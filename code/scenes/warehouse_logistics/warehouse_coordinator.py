"""Bonded Warehouse Logistics Cooperative Transport Coordinator (综保区厂仓物流多车协同运输).

Zero-hardcode multi-vehicle orchestrator auto-adapting to v1 (1T+1S), v2 (2T+2S, Berth A/B),
v3 (2T+3S, Berth D/E), SDK 0.1.3 / 0.1.4 (`junction_arms`), and competition layout changes:
1. Full-map traffic signal compliance (`obs.traffic_signals` + `static_data.traffic_signal_approaches`,
   zero red/yellow-light violations).
2. 15 km/h speed-limit zone proactive deceleration (<= 14.0 km/h) & 60 km/h global speed cap via TC/ABS.
3. State-based Signal A -> B -> C verification (immune to random hash object_ids!), <= 3.0 m key-visibility
   approach (`stop_radius_m = 1.8`), opportunistic all-vehicle submission, and passive coordinate caching of
   ALL visible task objects (including locked signals!).
4. Coordinated partitioned global-coverage search: fleet-wide 25 m coverage tracking + >= 45 m spatially
   separated targets across all available signal cars & waiting trucks (zero idle parked cars, zero pileups).
5. Full closed-road geofence (`ob_close_fence` + `ob_close_c1..c4` union OBB + road blocking from tick 0)
   with safe outside-zone Roadblock F scanning (<= 8.5 m).
6. Exclusive Roundabout Crossing (`junction_arms` SDK 0.1.4 exact stop-line + opposite-exit support AND
   0.1.3 geometric inference fallback): signal cars topologically banned, trucks stop behind stop line,
   `request_entry` -> cross to opposite exit -> full 4-corner exit -> `release` (with auto-nudge retry).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import ObstacleType, TrafficSignType, VehicleControl  # noqa: E402
from metacar_multiagent import (  # noqa: E402
    MultiVehicleSceneStaticData,
    ScenarioAPIError,
    ScenarioObservation,
    ScenarioObservedTaskObject,
    ScenarioSharedTaskObject,
    ScenarioTaskAPI,
    ScenarioTaskDefinition,
    ScenarioTaskState,
    ScenarioUncertaintyRegion,
    ScenarioVehicleState,
)

from core import OBB2D, metacar_ori_z_to_yaw, obb_corners, parse_speed_limit_text, world_to_ego  # noqa: E402
from multiagent import (  # noqa: E402
    BaseMultiAgentCoordinator,
    DynamicRoadGraph,
    FleetMotionController,
    MultiAgentRunner,
    SpeedZone,
    VehicleGoal,
)

logger = logging.getLogger(__name__)

_KEY_EXTRACT_RE = re.compile(r"(?:key|code|验证码|铭牌)\s*[:=：]\s*([A-Za-z0-9_\-]{2,32})", re.IGNORECASE)
_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{3,32}$")
_NON_KEY_WORDS = frozenset({"key", "code", "ready", "locked", "open", "available", "active", "verified", "key_visible"})
_DONE_STATES = frozenset(
    {"verified", "confirmed", "done", "completed", "delivered", "scanned", "blocked", "passed", "triggered"}
)
_READY_SIGNAL_STATES = frozenset(
    {"key_visible", "ready", "open", "available", "active", "unlocked", "pending_verify"}
)
_LOCKED_SIGNAL_STATES = frozenset({"locked", "disabled", "inactive"})


class RoundaboutStage(Enum):
    WAIT_PREREQ = "WAIT_PREREQ"
    STAGE_ENTRY = "STAGE_ENTRY"
    REQUESTING = "REQUESTING"
    CROSSING = "CROSSING"
    RELEASING = "RELEASING"
    DONE = "DONE"


@dataclass(frozen=True)
class _ParsedJunctionArm:
    """Normalized roundabout entry/exit arm parsed from SDK 0.1.4 `static_data.junction_arms`."""

    arm: str
    opposite_arm: str
    inbound_road_id: str
    inbound_lane_id: str
    exit_road_id: str
    exit_lane_id: str
    stop_line_p0: tuple[float, float]
    stop_line_p1: tuple[float, float]
    stop_line_mid: tuple[float, float]
    inbound_dir: tuple[float, float]  # unit vector pointing TOWARD roundabout across stop line
    entry_stage_xy: tuple[float, float]  # legal point behind stop line (nose clearance >= 3.0 m)
    exit_target_xy: tuple[float, float]  # legal point on opposite exit lane well past exit
    exit_dir: tuple[float, float]  # unit vector pointing OUTWARD along exit lane
    stop_line_radius: float


def _obj_xy(obj: ScenarioSharedTaskObject) -> tuple[float, float] | None:
    if obj.position is not None:
        return float(obj.position.x), float(obj.position.y)
    reg = obj.uncertainty_region
    if reg is not None:
        if reg.center is not None and (float(reg.radius_m or 0.0) > 0.0 or float(reg.diameter_m or 0.0) > 0.0):
            return float(reg.center.x), float(reg.center.y)
        if reg.minimum is not None and reg.maximum is not None:
            dx = abs(float(reg.maximum.x) - float(reg.minimum.x))
            dy = abs(float(reg.maximum.y) - float(reg.minimum.y))
            if dx > 1e-3 or dy > 1e-3:
                return (
                    0.5 * (float(reg.minimum.x) + float(reg.maximum.x)),
                    0.5 * (float(reg.minimum.y) + float(reg.maximum.y)),
                )
    return None


def _has_valid_uncertainty_region(reg: ScenarioUncertaintyRegion | None) -> bool:
    if reg is None:
        return False
    if reg.minimum is not None and reg.maximum is not None:
        if (
            abs(float(reg.maximum.x) - float(reg.minimum.x)) > 1.0
            or abs(float(reg.maximum.y) - float(reg.minimum.y)) > 1.0
        ):
            return True
    if reg.center is not None and (float(reg.radius_m or 0.0) > 1.0 or float(reg.diameter_m or 0.0) > 2.0):
        return True
    return False


def _extract_key(obs_obj: ScenarioObservedTaskObject) -> str | None:
    """Extract verification key from an observed signal object (supports API 0.1.3 & 0.1.4)."""
    st_low = (obs_obj.state or "").strip().lower()
    if st_low in _LOCKED_SIGNAL_STATES or st_low in _DONE_STATES:
        return None
    # Never run regex against obs_obj.state (which holds status strings like "key_visible"!)
    for val in (obs_obj.hint, obs_obj.display_name):
        if not val:
            continue
        text = str(val).strip()
        m = _KEY_EXTRACT_RE.search(text)
        if m:
            cand = m.group(1).strip()
            if cand and cand.lower() not in _NON_KEY_WORDS:
                return cand
    if obs_obj.hint and obs_obj.hint.strip():
        raw = obs_obj.hint.strip()
        for raw_tok in reversed(raw.split()):
            tok = raw_tok.strip(".,;:'\"()[]{}<>")
            if not tok or tok.lower() in _NON_KEY_WORDS:
                continue
            if st_low == "key_visible" or _ASCII_TOKEN_RE.match(tok):
                return tok
    return None


def _is_transporter_vehicle(role: str, vehicle_id: str, width_m: float) -> bool:
    r = (role or "").lower()
    if any(k in r for k in ("transport", "truck", "cargo", "delivery", "运输", "卡车")):
        return True
    if any(k in r for k in ("signal", "inspect", "scout", "patrol", "sedan", "信号", "巡检", "轿车")):
        return False
    if width_m >= 2.35:
        return True
    return vehicle_id.endswith(("_A", "_B"))


def _is_must_pass_object(obj: ScenarioSharedTaskObject) -> bool:
    oid = (obj.object_id or "").lower()
    otype = (obj.object_type or "").lower()
    dname = (obj.display_name or "").lower()
    if otype in ("must_pass", "waypoint", "beacon", "checkpoint", "target_o"):
        return True
    if oid in ("o", "point_o", "waypoint_o", "must_pass_o", "beacon_o") or "must_pass" in oid or "必经点" in dname:
        return True
    return False


def _is_roundabout_object(obj: ScenarioSharedTaskObject) -> bool:
    oid = (obj.object_id or "").lower()
    otype = (obj.object_type or "").lower()
    return otype in ("roundabout", "intersection") or "roundabout" in oid or "intersection" in oid


def _point_in_obb(px: float, py: float, z: OBB2D, pad: float = 0.0) -> bool:
    ex, ey = world_to_ego(px, py, z.cx, z.cy, z.yaw)
    return abs(ex) <= 0.5 * z.length + pad and abs(ey) <= 0.5 * z.width + pad


class WarehouseLogisticsCoordinator(BaseMultiAgentCoordinator):
    """Unified zero-hardcode coordinator for Bonded Warehouse Logistics (v1 / v2 / v3)."""

    def __init__(self, cruise_speed_kmh: float = 40.0) -> None:
        self.cruise_speed_mps = min(56.0, max(15.0, cruise_speed_kmh)) / 3.6
        self.static_data: MultiVehicleSceneStaticData | None = None
        self.task_def: ScenarioTaskDefinition | None = None
        self.road_graph: DynamicRoadGraph | None = None
        self.fleet: FleetMotionController | None = None

        self.transporter_ids: list[str] = []
        self.signal_car_ids: list[str] = []
        self.all_vehicle_ids: list[str] = []

        self._verified_signals: set[str] = set()
        self._roadblock_scanned: bool = False
        self._blocked_roads: set[str] = set()
        self._blocked_lanes: set[str] = set()
        self._closed_fence_road_ids: set[str] = set()
        self._closed_road_zones: list[OBB2D] = []
        self._closed_zone_has_cones: bool = False
        self._closed_zone_ends: list[tuple[float, float]] = []

        # Must-pass waypoint O state
        self._must_pass_id: str | None = None
        self._must_pass_xy: tuple[float, float] | None = None
        self._must_pass_done: bool = False
        self._must_pass_hold_timer: dict[str, float] = {}

        # Roundabout mutex & SDK 0.1.4 junction_arms state
        self._roundabout_id: str = "Roundabout"
        self._roundabout_xy: tuple[float, float] | None = None
        self._roundabout_radius_m: float = 12.0
        self._roundabout_explicit_size: bool = False
        self._roundabout_road_ids: set[str] = set()
        self._roundabout_ring_roads: set[str] = set()
        self._roundabout_arm_in_roads: set[str] = set()
        self._parsed_arms: list[_ParsedJunctionArm] = []
        self._truck_arm: dict[str, _ParsedJunctionArm] = {}
        self._rb_stage: dict[str, RoundaboutStage] = {}
        self._rb_entry_xy: dict[str, tuple[float, float]] = {}
        self._rb_exit_xy: dict[str, tuple[float, float]] = {}
        self._rb_exit_extra_m: dict[str, float] = {}
        self._rb_release_fails: dict[str, int] = {}

        # Berth assignment & delivery
        self._berth_assignment: dict[str, str] = {}
        self._delivered_berths: set[str] = set()
        self._delivered_transporters: set[str] = set()

        # Coordinated partitioned global-coverage search state
        self._global_search_pts: list[tuple[float, float]] = []
        self._ever_covered_idx: set[int] = set()
        self._covered_search_idx: set[int] = set()
        self._veh_search_idx: dict[str, int] = {}
        self._veh_search_age: dict[str, float] = {}
        self._veh_search_best_dist: dict[str, float] = {}
        self._veh_search_no_prog_s: dict[str, float] = {}
        self._veh_skip_until: dict[tuple[str, int], float] = {}
        self._veh_sector_x: dict[str, float] = {}
        self._veh_last_move_xy: dict[str, tuple[float, float]] = {}
        self._veh_stationary_s: dict[str, float] = {}
        self._last_active_signal_id: str | None = None
        self._signal_owner: str | None = None
        self._signal_best_dist = math.inf
        self._signal_progress_at = 0.0
        self._signal_retry_after: dict[str, float] = {}
        self._route_cache: dict[tuple, tuple[float, tuple[float, float], float, float]] = {}
        self._rb_coverage_reset_done: bool = False
        self._search_waypoints: dict[str, list[tuple[float, float]]] = {}
        self._search_cursor: dict[tuple[str, str], int] = {}
        self._seen_obj_xy: dict[str, tuple[float, float]] = {}

        self._interact_cooldown: dict[tuple[str, str, str], float] = {}
        self._known_speed_zone_ids: set[str] = set()
        self._non_collidable_ids: set[str] = set()

    def _build_closed_road_geofence(self, static_data: MultiVehicleSceneStaticData) -> None:
        """Build full closed-road geofence covering `ob_close_fence` + all `ob_close_c1..c4` cones."""
        assert self.road_graph is not None
        close_fences = []
        close_cones = []
        for sobj in static_data.static_objects or []:
            sid_low = sobj.id.lower()
            name = sobj.display_name or ""
            if "close_fence" in sid_low or ("fence" in sid_low and "close" in sid_low):
                close_fences.append(sobj)
            elif "close_c" in sid_low or ("封闭" in name and ("锥" in name or "筒" in name)):
                close_cones.append(sobj)

        if close_fences and close_cones:
            self._closed_zone_has_cones = True
            all_pts = [(float(o.position.x), float(o.position.y)) for o in close_fences + close_cones]
            cone_pts = [(float(o.position.x), float(o.position.y)) for o in close_cones]

            # Principal axis along closed road from farthest cone pair (fallback: perpendicular to fence yaw)
            best_pair_d = 0.0
            ux, uy = 0.0, 1.0
            for i in range(len(cone_pts)):
                for j in range(i + 1, len(cone_pts)):
                    dx = cone_pts[j][0] - cone_pts[i][0]
                    dy = cone_pts[j][1] - cone_pts[i][1]
                    d = math.hypot(dx, dy)
                    if d > best_pair_d:
                        best_pair_d = d
                        ux, uy = dx / d, dy / d
            if best_pair_d < 4.0:
                fyaw = metacar_ori_z_to_yaw(float(close_fences[0].orientation_degrees.z))
                ux, uy = -math.sin(fyaw), math.cos(fyaw)

            cx0 = sum(p[0] for p in all_pts) / len(all_pts)
            cy0 = sum(p[1] for p in all_pts) / len(all_pts)
            nx, ny = -uy, ux

            s_vals = [(p[0] - cx0) * ux + (p[1] - cy0) * uy for p in all_pts]
            d_vals = [(p[0] - cx0) * nx + (p[1] - cy0) * ny for p in all_pts]

            s_min = min(s_vals) - 1.6
            s_max = max(s_vals) + 1.6
            s_mid = 0.5 * (s_min + s_max)
            d_min = min(d_vals)
            d_max = max(d_vals)
            d_mid = 0.5 * (d_min + d_max)

            box_cx = cx0 + s_mid * ux + d_mid * nx
            box_cy = cy0 + s_mid * uy + d_mid * ny
            box_len = max(s_max - s_min, 16.0)
            # Rule: "中心线两侧各 7 米" -> width >= 15.2 m (strictly wider than +-7.0 m zero-out!)
            box_width = max(15.2, (d_max - d_min) + 5.0)
            box_yaw = math.atan2(uy, ux)

            closed_obb = OBB2D(cx=box_cx, cy=box_cy, yaw=box_yaw, length=box_len, width=box_width)
            self._closed_road_zones.append(closed_obb)

            # Block ALL roads/lanes intersecting this full closed zone from tick 0!
            for key, node in self.road_graph.nodes.items():
                if self.road_graph._node_hits_forbidden(node, [closed_obb]):
                    self._closed_fence_road_ids.add(node.road_id)
                    self._blocked_roads.add(node.road_id)
                    self._blocked_lanes.add(key)

            # Precompute safe outside ends (east exit preferred first: "扫码点位于东口外")
            end_lo = (box_cx + (-0.5 * box_len - 4.0) * ux, box_cy + (-0.5 * box_len - 4.0) * uy)
            end_hi = (box_cx + (0.5 * box_len + 4.0) * ux, box_cy + (0.5 * box_len + 4.0) * uy)
            east_cones = [o for o in close_cones if "东" in (o.display_name or "") or "east" in o.id.lower()]
            ends_raw = [end_lo, end_hi]
            if east_cones:
                ex_avg = sum(float(o.position.x) for o in east_cones) / len(east_cones)
                ey_avg = sum(float(o.position.y) for o in east_cones) / len(east_cones)
                ends_raw.sort(key=lambda p: math.hypot(p[0] - ex_avg, p[1] - ey_avg))
            self._closed_zone_ends = []
            for ep in ends_raw:
                snapped = self.road_graph.snap_to_legal_road(
                    ep[0],
                    ep[1],
                    blocked_roads=self._blocked_roads,
                    forbidden_zones=self._closed_road_zones,
                )
                self._closed_zone_ends.append(snapped or ep)
        else:
            for sobj in close_fences:
                yaw = metacar_ori_z_to_yaw(float(sobj.orientation_degrees.z))
                self._closed_road_zones.append(
                    OBB2D(
                        cx=float(sobj.position.x),
                        cy=float(sobj.position.y),
                        yaw=yaw,
                        length=max(float(sobj.length_m) + 8.0, 12.0),
                        width=max(float(sobj.width_m) + 8.0, 12.0),
                    )
                )

    def _find_lane_node(self, road_id: str, lane_id: str):
        assert self.road_graph is not None
        direct = self.road_graph.nodes.get(f"{road_id}:{lane_id}")
        if direct is not None:
            return direct
        for k in self.road_graph.road_to_nodes.get(road_id, ()):
            nd = self.road_graph.nodes[k]
            if nd.lane_id == lane_id:
                return nd
        keys = self.road_graph.road_to_nodes.get(road_id, ())
        return self.road_graph.nodes[keys[0]] if keys else None

    def _setup_roundabout_geometry(self, static_data: MultiVehicleSceneStaticData) -> None:
        """Configure roundabout mutex zones from SDK 0.1.4 `junction_arms` or 0.1.3 road geometry."""
        assert self.road_graph is not None
        raw_arms: list[Any] = list(getattr(static_data, "junction_arms", None) or [])
        is_large_map = len(static_data.roads or []) > 30

        if raw_arms:
            # Infer roundabout center from stop-line midpoints if shared object lacked position
            sl_mids: list[tuple[float, float]] = []
            for arm in raw_arms:
                sl = getattr(arm, "stop_line", None)
                if sl and len(sl) >= 2:
                    sl_mids.append((0.5 * (float(sl[0].x) + float(sl[1].x)), 0.5 * (float(sl[0].y) + float(sl[1].y))))
            if self._roundabout_xy is None and sl_mids:
                self._roundabout_xy = (
                    sum(p[0] for p in sl_mids) / len(sl_mids),
                    sum(p[1] for p in sl_mids) / len(sl_mids),
                )

            assert self._roundabout_xy is not None
            rx, ry = self._roundabout_xy
            max_truck_len = max((float(v.length_m or 6.0) for v in static_data.vehicles), default=6.2)
            # Standoff behind stop line so truck center + 0.5*len + stop_radius never crosses stop line!
            stage_back_m = 0.5 * max_truck_len + 3.4

            self._parsed_arms = []
            self._roundabout_arm_in_roads = set()
            exit_road_ids: set[str] = set()

            for arm in raw_arms:
                in_rid = str(getattr(arm, "inbound_road_id", ""))
                in_lid = str(getattr(arm, "inbound_lane_id", ""))
                ex_rid = str(getattr(arm, "exit_road_id", ""))
                ex_lid = str(getattr(arm, "exit_lane_id", ""))
                sl = getattr(arm, "stop_line", None)
                if not sl or len(sl) < 2:
                    continue
                p0 = (float(sl[0].x), float(sl[0].y))
                p1 = (float(sl[1].x), float(sl[1].y))
                sl_mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                sl_r = math.hypot(sl_mid[0] - rx, sl_mid[1] - ry)

                in_node = self._find_lane_node(in_rid, in_lid)
                ex_node = self._find_lane_node(ex_rid, ex_lid)

                # Inbound unit direction pointing INTO roundabout across stop_line
                if in_node is not None:
                    in_ux, in_uy = math.cos(in_node.end_yaw), math.sin(in_node.end_yaw)
                    # Ensure vector points toward roundabout center
                    if (rx - sl_mid[0]) * in_ux + (ry - sl_mid[1]) * in_uy < 0.0:
                        in_ux, in_uy = -in_ux, -in_uy
                else:
                    dx, dy = rx - sl_mid[0], ry - sl_mid[1]
                    dn = max(1e-3, math.hypot(dx, dy))
                    in_ux, in_uy = dx / dn, dy / dn

                # Compute entry staging point strictly behind stop line along inbound lane
                raw_stage = (sl_mid[0] - stage_back_m * in_ux, sl_mid[1] - stage_back_m * in_uy)
                stage_xy = raw_stage
                if in_node is not None and len(in_node.points) >= 2:
                    # Walk backwards along in_node polyline from stop_line projection
                    pts = in_node.points
                    best_pt = None
                    best_err = float("inf")
                    for idx in range(len(pts)):
                        px, py = float(pts[idx, 0]), float(pts[idx, 1])
                        behind = (sl_mid[0] - px) * in_ux + (sl_mid[1] - py) * in_uy
                        if behind >= 0.5 * max_truck_len + 2.5:
                            err = abs(behind - stage_back_m)
                            if err < best_err:
                                best_err = err
                                best_pt = (px, py)
                    if best_pt is not None:
                        stage_xy = best_pt
                    else:
                        snapped_stage = self.road_graph.snap_to_legal_road(
                            raw_stage[0], raw_stage[1], blocked_roads=self._blocked_roads
                        )
                        if (
                            snapped_stage is not None
                            and (sl_mid[0] - snapped_stage[0]) * in_ux + (sl_mid[1] - snapped_stage[1]) * in_uy
                            >= 0.5 * max_truck_len + 2.0
                            and math.hypot(snapped_stage[0] - raw_stage[0], snapped_stage[1] - raw_stage[1]) <= 12.0
                        ):
                            stage_xy = snapped_stage

                # Compute exit target point well past exit end of exit_lane
                if ex_node is not None:
                    ex_ux, ex_uy = math.cos(ex_node.end_yaw), math.sin(ex_node.end_yaw)
                    if (ex_node.end_xy[0] - rx) * ex_ux + (ex_node.end_xy[1] - ry) * ex_uy < 0.0:
                        ex_ux, ex_uy = -ex_ux, -ex_uy
                    ex_dist = math.hypot(ex_node.end_xy[0] - rx, ex_node.end_xy[1] - ry)
                    if ex_dist >= sl_r + 8.0:
                        exit_xy = ex_node.end_xy
                    else:
                        exit_xy = (
                            ex_node.end_xy[0] + (sl_r + 8.5 - ex_dist) * ex_ux,
                            ex_node.end_xy[1] + (sl_r + 8.5 - ex_dist) * ex_uy,
                        )
                else:
                    ex_ux, ex_uy = in_ux, in_uy
                    exit_xy = (rx + (sl_r + 9.0) * ex_ux, ry + (sl_r + 9.0) * ex_uy)

                self._parsed_arms.append(
                    _ParsedJunctionArm(
                        arm=str(getattr(arm, "arm", "")),
                        opposite_arm=str(getattr(arm, "opposite_arm", "")),
                        inbound_road_id=in_rid,
                        inbound_lane_id=in_lid,
                        exit_road_id=ex_rid,
                        exit_lane_id=ex_lid,
                        stop_line_p0=p0,
                        stop_line_p1=p1,
                        stop_line_mid=sl_mid,
                        inbound_dir=(in_ux, in_uy),
                        entry_stage_xy=stage_xy,
                        exit_target_xy=exit_xy,
                        exit_dir=(ex_ux, ex_uy),
                        stop_line_radius=sl_r,
                    )
                )
                if in_rid:
                    self._roundabout_arm_in_roads.add(in_rid)
                if ex_rid:
                    exit_road_ids.add(ex_rid)

            if self._parsed_arms:
                self._roundabout_radius_m = max(a.stop_line_radius for a in self._parsed_arms)
                self._roundabout_explicit_size = True
                # Identify interior ring roads strictly inside stop lines (distinct from inbound arms!)
                for rd in static_data.roads or []:
                    rid = str(rd.id)
                    if rid in self._roundabout_arm_in_roads or rid in exit_road_ids:
                        continue
                    if "roundabout" in rid.lower():
                        self._roundabout_ring_roads.add(rid)
                        continue
                    mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                    my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                    if math.hypot(mx - rx, my - ry) <= self._roundabout_radius_m + 0.5:
                        self._roundabout_ring_roads.add(rid)
                        continue
                    for ln in rd.lanes or []:
                        pts = ln.path_points or []
                        if any(
                            math.hypot(float(p.x) - rx, float(p.y) - ry) < self._roundabout_radius_m - 0.5
                            for p in pts[:: max(1, len(pts) // 6)]
                        ):
                            self._roundabout_ring_roads.add(rid)
                            break

                # Block BOTH ring roads AND all inbound arm roads for signal cars & unauthorized trucks!
                self._roundabout_road_ids |= self._roundabout_ring_roads | self._roundabout_arm_in_roads
                return

        # Fallback (SDK 0.1.3 / maps without junction_arms): infer roundabout outer radius geometrically
        if self._roundabout_xy is not None:
            rx, ry = self._roundabout_xy
            if not self._roundabout_explicit_size:
                ring_outer_r = 0.0
                stopline_r = 0.0
                for rd in static_data.roads or []:
                    for sl_p in rd.stop_line or []:
                        d_sl = math.hypot(float(sl_p.x) - rx, float(sl_p.y) - ry)
                        if 10.0 <= d_sl <= 48.0:
                            stopline_r = max(stopline_r, d_sl)
                    for ln in rd.lanes or []:
                        pts = ln.path_points or []
                        if len(pts) < 2:
                            continue
                        for i in range(len(pts) - 1):
                            p0, p1 = pts[i], pts[i + 1]
                            mx = 0.5 * (float(p0.x) + float(p1.x))
                            my = 0.5 * (float(p0.y) + float(p1.y))
                            rad = math.hypot(mx - rx, my - ry)
                            if 8.0 <= rad <= 42.0:
                                dx, dy = float(p1.x) - float(p0.x), float(p1.y) - float(p0.y)
                                seg_l = math.hypot(dx, dy)
                                if seg_l > 0.2:
                                    radial_dot = abs(((mx - rx) * dx + (my - ry) * dy) / (rad * seg_l))
                                    if radial_dot < 0.45:
                                        ring_outer_r = max(ring_outer_r, rad)
                self._roundabout_radius_m = max(
                    ring_outer_r + 3.5 if ring_outer_r > 0.0 else 0.0,
                    stopline_r + 2.0 if stopline_r > 0.0 else 0.0,
                    29.0 if is_large_map else 12.0,
                )

            # SDK 0.1.3 large-map arm inference: reconstruct real N/S/E/W inbound & opposite exit arms
            # from road geometry so trucks NEVER target diagonal off-road entry/exit coordinates!
            if is_large_map and self._infer_roundabout_arms_from_roads(static_data):
                return

            block_r = self._roundabout_radius_m + (3.5 if is_large_map else 3.0)
            for rd in static_data.roads or []:
                rid = str(rd.id)
                if "roundabout" in rid.lower():
                    self._roundabout_road_ids.add(rid)
                    self._roundabout_ring_roads.add(rid)
                    continue
                mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                if math.hypot(mx - rx, my - ry) <= block_r:
                    self._roundabout_road_ids.add(rid)
                    self._roundabout_ring_roads.add(rid)
                    continue
                if is_large_map:
                    hit_rb = False
                    for ln in rd.lanes or []:
                        pts = ln.path_points or []
                        for p in pts[:: max(1, len(pts) // 6)]:
                            if math.hypot(float(p.x) - rx, float(p.y) - ry) <= self._roundabout_radius_m + 1.5:
                                hit_rb = True
                                break
                        if hit_rb:
                            break
                    if hit_rb:
                        self._roundabout_road_ids.add(rid)
                        self._roundabout_ring_roads.add(rid)

    def _infer_roundabout_arms_from_roads(self, static_data: MultiVehicleSceneStaticData) -> bool:
        """Infer canonical N/S/E/W roundabout arms from road geometry when SDK 0.1.3 omits `junction_arms`."""
        assert self.road_graph is not None
        if self._roundabout_xy is None:
            return False
        rx, ry = self._roundabout_xy
        rb_r = self._roundabout_radius_m
        r_min = max(10.0, rb_r - 8.0)
        r_max = rb_r + 16.0

        def _quadrant(px: float, py: float) -> str:
            ang = math.degrees(math.atan2(py - ry, px - rx))
            if -45.0 <= ang < 45.0:
                return "E"
            if 45.0 <= ang < 135.0:
                return "N"
            if ang >= 135.0 or ang < -135.0:
                return "W"
            return "S"

        opp_map = {"N": "S", "S": "N", "E": "W", "W": "E"}
        in_by_q: dict[str, tuple[float, Any, tuple[float, float], tuple[float, float], tuple[float, float]]] = {}
        out_by_q: dict[str, tuple[float, Any]] = {}

        for rd in static_data.roads or []:
            rid = str(rd.id)
            if rid in self._blocked_roads or "roundabout" in rid.lower():
                continue
            bx, by = float(rd.begin_pos.x), float(rd.begin_pos.y)
            ex, ey = float(rd.end_pos.x), float(rd.end_pos.y)
            rd_len = math.hypot(ex - bx, ey - by)
            if rd_len < 6.0:
                continue
            ux, uy = (ex - bx) / rd_len, (ey - by) / rd_len

            # Check inbound arm candidate (end/stop_line near ring, pointing INWARD toward center)
            sl_pts = rd.stop_line or []
            if len(sl_pts) >= 2:
                p0 = (float(sl_pts[0].x), float(sl_pts[0].y))
                p1 = (float(sl_pts[-1].x), float(sl_pts[-1].y))
                sl_mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
            else:
                sl_mid = (ex, ey)
                p0 = (ex - 1.8 * (-uy), ey - 1.8 * ux)
                p1 = (ex + 1.8 * (-uy), ey + 1.8 * ux)
            d_end = math.hypot(sl_mid[0] - rx, sl_mid[1] - ry)
            if r_min <= d_end <= r_max:
                to_c_x = (rx - sl_mid[0]) / max(d_end, 1e-3)
                to_c_y = (ry - sl_mid[1]) / max(d_end, 1e-3)
                if ux * to_c_x + uy * to_c_y >= 0.65:
                    q = _quadrant(sl_mid[0], sl_mid[1])
                    # Prefer roads with explicit stop_line and closest to nominal ring radius
                    rank = abs(d_end - rb_r) - (4.0 if len(sl_pts) >= 2 else 0.0)
                    if q not in in_by_q or rank < in_by_q[q][0]:
                        in_by_q[q] = (rank, rd, p0, p1, sl_mid)

            # Check exit arm candidate (begin_pos near ring, pointing OUTWARD from center)
            d_beg = math.hypot(bx - rx, by - ry)
            if r_min <= d_beg <= r_max:
                from_c_x = (bx - rx) / max(d_beg, 1e-3)
                from_c_y = (by - ry) / max(d_beg, 1e-3)
                if ux * from_c_x + uy * from_c_y >= 0.65:
                    q = _quadrant(bx, by)
                    rank = abs(d_beg - rb_r)
                    if q not in out_by_q or rank < out_by_q[q][0]:
                        out_by_q[q] = (rank, rd)

        pairs = [(q, opp_map[q]) for q in in_by_q if opp_map[q] in out_by_q]
        if len(pairs) < 2:
            return False

        max_truck_len = max((float(v.length_m or 6.0) for v in static_data.vehicles), default=6.2)
        stage_back_m = 0.5 * max_truck_len + 3.4
        self._parsed_arms = []
        self._roundabout_arm_in_roads = set()
        exit_road_ids: set[str] = set()

        for arm_q, opp_q in pairs:
            _, in_rd, p0, p1, sl_mid = in_by_q[arm_q]
            _, ex_rd = out_by_q[opp_q]
            in_rid = str(in_rd.id)
            ex_rid = str(ex_rd.id)
            in_lid = str(in_rd.lanes[0].id) if in_rd.lanes else ""
            ex_lid = str(ex_rd.lanes[0].id) if ex_rd.lanes else ""
            sl_r = math.hypot(sl_mid[0] - rx, sl_mid[1] - ry)

            in_node = self._find_lane_node(in_rid, in_lid)
            ex_node = self._find_lane_node(ex_rid, ex_lid)
            if in_node is not None:
                in_ux, in_uy = math.cos(in_node.end_yaw), math.sin(in_node.end_yaw)
                if (rx - sl_mid[0]) * in_ux + (ry - sl_mid[1]) * in_uy < 0.0:
                    in_ux, in_uy = -in_ux, -in_uy
            else:
                dx, dy = rx - sl_mid[0], ry - sl_mid[1]
                dn = max(1e-3, math.hypot(dx, dy))
                in_ux, in_uy = dx / dn, dy / dn

            raw_stage = (sl_mid[0] - stage_back_m * in_ux, sl_mid[1] - stage_back_m * in_uy)
            stage_xy = raw_stage
            if in_node is not None and len(in_node.points) >= 2:
                best_pt = None
                best_err = float("inf")
                for idx in range(len(in_node.points)):
                    px, py = float(in_node.points[idx, 0]), float(in_node.points[idx, 1])
                    behind = (sl_mid[0] - px) * in_ux + (sl_mid[1] - py) * in_uy
                    if behind >= 0.5 * max_truck_len + 2.5:
                        err = abs(behind - stage_back_m)
                        if err < best_err:
                            best_err = err
                            best_pt = (px, py)
                if best_pt is not None:
                    stage_xy = best_pt

            if ex_node is not None:
                ex_ux, ex_uy = math.cos(ex_node.end_yaw), math.sin(ex_node.end_yaw)
                if (ex_node.end_xy[0] - rx) * ex_ux + (ex_node.end_xy[1] - ry) * ex_uy < 0.0:
                    ex_ux, ex_uy = -ex_ux, -ex_uy
                ex_dist = math.hypot(ex_node.end_xy[0] - rx, ex_node.end_xy[1] - ry)
                if ex_dist >= sl_r + 8.0:
                    exit_xy = ex_node.end_xy
                else:
                    exit_xy = (
                        ex_node.end_xy[0] + (sl_r + 8.5 - ex_dist) * ex_ux,
                        ex_node.end_xy[1] + (sl_r + 8.5 - ex_dist) * ex_uy,
                    )
            else:
                ex_ux, ex_uy = in_ux, in_uy
                exit_xy = (rx + (sl_r + 9.0) * ex_ux, ry + (sl_r + 9.0) * ex_uy)

            self._parsed_arms.append(
                _ParsedJunctionArm(
                    arm=arm_q,
                    opposite_arm=opp_q,
                    inbound_road_id=in_rid,
                    inbound_lane_id=in_lid,
                    exit_road_id=ex_rid,
                    exit_lane_id=ex_lid,
                    stop_line_p0=p0,
                    stop_line_p1=p1,
                    stop_line_mid=sl_mid,
                    inbound_dir=(in_ux, in_uy),
                    entry_stage_xy=stage_xy,
                    exit_target_xy=exit_xy,
                    exit_dir=(ex_ux, ex_uy),
                    stop_line_radius=sl_r,
                )
            )
            self._roundabout_arm_in_roads.add(in_rid)
            exit_road_ids.add(ex_rid)

        self._roundabout_radius_m = max(self._roundabout_radius_m, max(a.stop_line_radius for a in self._parsed_arms))
        self._roundabout_explicit_size = True
        for rd in static_data.roads or []:
            rid = str(rd.id)
            if rid in self._roundabout_arm_in_roads or rid in exit_road_ids:
                continue
            if "roundabout" in rid.lower():
                self._roundabout_ring_roads.add(rid)
                continue
            mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
            my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
            if math.hypot(mx - rx, my - ry) <= self._roundabout_radius_m + 0.5:
                self._roundabout_ring_roads.add(rid)
                continue
            for ln in rd.lanes or []:
                pts = ln.path_points or []
                if any(
                    math.hypot(float(p.x) - rx, float(p.y) - ry) < self._roundabout_radius_m - 0.5
                    for p in pts[:: max(1, len(pts) // 6)]
                ):
                    self._roundabout_ring_roads.add(rid)
                    break
        self._roundabout_road_ids |= self._roundabout_ring_roads | self._roundabout_arm_in_roads
        return True

    def _build_global_search_points(self) -> None:
        """Build 15 m-spaced legal non-roundabout, non-closed-road, obstacle-free search grid.

        15.0 m point spacing + 14.0 m coverage-mark radius = 29.0 m < 30.0 m sensor radius
        (mathematically eliminates triangle-inequality blind spots across the entire map!).
        """
        assert self.road_graph is not None
        blocked = set(self._blocked_roads) | set(self._roundabout_road_ids)
        rb_pad = self._roundabout_radius_m + (4.5 if len(self.road_graph.roads) > 30 else 2.5)

        # Exclude points sitting right on top of cones / water barriers / guardrails!
        obs_exclusions: list[tuple[float, float, float]] = []
        if self.static_data is not None:
            for sobj in self.static_data.static_objects or []:
                if sobj.id in self._non_collidable_ids:
                    continue
                rad = max(4.2, 0.5 * math.hypot(float(sobj.length_m), float(sobj.width_m)) + 2.4)
                obs_exclusions.append((float(sobj.position.x), float(sobj.position.y), rad))

        raw_pts: list[tuple[float, float]] = []
        for key, node in self.road_graph.nodes.items():
            if node.road_id in blocked or node.lane_id in self._blocked_lanes or key in self._blocked_lanes:
                continue
            if self._closed_road_zones and self.road_graph._node_hits_forbidden(node, self._closed_road_zones):
                continue
            pts = node.points
            # Sample every ~14 m along all lanes so no road segment or parking spur goes uncovered!
            n_samples = max(1, int(math.ceil(node.length_m / 14.0)))
            for k in range(n_samples):
                frac = (k + 0.5) / n_samples
                # Some long lanes only provide their two endpoints.
                s = frac * node.length_m
                px = float(np.interp(s, node.cum_s, pts[:, 0]))
                py = float(np.interp(s, node.cum_s, pts[:, 1]))
                if self._roundabout_xy is not None:
                    if math.hypot(px - self._roundabout_xy[0], py - self._roundabout_xy[1]) <= rb_pad:
                        continue
                if any(_point_in_obb(px, py, z, pad=2.0) for z in self._closed_road_zones):
                    continue
                if any(
                    abs(px - ox) < orad and abs(py - oy) < orad and math.hypot(px - ox, py - oy) < orad
                    for ox, oy, orad in obs_exclusions
                ):
                    continue
                raw_pts.append((px, py))

        # Downsample to 15.0 m spacing (15 m + 14 m cover radius = 29 m < 30 m sensor radius!)
        spaced: list[tuple[float, float]] = []
        for pt in raw_pts:
            if all(abs(pt[0] - q[0]) >= 15.0 or abs(pt[1] - q[1]) >= 15.0 or math.hypot(pt[0] - q[0], pt[1] - q[1]) >= 15.0 for q in spaced):
                spaced.append(pt)
        self._global_search_pts = spaced
        self._ever_covered_idx.clear()
        self._covered_search_idx.clear()
        self._veh_search_idx.clear()
        self._veh_search_age.clear()
        self._veh_search_best_dist.clear()
        self._veh_search_no_prog_s.clear()
        self._veh_skip_until.clear()

    def on_start(
        self,
        api: ScenarioTaskAPI,
        static_data: MultiVehicleSceneStaticData,
        task_def: ScenarioTaskDefinition,
    ) -> None:
        self.static_data = static_data
        self.task_def = task_def
        self.road_graph = DynamicRoadGraph(static_data.roads, prefer_local_links=True)
        self._route_cache.clear()
        self._signal_owner = None
        self._signal_retry_after.clear()

        non_collidable: set[str] = set()
        speed_zones: list[SpeedZone] = []

        # 1. Inspect shared task objects for beacons, roundabout, roadblocks, and non-collidable markers
        for obj in task_def.shared_task_objects or []:
            otype = (obj.object_type or "").lower()
            if otype in ("signal", "berth", "roundabout", "intersection") or _is_must_pass_object(obj):
                non_collidable.add(obj.object_id)
            if _is_must_pass_object(obj):
                self._must_pass_id = obj.object_id
                self._must_pass_xy = _obj_xy(obj)
            elif _is_roundabout_object(obj):
                self._roundabout_id = obj.object_id
                self._roundabout_xy = _obj_xy(obj)
                if obj.length_m > 4.0 or obj.width_m > 4.0:
                    self._roundabout_explicit_size = True
                    self._roundabout_radius_m = max(8.0, 0.5 * max(float(obj.length_m), float(obj.width_m)) + 2.0)
                for rid in obj.road_ids or []:
                    self._roundabout_road_ids.add(str(rid))

        # 2. Build full closed-road geofence (`ob_close_fence` + `ob_close_c1..c4`) & static speed zones
        self._build_closed_road_geofence(static_data)

        for sobj in static_data.static_objects or []:
            sid_low = sobj.id.lower()
            cat_low = (sobj.category or "").lower()
            if "must_pass" in sid_low or sid_low in ("o", "point_o", "beacon_o"):
                non_collidable.add(sobj.id)
                if self._must_pass_xy is None:
                    self._must_pass_id = sobj.id
                    self._must_pass_xy = (float(sobj.position.x), float(sobj.position.y))
            elif "speed" in sid_low or "speed" in cat_low or "限速" in (sobj.display_name or ""):
                non_collidable.add(sobj.id)
                lim_mps = parse_speed_limit_text(sobj.display_name or sobj.id) or (15.0 / 3.6)
                safe_lim = max(2.5, lim_mps - (1.0 / 3.6))
                speed_zones.append(
                    SpeedZone(
                        zone_id=sobj.id,
                        obb=OBB2D(
                            cx=float(sobj.position.x),
                            cy=float(sobj.position.y),
                            yaw=metacar_ori_z_to_yaw(float(sobj.orientation_degrees.z)),
                            length=max(float(sobj.length_m), 20.0),
                            width=max(float(sobj.width_m), 11.0),
                        ),
                        limit_mps=safe_lim,
                    )
                )
                self._known_speed_zone_ids.add(sobj.id)

        # 3. Any RoadInfo marked with SPEED_LIMIT_SIGN defaults to safe 14.0 km/h (1.5 km/h margin under 15.5!)
        for rd in static_data.roads or []:
            if rd.traffic_sign_type == TrafficSignType.SPEED_LIMIT_SIGN:
                mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                rd_len = max(
                    14.0,
                    math.hypot(float(rd.end_pos.x) - float(rd.begin_pos.x), float(rd.end_pos.y) - float(rd.begin_pos.y)),
                )
                rd_yaw = math.atan2(
                    float(rd.end_pos.y) - float(rd.begin_pos.y), float(rd.end_pos.x) - float(rd.begin_pos.x)
                )
                zid = f"road_speed_{rd.id}"
                speed_zones.append(
                    SpeedZone(
                        zone_id=zid,
                        obb=OBB2D(cx=mx, cy=my, yaw=rd_yaw, length=rd_len + 6.0, width=12.5),
                        limit_mps=14.0 / 3.6,
                    )
                )
                self._known_speed_zone_ids.add(zid)

        # 4. Roundabout geometry (SDK 0.1.4 `junction_arms` OR 0.1.3 dynamic inference)
        self._non_collidable_ids = set(non_collidable)
        self._setup_roundabout_geometry(static_data)

        # 5. Build fleet-wide cooperative coverage search points
        self._build_global_search_points()

        self.fleet = FleetMotionController(
            static_data=static_data,
            road_graph=self.road_graph,
            default_speed_mps=self.cruise_speed_mps,
            speed_zones=speed_zones,
            non_collidable_object_ids=non_collidable,
            warehouse_traffic=len(static_data.roads or []) > 30,
        )

        self.transporter_ids = []
        self.signal_car_ids = []
        for v in static_data.vehicles:
            if _is_transporter_vehicle(v.role, v.vehicle_id, float(v.width_m)):
                self.transporter_ids.append(v.vehicle_id)
                self._rb_stage[v.vehicle_id] = RoundaboutStage.WAIT_PREREQ
            else:
                self.signal_car_ids.append(v.vehicle_id)
        self.all_vehicle_ids = self.transporter_ids + self.signal_car_ids

        logger.info(
            "WarehouseLogisticsCoordinator initialized (fleet %dT+%dS): trucks=%s signals=%s "
            "roundabout=%s@%s(r=%.1fm,arms=%d,blocked_roads=%d) closed_zones=%d(roads=%d) "
            "must_pass=%s@%s search_pts=%d speed_zones=%d",
            len(self.transporter_ids),
            len(self.signal_car_ids),
            self.transporter_ids,
            self.signal_car_ids,
            self._roundabout_id,
            self._roundabout_xy,
            self._roundabout_radius_m,
            len(self._parsed_arms),
            len(self._roundabout_road_ids),
            len(self._closed_road_zones),
            len(self._closed_fence_road_ids),
            self._must_pass_id,
            self._must_pass_xy,
            len(self._global_search_pts),
            len(speed_zones),
        )

    def _can_interact(self, vid: str, oid: str, action: str, elapsed_s: float, min_gap: float = 0.45) -> bool:
        key = (vid, oid, action)
        if elapsed_s - self._interact_cooldown.get(key, -1e9) < min_gap:
            return False
        self._interact_cooldown[key] = elapsed_s
        return True

    def _safe_interact(
        self,
        api: ScenarioTaskAPI,
        vid: str,
        oid: str,
        action: str,
        payload: dict[str, str] | str | None = None,
    ):
        try:
            res = api.interact(vid, oid, action, payload)
            logger.info(
                "Warehouse interact(%s, %s, %s) -> granted=%s state=%s msg=%s",
                vid,
                oid,
                action,
                res.granted,
                res.object_state,
                res.message,
            )
            return res
        except (ScenarioAPIError, ValueError) as exc:
            logger.warning("Warehouse interact(%s, %s, %s) error: %s", vid, oid, action, exc)
            return None

    def _select_active_signal(
        self,
        signal_objs: Sequence[ScenarioSharedTaskObject],
        observations: Mapping[str, ScenarioObservation],
    ) -> ScenarioSharedTaskObject | None:
        """Select the currently active/ready unverified signal (immune to random hash object_ids!)."""
        # Track any signal whose live observation reports ready/key_visible
        vis_ready_ids: set[str] = set()
        for obs in observations.values():
            for item in obs.visible_objects or []:
                if (item.object_type or "").lower() == "signal":
                    vst = (item.state or "").strip().lower()
                    if vst in _READY_SIGNAL_STATES or _extract_key(item) is not None:
                        vis_ready_ids.add(item.object_id)

        unverified = [
            o
            for o in signal_objs
            if o.object_id not in self._verified_signals and (o.state or "").strip().lower() not in _DONE_STATES
        ]
        if not unverified:
            return None

        def _rank(o: ScenarioSharedTaskObject) -> tuple[int, int, str]:
            st = (o.state or "").strip().lower()
            known_pos = 0 if (o.position is not None or o.object_id in self._seen_obj_xy) else 1
            if o.object_id in vis_ready_ids or st in _READY_SIGNAL_STATES:
                return (0, known_pos, o.object_id)
            if st not in _LOCKED_SIGNAL_STATES and st != "":
                return (1, known_pos, o.object_id)
            if st == "" and known_pos == 0:
                return (2, 0, o.object_id)
            if st == "":
                return (3, 1, o.object_id)
            return (4, known_pos, o.object_id)

        unverified.sort(key=_rank)
        return unverified[0]

    def _sync_state_and_speed_signs(
        self,
        task_state: ScenarioTaskState,
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        dt: float,
    ) -> dict[str, ScenarioSharedTaskObject]:
        assert self.fleet is not None
        shared_map: dict[str, ScenarioSharedTaskObject] = {}
        for obj in task_state.shared_task_objects or []:
            shared_map[obj.object_id] = obj
        for obs in observations.values():
            for obj in obs.shared_task_objects or []:
                shared_map[obj.object_id] = obj
            # Dynamically absorb any runtime SPEED_LIMIT_SIGN obstacles (e.g. "SpeedLimit|15")
            for o in obs.obstacles or []:
                if o.type == ObstacleType.SPEED_LIMIT_SIGN and o.extra_info:
                    zid = f"obs_speed_{o.id}"
                    if zid not in self._known_speed_zone_ids:
                        lim = parse_speed_limit_text(o.extra_info)
                        if lim is not None and lim > 1.0:
                            self._known_speed_zone_ids.add(zid)
                            self.fleet.speed_zones.append(
                                SpeedZone(
                                    zone_id=zid,
                                    obb=OBB2D(
                                        cx=float(o.pos_x),
                                        cy=float(o.pos_y),
                                        yaw=metacar_ori_z_to_yaw(float(o.ori_z)),
                                        length=30.0,
                                        width=12.5,
                                    ),
                                    limit_mps=max(2.5, lim - (1.0 / 3.6)),
                                )
                            )

        for oid, obj in shared_map.items():
            otype = (obj.object_type or "").lower()
            st = (obj.state or "").strip().lower()
            if otype == "signal" and st in _DONE_STATES:
                self._verified_signals.add(oid)
            elif otype == "berth" and st in ("delivered", "completed", "done"):
                self._delivered_berths.add(oid)
            elif _is_must_pass_object(obj):
                self._must_pass_id = oid
                pos = _obj_xy(obj)
                if pos is not None:
                    self._must_pass_xy = pos
                if st in _DONE_STATES:
                    self._must_pass_done = True
            elif _is_roundabout_object(obj):
                self._roundabout_id = oid
                pos = _obj_xy(obj)
                if pos is not None:
                    self._roundabout_xy = pos
                for rid in obj.road_ids or []:
                    self._roundabout_road_ids.add(str(rid))
            elif otype == "roadblock":
                if st in ("blocked", "scanned", "confirmed") or obj.road_ids or obj.lane_ids:
                    self._roadblock_scanned = True
                    for rid in obj.road_ids or []:
                        self._blocked_roads.add(str(rid))
                    for lid in obj.lane_ids or []:
                        self._blocked_lanes.add(str(lid))
                    rb_xy = _obj_xy(obj)
                    if rb_xy is not None and not self._closed_zone_has_cones:
                        rb_yaw = metacar_ori_z_to_yaw(float(obj.orientation.z)) if obj.orientation else 0.0
                        rb_len = max(float(obj.length_m or 8.0) + 14.0, 22.0)
                        rb_obb = OBB2D(cx=rb_xy[0], cy=rb_xy[1], yaw=rb_yaw, length=rb_len, width=15.0)
                        if not any(math.hypot(z.cx - rb_obb.cx, z.cy - rb_obb.cy) < 1.0 for z in self._closed_road_zones):
                            self._closed_road_zones.append(rb_obb)

        # Update fleet-wide coverage grid from ALL vehicles' current positions (14 m + 15 m spacing = 29 m < 30 m sensor!)
        if self._global_search_pts:
            veh_xys = [(float(st.pose.pos_x), float(st.pose.pos_y)) for st in states.values()]
            for idx, (px, py) in enumerate(self._global_search_pts):
                if idx in self._ever_covered_idx and idx in self._covered_search_idx:
                    continue
                for vx, vy in veh_xys:
                    if abs(vx - px) <= 14.0 and abs(vy - py) <= 14.0 and math.hypot(vx - px, vy - py) <= 14.0:
                        self._ever_covered_idx.add(idx)
                        self._covered_search_idx.add(idx)
                        break

        # Track per-vehicle stationary duration (fallback if FleetMotionController.stuck_duration_s unavailable)
        for vid, st in states.items():
            vx, vy = float(st.pose.pos_x), float(st.pose.pos_y)
            spd = abs(float(st.speed_mps))
            last_xy = self._veh_last_move_xy.get(vid)
            if last_xy is None or spd >= 0.35 or math.hypot(vx - last_xy[0], vy - last_xy[1]) >= 1.2:
                self._veh_last_move_xy[vid] = (vx, vy)
                self._veh_stationary_s[vid] = 0.0
            else:
                self._veh_stationary_s[vid] = self._veh_stationary_s.get(vid, 0.0) + dt

        # Lazily initialize soft X-corridor sector centers from spawn order so fleet fans out immediately
        if not self._veh_sector_x and states and self._global_search_pts:
            xs_pts = [p[0] for p in self._global_search_pts]
            x_lo, x_hi = min(xs_pts), max(xs_pts)
            span_x = max(1.0, x_hi - x_lo)
            ordered_vids = sorted(states.keys(), key=lambda v: (float(states[v].pose.pos_x), v))
            n_v = max(1, len(ordered_vids))
            for k_idx, vid in enumerate(ordered_vids):
                self._veh_sector_x[vid] = x_lo + span_x * (k_idx + 0.5) / n_v

        # Track 0.5 s hold dwell for Must-Pass Point O across all vehicles
        if self._must_pass_xy is not None and not self._must_pass_done:
            ox, oy = self._must_pass_xy
            for vid, st in states.items():
                d = math.hypot(float(st.pose.pos_x) - ox, float(st.pose.pos_y) - oy)
                if d <= 2.9:
                    self._must_pass_hold_timer[vid] = self._must_pass_hold_timer.get(vid, 0.0) + dt
                    if self._must_pass_hold_timer[vid] >= 0.85:
                        self._must_pass_done = True
                        logger.info("Warehouse Must-Pass Point O triggered by %s!", vid)
                else:
                    self._must_pass_hold_timer[vid] = 0.0

        return shared_map

    def _vehicle_stuck_s(self, vid: str) -> float:
        """Return how long `vid` has been physically stuck (excluding clean red-light waits when supported)."""
        if self.fleet is not None:
            mv = self.fleet.vehicles.get(vid)
            if mv is not None and hasattr(mv, "stuck_duration_s"):
                return float(getattr(mv, "stuck_duration_s", 0.0))
        return self._veh_stationary_s.get(vid, 0.0)

    def _pick_truck_arm(
        self,
        tid: str,
        ego_xy: tuple[float, float],
        shared_map: Mapping[str, ScenarioSharedTaskObject],
    ) -> _ParsedJunctionArm | None:
        if not self._parsed_arms:
            return None
        if tid in self._truck_arm:
            return self._truck_arm[tid]

        # Filter out any arm whose inbound or exit road is closed
        legal_arms = [
            a
            for a in self._parsed_arms
            if a.inbound_road_id not in self._blocked_roads and a.exit_road_id not in self._blocked_roads
        ] or list(self._parsed_arms)

        berth_xy: tuple[float, float] | None = None
        assigned_b = self._berth_assignment.get(tid)
        if assigned_b and assigned_b in shared_map and shared_map[assigned_b].position is not None:
            bp = shared_map[assigned_b].position
            berth_xy = (float(bp.x), float(bp.y))

        used_arms = {a.arm for other_tid, a in self._truck_arm.items() if other_tid != tid}

        def _score(arm: _ParsedJunctionArm) -> float:
            d_in = math.hypot(ego_xy[0] - arm.entry_stage_xy[0], ego_xy[1] - arm.entry_stage_xy[1])
            d_out = (
                math.hypot(arm.exit_target_xy[0] - berth_xy[0], arm.exit_target_xy[1] - berth_xy[1])
                if berth_xy is not None
                else 0.0
            )
            # Strong tie-break penalty to spread two trucks to different entry arms (prevents single-arm queuing!)
            dup_pen = 65.0 if arm.arm in used_arms else 0.0
            return d_in + 0.65 * d_out + dup_pen

        chosen = min(legal_arms, key=_score)
        self._truck_arm[tid] = chosen
        self._rb_entry_xy[tid] = chosen.entry_stage_xy
        self._rb_exit_xy[tid] = chosen.exit_target_xy
        logger.info(
            "Warehouse truck %s assigned junction arm %s -> %s (entry=%s, exit=%s)",
            tid,
            chosen.arm,
            chosen.opposite_arm,
            (round(chosen.entry_stage_xy[0], 1), round(chosen.entry_stage_xy[1], 1)),
            (round(chosen.exit_target_xy[0], 1), round(chosen.exit_target_xy[1], 1)),
        )
        return chosen

    def _compute_roundabout_entry_exit(
        self,
        vid: str,
        ego_xy: tuple[float, float],
        shared_map: Mapping[str, ScenarioSharedTaskObject] | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        assert self._roundabout_xy is not None
        assert self.road_graph is not None

        if self._parsed_arms:
            arm = self._pick_truck_arm(vid, ego_xy, shared_map or {})
            if arm is not None:
                extra = self._rb_exit_extra_m.get(vid, 0.0)
                ex = (
                    arm.exit_target_xy[0] + extra * arm.exit_dir[0],
                    arm.exit_target_xy[1] + extra * arm.exit_dir[1],
                )
                return arm.entry_stage_xy, ex

        rx, ry = self._roundabout_xy
        if vid in self._rb_entry_xy and vid in self._rb_exit_xy:
            base_en, base_ex = self._rb_entry_xy[vid], self._rb_exit_xy[vid]
            extra = self._rb_exit_extra_m.get(vid, 0.0)
            if extra > 0.0:
                dx, dy = base_ex[0] - base_en[0], base_ex[1] - base_en[1]
                dn = max(1e-3, math.hypot(dx, dy))
                return base_en, (base_ex[0] + extra * dx / dn, base_ex[1] + extra * dy / dn)
            return base_en, base_ex

        dx = rx - ego_xy[0]
        dy = ry - ego_xy[1]
        norm = max(1e-3, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        is_large_map = len(self.static_data.roads or []) > 30 if self.static_data else False
        standoff = self._roundabout_radius_m + (7.5 if is_large_map else 7.0)
        raw_entry = (rx - standoff * ux, ry - standoff * uy)
        raw_exit = (rx + (standoff + 3.0) * ux, ry + (standoff + 3.0) * uy)

        entry_xy = raw_entry
        exit_xy = raw_exit
        if is_large_map:
            rb_blocked = set(self._blocked_roads) | set(self._roundabout_road_ids)
            snapped_entry = self.road_graph.snap_to_legal_road(raw_entry[0], raw_entry[1], blocked_roads=rb_blocked)
            if (
                snapped_entry is not None
                and math.hypot(snapped_entry[0] - rx, snapped_entry[1] - ry) >= self._roundabout_radius_m + 3.5
                and math.hypot(snapped_entry[0] - raw_entry[0], snapped_entry[1] - raw_entry[1]) <= 18.0
            ):
                entry_xy = snapped_entry

            snapped_exit = self.road_graph.snap_to_legal_road(raw_exit[0], raw_exit[1], blocked_roads=rb_blocked)
            if (
                snapped_exit is not None
                and math.hypot(snapped_exit[0] - rx, snapped_exit[1] - ry) >= self._roundabout_radius_m + 3.5
                and math.hypot(snapped_exit[0] - raw_exit[0], snapped_exit[1] - raw_exit[1]) <= 18.0
            ):
                exit_xy = snapped_exit

        self._rb_entry_xy[vid] = entry_xy
        self._rb_exit_xy[vid] = exit_xy
        return entry_xy, exit_xy

    def _route_cost(
        self, vid: str, start: tuple[float, float], yaw: float, goal: tuple[float, float],
        blocked: set[str], forbidden: Sequence[OBB2D], now: float, tolerance: float = 2.8,
    ) -> float:
        """Travel cost in equivalent metres, including turn and incomplete-route penalties."""
        assert self.road_graph is not None
        direct = math.dist(start, goal)
        if direct <= tolerance:
            return direct
        key = (vid, goal, frozenset(blocked), frozenset(self._blocked_lanes),
               tuple((z.cx, z.cy, z.yaw, z.length, z.width) for z in forbidden), tolerance)
        cached = self._route_cache.get(key)
        if cached is not None:
            when, origin, heading, cost = cached
            if (now - when < 4.0 and math.dist(start, origin) < 20.0
                    and math.cos(yaw - heading) > 0.65):
                return max(direct, cost + direct - math.dist(origin, goal))
        path, roads = self.road_graph.plan_route(
            start, goal, start_yaw=yaw, blocked_roads=blocked, blocked_lanes=self._blocked_lanes,
            forbidden_zones=forbidden, spacing=1.0,
        )
        cost = max(path.total_length, direct)
        if len(path) >= 2:
            residual = math.dist(path.points[-1, :2], goal)
            if residual > tolerance or (not roads and self.road_graph.nodes):
                cost += 1000.0 + residual
            cost += 10.0 * (1.0 - math.cos(float(path.headings[0]) - yaw))
            cost += 4.0 * float(np.abs(np.diff(np.unwrap(path.headings))).sum())
            if any(_point_in_obb(x, y, z) for z in forbidden for x, y in path.points[::3, :2]):
                cost += 1000.0
        else:
            cost += 1000.0
        if len(self._route_cache) >= 256:
            self._route_cache = {k: v for k, v in self._route_cache.items() if now - v[0] < 4.0}
        self._route_cache[key] = now, start, yaw, cost
        return cost

    def _pick_signal_vehicle(
        self, states: Mapping[str, ScenarioVehicleState], xy: tuple[float, float],
        blocked: set[str], forbidden: Sequence[OBB2D], now: float, large_map: bool,
    ) -> str | None:
        eligible = [v for v in self.signal_car_ids if v in states]
        if large_map and not self._roadblock_scanned:
            eligible.extend(t for t in self.transporter_ids
                            if t in states and self._rb_stage.get(t) == RoundaboutStage.WAIT_PREREQ)
        if not eligible:
            return None
        positions = {v: (float(states[v].pose.pos_x), float(states[v].pose.pos_y)) for v in eligible}
        owner = self._signal_owner
        if owner in positions:
            distance = math.dist(positions[owner], xy)
            if distance <= 3.0 or distance < self._signal_best_dist - 1.5:
                self._signal_best_dist, self._signal_progress_at = distance, now
            elif self._vehicle_stuck_s(owner) >= 9.0 or now - self._signal_progress_at > 24.0:
                # Also catch cycling in and out of reverse with no net gain.
                self._signal_retry_after[owner] = now + 30.0

        def score(vid: str) -> float:
            pos = positions[vid]
            d = math.dist(pos, xy)
            if d <= 3.0:
                return d
            yaw = metacar_ori_z_to_yaw(float(states[vid].pose.ori_z))
            cost = self._route_cost(vid, pos, yaw, xy, blocked, forbidden, now) if large_map else d
            if self._vehicle_stuck_s(vid) >= 9.0 or self._signal_retry_after.get(vid, 0.0) > now:
                cost += 2000.0
            if vid in self.transporter_ids:
                cost += 12.0
            if vid == owner and large_map:
                cost -= 24.0 if d > 12.0 else 50.0
            return max(3.01, cost)

        best = min(eligible, key=score)
        if best != owner:
            self._signal_owner = best
            self._signal_best_dist = math.dist(positions[best], xy)
            self._signal_progress_at = now
            logger.info("Warehouse signal %s -> %s (previous=%s, distance=%.1fm)",
                        self._last_active_signal_id, best, owner, self._signal_best_dist)
        return best

    def _pick_partitioned_search_target(
        self,
        vid: str,
        ego_xy: tuple[float, float],
        claimed_targets: list[tuple[float, float]],
        dt: float,
        uncertainty_region: ScenarioUncertaintyRegion | None = None,
        min_sep_m: float = 45.0,
        elapsed_s: float = 0.0,
        yaw: float | None = None,
        blocked: set[str] | None = None,
        forbidden: Sequence[OBB2D] = (),
    ) -> tuple[float, float] | None:
        """Assign a spatially separated, uncovered search waypoint to `vid` (zero pileup, zero fake-covering!)."""
        if not self._global_search_pts:
            return None

        n_pts = len(self._global_search_pts)
        eff_sep = max(min_sep_m, 52.0) if n_pts > 40 else min_sep_m
        stuck_s = self._vehicle_stuck_s(vid)

        # Two-tier coverage:
        # Tier 1: Never-visited points (`not in _ever_covered_idx`) guarantee 100% map sweep before any re-sweep!
        # Tier 2: Once 100% of the map has been physically visited at least once, re-sweep points not visited
        #         since the current signal unlocked (`not in _covered_search_idx`).
        tier1_uncovered = [i for i in range(n_pts) if i not in self._ever_covered_idx]
        if tier1_uncovered:
            active_covered = self._ever_covered_idx
            uncovered = tier1_uncovered
        else:
            tier2_uncovered = [i for i in range(n_pts) if i not in self._covered_search_idx]
            if not tier2_uncovered:
                self._ever_covered_idx.clear()
                self._covered_search_idx.clear()
                self._veh_search_idx.clear()
                self._veh_search_age.clear()
                self._veh_search_best_dist.clear()
                self._veh_search_no_prog_s.clear()
                self._veh_skip_until.clear()
                active_covered = self._ever_covered_idx
                uncovered = list(range(n_pts))
            else:
                active_covered = self._covered_search_idx
                uncovered = tier2_uncovered

        # Check current persistent search target for hysteresis (NEVER falsely mark unvisited points covered!)
        cur_idx = self._veh_search_idx.get(vid)
        if cur_idx is not None and 0 <= cur_idx < n_pts:
            cur_pt = self._global_search_pts[cur_idx]
            cur_d = math.hypot(cur_pt[0] - ego_xy[0], cur_pt[1] - ego_xy[1])
            age = self._veh_search_age.get(vid, 0.0) + dt
            self._veh_search_age[vid] = age
            best_d = self._veh_search_best_dist.get(vid, cur_d)
            if cur_d + 1.2 < best_d:
                self._veh_search_best_dist[vid] = cur_d
                self._veh_search_no_prog_s[vid] = 0.0
            else:
                self._veh_search_no_prog_s[vid] = self._veh_search_no_prog_s.get(vid, 0.0) + dt
            no_prog = self._veh_search_no_prog_s[vid]

            too_close_to_claimed = any(
                math.hypot(cur_pt[0] - cx, cur_pt[1] - cy) < eff_sep * 0.78 for cx, cy in claimed_targets
            )
            stuck_on_target = (no_prog >= 14.0 and stuck_s >= 9.0) or no_prog >= 35.0 or age >= 85.0
            if cur_idx not in active_covered and not too_close_to_claimed and not stuck_on_target:
                if stuck_s < 8.0:
                    claimed_targets.append(cur_pt)
                return cur_pt
            if stuck_on_target and cur_idx not in active_covered:
                # Per-vehicle temporary skip ONLY: leaves cur_idx UNCOVERED so another healthy car can sweep it!
                self._veh_skip_until[(vid, cur_idx)] = elapsed_s + 50.0

        # Filter out points currently on temporary per-vehicle skip cooldown (unless nothing else remains)
        non_skipped = [i for i in uncovered if self._veh_skip_until.get((vid, i), -1e9) <= elapsed_s]
        if non_skipped:
            uncovered = non_skipped

        # If a valid uncertainty region exists, prioritize uncovered points inside it first
        if _has_valid_uncertainty_region(uncertainty_region) and uncertainty_region is not None:
            pad = 18.0
            in_reg: list[int] = []
            for i in uncovered:
                px, py = self._global_search_pts[i]
                if uncertainty_region.minimum is not None and uncertainty_region.maximum is not None:
                    if (
                        float(uncertainty_region.minimum.x) - pad <= px <= float(uncertainty_region.maximum.x) + pad
                        and float(uncertainty_region.minimum.y) - pad <= py <= float(uncertainty_region.maximum.y) + pad
                    ):
                        in_reg.append(i)
                elif uncertainty_region.center is not None:
                    rad = float(uncertainty_region.radius_m or (0.5 * float(uncertainty_region.diameter_m or 60.0))) + pad
                    if math.hypot(px - float(uncertainty_region.center.x), py - float(uncertainty_region.center.y)) <= rad:
                        in_reg.append(i)
            if in_reg:
                uncovered = in_reg

        # Soft X-sector affinity keeps vehicles fanned out across parallel corridors until their corridor is swept
        sec_x = self._veh_sector_x.get(vid)
        has_local_sector_pts = False
        if sec_x is not None and n_pts > 40:
            has_local_sector_pts = any(abs(self._global_search_pts[i][0] - sec_x) <= 55.0 for i in uncovered)

        # Prefer uncovered points strictly >= eff_sep from ALL other healthy vehicles' claimed targets!
        well_sep: list[tuple[float, int]] = []
        fallback_cands: list[tuple[float, int]] = []
        for i in uncovered:
            px, py = self._global_search_pts[i]
            d_ego = math.hypot(px - ego_xy[0], py - ego_xy[1])
            sec_bias = 0.25 * abs(px - sec_x) if (has_local_sector_pts and sec_x is not None) else 0.0
            score_dist = d_ego + sec_bias
            if yaw is not None and n_pts > 40:
                bearing = math.atan2(py - ego_xy[1], px - ego_xy[0])
                score_dist += 16.0 * (1.0 - math.cos(bearing - yaw))
            min_c = (
                min(math.hypot(px - cx, py - cy) for cx, cy in claimed_targets)
                if claimed_targets
                else 1e9
            )
            if min_c >= eff_sep:
                well_sep.append((score_dist, i))
            else:
                fallback_cands.append((min_c - 0.35 * score_dist, i))

        if well_sep:
            well_sep.sort(key=lambda item: item[0])
            best_idx = well_sep[0][1]
            if yaw is not None and blocked is not None and n_pts > 40:
                # Only plan the two most promising corridors on a new assignment.
                def sweep_cost(item: tuple[float, int]) -> float:
                    base, idx = item
                    point = self._global_search_pts[idx]
                    length = self._route_cost(vid, ego_xy, yaw, point, blocked, forbidden, elapsed_s, 14.0)
                    gain = sum(math.dist(point, self._global_search_pts[i]) <= 29.0 for i in uncovered)
                    return base + length - math.dist(ego_xy, point) - 3.0 * min(gain, 6)

                best_idx = min(well_sep[:2], key=sweep_cost)[1]
        else:
            fallback_cands.sort(key=lambda item: item[0], reverse=True)
            best_idx = fallback_cands[0][1]

        chosen_pt = self._global_search_pts[best_idx]
        self._veh_search_idx[vid] = best_idx
        self._veh_search_age[vid] = 0.0
        self._veh_search_best_dist[vid] = math.hypot(chosen_pt[0] - ego_xy[0], chosen_pt[1] - ego_xy[1])
        self._veh_search_no_prog_s[vid] = 0.0
        if stuck_s < 8.0:
            claimed_targets.append(chosen_pt)
        return chosen_pt

    def _get_search_target_for_hidden_object(
        self,
        vid: str,
        obj: ScenarioSharedTaskObject,
        ego_xy: tuple[float, float],
        blocked_roads: set[str],
        forbidden_zones: list[OBB2D],
    ) -> tuple[float, float] | None:
        """Return the next legal on-road coverage-sweep waypoint to locate a `pos=hidden` (lv0) object."""
        assert self.road_graph is not None
        oid = obj.object_id
        if oid in self._seen_obj_xy:
            return self._seen_obj_xy[oid]
        if obj.position is not None:
            return float(obj.position.x), float(obj.position.y)

        if self._global_search_pts:
            pt = self._pick_partitioned_search_target(
                vid=vid,
                ego_xy=ego_xy,
                claimed_targets=[],
                dt=0.05,
                uncertainty_region=obj.uncertainty_region,
            )
            if pt is not None:
                return pt

        # Fallback if global search points are empty
        fallback = _obj_xy(obj)
        if fallback is not None:
            return (
                self.road_graph.snap_to_legal_road(
                    fallback[0], fallback[1], blocked_roads=blocked_roads, forbidden_zones=forbidden_zones
                )
                or fallback
            )
        return None

    def _compute_safe_roadblock_scan_goal(
        self,
        rb_xy: tuple[float, float] | None,
        rb_geofence: list[OBB2D],
        scanner_xy: tuple[float, float] | None = None,
    ) -> tuple[tuple[float, float] | None, float, set[str], list[OBB2D]]:
        """Compute `(goal_xy, stop_radius_m, blocked_roads, forbidden_zones)` for Roadblock F scan.

        Guarantees scanner stays strictly OUTSIDE `self._closed_road_zones` (never triggers closed-road zero-out!)
        while pulling cleanly within `<= 8.5 m` (< 10 m scan range) of the dynamic roadblock.
        """
        assert self.road_graph is not None
        if rb_xy is None:
            # Roadblock F not yet spotted: head to east end outside closed zone ("扫码点位于东口外")
            if self._closed_zone_ends:
                return (
                    self._closed_zone_ends[0],
                    4.0,
                    set(self._blocked_roads) | set(self._roundabout_road_ids),
                    list(self._closed_road_zones) + list(rb_geofence),
                )
            return None, 6.0, set(self._blocked_roads) | set(self._roundabout_road_ids), list(self._closed_road_zones) + list(rb_geofence)

        inside_closed = any(_point_in_obb(rb_xy[0], rb_xy[1], z, pad=0.5) for z in self._closed_road_zones)
        if not inside_closed:
            # Scan point is ALREADY outside closed road (real v2/v3 east exit!) -> keep FULL closed-road geofence active!
            blocked = set(self._blocked_roads) | set(self._roundabout_road_ids)
            forb = list(self._closed_road_zones) + list(rb_geofence)
            snapped = self.road_graph.snap_to_legal_road(rb_xy[0], rb_xy[1], blocked_roads=blocked, forbidden_zones=forb)
            goal_pt = snapped if (snapped is not None and math.hypot(snapped[0] - rb_xy[0], snapped[1] - rb_xy[1]) <= 8.0) else rb_xy
            return goal_pt, 5.5, blocked, forb

        if self._closed_zone_has_cones:
            # Real long closed road: ALWAYS keep FULL closed-road geofence active! Approach nearest safe outside end.
            blocked = set(self._blocked_roads) | set(self._roundabout_road_ids)
            forb = list(self._closed_road_zones) + list(rb_geofence)
            if self._closed_zone_ends:
                best_end = min(self._closed_zone_ends, key=lambda p: math.hypot(p[0] - rb_xy[0], p[1] - rb_xy[1]))
                return best_end, 4.5, blocked, forb
            snapped = self.road_graph.snap_to_legal_road(rb_xy[0], rb_xy[1], blocked_roads=blocked, forbidden_zones=forb)
            return snapped or rb_xy, 5.5, blocked, forb

        # Compact map (single fence OBB at rb_xy): compute explicit staging point 7.8 m on approach side
        # so path terminates cleanly outside 4.6 m shield while well inside 10.0 m scan radius (zero geo_block loop!)
        scan_shield = [OBB2D(rb_xy[0], rb_xy[1], 0.0, 9.2, 9.2)]
        ux, uy = -1.0, 0.0
        if scanner_xy is not None:
            dx, dy = scanner_xy[0] - rb_xy[0], scanner_xy[1] - rb_xy[1]
            dn = math.hypot(dx, dy)
            if dn > 1e-3:
                ux, uy = dx / dn, dy / dn
        raw_pt = (rb_xy[0] + 7.8 * ux, rb_xy[1] + 7.8 * uy)
        snapped = self.road_graph.snap_to_legal_road(
            raw_pt[0], raw_pt[1], blocked_roads=self._roundabout_road_ids, forbidden_zones=rb_geofence
        )
        if snapped is not None and 6.2 <= math.hypot(snapped[0] - rb_xy[0], snapped[1] - rb_xy[1]) <= 8.8:
            goal_pt = snapped
        else:
            goal_pt = raw_pt
        return goal_pt, 2.0, set(self._roundabout_road_ids), list(rb_geofence) + scan_shield

    def _vehicle_fully_outside_roundabout(self, st: ScenarioVehicleState, mv_len: float, mv_w: float) -> bool:
        assert self._roundabout_xy is not None
        rx, ry = self._roundabout_xy
        obb = OBB2D(
            cx=float(st.pose.pos_x),
            cy=float(st.pose.pos_y),
            yaw=metacar_ori_z_to_yaw(float(st.pose.ori_z)),
            length=mv_len,
            width=mv_w,
        )
        return all(math.hypot(px - rx, py - ry) > self._roundabout_radius_m + 1.0 for px, py in obb_corners(obb))

    def _assign_berths(
        self,
        shared_map: Mapping[str, ScenarioSharedTaskObject],
        states: Mapping[str, ScenarioVehicleState],
    ) -> None:
        berths = [
            o
            for o in shared_map.values()
            if (o.object_type or "").lower() == "berth"
            and o.object_id not in self._delivered_berths
            and o.position is not None
        ]
        avail_t = [
            tid
            for tid in self.transporter_ids
            if tid not in self._delivered_transporters and tid not in self._berth_assignment
        ]
        assigned_b = set(self._berth_assignment.values())
        free_b = [b for b in berths if b.object_id not in assigned_b]

        if not avail_t or not free_b:
            return

        if len(avail_t) == 2 and len(free_b) == 2:
            t0, t1 = avail_t
            b0, b1 = free_b
            s0, s1 = states.get(t0), states.get(t1)
            if s0 and s1 and b0.position and b1.position:
                d00 = math.hypot(float(s0.pose.pos_x) - float(b0.position.x), float(s0.pose.pos_y) - float(b0.position.y))
                d01 = math.hypot(float(s0.pose.pos_x) - float(b1.position.x), float(s0.pose.pos_y) - float(b1.position.y))
                d10 = math.hypot(float(s1.pose.pos_x) - float(b0.position.x), float(s1.pose.pos_y) - float(b0.position.y))
                d11 = math.hypot(float(s1.pose.pos_x) - float(b1.position.x), float(s1.pose.pos_y) - float(b1.position.y))
                if max(d00, d11) <= max(d01, d10):
                    self._berth_assignment[t0] = b0.object_id
                    self._berth_assignment[t1] = b1.object_id
                else:
                    self._berth_assignment[t0] = b1.object_id
                    self._berth_assignment[t1] = b0.object_id
                logger.info("Warehouse optimal 2x2 berth match: %s", self._berth_assignment)
                return

        for tid in avail_t:
            st = states.get(tid)
            if st is None or not free_b:
                continue
            best_b = min(
                free_b,
                key=lambda b: math.hypot(
                    float(st.pose.pos_x) - float(b.position.x), float(st.pose.pos_y) - float(b.position.y)
                )
                if b.position
                else 1e9,
            )
            self._berth_assignment[tid] = best_b.object_id
            free_b.remove(best_b)
            logger.info("Warehouse assigned %s -> %s", tid, best_b.object_id)

    def step(
        self,
        api: ScenarioTaskAPI,
        task_state: ScenarioTaskState,
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        dt: float,
        elapsed_s: float,
    ) -> tuple[dict[str, VehicleControl], bool]:
        assert self.fleet is not None
        assert self.road_graph is not None

        shared_map = self._sync_state_and_speed_signs(task_state, states, observations, dt)
        all_signals_done = (
            task_state.total_signal_count > 0
            and task_state.verified_signal_count >= task_state.total_signal_count
        )

        # 1. Passively cache exact coordinates of ALL visible task objects (EVEN LOCKED SIGNALS!)
        #    AND opportunistically submit observation tokens & ANY ready/key_visible signal keys!
        for vid, obs in observations.items():
            for item in obs.visible_objects or []:
                otype = (item.object_type or "").lower()
                if item.position is not None:
                    xy = (float(item.position.x), float(item.position.y))
                    if item.object_id not in self._seen_obj_xy and otype in ("signal", "roadblock", "berth"):
                        logger.info(
                            "Warehouse spotted %s %s (state=%s) at (%.1f, %.1f) via %s (d=%.1fm)",
                            otype,
                            item.object_id,
                            item.state,
                            xy[0],
                            xy[1],
                            vid,
                            float(item.distance_m),
                        )
                    self._seen_obj_xy[item.object_id] = xy

                token = (item.observation_token or "").strip()
                if token:
                    shared = shared_map.get(item.object_id)
                    if shared is None or shared.information_level_index < 3:
                        if self._can_interact(vid, item.object_id, "report_observation", elapsed_s, min_gap=0.8):
                            self._safe_interact(api, vid, item.object_id, "report_observation", {"observation_token": token})

                # Opportunistic key submission for ANY unverified visible signal with visible key!
                if otype == "signal" and item.object_id not in self._verified_signals:
                    key = _extract_key(item)
                    if key and item.distance_m <= 3.0:
                        if self._can_interact(vid, item.object_id, "submit_key", elapsed_s, min_gap=0.45):
                            res = self._safe_interact(api, vid, item.object_id, "submit_key", {"key": key})
                            if res is not None and res.granted:
                                self._verified_signals.add(item.object_id)

        # Re-evaluate signal list & active ready signal (state-based, immune to random hash IDs!)
        signal_objs = [o for o in shared_map.values() if (o.object_type or "").lower() == "signal"]
        if signal_objs and len(self._verified_signals) >= len(signal_objs):
            all_signals_done = True
        next_signal = self._select_active_signal(signal_objs, observations)

        # If a newly unlocked signal (B or C) became active and was NOT passively spotted earlier,
        # clear ONLY Tier-2 phase coverage while PRESERVING Tier-1 `_ever_covered_idx` so the fleet
        # finishes sweeping ALL never-visited roads FIRST before re-sweeping already-scanned roads!
        if next_signal is not None and next_signal.object_id != self._last_active_signal_id:
            prev_sig = self._last_active_signal_id
            self._last_active_signal_id = next_signal.object_id
            self._signal_owner = None
            self._signal_retry_after.clear()
            if (
                prev_sig is not None
                and next_signal.object_id not in self._seen_obj_xy
                and next_signal.position is None
            ):
                self._covered_search_idx.clear()
                logger.info(
                    "Warehouse active signal advanced %s -> %s (hidden); keeping %d/%d ever-visited cells.",
                    prev_sig,
                    next_signal.object_id,
                    len(self._ever_covered_idx),
                    len(self._global_search_pts),
                )

        # Opportunistic roadblock scan (ALL vehicles permitted once 3 signals verified!)
        rb_shared = next((o for o in shared_map.values() if (o.object_type or "").lower() == "roadblock"), None)
        if (all_signals_done or task_state.roadblock_active) and not self._roadblock_scanned:
            if not self._rb_coverage_reset_done:
                self._rb_coverage_reset_done = True
                if rb_shared is None or (rb_shared.object_id not in self._seen_obj_xy and rb_shared.position is None):
                    self._covered_search_idx.clear()
            for vid in self.all_vehicle_ids:
                obs = observations.get(vid)
                if obs is None:
                    continue
                vis_rb = next((i for i in (obs.visible_objects or []) if (i.object_type or "").lower() == "roadblock"), None)
                if vis_rb is not None and vis_rb.distance_m <= 10.0:
                    if self._can_interact(vid, vis_rb.object_id, "scan", elapsed_s, min_gap=0.45):
                        res = self._safe_interact(api, vid, vis_rb.object_id, "scan")
                        if res is not None and res.granted:
                            self._roadblock_scanned = True
                            break

        # Roundabout hard geofence (ALWAYS applied to signal cars, and applied to unauthorized trucks!)
        is_large_map = len(self.static_data.roads or []) > 30 if self.static_data else False
        rb_geofence: list[OBB2D] = []
        if self._roundabout_xy is not None:
            pad_m = 2.5 if is_large_map else 0.8
            diam = 2.0 * (self._roundabout_radius_m + pad_m)
            rb_geofence.append(OBB2D(self._roundabout_xy[0], self._roundabout_xy[1], 0.0, diam, diam))

        signal_car_blocked_roads = set(self._blocked_roads) | set(self._roundabout_road_ids)
        signal_car_forbidden = list(self._closed_road_zones) + list(rb_geofence)

        goals: dict[str, VehicleGoal] = {}
        assigned_signal_cars: set[str] = set()
        claimed_targets: list[tuple[float, float]] = []

        # Helper to check known position of a signal object
        def _known_xy(obj: ScenarioSharedTaskObject) -> tuple[float, float] | None:
            if obj.object_id in self._seen_obj_xy:
                return self._seen_obj_xy[obj.object_id]
            if obj.position is not None:
                return float(obj.position.x), float(obj.position.y)
            return None

        # =====================================================================
        # A. SIGNAL CAR PARALLEL DISPATCH: Signals A->B->C | Roadblock F | Must-Pass O | Partitioned Search
        # =====================================================================
        # 1. Dispatch closest eligible vehicle to active ready Signal A/B/C when its coordinates are known!
        #    (Both signal cars and waiting trucks may verify signals per Rules Table 1!)
        known_next_sig_xy = (
            _known_xy(next_signal)
            if (next_signal is not None and next_signal.object_id not in self._verified_signals)
            else None
        )
        if known_next_sig_xy is not None:
            best_v = self._pick_signal_vehicle(
                states, known_next_sig_xy, signal_car_blocked_roads, signal_car_forbidden, elapsed_s, is_large_map
            )
            if best_v is not None:
                if best_v in self.signal_car_ids:
                    assigned_signal_cars.add(best_v)
                claimed_targets.append(known_next_sig_xy)
                goals[best_v] = VehicleGoal(
                    goal_xy=known_next_sig_xy,
                    stop_at_goal=True,
                    stop_radius_m=1.8,  # Strictly inside <= 3.0 m key_visible radius (API 3.1.2)!
                    speed_limit_mps=min(self.cruise_speed_mps, 6.0) if is_large_map else self.cruise_speed_mps,
                    priority=8,
                    blocked_roads=signal_car_blocked_roads,
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=signal_car_forbidden,
                    obey_traffic_lights=True,
                )

        # 2. Dispatch closest available signal car (or much-closer waiting truck) to Roadblock F scan (once 3 signals confirmed)
        if (all_signals_done or task_state.roadblock_active) and not self._roadblock_scanned:
            rb_xy: tuple[float, float] | None = None
            if rb_shared is not None:
                rb_xy = self._seen_obj_xy.get(rb_shared.object_id) or _obj_xy(rb_shared)
            free_s = [v for v in self.signal_car_ids if v not in assigned_signal_cars] or list(self.signal_car_ids)
            ref_xy = rb_xy or (self._closed_zone_ends[0] if self._closed_zone_ends else None)
            if ref_xy is not None and (free_s or self.transporter_ids):
                scan_cands: list[tuple[float, str]] = []
                for vid in free_s:
                    if vid in states:
                        d = math.hypot(float(states[vid].pose.pos_x) - ref_xy[0], float(states[vid].pose.pos_y) - ref_xy[1])
                        scan_cands.append((d + (120.0 if self._vehicle_stuck_s(vid) >= 10.0 else 0.0), vid))
                if is_large_map:
                    for tid in self.transporter_ids:
                        if tid in states and tid not in goals and self._rb_stage.get(tid) == RoundaboutStage.WAIT_PREREQ:
                            d = math.hypot(float(states[tid].pose.pos_x) - ref_xy[0], float(states[tid].pose.pos_y) - ref_xy[1])
                            scan_cands.append((d + 40.0 + (120.0 if self._vehicle_stuck_s(tid) >= 10.0 else 0.0), tid))
                if scan_cands:
                    scan_cands.sort(key=lambda item: item[0])
                    best_s = scan_cands[0][1]
                    scanner_xy = (
                        (float(states[best_s].pose.pos_x), float(states[best_s].pose.pos_y)) if best_s in states else None
                    )
                    scan_goal_xy, scan_rad, scan_blocked, scan_forb = self._compute_safe_roadblock_scan_goal(
                        rb_xy, rb_geofence, scanner_xy=scanner_xy
                    )
                    if scan_goal_xy is not None:
                        if best_s in self.signal_car_ids:
                            assigned_signal_cars.add(best_s)
                        claimed_targets.append(scan_goal_xy)
                        goals[best_s] = VehicleGoal(
                            goal_xy=scan_goal_xy,
                            stop_at_goal=True,
                            stop_radius_m=scan_rad,
                            speed_limit_mps=min(self.cruise_speed_mps, 25.0 / 3.6),
                            priority=8,
                            blocked_roads=scan_blocked,
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=scan_forb,
                            obey_traffic_lights=True,
                        )

        # 3. Dispatch closest free signal car to Must-Pass Point O immediately (300 pts, no prerequisite!)
        if self._must_pass_xy is not None and not self._must_pass_done:
            free_s = [v for v in self.signal_car_ids if v not in assigned_signal_cars]
            # In v1 (1 signal car) when active signal isn't known yet or O is closer, let the single car grab O too
            if not free_s and len(self.signal_car_ids) == 1 and known_next_sig_xy is None:
                free_s = list(self.signal_car_ids)
            if free_s:
                ox, oy = self._must_pass_xy
                best_s = min(
                    free_s,
                    key=lambda vid: (
                        math.hypot(float(states[vid].pose.pos_x) - ox, float(states[vid].pose.pos_y) - oy)
                        + (120.0 if self._vehicle_stuck_s(vid) >= 10.0 else 0.0)
                    )
                    if vid in states
                    else 1e9,
                )
                assigned_signal_cars.add(best_s)
                claimed_targets.append(self._must_pass_xy)
                goals[best_s] = VehicleGoal(
                    goal_xy=self._must_pass_xy,
                    stop_at_goal=True,
                    stop_radius_m=1.6,
                    speed_limit_mps=self.cruise_speed_mps,
                    priority=7,
                    blocked_roads=signal_car_blocked_roads,
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=signal_car_forbidden,
                    obey_traffic_lights=True,
                )

        # 4. Pre-stage extra signal cars on known future signals OR sweep partitioned uncovered search targets!
        unverified_signals = [
            o for o in signal_objs if o.object_id not in self._verified_signals and (o.state or "").strip().lower() not in _DONE_STATES
        ]
        future_known = [
            o
            for o in unverified_signals
            if (next_signal is None or o.object_id != next_signal.object_id) and _known_xy(o) is not None
        ]
        any_hidden_signal = any(_known_xy(o) is None for o in unverified_signals)
        need_search = (not all_signals_done and (known_next_sig_xy is None or any_hidden_signal)) or (
            (all_signals_done or task_state.roadblock_active)
            and not self._roadblock_scanned
            and rb_shared is not None
            and (self._seen_obj_xy.get(rb_shared.object_id) or _obj_xy(rb_shared)) is None
        )

        future_idx = 0
        # Only pre-stage on a locked future signal if NO signals are still hidden, OR we still have >= 3
        # healthy unassigned search vehicles (never starve active Signal B search by idling at locked Signal C!)
        unassigned_searchers = sum(
            1
            for v in self.all_vehicle_ids
            if v in states and v not in goals and self._vehicle_stuck_s(v) < 8.0
        )
        allow_prestage = (not any_hidden_signal) or (unassigned_searchers >= 4)

        for vid in self.signal_car_ids:
            if vid in goals:
                continue
            st_s = states.get(vid)
            if st_s is None:
                goals[vid] = VehicleGoal(force_hold=True, priority=1)
                continue
            sx, sy = float(st_s.pose.pos_x), float(st_s.pose.pos_y)

            # 4a. Pre-stage at an already-spotted future signal (B or C) for instant verification!
            if allow_prestage and future_idx < len(future_known):
                fxy = _known_xy(future_known[future_idx])
                future_idx += 1
                if fxy is not None:
                    claimed_targets.append(fxy)
                    goals[vid] = VehicleGoal(
                        goal_xy=fxy,
                        stop_at_goal=True,
                        stop_radius_m=2.0,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=6,
                        blocked_roads=signal_car_blocked_roads,
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=signal_car_forbidden,
                        obey_traffic_lights=True,
                    )
                    continue

            # 4b. Actively sweep spatially partitioned uncovered waypoints whenever ANY signal/roadblock is still hidden!
            if need_search:
                ureg = next_signal.uncertainty_region if (next_signal is not None and known_next_sig_xy is None) else None
                sweep_xy = self._pick_partitioned_search_target(
                    vid=vid,
                    ego_xy=(sx, sy),
                    claimed_targets=claimed_targets,
                    yaw=metacar_ori_z_to_yaw(float(st_s.pose.ori_z)),
                    blocked=signal_car_blocked_roads,
                    forbidden=signal_car_forbidden,
                    dt=dt,
                    uncertainty_region=ureg,
                    elapsed_s=elapsed_s,
                )
                if sweep_xy is not None:
                    goals[vid] = VehicleGoal(
                        goal_xy=sweep_xy,
                        stop_at_goal=False,
                        stop_radius_m=4.0,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=6,
                        blocked_roads=signal_car_blocked_roads,
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=signal_car_forbidden,
                        obey_traffic_lights=True,
                    )
                    continue

            # 4c. All signal-car tasks done -> pull clear of berths & active truck corridors and park safely!
            yield_xy: tuple[float, float] | None = None
            berth_pts = [
                bxy
                for o in shared_map.values()
                if ((o.object_type or "").lower() == "berth" or "berth" in (o.object_id or "").lower())
                and o.object_id not in self._delivered_berths
                for bxy in (_obj_xy(o),)
                if bxy is not None
            ]
            truck_pts = [
                (float(states[tid].pose.pos_x), float(states[tid].pose.pos_y))
                for tid in self.transporter_ids
                if tid in states and tid not in self._delivered_transporters
            ]
            near_berth = any(math.hypot(sx - bx, sy - by) <= 20.0 for bx, by in berth_pts)
            near_truck = any(math.hypot(sx - tx, sy - ty) <= 16.0 for tx, ty in truck_pts)
            if near_berth or near_truck:
                best_cand: tuple[float, tuple[float, float]] | None = None
                for cx, cy in self._global_search_pts:
                    if any(math.hypot(cx - bx, cy - by) < 25.0 for bx, by in berth_pts):
                        continue
                    if any(math.hypot(cx - tx, cy - ty) < 18.0 for tx, ty in truck_pts):
                        continue
                    d_cur = math.hypot(cx - sx, cy - sy)
                    if best_cand is None or d_cur < best_cand[0]:
                        best_cand = (d_cur, (cx, cy))
                if best_cand is not None:
                    yield_xy = best_cand[1]
            if yield_xy is not None:
                goals[vid] = VehicleGoal(
                    goal_xy=yield_xy,
                    stop_at_goal=True,
                    stop_radius_m=3.0,
                    speed_limit_mps=self.cruise_speed_mps,
                    priority=2,
                    blocked_roads=signal_car_blocked_roads,
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=signal_car_forbidden,
                    obey_traffic_lights=True,
                )
            else:
                goals[vid] = VehicleGoal(force_hold=True, priority=1)

        # =====================================================================
        # B. TRANSPORTER (TRUCK) DISPATCH: Helper Search -> Roundabout Mutex -> Optimal Berth Delivery
        # =====================================================================
        if all_signals_done:
            self._assign_berths(shared_map, states)

        any_in_rb = any(
            st in (RoundaboutStage.REQUESTING, RoundaboutStage.CROSSING, RoundaboutStage.RELEASING)
            for st in self._rb_stage.values()
        )

        for tid in self.transporter_ids:
            if tid in goals:
                continue
            st = states.get(tid)
            mv = self.fleet.vehicles.get(tid)
            if st is None or mv is None:
                goals[tid] = VehicleGoal(force_hold=True, priority=10)
                continue

            if tid in self._delivered_transporters:
                goals[tid] = VehicleGoal(force_hold=True, priority=1)
                continue

            tx, ty = float(st.pose.pos_x), float(st.pose.pos_y)
            spd = float(st.speed_mps)
            stage = self._rb_stage.get(tid, RoundaboutStage.WAIT_PREREQ)

            # 1. Controlled roundabout crossing (mandatory before delivery!)
            if stage != RoundaboutStage.DONE and self._roundabout_xy is not None:
                rx, ry = self._roundabout_xy

                # Without marked arms, vehicles on the same approach would
                # otherwise target overlapping staging points before clearance.
                if not self._parsed_arms and stage in (RoundaboutStage.WAIT_PREREQ, RoundaboutStage.STAGE_ENTRY) and not (need_search and (is_large_map or known_next_sig_xy is None)):
                    entry, _ = self._compute_roundabout_entry_exit(tid, (tx, ty), shared_map)
                    queued = False
                    for other in self.transporter_ids:
                        if other == tid or other not in states or self._rb_stage.get(other) == RoundaboutStage.DONE:
                            continue
                        peer = states[other].pose
                        xy = (float(peer.pos_x), float(peer.pos_y))
                        peer_entry, _ = self._compute_roundabout_entry_exit(other, xy, shared_map)
                        if math.dist(entry, peer_entry) >= mv.length_m + 3.0:
                            continue
                        if (math.dist(xy, peer_entry), other) < (math.dist((tx, ty), entry), tid):
                            queued = True
                            break
                    if queued:
                        # Leave the upstream junction clear while waiting.
                        gap = mv.length_m + 5.0
                        scale = gap / max(math.dist(entry, (rx, ry)), 1.0)
                        waiting = (entry[0] + scale * (entry[0] - rx), entry[1] + scale * (entry[1] - ry))
                        goals[tid] = VehicleGoal(
                            goal_xy=waiting, stop_at_goal=True, stop_radius_m=2.0, priority=8,
                            blocked_roads=signal_car_blocked_roads, blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=signal_car_forbidden, obey_traffic_lights=True,
                            speed_limit_mps=self.cruise_speed_mps,
                        )
                        continue

                def _arm_stage_forb(a: _ParsedJunctionArm) -> list[OBB2D]:
                    inner_d = 2.0 * max(3.5, 0.70 * a.stop_line_radius)
                    sl_x, sl_y = a.stop_line_mid
                    in_ux, in_uy = a.inbound_dir
                    sl_yaw = math.atan2(-in_ux, in_uy)  # tangent along stop line
                    sl_bar = OBB2D(
                        cx=sl_x + 0.6 * in_ux,
                        cy=sl_y + 0.6 * in_uy,
                        yaw=sl_yaw,
                        length=12.0,
                        width=0.8,
                    )
                    return list(self._closed_road_zones) + [OBB2D(rx, ry, 0.0, inner_d, inner_d), sl_bar]

                if stage == RoundaboutStage.WAIT_PREREQ:
                    if self._roadblock_scanned:
                        stage = RoundaboutStage.STAGE_ENTRY
                        self._rb_stage[tid] = stage
                    else:
                        # On maps with hidden signals, let waiting trucks help sweep spatially separated roads
                        # BEFORE locking a roundabout entry arm!
                        if need_search and (is_large_map or known_next_sig_xy is None):
                            ureg = next_signal.uncertainty_region if (next_signal is not None and known_next_sig_xy is None) else None
                            sweep_xy = self._pick_partitioned_search_target(
                                vid=tid,
                                ego_xy=(tx, ty),
                                claimed_targets=claimed_targets,
                                yaw=metacar_ori_z_to_yaw(float(st.pose.ori_z)),
                                blocked=signal_car_blocked_roads,
                                forbidden=signal_car_forbidden,
                                dt=dt,
                                uncertainty_region=ureg,
                                elapsed_s=elapsed_s,
                            )
                            if sweep_xy is not None:
                                goals[tid] = VehicleGoal(
                                    goal_xy=sweep_xy,
                                    stop_at_goal=False,
                                    stop_radius_m=4.0,
                                    speed_limit_mps=self.cruise_speed_mps,
                                    priority=9,
                                    blocked_roads=signal_car_blocked_roads,
                                    blocked_lanes=set(self._blocked_lanes),
                                    forbidden_zones=signal_car_forbidden,
                                    obey_traffic_lights=True,
                                )
                                continue

                        # Otherwise pre-stage cleanly behind roundabout entry stop line!
                        entry_xy, exit_xy = self._compute_roundabout_entry_exit(tid, (tx, ty), shared_map)
                        arm = self._truck_arm.get(tid)
                        stage_blocked = (
                            set(self._blocked_roads)
                            | set(self._roundabout_ring_roads)
                            | (set(self._roundabout_arm_in_roads) - ({arm.inbound_road_id} if arm else set()))
                            if arm is not None
                            else signal_car_blocked_roads
                        )
                        stage_forb = _arm_stage_forb(arm) if arm is not None else signal_car_forbidden
                        goals[tid] = VehicleGoal(
                            goal_xy=entry_xy,
                            stop_at_goal=True,
                            stop_radius_m=2.0,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=9,
                            blocked_roads=stage_blocked,
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=stage_forb,
                            obey_traffic_lights=True,
                            stop_line_hold_point=arm.stop_line_mid if arm is not None else None,
                        )
                        continue

                entry_xy, exit_xy = self._compute_roundabout_entry_exit(tid, (tx, ty), shared_map)
                arm = self._truck_arm.get(tid)

                if stage == RoundaboutStage.STAGE_ENTRY:
                    if task_state.intersection_owner == tid:
                        self._rb_stage[tid] = RoundaboutStage.CROSSING
                        goals[tid] = VehicleGoal(
                            goal_xy=exit_xy,
                            stop_at_goal=False,
                            stop_radius_m=1.5,
                            speed_limit_mps=min(self.cruise_speed_mps, 18.0 / 3.6),
                            priority=12,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(self._closed_road_zones),
                            obey_traffic_lights=True,
                        )
                        continue

                    # Verify truck is cleanly staged & stopped strictly BEHIND the entry stop line!
                    behind_stopline = True
                    if arm is not None:
                        sl_x, sl_y = arm.stop_line_mid
                        in_ux, in_uy = arm.inbound_dir
                        signed_ahead = (tx - sl_x) * in_ux + (ty - sl_y) * in_uy
                        behind_stopline = signed_ahead <= (-0.5 * mv.length_m - 0.4)
                    at_entry = (
                        math.hypot(tx - entry_xy[0], ty - entry_xy[1]) <= 4.0
                        and abs(spd) <= 0.20
                        and behind_stopline
                    )
                    if at_entry and not any_in_rb and not task_state.intersection_owner:
                        self._rb_stage[tid] = RoundaboutStage.REQUESTING
                        any_in_rb = True
                        goals[tid] = VehicleGoal(force_hold=True, priority=10)
                    else:
                        stage_blocked = (
                            set(self._blocked_roads)
                            | set(self._roundabout_ring_roads)
                            | (set(self._roundabout_arm_in_roads) - ({arm.inbound_road_id} if arm else set()))
                            if arm is not None
                            else (set(self._blocked_roads) | set(self._roundabout_road_ids))
                        )
                        stage_forb = (
                            _arm_stage_forb(arm)
                            if arm is not None
                            else (list(self._closed_road_zones) + list(rb_geofence))
                        )
                        goals[tid] = VehicleGoal(
                            goal_xy=entry_xy,
                            stop_at_goal=True,
                            stop_radius_m=1.8,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=10,
                            blocked_roads=stage_blocked,
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=stage_forb,
                            obey_traffic_lights=True,
                            stop_line_hold_point=arm.stop_line_mid if arm is not None else None,
                        )
                    continue

                if stage == RoundaboutStage.REQUESTING:
                    if task_state.intersection_owner == tid:
                        self._rb_stage[tid] = RoundaboutStage.CROSSING
                    elif not task_state.intersection_owner and self._can_interact(
                        tid, self._roundabout_id, "request_entry", elapsed_s, min_gap=0.45
                    ):
                        res = self._safe_interact(api, tid, self._roundabout_id, "request_entry")
                        if res is not None and res.granted:
                            self._rb_stage[tid] = RoundaboutStage.CROSSING
                    goals[tid] = VehicleGoal(force_hold=True, priority=10)
                    continue

                if stage == RoundaboutStage.CROSSING:
                    extra = self._rb_exit_extra_m.get(tid, 0.0)
                    if arm is not None:
                        ex_ux, ex_uy = arm.exit_dir
                        progress = (tx - rx) * ex_ux + (ty - ry) * ex_uy
                        req_progress = self._roundabout_radius_m + 2.0 + extra
                    else:
                        dir_x = exit_xy[0] - entry_xy[0]
                        dir_y = exit_xy[1] - entry_xy[1]
                        dir_norm = max(1e-3, math.hypot(dir_x, dir_y))
                        progress = ((tx - rx) * dir_x + (ty - ry) * dir_y) / dir_norm
                        req_progress = self._roundabout_radius_m + extra
                    fully_clear = self._vehicle_fully_outside_roundabout(st, mv.length_m, mv.width_m)

                    if progress >= req_progress and fully_clear:
                        stage = RoundaboutStage.RELEASING
                        self._rb_stage[tid] = stage
                    else:
                        # Authorized! Remove roundabout geofence ONLY for this truck; cap cornering speed!
                        goals[tid] = VehicleGoal(
                            goal_xy=exit_xy,
                            stop_at_goal=False,
                            stop_radius_m=1.5,
                            speed_limit_mps=min(self.cruise_speed_mps, 18.0 / 3.6),
                            priority=12,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(self._closed_road_zones),
                            obey_traffic_lights=True,
                        )
                        continue

                if stage == RoundaboutStage.RELEASING:
                    if task_state.intersection_owner != tid:
                        self._rb_stage[tid] = RoundaboutStage.DONE
                        self._rb_release_fails[tid] = 0
                    else:
                        if self._can_interact(tid, self._roundabout_id, "release", elapsed_s, min_gap=0.4):
                            res = self._safe_interact(api, tid, self._roundabout_id, "release")
                            if res is not None and res.granted:
                                self._rb_stage[tid] = RoundaboutStage.DONE
                                self._rb_release_fails[tid] = 0
                            elif res is not None:
                                fails = self._rb_release_fails.get(tid, 0) + 1
                                self._rb_release_fails[tid] = fails
                                if fails >= 2:
                                    # Judge hasn't registered full exit yet -> nudge 5 m further out along exit lane!
                                    self._rb_exit_extra_m[tid] = self._rb_exit_extra_m.get(tid, 0.0) + 5.0
                                    self._rb_release_fails[tid] = 0
                                    self._rb_stage[tid] = RoundaboutStage.CROSSING
                        if self._rb_stage[tid] != RoundaboutStage.DONE:
                            goals[tid] = VehicleGoal(force_hold=True, priority=10)
                            continue

            # 2. Berth delivery (v1: 1 berth, v2: A/B, v3: D/E)
            assigned_b = self._berth_assignment.get(tid)
            berth_obj = shared_map.get(assigned_b) if assigned_b else None
            if berth_obj is not None and berth_obj.position is not None:
                bx, by = float(berth_obj.position.x), float(berth_obj.position.y)
                dist_b = math.hypot(tx - bx, ty - by)
                if dist_b <= 2.92 and abs(spd) <= 0.14:
                    if self._can_interact(tid, berth_obj.object_id, "deliver", elapsed_s, min_gap=0.55):
                        res = self._safe_interact(api, tid, berth_obj.object_id, "deliver")
                        if res is not None and res.granted:
                            self._delivered_berths.add(berth_obj.object_id)
                            self._delivered_transporters.add(tid)
                    goals[tid] = VehicleGoal(force_hold=True, priority=10)
                else:
                    goals[tid] = VehicleGoal(
                        goal_xy=(bx, by),
                        stop_at_goal=True,
                        stop_radius_m=1.6,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=10,
                        blocked_roads=set(self._blocked_roads) | set(self._roundabout_road_ids),
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=list(self._closed_road_zones) + list(rb_geofence),
                        obey_traffic_lights=True,
                    )
            else:
                goals[tid] = VehicleGoal(force_hold=True, priority=8)

        controls = self.fleet.compute_controls(states, observations, goals, dt)

        all_berths_done = len(self._delivered_transporters) >= len(self.transporter_ids) and len(self.transporter_ids) > 0
        must_pass_ok = (self._must_pass_xy is None) or self._must_pass_done
        done = all_signals_done and self._roadblock_scanned and all_berths_done and must_pass_ok
        return controls, done


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bonded Warehouse Logistics Coordinator (v1/v2/v3 auto).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--listen", action="store_true", help="Wait for MetaCar Player to actively connect.")
    parser.add_argument("--speed-kmh", type=float, default=40.0, help="Global cruise cap (<60 km/h).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    MultiAgentRunner(
        WarehouseLogisticsCoordinator(cruise_speed_kmh=args.speed_kmh),
        host=args.host,
        port=args.port,
        listen=args.listen,
    ).run()


if __name__ == "__main__":
    main()
