"""Bonded Warehouse Logistics Cooperative Transport Coordinator (综保区厂仓物流多车协同运输).

Zero-hardcode multi-vehicle orchestrator auto-adapting to v1 (1T+1S), v2 (2T+2S, Berth A/B),
v3 (2T+3S, Berth D/E), and competition layout changes:
1. Full-map traffic signal compliance (`obs.traffic_signals` + `static_data.traffic_signal_approaches`,
   zero red/yellow-light violations).
2. 15 km/h speed-limit zone proactive deceleration & 60 km/h global speed cap via per-vehicle TC/ABS.
3. Parallel task scheduling for maximum time bonus `max(w * (T - t), 0)`:
   - Must-pass point `O` dispatched immediately from t=0 (any vehicle, <= 3 m hold >= 0.85 s, non-collidable).
   - Signals `A -> B -> C` confirmed in order (both trucks and signal cars permitted!).
   - Dynamic roadblock `F` scanned within 10 m after all 3 signals (signal car or truck), locking closed road.
   - `ob_close_fence` treated as hard impassable closed-road wall from frame 0 (anti-zero-out!).
4. Exclusive Roundabout Crossing (`Intersection / Roundabout` mutex):
   - Signal cars are topologically banned from entering roundabout (hard road & OBB geofence -> zero-out proof!).
   - Trucks stop before entry stop line (nose clearance >= 2.0 m), request_entry -> granted -> cross -> full
     4-corner opposite exit -> release.
5. Precision 3.17 m narrow-gate corridor offsetting (`ob_*` water barriers / slalom barrels) & moving
   dynamic-obstacle (`dyn_*` bikes/cars/pedestrians) passing-window yielding via `FleetMotionController`.
"""

from __future__ import annotations

import argparse
from enum import Enum
import logging
import math
from pathlib import Path
import re
import sys
from typing import Mapping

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
    ScenarioVehicleState,
)

from core import OBB2D, metacar_ori_z_to_yaw, obb_corners, parse_speed_limit_text  # noqa: E402
from multiagent import (  # noqa: E402
    BaseMultiAgentCoordinator,
    DynamicRoadGraph,
    FleetMotionController,
    MultiAgentRunner,
    SpeedZone,
    VehicleGoal,
)

logger = logging.getLogger(__name__)

_KEY_EXTRACT_RE = re.compile(r"(?:key|code|验证码)\s*[:=：]\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_DONE_STATES = frozenset({"verified", "confirmed", "done", "completed", "delivered", "scanned", "blocked", "passed", "triggered"})


class RoundaboutStage(Enum):
    WAIT_PREREQ = "WAIT_PREREQ"
    STAGE_ENTRY = "STAGE_ENTRY"
    REQUESTING = "REQUESTING"
    CROSSING = "CROSSING"
    RELEASING = "RELEASING"
    DONE = "DONE"


def _obj_xy(obj: ScenarioSharedTaskObject) -> tuple[float, float] | None:
    if obj.position is not None:
        return float(obj.position.x), float(obj.position.y)
    reg = obj.uncertainty_region
    if reg is not None:
        if reg.center is not None:
            return float(reg.center.x), float(reg.center.y)
        if reg.minimum is not None and reg.maximum is not None:
            return (
                0.5 * (float(reg.minimum.x) + float(reg.maximum.x)),
                0.5 * (float(reg.minimum.y) + float(reg.maximum.y)),
            )
    return None


def _extract_key(obs_obj: ScenarioObservedTaskObject) -> str | None:
    for val in (obs_obj.hint, obs_obj.display_name, obs_obj.state):
        if not val:
            continue
        text = str(val).strip()
        m = _KEY_EXTRACT_RE.search(text)
        if m:
            return m.group(1).strip()
    if obs_obj.hint and obs_obj.hint.strip():
        tok = obs_obj.hint.strip().split()[-1]
        if tok:
            return tok
    return None


def _is_transporter_vehicle(role: str, vehicle_id: str, width_m: float) -> bool:
    r = (role or "").lower()
    if any(k in r for k in ("transport", "truck", "cargo", "delivery", "运输", "卡车")):
        return True
    if any(k in r for k in ("signal", "inspect", "scout", "sedan", "信号", "巡检", "轿车")):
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


class WarehouseLogisticsCoordinator(BaseMultiAgentCoordinator):
    """Unified zero-hardcode coordinator for Bonded Warehouse Logistics (v1 / v2 / v3)."""

    def __init__(self, cruise_speed_kmh: float = 36.0) -> None:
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
        self._closed_road_zones: list[OBB2D] = []

        # Must-pass waypoint O state
        self._must_pass_id: str | None = None
        self._must_pass_xy: tuple[float, float] | None = None
        self._must_pass_done: bool = False
        self._must_pass_hold_timer: dict[str, float] = {}

        # Roundabout mutex state
        self._roundabout_id: str = "Roundabout"
        self._roundabout_xy: tuple[float, float] | None = None
        self._roundabout_radius_m: float = 12.0
        self._roundabout_explicit_size: bool = False
        self._roundabout_road_ids: set[str] = set()
        self._rb_stage: dict[str, RoundaboutStage] = {}
        self._rb_entry_xy: dict[str, tuple[float, float]] = {}
        self._rb_exit_xy: dict[str, tuple[float, float]] = {}

        # Berth assignment & delivery
        self._berth_assignment: dict[str, str] = {}
        self._delivered_berths: set[str] = set()
        self._delivered_transporters: set[str] = set()

        # Active exploration sweep queues for hidden (lv0) signals & roadblocks
        self._search_waypoints: dict[str, list[tuple[float, float]]] = {}  # obj_id -> sweep points
        self._search_cursor: dict[tuple[str, str], int] = {}  # (vid, obj_id) -> index
        self._seen_obj_xy: dict[str, tuple[float, float]] = {}  # exact xy spotted in visible_objects

        self._interact_cooldown: dict[tuple[str, str, str], float] = {}
        self._known_speed_zone_ids: set[str] = set()

    def on_start(
        self,
        api: ScenarioTaskAPI,
        static_data: MultiVehicleSceneStaticData,
        task_def: ScenarioTaskDefinition,
    ) -> None:
        self.static_data = static_data
        self.task_def = task_def
        self.road_graph = DynamicRoadGraph(static_data.roads)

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

        # 2. Extract ob_close_fence as hard closed-road zone from tick 0 (anti-zero-out!) & any static speed zones
        for sobj in static_data.static_objects or []:
            sid_low = sobj.id.lower()
            cat_low = (sobj.category or "").lower()
            if "close_fence" in sid_low or "fence" in sid_low and "close" in sid_low:
                yaw = metacar_ori_z_to_yaw(float(sobj.orientation_degrees.z))
                self._closed_road_zones.append(
                    OBB2D(
                        cx=float(sobj.position.x),
                        cy=float(sobj.position.y),
                        yaw=yaw,
                        length=max(float(sobj.length_m) + 10.0, 16.0),
                        width=max(float(sobj.width_m) + 10.0, 15.0),
                    )
                )
            elif "must_pass" in sid_low or sid_low in ("o", "point_o", "beacon_o"):
                non_collidable.add(sobj.id)
                if self._must_pass_xy is None:
                    self._must_pass_id = sobj.id
                    self._must_pass_xy = (float(sobj.position.x), float(sobj.position.y))
            elif "speed" in sid_low or "speed" in cat_low or "限速" in (sobj.display_name or ""):
                non_collidable.add(sobj.id)
                lim_mps = parse_speed_limit_text(sobj.display_name or sobj.id) or (15.0 / 3.6)
                safe_lim = max(2.5, lim_mps - (0.8 / 3.6))
                speed_zones.append(
                    SpeedZone(
                        zone_id=sobj.id,
                        obb=OBB2D(
                            cx=float(sobj.position.x),
                            cy=float(sobj.position.y),
                            yaw=metacar_ori_z_to_yaw(float(sobj.orientation_degrees.z)),
                            length=max(float(sobj.length_m), 18.0),
                            width=max(float(sobj.width_m), 10.0),
                        ),
                        limit_mps=safe_lim,
                    )
                )
                self._known_speed_zone_ids.add(sobj.id)

        # 3. Any RoadInfo marked with SPEED_LIMIT_SIGN defaults to safe 14.2 km/h zone if no higher limit parsed
        for rd in static_data.roads or []:
            if rd.traffic_sign_type == TrafficSignType.SPEED_LIMIT_SIGN:
                mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                rd_len = max(12.0, math.hypot(float(rd.end_pos.x) - float(rd.begin_pos.x), float(rd.end_pos.y) - float(rd.begin_pos.y)))
                rd_yaw = math.atan2(float(rd.end_pos.y) - float(rd.begin_pos.y), float(rd.end_pos.x) - float(rd.begin_pos.x))
                zid = f"road_speed_{rd.id}"
                speed_zones.append(
                    SpeedZone(
                        zone_id=zid,
                        obb=OBB2D(cx=mx, cy=my, yaw=rd_yaw, length=rd_len + 4.0, width=12.0),
                        limit_mps=14.2 / 3.6,
                    )
                )
                self._known_speed_zone_ids.add(zid)

        # 4. Dynamically infer true roundabout outer radius & block ALL ring + entry roads (anti-zero-out!)
        if self._roundabout_xy is not None:
            rx, ry = self._roundabout_xy
            is_large_map = len(static_data.roads or []) > 30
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
                                    # Tangential ring segments have |dot(radial_unit, tangent_unit)| < 0.45
                                    radial_dot = abs(((mx - rx) * dx + (my - ry) * dy) / (rad * seg_l))
                                    if radial_dot < 0.45:
                                        ring_outer_r = max(ring_outer_r, rad)
                # Real 3-lane roundabout outer entry stop lines sit around ~26-30 m from center
                self._roundabout_radius_m = max(
                    ring_outer_r + 3.5 if ring_outer_r > 0.0 else 0.0,
                    stopline_r + 2.0 if stopline_r > 0.0 else 0.0,
                    29.0 if is_large_map else 12.0,
                )

            block_r = self._roundabout_radius_m + (3.5 if is_large_map else 3.0)
            for rd in static_data.roads or []:
                rid = str(rd.id)
                if "roundabout" in rid.lower():
                    self._roundabout_road_ids.add(rid)
                    continue
                mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                if math.hypot(mx - rx, my - ry) <= block_r:
                    self._roundabout_road_ids.add(rid)
                    continue
                # Also block any road whose lane points enter inside the roundabout radius
                if is_large_map:
                    hit_rb = False
                    for ln in rd.lanes or []:
                        for p in (ln.path_points or [])[:: max(1, len(ln.path_points or []) // 6)]:
                            if math.hypot(float(p.x) - rx, float(p.y) - ry) <= self._roundabout_radius_m + 1.5:
                                hit_rb = True
                                break
                        if hit_rb:
                            break
                    if hit_rb:
                        self._roundabout_road_ids.add(rid)

        self.fleet = FleetMotionController(
            static_data=static_data,
            road_graph=self.road_graph,
            default_speed_mps=self.cruise_speed_mps,
            speed_zones=speed_zones,
            non_collidable_object_ids=non_collidable,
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
            "WarehouseLogisticsCoordinator initialized (fleet %dT+%dS): trucks=%s signals=%s roundabout=%s@%s(r=%.1fm,blocked_roads=%d) must_pass=%s@%s speed_zones=%d",
            len(self.transporter_ids),
            len(self.signal_car_ids),
            self.transporter_ids,
            self.signal_car_ids,
            self._roundabout_id,
            self._roundabout_xy,
            self._roundabout_radius_m,
            len(self._roundabout_road_ids),
            self._must_pass_id,
            self._must_pass_xy,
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
                                        length=28.0,
                                        width=12.0,
                                    ),
                                    limit_mps=max(2.5, lim - (0.8 / 3.6)),
                                )
                            )

        for oid, obj in shared_map.items():
            otype = (obj.object_type or "").lower()
            st = (obj.state or "").lower()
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
                    if rb_xy is not None:
                        rb_yaw = metacar_ori_z_to_yaw(float(obj.orientation.z)) if obj.orientation else 0.0
                        rb_len = max(float(obj.length_m or 8.0) + 14.0, 22.0)
                        rb_obb = OBB2D(cx=rb_xy[0], cy=rb_xy[1], yaw=rb_yaw, length=rb_len, width=15.0)
                        if not any(math.hypot(z.cx - rb_obb.cx, z.cy - rb_obb.cy) < 1.0 for z in self._closed_road_zones):
                            self._closed_road_zones.append(rb_obb)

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

    def _compute_roundabout_entry_exit(
        self,
        vid: str,
        ego_xy: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        assert self._roundabout_xy is not None
        assert self.road_graph is not None
        rx, ry = self._roundabout_xy
        if vid in self._rb_entry_xy and vid in self._rb_exit_xy:
            return self._rb_entry_xy[vid], self._rb_exit_xy[vid]

        dx = rx - ego_xy[0]
        dy = ry - ego_xy[1]
        norm = max(1e-3, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        is_large_map = len(self.static_data.roads or []) > 30 if self.static_data else False
        standoff = self._roundabout_radius_m + (7.5 if is_large_map else 4.5)
        raw_entry = (rx - standoff * ux, ry - standoff * uy)
        raw_exit = (rx + (standoff + 3.0) * ux, ry + (standoff + 3.0) * uy)

        # On large real maps, snap entry_xy/exit_xy onto a nearby legal non-roundabout approach/exit road outside stop line!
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
        # If any vehicle already spotted exact coordinates in visible_objects, drive directly there!
        if oid in self._seen_obj_xy:
            return self._seen_obj_xy[oid]
        if obj.position is not None:
            return float(obj.position.x), float(obj.position.y)

        wps = self._search_waypoints.get(oid)
        if not wps:
            reg = obj.uncertainty_region
            candidates: list[tuple[float, float]] = []
            for key, node in self.road_graph.nodes.items():
                if node.road_id in blocked_roads or node.lane_id in self._blocked_lanes or key in self._blocked_lanes:
                    continue
                if forbidden_zones and self.road_graph._node_hits_forbidden(node, forbidden_zones):
                    continue
                mid_idx = len(node.points) // 2
                mx, my = float(node.points[mid_idx, 0]), float(node.points[mid_idx, 1])
                if reg is not None:
                    pad = 18.0
                    if reg.minimum is not None and reg.maximum is not None:
                        if not (
                            float(reg.minimum.x) - pad <= mx <= float(reg.maximum.x) + pad
                            and float(reg.minimum.y) - pad <= my <= float(reg.maximum.y) + pad
                        ):
                            continue
                    elif reg.center is not None and (reg.radius_m or reg.diameter_m):
                        rad = float(reg.radius_m or (0.5 * float(reg.diameter_m or 60.0))) + pad
                        if math.hypot(mx - float(reg.center.x), my - float(reg.center.y)) > rad:
                            continue
                candidates.append((mx, my))

            if not candidates:
                # Fallback: sample across all non-roundabout legal roads
                for key, node in self.road_graph.nodes.items():
                    if node.road_id in blocked_roads:
                        continue
                    mid_idx = len(node.points) // 2
                    candidates.append((float(node.points[mid_idx, 0]), float(node.points[mid_idx, 1])))

            # Downsample to ~30 m spacing (matches 30 m sensor radius!) and order nearest-neighbor
            spaced: list[tuple[float, float]] = []
            for pt in candidates:
                if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) >= 28.0 for q in spaced):
                    spaced.append(pt)

            ordered: list[tuple[float, float]] = []
            cur = ego_xy
            rem = list(spaced)
            while rem:
                nxt = min(rem, key=lambda p: math.hypot(p[0] - cur[0], p[1] - cur[1]))
                ordered.append(nxt)
                rem.remove(nxt)
                cur = nxt

            if not ordered:
                fallback = _obj_xy(obj)
                if fallback is not None:
                    snapped = self.road_graph.snap_to_legal_road(
                        fallback[0], fallback[1], blocked_roads=blocked_roads, forbidden_zones=forbidden_zones
                    )
                    ordered = [snapped or fallback]

            wps = ordered
            self._search_waypoints[oid] = wps

        if not wps:
            return None

        c_key = (vid, oid)
        if c_key not in self._search_cursor:
            # Spread multiple searching vehicles to opposite ends of the sweep queue for 2x faster discovery!
            v_idx = self.all_vehicle_ids.index(vid) if vid in self.all_vehicle_ids else 0
            self._search_cursor[c_key] = (v_idx * max(1, len(wps) // max(1, len(self.all_vehicle_ids)))) % len(wps)

        idx = self._search_cursor[c_key] % len(wps)
        target = wps[idx]
        if math.hypot(ego_xy[0] - target[0], ego_xy[1] - target[1]) <= 13.0:
            idx = (idx + 1) % len(wps)
            self._search_cursor[c_key] = idx
            target = wps[idx]
        return target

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

        # Record exact coordinates of any visible task objects & opportunistically submit observation tokens
        for vid, obs in observations.items():
            for item in obs.visible_objects or []:
                if item.position is not None:
                    self._seen_obj_xy[item.object_id] = (float(item.position.x), float(item.position.y))
                token = (item.observation_token or "").strip()
                if token:
                    shared = shared_map.get(item.object_id)
                    if shared is None or shared.information_level_index < 3:
                        if self._can_interact(vid, item.object_id, "report_observation", elapsed_s, min_gap=0.8):
                            self._safe_interact(api, vid, item.object_id, "report_observation", {"observation_token": token})

        # Roundabout hard geofence (ALWAYS applied to signal cars, and applied to unauthorized trucks!)
        rb_geofence: list[OBB2D] = []
        if self._roundabout_xy is not None:
            is_large_map = len(self.static_data.roads or []) > 30 if self.static_data else False
            pad_m = 2.5 if is_large_map else 0.8
            diam = 2.0 * (self._roundabout_radius_m + pad_m)
            rb_geofence.append(OBB2D(self._roundabout_xy[0], self._roundabout_xy[1], 0.0, diam, diam))

        signal_car_blocked_roads = set(self._blocked_roads) | set(self._roundabout_road_ids)
        signal_car_forbidden = list(self._closed_road_zones) + list(rb_geofence)

        # Opportunistic key submission (ALL vehicles permitted in Warehouse Logistics!)
        signal_objs = sorted(
            [o for o in shared_map.values() if (o.object_type or "").lower() == "signal"],
            key=lambda o: o.object_id,
        )
        next_signal = next((o for o in signal_objs if o.object_id not in self._verified_signals), None)
        if next_signal is not None:
            for vid in self.all_vehicle_ids:
                obs = observations.get(vid)
                if obs is None:
                    continue
                vis_sig = next((i for i in (obs.visible_objects or []) if i.object_id == next_signal.object_id), None)
                if vis_sig is not None and vis_sig.distance_m <= 8.5:
                    key = _extract_key(vis_sig)
                    if key and self._can_interact(vid, next_signal.object_id, "submit_key", elapsed_s, min_gap=0.45):
                        res = self._safe_interact(api, vid, next_signal.object_id, "submit_key", {"key": key})
                        if res is not None and res.granted:
                            self._verified_signals.add(next_signal.object_id)
                            break

        # Opportunistic roadblock scan (ALL vehicles permitted once 3 signals verified!)
        rb_shared = next((o for o in shared_map.values() if (o.object_type or "").lower() == "roadblock"), None)
        if (all_signals_done or task_state.roadblock_active) and not self._roadblock_scanned:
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

        goals: dict[str, VehicleGoal] = {}
        assigned_signal_cars: set[str] = set()

        # =====================================================================
        # A. SIGNAL CAR PARALLEL DISPATCH: Signals A->B->C | Must-Pass O | Roadblock F Scan
        # =====================================================================
        # 1. Dispatch closest signal car to active Signal A/B/C (exact xy OR active legal-road sweep if hidden!)
        if next_signal is not None and next_signal.object_id not in self._verified_signals and self.signal_car_ids:
            known_sig_xy = self._seen_obj_xy.get(next_signal.object_id) or (
                (float(next_signal.position.x), float(next_signal.position.y)) if next_signal.position is not None else None
            )
            if known_sig_xy is not None:
                best_s = min(
                    self.signal_car_ids,
                    key=lambda vid: math.hypot(
                        float(states[vid].pose.pos_x) - known_sig_xy[0], float(states[vid].pose.pos_y) - known_sig_xy[1]
                    )
                    if vid in states
                    else 1e9,
                )
                assigned_signal_cars.add(best_s)
                goals[best_s] = VehicleGoal(
                    goal_xy=known_sig_xy,
                    stop_at_goal=True,
                    stop_radius_m=3.5,
                    speed_limit_mps=self.cruise_speed_mps,
                    priority=7,
                    blocked_roads=signal_car_blocked_roads,
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=signal_car_forbidden,
                    obey_traffic_lights=True,
                )
            else:
                # Signal is lv0 / pos=hidden -> actively sweep legal roads inside uncertainty region / map!
                best_s = self.signal_car_ids[0]
                st_s = states.get(best_s)
                if st_s is not None:
                    sweep_xy = self._get_search_target_for_hidden_object(
                        best_s,
                        next_signal,
                        (float(st_s.pose.pos_x), float(st_s.pose.pos_y)),
                        signal_car_blocked_roads,
                        signal_car_forbidden,
                    )
                    if sweep_xy is not None:
                        assigned_signal_cars.add(best_s)
                        goals[best_s] = VehicleGoal(
                            goal_xy=sweep_xy,
                            stop_at_goal=False,
                            stop_radius_m=4.0,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=7,
                            blocked_roads=signal_car_blocked_roads,
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=signal_car_forbidden,
                            obey_traffic_lights=True,
                        )

        # 2. Dispatch closest available signal car to Roadblock F scan (once 3 signals confirmed)
        if (all_signals_done or task_state.roadblock_active) and not self._roadblock_scanned and rb_shared is not None:
            rb_xy = _obj_xy(rb_shared)
            free_s = [v for v in self.signal_car_ids if v not in assigned_signal_cars] or list(self.signal_car_ids)
            if rb_xy is not None and free_s:
                best_s = min(
                    free_s,
                    key=lambda vid: math.hypot(
                        float(states[vid].pose.pos_x) - rb_xy[0], float(states[vid].pose.pos_y) - rb_xy[1]
                    )
                    if vid in states
                    else 1e9,
                )
                assigned_signal_cars.add(best_s)
                # Keep a tight 5.5 m standoff shield around the roadblock/fence so scanner stops at ~7.5 m (<10m scan, >5.5m fence!)
                scan_shield = [OBB2D(rb_xy[0], rb_xy[1], 0.0, 11.0, 11.0)]
                goals[best_s] = VehicleGoal(
                    goal_xy=rb_xy,
                    stop_at_goal=True,
                    stop_radius_m=8.0,
                    speed_limit_mps=min(self.cruise_speed_mps, 25.0 / 3.6),
                    priority=8,
                    blocked_roads=set(self._roundabout_road_ids),
                    forbidden_zones=list(rb_geofence) + scan_shield,
                    obey_traffic_lights=True,
                )

        # 3. Dispatch closest free signal car to Must-Pass Point O immediately (no prerequisite!)
        if self._must_pass_xy is not None and not self._must_pass_done:
            free_s = [v for v in self.signal_car_ids if v not in assigned_signal_cars]
            if free_s:
                ox, oy = self._must_pass_xy
                best_s = min(
                    free_s,
                    key=lambda vid: math.hypot(
                        float(states[vid].pose.pos_x) - ox, float(states[vid].pose.pos_y) - oy
                    )
                    if vid in states
                    else 1e9,
                )
                assigned_signal_cars.add(best_s)
                goals[best_s] = VehicleGoal(
                    goal_xy=self._must_pass_xy,
                    stop_at_goal=True,
                    stop_radius_m=1.6,
                    speed_limit_mps=self.cruise_speed_mps,
                    priority=6,
                    blocked_roads=signal_car_blocked_roads,
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=signal_car_forbidden,
                    obey_traffic_lights=True,
                )

        # 4. Pre-stage extra signal cars (e.g., 3rd signal car in v3) near future Signal_B/C or hold safely
        future_signals = [o for o in signal_objs if o.object_id not in self._verified_signals and o != next_signal]
        for idx, vid in enumerate(self.signal_car_ids):
            if vid in goals:
                continue
            if idx < len(future_signals):
                fxy = _obj_xy(future_signals[idx])
                if fxy is not None:
                    goals[vid] = VehicleGoal(
                        goal_xy=fxy,
                        stop_at_goal=True,
                        stop_radius_m=4.0,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=5,
                        blocked_roads=signal_car_blocked_roads,
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=signal_car_forbidden,
                        obey_traffic_lights=True,
                    )
                    continue
            # Idle signal car: if parked near an undelivered berth or active truck corridor, pull clear so trucks never deadlock!
            st_s = states.get(vid)
            yield_xy: tuple[float, float] | None = None
            if st_s is not None and self.road_graph is not None:
                sx, sy = float(st_s.pose.pos_x), float(st_s.pose.pos_y)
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
                    for key, node in self.road_graph.nodes.items():
                        if node.road_id in signal_car_blocked_roads or node.lane_id in self._blocked_lanes or key in self._blocked_lanes:
                            continue
                        if signal_car_forbidden and self.road_graph._node_hits_forbidden(node, signal_car_forbidden):
                            continue
                        for frac in (0.25, 0.5, 0.75):
                            pidx = min(len(node.points) - 1, int(frac * (len(node.points) - 1)))
                            cx, cy = float(node.points[pidx, 0]), float(node.points[pidx, 1])
                            if any(math.hypot(cx - bx, cy - by) < 25.0 for bx, by in berth_pts):
                                continue
                            if any(math.hypot(cx - tx, cy - ty) < 18.0 for tx, ty in truck_pts):
                                continue
                            if self._roundabout_xy is not None and math.hypot(cx - self._roundabout_xy[0], cy - self._roundabout_xy[1]) < self._roundabout_radius_m + 6.0:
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
        # B. TRANSPORTER (TRUCK) DISPATCH: Roundabout Mutex -> Optimal Berth Delivery
        # =====================================================================
        if all_signals_done:
            self._assign_berths(shared_map, states)

        any_in_rb = any(
            st in (RoundaboutStage.REQUESTING, RoundaboutStage.CROSSING, RoundaboutStage.RELEASING)
            for st in self._rb_stage.values()
        )

        for tid in self.transporter_ids:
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
                entry_xy, exit_xy = self._compute_roundabout_entry_exit(tid, (tx, ty))

                if stage == RoundaboutStage.WAIT_PREREQ:
                    if self._roadblock_scanned:
                        stage = RoundaboutStage.STAGE_ENTRY
                        self._rb_stage[tid] = stage
                    else:
                        # Before roadblock is scanned, NEVER drive unauthorized trucks right up to the roundabout
                        # on real maps when Signal A/B/C are still hidden — instead help sweep/find signals safely!
                        if next_signal is not None and next_signal.position is None and next_signal.object_id not in self._seen_obj_xy:
                            sweep_xy = self._get_search_target_for_hidden_object(
                                tid, next_signal, (tx, ty), signal_car_blocked_roads, signal_car_forbidden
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
                        goals[tid] = VehicleGoal(
                            goal_xy=entry_xy,
                            stop_at_goal=True,
                            stop_radius_m=2.5,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=9,
                            blocked_roads=signal_car_blocked_roads,
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=signal_car_forbidden,
                            obey_traffic_lights=True,
                        )
                        continue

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
                    at_entry = math.hypot(tx - entry_xy[0], ty - entry_xy[1]) <= 3.5 and abs(spd) <= 0.25
                    if at_entry and not any_in_rb and not task_state.intersection_owner:
                        self._rb_stage[tid] = RoundaboutStage.REQUESTING
                        any_in_rb = True
                        goals[tid] = VehicleGoal(force_hold=True, priority=10)
                    else:
                        goals[tid] = VehicleGoal(
                            goal_xy=entry_xy,
                            stop_at_goal=True,
                            stop_radius_m=2.0,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=10,
                            blocked_roads=set(self._blocked_roads) | set(self._roundabout_road_ids),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(self._closed_road_zones) + list(rb_geofence),
                            obey_traffic_lights=True,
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
                    dir_x = exit_xy[0] - entry_xy[0]
                    dir_y = exit_xy[1] - entry_xy[1]
                    dir_norm = max(1e-3, math.hypot(dir_x, dir_y))
                    progress = ((tx - rx) * dir_x + (ty - ry) * dir_y) / dir_norm
                    fully_clear = self._vehicle_fully_outside_roundabout(st, mv.length_m, mv.width_m)

                    if progress >= self._roundabout_radius_m and fully_clear:
                        stage = RoundaboutStage.RELEASING
                        self._rb_stage[tid] = stage
                    else:
                        # Authorized! Remove roundabout geofence ONLY for this truck; cap roundabout cornering speed!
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
                    else:
                        if self._can_interact(tid, self._roundabout_id, "release", elapsed_s, min_gap=0.4):
                            res = self._safe_interact(api, tid, self._roundabout_id, "release")
                            if res is not None and res.granted:
                                self._rb_stage[tid] = RoundaboutStage.DONE
                        if self._rb_stage[tid] != RoundaboutStage.DONE:
                            goals[tid] = VehicleGoal(force_hold=True, priority=10)
                            continue

            # 2. Berth delivery (v1: 1 berth, v2: A/B, v3: D/E)
            assigned_b = self._berth_assignment.get(tid)
            berth_obj = shared_map.get(assigned_b) if assigned_b else None
            if berth_obj is not None and berth_obj.position is not None:
                bx, by = float(berth_obj.position.x), float(berth_obj.position.y)
                dist_b = math.hypot(tx - bx, ty - by)
                if dist_b <= 2.6 and abs(spd) <= 0.12:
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
    parser.add_argument("--speed-kmh", type=float, default=36.0, help="Global cruise cap (<60 km/h).")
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
