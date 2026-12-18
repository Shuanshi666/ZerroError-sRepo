"""Port Fog Cooperative Transport Coordinator (港口迷雾协同运输).

Zero-hardcode 4-vehicle multi-agent orchestrator covering all 8 scored achievements (1000 pts):
1. Sequential Signal Confirmation (`Signal_A -> Signal_B -> Signal_C`, 80 x 3 = 240 pts, inspectors only)
2. Multi-vehicle Shared Localization (`lv0 -> lv3` for `Berth_A/B` & `Obstacle_1/2` via 2 distinct vehicles
   with >= max(length) separation within 30 s fusion window)
3. Dynamic Roadblock Discovery & Scan (`object_type == "roadblock"`, East/West auto-adapted, 160 pts,
   inspectors only) + hard +-7.5 m exclusion wall against zero-out
4. Mutual-Exclusion Central Intersection Crossing (`Intersection_Center`, 100 x 2 = 200 pts, transporters only,
   hard 6.8 m unauthorized-entry geofence, 4-corner full exit verification before `release`)
5. Optimal 2x2 Berth Assignment & Delivery (`Berth_A`, `Berth_B`, 200 x 2 = 400 pts, transporters only,
   <= 3 m steady standstill + residency confirmation)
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
from typing import Mapping

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import VehicleControl  # noqa: E402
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

from core import OBB2D, metacar_ori_z_to_yaw, obb_corners  # noqa: E402
from multiagent import (  # noqa: E402
    BaseMultiAgentCoordinator,
    DynamicRoadGraph,
    FleetMotionController,
    MultiAgentRunner,
    VehicleGoal,
)

logger = logging.getLogger(__name__)

_KEY_EXTRACT_RE = re.compile(r"(?:key|code|验证码)\s*[:=：]\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_DONE_STATES = frozenset({"verified", "confirmed", "done", "completed", "delivered", "scanned", "blocked", "passed"})


class CrossingStage(Enum):
    WAIT_PREREQ = "WAIT_PREREQ"
    STAGE_ENTRY = "STAGE_ENTRY"
    REQUESTING = "REQUESTING"
    CROSSING = "CROSSING"
    RELEASING = "RELEASING"
    DONE = "DONE"


@dataclass
class _ObsRecord:
    vehicle_id: str
    x: float
    y: float
    timestamp_s: float
    level_index: int


def _shared_obj_xy(obj: ScenarioSharedTaskObject) -> tuple[float, float] | None:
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


def _extract_signal_key(obs_obj: ScenarioObservedTaskObject) -> str | None:
    """Robustly extract the dynamic on-site verification key from an observed signal object."""
    for field_val in (obs_obj.hint, obs_obj.display_name, obs_obj.state):
        if not field_val:
            continue
        text = str(field_val).strip()
        m = _KEY_EXTRACT_RE.search(text)
        if m:
            return m.group(1).strip()
    if obs_obj.hint and obs_obj.hint.strip():
        tok = obs_obj.hint.strip().split()[-1]
        if tok:
            return tok
    return None


def _is_inspector_role(role: str, vehicle_id: str) -> bool:
    r = (role or "").lower()
    if any(k in r for k in ("inspect", "scout", "patrol", "signal", "巡检", "信号")):
        return True
    if any(k in r for k in ("transport", "cargo", "truck", "delivery", "运输")):
        return False
    return vehicle_id.endswith(("_C", "_D", "_E"))


class PortFogCoordinator(BaseMultiAgentCoordinator):
    """Dynamic 4-vehicle coordinator for Port Fog Cooperative Transport."""

    def __init__(self, cruise_speed_kmh: float = 19.0) -> None:
        self.cruise_speed_mps = min(19.2, max(8.0, cruise_speed_kmh)) / 3.6
        self.static_data: MultiVehicleSceneStaticData | None = None
        self.task_def: ScenarioTaskDefinition | None = None
        self.road_graph: DynamicRoadGraph | None = None
        self.fleet: FleetMotionController | None = None

        self.inspector_ids: list[str] = []
        self.transporter_ids: list[str] = []

        self._verified_signals: set[str] = set()
        self._roadblock_scanned: bool = False
        self._blocked_roads: set[str] = set()
        self._blocked_lanes: set[str] = set()
        self._roadblock_zones: list[OBB2D] = []

        self._obs_ledger: dict[str, list[_ObsRecord]] = {}
        self._interact_cooldown: dict[tuple[str, str, str], float] = {}

        # Central intersection crossing state per transporter
        self._intersection_id: str = "Intersection_Center"
        self._intersection_xy: tuple[float, float] | None = None
        self._crossing_stage: dict[str, CrossingStage] = {}
        self._crossing_entry_xy: dict[str, tuple[float, float]] = {}
        self._crossing_exit_xy: dict[str, tuple[float, float]] = {}

        # Berth assignments & delivery tracking
        self._berth_assignment: dict[str, str] = {}  # transporter_id -> berth_id
        self._delivered_berths: set[str] = set()
        self._delivered_transporters: set[str] = set()

        # Exploration sweep points for hidden roadblocks / search zones
        self._sweep_cursor: int = 0

    def on_start(
        self,
        api: ScenarioTaskAPI,
        static_data: MultiVehicleSceneStaticData,
        task_def: ScenarioTaskDefinition,
    ) -> None:
        self.static_data = static_data
        self.task_def = task_def
        self.road_graph = DynamicRoadGraph(static_data.roads)

        # Exclude signals, berths, and intersection markers from collision OBBs
        non_collidable: set[str] = set()
        for obj in task_def.shared_task_objects:
            if (obj.object_type or "").lower() in ("signal", "berth", "intersection"):
                non_collidable.add(obj.object_id)

        self.fleet = FleetMotionController(
            static_data=static_data,
            road_graph=self.road_graph,
            default_speed_mps=self.cruise_speed_mps,
            non_collidable_object_ids=non_collidable,
        )

        self.inspector_ids = []
        self.transporter_ids = []
        for v in static_data.vehicles:
            if _is_inspector_role(v.role, v.vehicle_id):
                self.inspector_ids.append(v.vehicle_id)
            else:
                self.transporter_ids.append(v.vehicle_id)

        for tid in self.transporter_ids:
            self._crossing_stage[tid] = CrossingStage.WAIT_PREREQ

        for obj in task_def.shared_task_objects:
            if (obj.object_type or "").lower() == "intersection" or "intersection" in obj.object_id.lower():
                self._intersection_id = obj.object_id
                self._intersection_xy = _shared_obj_xy(obj)

        logger.info(
            "PortFogCoordinator initialized: inspectors=%s transporters=%s intersection=%s@%s",
            self.inspector_ids,
            self.transporter_ids,
            self._intersection_id,
            self._intersection_xy,
        )

    def _can_interact(self, vid: str, oid: str, action: str, elapsed_s: float, min_gap: float = 0.45) -> bool:
        key = (vid, oid, action)
        last = self._interact_cooldown.get(key, -1e9)
        if elapsed_s - last < min_gap:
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
                "PortFog interact(%s, %s, %s) -> granted=%s state=%s msg=%s",
                vid,
                oid,
                action,
                res.granted,
                res.object_state,
                res.message,
            )
            return res
        except (ScenarioAPIError, ValueError) as exc:
            logger.warning("PortFog interact(%s, %s, %s) error: %s", vid, oid, action, exc)
            return None

    def _sync_shared_state(
        self,
        task_state: ScenarioTaskState,
        observations: Mapping[str, ScenarioObservation],
    ) -> dict[str, ScenarioSharedTaskObject]:
        shared_map: dict[str, ScenarioSharedTaskObject] = {}
        for obj in task_state.shared_task_objects or []:
            shared_map[obj.object_id] = obj
        # Also refresh from observation snapshots if richer
        for obs in observations.values():
            for obj in obs.shared_task_objects or []:
                shared_map[obj.object_id] = obj

        for oid, obj in shared_map.items():
            otype = (obj.object_type or "").lower()
            st = (obj.state or "").lower()
            if otype == "signal" and st in _DONE_STATES:
                self._verified_signals.add(oid)
            elif otype == "berth" and st in ("delivered", "completed", "done"):
                self._delivered_berths.add(oid)
            elif otype == "intersection" or "intersection" in oid.lower():
                self._intersection_id = oid
                pos = _shared_obj_xy(obj)
                if pos is not None:
                    self._intersection_xy = pos
            elif otype == "roadblock":
                if st in ("blocked", "scanned", "confirmed") or obj.road_ids or obj.lane_ids:
                    self._roadblock_scanned = True
                    for rid in obj.road_ids or []:
                        self._blocked_roads.add(str(rid))
                    for lid in obj.lane_ids or []:
                        self._blocked_lanes.add(str(lid))
                    rb_xy = _shared_obj_xy(obj)
                    if rb_xy is not None:
                        rb_yaw = metacar_ori_z_to_yaw(float(obj.orientation.z)) if obj.orientation else 0.0
                        rb_len = max(float(obj.length_m or 8.0) + 14.0, 22.0)
                        # Hard +-7.5 m exclusion around roadblock centerline (> +-7.0 m zero-out boundary!)
                        rb_obb = OBB2D(cx=rb_xy[0], cy=rb_xy[1], yaw=rb_yaw, length=rb_len, width=15.0)
                        if not any(math.hypot(z.cx - rb_obb.cx, z.cy - rb_obb.cy) < 1.0 for z in self._roadblock_zones):
                            self._roadblock_zones.append(rb_obb)

        return shared_map

    def _process_opportunistic_observations(
        self,
        api: ScenarioTaskAPI,
        shared_map: Mapping[str, ScenarioSharedTaskObject],
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        elapsed_s: float,
    ) -> None:
        """Automatically submit valid observation tokens from ANY vehicle respecting separation & 30 s window."""
        assert self.fleet is not None
        for vid, obs in observations.items():
            st = states.get(vid)
            mv = self.fleet.vehicles.get(vid)
            if st is None or mv is None:
                continue
            vx, vy = float(st.pose.pos_x), float(st.pose.pos_y)

            for item in obs.visible_objects or []:
                token = (item.observation_token or "").strip()
                if not token:
                    continue
                oid = item.object_id
                shared = shared_map.get(oid)
                if shared is not None and shared.information_level_index >= 3:
                    continue
                cur_lvl = shared.information_level_index if shared is not None else 0

                # Prune records older than 29 s (30 s fusion window)
                recs = [
                    r
                    for r in self._obs_ledger.get(oid, [])
                    if (elapsed_s - r.timestamp_s) <= 29.0 and r.level_index == cur_lvl
                ]
                self._obs_ledger[oid] = recs

                # Must be a different vehicle AND separated by >= max(length_1, length_2) + 0.8 m
                if any(r.vehicle_id == vid for r in recs):
                    continue
                too_close = False
                for r in recs:
                    other_mv = self.fleet.vehicles.get(r.vehicle_id)
                    req_sep = max(mv.length_m, other_mv.length_m if other_mv else mv.length_m) + 0.8
                    if math.hypot(vx - r.x, vy - r.y) < req_sep:
                        too_close = True
                        break
                if too_close:
                    continue

                if self._can_interact(vid, oid, "report_observation", elapsed_s, min_gap=0.5):
                    res = self._safe_interact(
                        api, vid, oid, "report_observation", {"observation_token": token}
                    )
                    if res is not None and res.granted:
                        recs.append(_ObsRecord(vid, vx, vy, elapsed_s, cur_lvl))
                        self._obs_ledger[oid] = recs

    def _compute_intersection_entry_exit(
        self,
        vid: str,
        ego_xy: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Dynamically determine West/East approach lane point (8.5..10.5 m) & opposite exit point."""
        assert self._intersection_xy is not None
        ix, iy = self._intersection_xy

        if vid in self._crossing_entry_xy and vid in self._crossing_exit_xy:
            return self._crossing_entry_xy[vid], self._crossing_exit_xy[vid]

        # Infer horizontal East-West axis from roads nearest Intersection_Center (fallback: +/-x axis)
        axis_yaw = 0.0
        if self.static_data and self.static_data.roads:
            best_d = float("inf")
            for rd in self.static_data.roads:
                mx = 0.5 * (float(rd.begin_pos.x) + float(rd.end_pos.x))
                my = 0.5 * (float(rd.begin_pos.y) + float(rd.end_pos.y))
                d = math.hypot(mx - ix, my - iy)
                if d < best_d and d < 25.0:
                    dx = float(rd.end_pos.x) - float(rd.begin_pos.x)
                    dy = float(rd.end_pos.y) - float(rd.begin_pos.y)
                    if math.hypot(dx, dy) > 2.0:
                        best_d = d
                        axis_yaw = math.atan2(dy, dx)

        ux, uy = math.cos(axis_yaw), math.sin(axis_yaw)
        cand_a = (ix - 9.2 * ux, iy - 9.2 * uy)
        cand_b = (ix + 9.2 * ux, iy + 9.2 * uy)

        # Pick closer side to transporter's current position as entry; opposite side (11.5 m past) as exit
        if math.hypot(ego_xy[0] - cand_a[0], ego_xy[1] - cand_a[1]) <= math.hypot(
            ego_xy[0] - cand_b[0], ego_xy[1] - cand_b[1]
        ):
            entry_xy = cand_a
            exit_xy = (ix + 11.5 * ux, iy + 11.5 * uy)
        else:
            entry_xy = cand_b
            exit_xy = (ix - 11.5 * ux, iy - 11.5 * uy)

        self._crossing_entry_xy[vid] = entry_xy
        self._crossing_exit_xy[vid] = exit_xy
        return entry_xy, exit_xy

    def _vehicle_fully_outside_circle(
        self,
        st: ScenarioVehicleState,
        mv_len: float,
        mv_w: float,
        cx: float,
        cy: float,
        radius_m: float,
    ) -> bool:
        obb = OBB2D(
            cx=float(st.pose.pos_x),
            cy=float(st.pose.pos_y),
            yaw=metacar_ori_z_to_yaw(float(st.pose.ori_z)),
            length=mv_len,
            width=mv_w,
        )
        return all(math.hypot(px - cx, py - cy) > radius_m for px, py in obb_corners(obb))

    def _assign_berths(
        self,
        shared_map: Mapping[str, ScenarioSharedTaskObject],
        states: Mapping[str, ScenarioVehicleState],
    ) -> None:
        """Dynamically solve optimal 2x2 matching between transporters and exact-localized berths."""
        berths = [
            obj
            for obj in shared_map.values()
            if (obj.object_type or "").lower() == "berth"
            and obj.object_id not in self._delivered_berths
            and obj.information_level_index >= 3
            and obj.position is not None
        ]
        available_transporters = [
            tid
            for tid in self.transporter_ids
            if tid not in self._delivered_transporters and tid not in self._berth_assignment
        ]
        assigned_berth_ids = set(self._berth_assignment.values())
        free_berths = [b for b in berths if b.object_id not in assigned_berth_ids]

        if not available_transporters or not free_berths:
            return

        if len(available_transporters) == 2 and len(free_berths) == 2:
            t0, t1 = available_transporters[0], available_transporters[1]
            b0, b1 = free_berths[0], free_berths[1]
            s0, s1 = states.get(t0), states.get(t1)
            if s0 is not None and s1 is not None and b0.position and b1.position:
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
                logger.info("PortFog optimal 2x2 berth match: %s", self._berth_assignment)
                return

        # Greedy nearest match when only 1 berth/transporter is currently ready
        for tid in available_transporters:
            st = states.get(tid)
            if st is None or not free_berths:
                continue
            best_b = min(
                free_berths,
                key=lambda b: math.hypot(
                    float(st.pose.pos_x) - float(b.position.x), float(st.pose.pos_y) - float(b.position.y)
                )
                if b.position
                else 1e9,
            )
            self._berth_assignment[tid] = best_b.object_id
            free_berths.remove(best_b)
            logger.info("PortFog assigned %s -> %s", tid, best_b.object_id)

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

        shared_map = self._sync_shared_state(task_state, observations)
        self._process_opportunistic_observations(api, shared_map, states, observations, elapsed_s)

        all_signals_done = (
            task_state.total_signal_count > 0
            and task_state.verified_signal_count >= task_state.total_signal_count
        )

        # Ordered unverified signals (Signal_A -> Signal_B -> Signal_C)
        signal_objs = sorted(
            [o for o in shared_map.values() if (o.object_type or "").lower() == "signal"],
            key=lambda o: o.object_id,
        )
        next_signal = next((o for o in signal_objs if o.object_id not in self._verified_signals), None)

        # Find active roadblock object (either in shared_map or any vehicle's visible_objects)
        rb_shared = next((o for o in shared_map.values() if (o.object_type or "").lower() == "roadblock"), None)
        rb_visible: tuple[str, ScenarioObservedTaskObject] | None = None
        for vid in self.inspector_ids:
            obs = observations.get(vid)
            if obs is None:
                continue
            for item in obs.visible_objects or []:
                if (item.object_type or "").lower() == "roadblock":
                    rb_visible = (vid, item)
                    break

        # Berths needing localization (< lv3)
        unlocalized_berths = [
            o
            for o in shared_map.values()
            if (o.object_type or "").lower() == "berth" and o.information_level_index < 3
        ]
        unlocalized_obs = [
            o
            for o in shared_map.values()
            if (o.object_type or "").lower() in ("obstacle", "task_obstacle") and o.information_level_index < 3
        ]

        # Intersection hard geofence (6.8 m radius square OBB) for any unauthorized vehicle
        inter_geofence: list[OBB2D] = []
        if self._intersection_xy is not None:
            inter_geofence.append(OBB2D(self._intersection_xy[0], self._intersection_xy[1], 0.0, 13.6, 13.6))

        goals: dict[str, VehicleGoal] = {}

        # =====================================================================
        # A. INSPECTOR DISPATCH (Car_C, Car_D): Signals -> Roadblock Scan -> Berth lv3 Localization
        # =====================================================================
        signal_assigned_vid: str | None = None
        if next_signal is not None:
            sig_xy = _shared_obj_xy(next_signal)
            # Check if any inspector already sees next_signal within 7 m -> submit_key immediately!
            for vid in self.inspector_ids:
                obs = observations.get(vid)
                if obs is None:
                    continue
                vis_sig = next((i for i in (obs.visible_objects or []) if i.object_id == next_signal.object_id), None)
                if vis_sig is not None and vis_sig.distance_m <= 7.0:
                    key = _extract_signal_key(vis_sig)
                    if key and self._can_interact(vid, next_signal.object_id, "submit_key", elapsed_s, min_gap=0.5):
                        res = self._safe_interact(api, vid, next_signal.object_id, "submit_key", {"key": key})
                        if res is not None and res.granted:
                            self._verified_signals.add(next_signal.object_id)

            if next_signal.object_id not in self._verified_signals and sig_xy is not None and self.inspector_ids:
                # Dispatch closest inspector to active signal
                signal_assigned_vid = min(
                    self.inspector_ids,
                    key=lambda vid: math.hypot(
                        float(states[vid].pose.pos_x) - sig_xy[0], float(states[vid].pose.pos_y) - sig_xy[1]
                    )
                    if vid in states
                    else 1e9,
                )
                goals[signal_assigned_vid] = VehicleGoal(
                    goal_xy=sig_xy,
                    stop_at_goal=True,
                    stop_radius_m=3.8,
                    speed_limit_mps=self.cruise_speed_mps,
                    priority=6,
                    blocked_roads=set(self._blocked_roads),
                    blocked_lanes=set(self._blocked_lanes),
                    forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                )

        # Roadblock scan (only after all 3 signals verified)
        scan_assigned_vid: str | None = None
        if (all_signals_done or task_state.roadblock_active) and not self._roadblock_scanned:
            # Immediate scan if any inspector is already within 10 m of visible roadblock!
            if rb_visible is not None:
                rvid, robj = rb_visible
                if robj.distance_m <= 10.0 and self._can_interact(rvid, robj.object_id, "scan", elapsed_s, min_gap=0.5):
                    res = self._safe_interact(api, rvid, robj.object_id, "scan")
                    if res is not None and res.granted:
                        self._roadblock_scanned = True

            if not self._roadblock_scanned:
                rb_xy: tuple[float, float] | None = None
                if rb_visible is not None and rb_visible[1].position is not None:
                    rb_xy = (float(rb_visible[1].position.x), float(rb_visible[1].position.y))
                elif rb_shared is not None:
                    rb_xy = _shared_obj_xy(rb_shared)

                free_insps = [v for v in self.inspector_ids if v != signal_assigned_vid] or list(self.inspector_ids)
                if free_insps:
                    if rb_xy is not None:
                        scan_assigned_vid = min(
                            free_insps,
                            key=lambda vid: math.hypot(
                                float(states[vid].pose.pos_x) - rb_xy[0], float(states[vid].pose.pos_y) - rb_xy[1]
                            )
                            if vid in states
                            else 1e9,
                        )
                        goals[scan_assigned_vid] = VehicleGoal(
                            goal_xy=rb_xy,
                            stop_at_goal=True,
                            stop_radius_m=6.5,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=7,
                            forbidden_zones=list(inter_geofence),
                        )
                    else:
                        # Sweep central/east/west road nodes to discover dynamic roadblock within 30 m FOV
                        scan_assigned_vid = free_insps[0]
                        node_list = list(self.road_graph.nodes.values())
                        if node_list:
                            probe_node = node_list[self._sweep_cursor % len(node_list)]
                            st = states.get(scan_assigned_vid)
                            if st and math.hypot(
                                float(st.pose.pos_x) - probe_node.end_xy[0],
                                float(st.pose.pos_y) - probe_node.end_xy[1],
                            ) < 8.0:
                                self._sweep_cursor += 1
                                probe_node = node_list[self._sweep_cursor % len(node_list)]
                            goals[scan_assigned_vid] = VehicleGoal(
                                goal_xy=probe_node.end_xy,
                                stop_at_goal=False,
                                speed_limit_mps=self.cruise_speed_mps,
                                priority=6,
                                forbidden_zones=list(inter_geofence),
                            )

        # Remaining idle inspector(s): proactively localize unlocalized berths / obstacles (2 distinct viewpoints!)
        loc_targets = unlocalized_berths + unlocalized_obs
        for idx, vid in enumerate(self.inspector_ids):
            if vid in goals:
                continue
            # Prefer a target this specific inspector has NOT yet observed at its current level!
            vid_targets = [
                t
                for t in loc_targets
                if not any(
                    r.vehicle_id == vid and r.level_index == t.information_level_index
                    for r in self._obs_ledger.get(t.object_id, [])
                )
            ]
            if vid_targets:
                target = vid_targets[idx % len(vid_targets)]
                txy = _shared_obj_xy(target)
                if txy is not None:
                    recs = self._obs_ledger.get(target.object_id, [])
                    goal_pt = txy
                    if recs:
                        # Approach from opposite side (>= 10 m separation from 1st observer!)
                        dx = txy[0] - recs[0].x
                        dy = txy[1] - recs[0].y
                        dn = max(1e-3, math.hypot(dx, dy))
                        goal_pt = (txy[0] + 10.0 * (dx / dn), txy[1] + 10.0 * (dy / dn))
                    goals[vid] = VehicleGoal(
                        goal_xy=goal_pt,
                        stop_at_goal=True,
                        stop_radius_m=8.0,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=5,
                        blocked_roads=set(self._blocked_roads),
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                    )
                    continue
            # Park safely out of transporters' way once all inspector jobs are finished
            goals[vid] = VehicleGoal(force_hold=True, priority=1)

        # =====================================================================
        # B. TRANSPORTER DISPATCH (Car_A, Car_B): Intersection Mutex -> Optimal Berth Delivery
        # =====================================================================
        self._assign_berths(shared_map, states)
        any_crossing = any(
            st in (CrossingStage.REQUESTING, CrossingStage.CROSSING, CrossingStage.RELEASING)
            for st in self._crossing_stage.values()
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
            stage = self._crossing_stage.get(tid, CrossingStage.WAIT_PREREQ)

            # 1. Central intersection crossing workflow (mandatory before delivery!)
            if stage != CrossingStage.DONE and self._intersection_xy is not None:
                ix, iy = self._intersection_xy
                entry_xy, exit_xy = self._compute_intersection_entry_exit(tid, (tx, ty))
                dist_inter = math.hypot(tx - ix, ty - iy)

                if stage == CrossingStage.WAIT_PREREQ:
                    # Pre-stage cleanly at approach outside 6.8 m geofence while inspectors finish signals & scan
                    if self._roadblock_scanned:
                        stage = CrossingStage.STAGE_ENTRY
                        self._crossing_stage[tid] = stage
                    goals[tid] = VehicleGoal(
                        goal_xy=entry_xy,
                        stop_at_goal=True,
                        stop_radius_m=2.0,
                        speed_limit_mps=self.cruise_speed_mps,
                        priority=9,
                        blocked_roads=set(self._blocked_roads),
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                    )
                    continue

                if stage == CrossingStage.STAGE_ENTRY:
                    if task_state.intersection_owner == tid:
                        self._crossing_stage[tid] = CrossingStage.CROSSING
                        goals[tid] = VehicleGoal(
                            goal_xy=exit_xy,
                            stop_at_goal=False,
                            stop_radius_m=1.5,
                            speed_limit_mps=min(self.cruise_speed_mps, 16.0 / 3.6),
                            priority=12,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(self._roadblock_zones),
                        )
                        continue
                    in_entry_band = 6.8 < dist_inter <= 11.8 and math.hypot(tx - entry_xy[0], ty - entry_xy[1]) <= 3.0
                    if in_entry_band and abs(spd) <= 0.25 and not any_crossing and not task_state.intersection_owner:
                        self._crossing_stage[tid] = CrossingStage.REQUESTING
                        any_crossing = True
                        goals[tid] = VehicleGoal(force_hold=True, priority=10)
                    else:
                        goals[tid] = VehicleGoal(
                            goal_xy=entry_xy,
                            stop_at_goal=True,
                            stop_radius_m=1.8,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=10,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                        )
                    continue

                if stage == CrossingStage.REQUESTING:
                    if task_state.intersection_owner == tid:
                        self._crossing_stage[tid] = CrossingStage.CROSSING
                    elif not task_state.intersection_owner and self._can_interact(
                        tid, self._intersection_id, "request_entry", elapsed_s, min_gap=0.5
                    ):
                        res = self._safe_interact(api, tid, self._intersection_id, "request_entry")
                        if res is not None and res.granted:
                            self._crossing_stage[tid] = CrossingStage.CROSSING
                    # Always wait until next tick's fresh task_state confirms ownership (no stale fallthrough!)
                    goals[tid] = VehicleGoal(force_hold=True, priority=10)
                    continue

                if stage == CrossingStage.CROSSING:
                    # Check if revoked before entering
                    if task_state.intersection_owner != tid and dist_inter > 6.5:
                        self._crossing_stage[tid] = CrossingStage.STAGE_ENTRY
                        goals[tid] = VehicleGoal(force_hold=True, priority=10)
                        continue

                    # Verify entire vehicle OBB exited 6.5 m radius on the opposite exit side!
                    dir_x = exit_xy[0] - entry_xy[0]
                    dir_y = exit_xy[1] - entry_xy[1]
                    dir_norm = max(1e-3, math.hypot(dir_x, dir_y))
                    progress = ((tx - ix) * dir_x + (ty - iy) * dir_y) / dir_norm
                    fully_clear = self._vehicle_fully_outside_circle(st, mv.length_m, mv.width_m, ix, iy, 6.5)

                    if progress >= 7.2 and fully_clear:
                        stage = CrossingStage.RELEASING
                        self._crossing_stage[tid] = stage
                    else:
                        # Authorized! Remove intersection geofence ONLY for this transporter while crossing
                        goals[tid] = VehicleGoal(
                            goal_xy=exit_xy,
                            stop_at_goal=False,
                            stop_radius_m=1.5,
                            speed_limit_mps=min(self.cruise_speed_mps, 16.0 / 3.6),
                            priority=12,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(self._roadblock_zones),
                        )
                        continue

                if stage == CrossingStage.RELEASING:
                    if task_state.intersection_owner != tid:
                        self._crossing_stage[tid] = CrossingStage.DONE
                    else:
                        if self._can_interact(tid, self._intersection_id, "release", elapsed_s, min_gap=0.4):
                            res = self._safe_interact(api, tid, self._intersection_id, "release")
                            if res is not None and res.granted:
                                self._crossing_stage[tid] = CrossingStage.DONE
                        if self._crossing_stage[tid] != CrossingStage.DONE:
                            goals[tid] = VehicleGoal(force_hold=True, priority=10)
                            continue

            # 2. Berth delivery workflow (after crossing central intersection!)
            assigned_berth_id = self._berth_assignment.get(tid)
            berth_obj = shared_map.get(assigned_berth_id) if assigned_berth_id else None
            if berth_obj is not None and berth_obj.position is not None:
                bx, by = float(berth_obj.position.x), float(berth_obj.position.y)
                dist_b = math.hypot(tx - bx, ty - by)
                if dist_b <= 2.6 and abs(spd) <= 0.12:
                    if self._can_interact(tid, berth_obj.object_id, "deliver", elapsed_s, min_gap=0.6):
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
                        blocked_roads=set(self._blocked_roads),
                        blocked_lanes=set(self._blocked_lanes),
                        forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                    )
            else:
                # Berth not yet at lv3 -> actively drive toward unlocalized berth search zone to supply 2nd viewpoint!
                unassigned_berths = [
                    b
                    for b in unlocalized_berths
                    if b.object_id not in self._delivered_berths and b.object_id not in self._berth_assignment.values()
                ]
                if unassigned_berths:
                    b_target = min(
                        unassigned_berths,
                        key=lambda b: math.hypot(tx - (_shared_obj_xy(b) or (tx, ty))[0], ty - (_shared_obj_xy(b) or (tx, ty))[1]),
                    )
                    b_search_xy = _shared_obj_xy(b_target)
                    if b_search_xy is not None:
                        goals[tid] = VehicleGoal(
                            goal_xy=b_search_xy,
                            stop_at_goal=True,
                            stop_radius_m=8.0,
                            speed_limit_mps=self.cruise_speed_mps,
                            priority=9,
                            blocked_roads=set(self._blocked_roads),
                            blocked_lanes=set(self._blocked_lanes),
                            forbidden_zones=list(inter_geofence) + list(self._roadblock_zones),
                        )
                        continue
                goals[tid] = VehicleGoal(force_hold=True, priority=8)

        controls = self.fleet.compute_controls(states, observations, goals, dt)

        # Episode completes once both berths are delivered and all 8 achievements are done
        all_berths_done = len(self._delivered_transporters) >= len(self.transporter_ids) and len(self.transporter_ids) > 0
        done = all_signals_done and self._roadblock_scanned and all_berths_done
        return controls, done


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Port Fog 4-Vehicle Cooperative Transport Coordinator.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--listen", action="store_true", help="Wait for MetaCar Player to actively connect.")
    parser.add_argument("--speed-kmh", type=float, default=19.0, help="Safe cruise speed cap (<20.5 km/h).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    MultiAgentRunner(
        PortFogCoordinator(cruise_speed_kmh=args.speed_kmh),
        host=args.host,
        port=args.port,
        listen=args.listen,
    ).run()


if __name__ == "__main__":
    main()
