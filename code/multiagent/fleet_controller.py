"""Multi-vehicle TC + ABS fleet motion controller with geofence, traffic lights, narrow gates & deadlock recovery.

Every controlled vehicle gets its OWN independent `LongitudinalController` (full TC + ABS + STM + CBC)
and `LateralController` (Pure Pursuit + Stanley + border clamping), automatically calibrated to its
exact real dimensions (`length_m`, `width_m`, `maximum_speed_mps`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

from metacar import GearMode, VehicleControl
from metacar_multiagent import (
    MultiVehicleSceneStaticData,
    ScenarioObservation,
    ScenarioTrafficSignalState,
    ScenarioVehicleInfo,
    ScenarioVehicleState,
)

from core import (
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalState,
    OBB2D,
    ReferencePath,
    VehicleConfig,
    angle_diff,
    clamp,
    match_ego_to_lane,
    metacar_ori_z_to_yaw,
    obb_distance,
    obstacle_world_velocity,
    project_point_to_polyline,
    world_to_ego,
)
from robust_longitudinal import RobustLongitudinalController
from .road_graph import DynamicRoadGraph, apply_narrow_gate_offsets_with_zones


@dataclass(frozen=True)
class SpeedZone:
    """Geographic speed-limit zone (e.g., 15 km/h zone in Warehouse Logistics)."""

    zone_id: str
    obb: OBB2D
    limit_mps: float


@dataclass
class VehicleGoal:
    """Active motion target and safety constraints for one managed vehicle."""

    goal_xy: tuple[float, float] | None = None
    stop_at_goal: bool = True
    stop_radius_m: float = 1.6
    force_hold: bool = False
    speed_limit_mps: float = 5.3
    priority: int = 1  # Higher value yields less (e.g., transporter=10, inspector/signal=5)
    blocked_roads: set[str] = field(default_factory=set)
    blocked_lanes: set[str] = field(default_factory=set)
    forbidden_zones: list[OBB2D] = field(default_factory=list)
    ignore_obstacle_ids: set[str] = field(default_factory=set)
    obey_traffic_lights: bool = False
    stop_line_hold_point: tuple[float, float] | None = None


class ManagedVehicle:
    """Per-vehicle TC/ABS longitudinal + lateral controller and path/deadlock state."""

    def __init__(self, info: ScenarioVehicleInfo, default_speed_mps: float = 5.3) -> None:
        self.info = info
        self.vehicle_id = info.vehicle_id
        self.role = info.role
        self.length_m = max(float(info.length_m or 4.8), 2.5)
        self.width_m = max(float(info.width_m or 2.0), 1.4)
        is_truck = self.width_m >= 2.35 or self.length_m >= 6.0

        veh_cfg = VehicleConfig(
            length=self.length_m,
            width=self.width_m,
            height=max(float(info.height_m or 1.6), 1.2),
            wheelbase=max(2.6, self.length_m * 0.58),
            max_speed_mps=min(default_speed_mps, max(float(info.maximum_speed_mps or default_speed_mps), 3.0)),
            default_cruise_margin_mps=0.45,
        )
        lat_cfg = LateralConfig(
            k_lookahead=0.58 if is_truck else 0.55,
            min_lookahead=3.2 if is_truck else 2.8,
            max_lookahead=15.0,
            pure_pursuit_weight=0.52 if is_truck else 0.58,
            k_stanley=0.85 if is_truck else 0.75,
            lane_border_margin=0.22 if is_truck else 0.25,
        )
        lon_cfg = LongitudinalConfig(
            max_accel_target=2.4 if is_truck else 2.6,
            accel_guard_start=2.0,
            accel_guard_hard=3.0,
            comfort_decel=1.55,
            max_lat_accel=1.65 if is_truck else 1.80,
            precision_stop_enter_dist=9.5,
            precision_stop_tol=0.20,
        )
        self.config = CoreConfig(vehicle=veh_cfg, lateral=lat_cfg, longitudinal=lon_cfg)
        self._base_min_lookahead = lat_cfg.min_lookahead
        self._base_k_stanley = lat_cfg.k_stanley
        self.lat_ctrl = LateralController(veh_cfg, lat_cfg)
        self.lon_ctrl = RobustLongitudinalController(veh_cfg, lon_cfg, low_rate_mode=False, disable_kickdown_probe=False)

        self.active_path: ReferencePath | None = None
        self.active_road_ids: list[str] = []
        self.narrow_gate_ranges: list[tuple[float, float]] = []
        self._last_goal_xy: tuple[float, float] | None = None
        self._last_block_sig: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._replan_cooldown: float = 0.0
        self._stall_timer: float = 0.0
        self._phys_stall_timer: float = 0.0
        self._hold_stall_timer: float = 0.0
        self._stopped_duration: float = 0.0
        self.stuck_duration_s: float = 0.0
        self._last_progress_xy: tuple[float, float] | None = None
        self._last_path_idx: int | None = None
        self._reverse_recover_timer: float = 0.0
        self._reverse_steer: float = 0.0
        self._reverse_count: int = 0
        self._reverse_start_xy: tuple[float, float] | None = None
        self._prev_steer_cmd: float = 0.0

    def reset(self) -> None:
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.active_path = None
        self.active_road_ids = []
        self.narrow_gate_ranges = []
        self._last_goal_xy = None
        self._last_block_sig = (0, 0, 0, 0)
        self._replan_cooldown = 0.0
        self._stall_timer = 0.0
        self._phys_stall_timer = 0.0
        self._hold_stall_timer = 0.0
        self._stopped_duration = 0.0
        self.stuck_duration_s = 0.0
        self._last_progress_xy = None
        self._last_path_idx = None
        self._reverse_recover_timer = 0.0
        self._reverse_count = 0
        self._reverse_start_xy = None
        self._prev_steer_cmd = 0.0


class FleetMotionController:
    """Coordinated multi-vehicle trajectory tracker with TC/ABS, geofences, signals, and collision avoidance."""

    def __init__(
        self,
        static_data: MultiVehicleSceneStaticData,
        road_graph: DynamicRoadGraph,
        default_speed_mps: float = 5.3,
        speed_zones: Sequence[SpeedZone] = (),
        non_collidable_object_ids: set[str] | None = None,
        warehouse_traffic: bool = False,
    ) -> None:
        self.warehouse_traffic = warehouse_traffic
        self.static_data = static_data
        self.road_graph = road_graph
        self.speed_zones: list[SpeedZone] = list(speed_zones)
        self.non_collidable_ids: set[str] = set(non_collidable_object_ids or set())
        self.vehicles: dict[str, ManagedVehicle] = {
            v.vehicle_id: ManagedVehicle(v, default_speed_mps=default_speed_mps)
            for v in static_data.vehicles
        }
        self._approach_road_ids: set[str] = {
            str(a.road_id) for a in (static_data.traffic_signal_approaches or [])
        }
        # Precompute stop-line centers and road headings ONCE for O(1) traffic-signal lookup (fixes 522-road scan!)
        self._signal_road_geom: dict[str, tuple[float, float, float]] = {}
        for rd in static_data.roads or []:
            rid = str(rd.id)
            sl_pts = rd.stop_line or []
            if sl_pts:
                sx = sum(float(p.x) for p in sl_pts) / len(sl_pts)
                sy = sum(float(p.y) for p in sl_pts) / len(sl_pts)
            else:
                lane_ends = [
                    (float(ln.path_points[-1].x), float(ln.path_points[-1].y))
                    for ln in (rd.lanes or [])
                    if ln.path_points and len(ln.path_points) >= 2
                ]
                if lane_ends:
                    sx = sum(p[0] for p in lane_ends) / len(lane_ends)
                    sy = sum(p[1] for p in lane_ends) / len(lane_ends)
                else:
                    sx, sy = float(rd.end_pos.x), float(rd.end_pos.y)
            rd_yaw = math.atan2(
                float(rd.end_pos.y) - float(rd.begin_pos.y),
                float(rd.end_pos.x) - float(rd.begin_pos.x),
            )
            self._signal_road_geom[rid] = (sx, sy, rd_yaw)

        # Pre-compute fixed static_objects OBBs (excluding non-collidable markers)
        self._fixed_static_obbs: list[tuple[str, OBB2D]] = []
        for obj in static_data.static_objects or []:
            if obj.id in self.non_collidable_ids:
                continue
            self._fixed_static_obbs.append(
                (
                    str(obj.id),
                    OBB2D(
                        cx=float(obj.position.x),
                        cy=float(obj.position.y),
                        yaw=metacar_ori_z_to_yaw(float(obj.orientation_degrees.z)),
                        length=max(float(obj.length_m), 0.5),
                        width=max(float(obj.width_m), 0.5),
                    ),
                )
            )

    def _collect_static_and_dynamic_obstacles(
        self,
        vid: str,
        obs: ScenarioObservation | None,
        ignore_ids: set[str],
    ) -> tuple[list[OBB2D], list[OBB2D], list[tuple[OBB2D, float, float]]]:
        """Return `(all_static_obbs, runtime_static_obbs, dynamic_obbs_with_vel)` around vehicle `vid`."""
        static_obbs: list[OBB2D] = [
            obb for oid, obb in self._fixed_static_obbs if oid not in ignore_ids and oid not in self.non_collidable_ids
        ]
        runtime_static_obbs: list[OBB2D] = []
        dynamic_list: list[tuple[OBB2D, float, float]] = []

        if obs is None:
            return static_obbs, runtime_static_obbs, dynamic_list

        # 1. Observed task/parked/moving objects (parked NPC cars appear ONLY in visible_objects per API 3.1.2!)
        seen_positions: list[tuple[float, float]] = []
        for item in obs.visible_objects or []:
            if item.position is None:
                continue
            oid = str(item.object_id)
            otype = (item.object_type or "").lower()
            if oid in ignore_ids or oid in self.non_collidable_ids:
                continue
            if otype in ("signal", "berth", "intersection", "roundabout", "beacon", "waypoint", "must_pass", "checkpoint"):
                continue
            obb = OBB2D(
                cx=float(item.position.x),
                cy=float(item.position.y),
                yaw=metacar_ori_z_to_yaw(float(item.orientation.z)) if item.orientation else 0.0,
                length=max(float(item.length_m), 0.7),
                width=max(float(item.width_m), 0.7),
            )
            vx = float(item.velocity.x) if item.velocity else 0.0
            vy = float(item.velocity.y) if item.velocity else 0.0
            seen_positions.append((obb.cx, obb.cy))
            if math.hypot(vx, vy) > 0.25:
                dynamic_list.append((obb, vx, vy))
            else:
                static_obbs.append(obb)
                runtime_static_obbs.append(obb)

        # 2. Native obstacles (other NPC cars, bikes, pedestrians, cones)
        for o in obs.obstacles or []:
            if str(o.id) in ignore_ids or str(o.id) in self.non_collidable_ids:
                continue
            # Deduplicate against visible_objects already added
            if any(math.hypot(float(o.pos_x) - sx, float(o.pos_y) - sy) < 0.35 for sx, sy in seen_positions):
                continue
            obb = OBB2D(
                cx=float(o.pos_x),
                cy=float(o.pos_y),
                yaw=metacar_ori_z_to_yaw(float(o.ori_z)),
                length=max(float(o.length), 0.6),
                width=max(float(o.width), 0.6),
            )
            vx_w, vy_w = obstacle_world_velocity(o)
            if math.hypot(vx_w, vy_w) > 0.25:
                dynamic_list.append((obb, vx_w, vy_w))
            else:
                static_obbs.append(obb)
                runtime_static_obbs.append(obb)

        return static_obbs, runtime_static_obbs, dynamic_list

    def _evaluate_traffic_signal_stop(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_speed: float,
        ego_len: float,
        path: ReferencePath,
        ego_s: float,
        signals: Sequence[ScenarioTrafficSignalState],
        dt_eff: float = 0.05,
        ego_idx: int | None = None,
    ) -> tuple[float | None, float | None]:
        """Return `(stop_distance, approach_speed_cap)` for upcoming traffic lights.

        Uses precomputed O(1) road stop-line geometry + 75 m quick distance filter before calling
        `path.project`, eliminating O(522 roads x 5 vehicles) scans every tick!
        """
        if not signals or not self._signal_road_geom:
            return None, None

        best_stop: float | None = None
        approach_cap: float | None = None
        standoff_m = 2.8 if dt_eff > 0.08 else 2.0
        green_margin_s = 2.2 if dt_eff > 0.08 else 1.6

        for sig in signals:
            geom = self._signal_road_geom.get(str(sig.road_id))
            if geom is None:
                continue
            sx, sy, rd_yaw = geom
            # Fast planar distance filter skips ~95% of full-map signals before calling path.project!
            if abs(sx - ego_x) > 75.0 or abs(sy - ego_y) > 75.0:
                continue
            if math.hypot(sx - ego_x, sy - ego_y) > 75.0:
                continue

            proj = path.project(sx, sy, hint_index=ego_idx, search_window=160)
            rel_s = proj.s - ego_s
            # Check from slightly behind bumper (to keep holding if already near line) up to 62 m ahead
            if proj.distance > 6.5 or rel_s < (0.5 * ego_len - 0.35) or rel_s > 62.0:
                continue

            # Compare road heading against path tangent at stop line (robust even during turns!)
            _, _, _, path_h_sl, _, _ = path.sample_at_s(min(max(proj.s, 0.0), path.total_length))
            if abs(angle_diff(rd_yaw, path_h_sl)) > math.radians(60.0):
                continue

            nose_dist = max(0.0, rel_s - 0.5 * ego_len)
            # Moderate approach speed entering signalized intersection
            if nose_dist <= 40.0:
                cap = 7.8 if dt_eff > 0.08 else 11.2
                approach_cap = min(approach_cap, cap) if approach_cap is not None else cap

            must_stop = False
            if sig.color in ("red", "yellow"):
                must_stop = True
            elif sig.color == "green":
                eta = nose_dist / max(ego_speed, 2.2)
                if float(sig.seconds_until_change) < eta + green_margin_s:
                    must_stop = True

            if must_stop:
                stop_target = max(0.0, nose_dist - standoff_m)
                if best_stop is None or stop_target < best_stop:
                    best_stop = stop_target

        return best_stop, approach_cap

    def _compute_zone_speed_limit(
        self,
        path: ReferencePath,
        ego_s: float,
        base_limit_mps: float,
    ) -> float:
        """Proactively lower speed limit up to 44 m ahead of any SpeedZone (e.g., 15 km/h zone)."""
        if not self.speed_zones:
            return base_limit_mps
        eff_limit = base_limit_mps
        # Look ahead 0..44 m along planned path so 40 km/h vehicles decelerate smoothly before 15 km/h zones!
        for ds in (0.0, 4.0, 8.0, 12.0, 18.0, 24.0, 30.0, 36.0, 44.0):
            s_q = min(path.total_length, ego_s + ds)
            px, py, _, _, _, _ = path.sample_at_s(s_q)
            for sz in self.speed_zones:
                r_pad = 0.5 * math.hypot(sz.obb.length, sz.obb.width) + 2.5
                if abs(px - sz.obb.cx) > r_pad or abs(py - sz.obb.cy) > r_pad:
                    continue
                ex, ey = world_to_ego(px, py, sz.obb.cx, sz.obb.cy, sz.obb.yaw)
                if abs(ex) <= 0.5 * sz.obb.length + 2.0 and abs(ey) <= 0.5 * sz.obb.width + 1.8:
                    # Kinematic decel ramp so vehicle enters zone already <= sz.limit_mps
                    v_ramp = math.sqrt(sz.limit_mps * sz.limit_mps + 2.0 * 1.35 * max(0.0, ds - 3.0))
                    eff_limit = min(eff_limit, v_ramp)
        return eff_limit

    def _rear_is_blocked(
        self,
        vid: str,
        mv: ManagedVehicle,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        all_states: Mapping[str, ScenarioVehicleState],
        static_obbs: Sequence[OBB2D],
        forbidden_zones: Sequence[OBB2D] = (),
    ) -> bool:
        """Return True if reversing would immediately back into another fleet car or static obstacle."""
        bx = ego_x - 1.35 * math.cos(ego_yaw)
        by = ego_y - 1.35 * math.sin(ego_yaw)
        rear_probe = OBB2D(cx=bx, cy=by, yaw=ego_yaw, length=mv.length_m + 0.8, width=mv.width_m + 0.4)
        # A long closure can reach the rear bumper even if its centre is
        # far beyond the nearby-object filter or off to the side.
        if any(obb_distance(rear_probe, zone) <= 0.25 for zone in forbidden_zones):
            return True
        for other_id, other_st in all_states.items():
            if other_id == vid:
                continue
            other_mv = self.vehicles.get(other_id)
            if other_mv is None:
                continue
            ox, oy = float(other_st.pose.pos_x), float(other_st.pose.pos_y)
            if abs(ox - ego_x) > 12.0 or abs(oy - ego_y) > 12.0:
                continue
            rel_x, _ = world_to_ego(ox, oy, ego_x, ego_y, ego_yaw)
            if rel_x > -0.5:
                continue
            other_obb = OBB2D(
                cx=ox,
                cy=oy,
                yaw=metacar_ori_z_to_yaw(float(other_st.pose.ori_z)),
                length=other_mv.length_m + 0.4,
                width=other_mv.width_m + 0.3,
            )
            if obb_distance(rear_probe, other_obb) <= 0.35:
                return True
        for sobb in static_obbs:
            if abs(sobb.cx - ego_x) > 10.0 or abs(sobb.cy - ego_y) > 10.0:
                continue
            rel_x, _ = world_to_ego(sobb.cx, sobb.cy, ego_x, ego_y, ego_yaw)
            if rel_x > -0.5:
                continue
            if obb_distance(rear_probe, sobb) <= 0.25:
                return True
        return False

    def _compute_geofence_stop_distance(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_len: float,
        ego_w: float,
        path: ReferencePath,
        ego_s: float,
        forbidden_zones: Sequence[OBB2D],
    ) -> float | None:
        """Hard anti-zero-out safety stop before any forbidden zone (roadblock, unauthorized intersection/roundabout)."""
        if not forbidden_zones:
            return None
        ego_r = 0.5 * math.hypot(ego_len + 0.6, ego_w + 0.4)
        active_zones: list[tuple[OBB2D, float]] = []
        for z in forbidden_zones:
            zr = 0.5 * math.hypot(z.length, z.width) + ego_r + 0.35
            if abs(ego_x - z.cx) <= zr + 17.0 and abs(ego_y - z.cy) <= zr + 17.0:
                active_zones.append((z, zr))
        if not active_zones:
            return None

        best_stop: float | None = None
        for ds in (0.0, 1.5, 3.0, 5.0, 7.5, 10.0, 13.0, 16.0):
            s_q = min(path.total_length, ego_s + ds)
            px, py, _, ph, _, _ = path.sample_at_s(s_q)
            probe_obb = OBB2D(cx=px, cy=py, yaw=ph, length=ego_len + 0.6, width=ego_w + 0.4)
            for z, zr in active_zones:
                if abs(px - z.cx) > zr or abs(py - z.cy) > zr:
                    continue
                if obb_distance(probe_obb, z) <= 0.25:
                    stop_d = max(0.0, ds - 1.5)
                    if best_stop is None or stop_d < best_stop:
                        best_stop = stop_d
                    break
        return best_stop

    def _predict_conflict_stop(
        self,
        vid: str,
        mv: ManagedVehicle,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_speed: float,
        goal: VehicleGoal,
        path: ReferencePath,
        ego_s: float,
        all_states: Mapping[str, ScenarioVehicleState],
        all_goals: Mapping[str, VehicleGoal],
        dynamic_obs: Sequence[tuple[OBB2D, float, float]],
    ) -> tuple[float | None, bool, bool, bool]:
        """Predict spatiotemporal conflicts with other controlled cars and dynamic traffic.

        Returns `(stop_distance_or_None, head_on_with_fleet_car, parked_fleet_block, dyn_npc_stop)`.
        """
        best_stop: float | None = None
        head_on_fleet = False
        parked_fleet_block = False
        dyn_npc_stop = False
        ego_pred_v = max(ego_speed, 2.0)
        ego_obb_now = OBB2D(cx=ego_x, cy=ego_y, yaw=ego_yaw, length=mv.length_m + 0.6, width=mv.width_m + 0.4)
        ego_r_fut = 0.5 * math.hypot(mv.length_m + 1.0, mv.width_m + 0.5)

        # 1. Dynamic NPC traffic (dyn_cross_w, dyn_rb_bike, dyn_h0_bike, pedestrians, etc.)
        for dyn_obb, vx, vy in dynamic_obs:
            dyn_r = 0.5 * math.hypot(dyn_obb.length + 0.6, dyn_obb.width + 0.5) + ego_r_fut + 0.45
            if abs(dyn_obb.cx - ego_x) > 55.0 and abs(dyn_obb.cy - ego_y) > 55.0:
                continue
            for t in (0.0, 0.5, 1.0, 1.5, 2.2, 3.0, 4.0, 5.0):
                s_ego = min(path.total_length, ego_s + ego_pred_v * t)
                ex, ey, _, eh, _, _ = path.sample_at_s(s_ego)
                dcx = dyn_obb.cx + vx * t
                dcy = dyn_obb.cy + vy * t
                if abs(ex - dcx) > dyn_r or abs(ey - dcy) > dyn_r:
                    continue
                ego_fut = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 1.0, width=mv.width_m + 0.5)
                dyn_fut = OBB2D(
                    cx=dcx,
                    cy=dcy,
                    yaw=dyn_obb.yaw,
                    length=dyn_obb.length + 0.6,
                    width=dyn_obb.width + 0.5,
                )
                if obb_distance(ego_fut, dyn_fut) <= 0.35:
                    stop_d = max(0.0, (s_ego - ego_s) - 0.5 * mv.length_m - 2.5)
                    if best_stop is None or stop_d < best_stop:
                        best_stop = stop_d
                        dyn_npc_stop = True
                    break

        # 2. Other controlled fleet vehicles
        for other_id, other_st in all_states.items():
            if other_id == vid:
                continue
            other_mv = self.vehicles.get(other_id)
            if other_mv is None:
                continue
            ox, oy = float(other_st.pose.pos_x), float(other_st.pose.pos_y)
            oyaw = metacar_ori_z_to_yaw(float(other_st.pose.ori_z))
            ospd = float(other_st.speed_mps)
            dist_now = math.hypot(ox - ego_x, oy - ego_y)
            if dist_now > 30.0:
                continue

            other_goal = all_goals.get(other_id, VehicleGoal())
            # Determine yield priority: lower priority yields; tie-break by vehicle_id lexicographically
            should_yield = (goal.priority < other_goal.priority) or (
                goal.priority == other_goal.priority and vid > other_id
            )
            # Immediate proximity safety ALWAYS applies regardless of priority — EXCEPT never brake/reverse
            # for a trailing vehicle strictly behind ego when advancing forward increases separation!
            rel_x, _ = world_to_ego(ox, oy, ego_x, ego_y, ego_yaw)
            other_obb_now = OBB2D(cx=ox, cy=oy, yaw=oyaw, length=other_mv.length_m + 0.6, width=other_mv.width_m + 0.4)
            clr_now = obb_distance(ego_obb_now, other_obb_now)
            oth_r_sum = ego_r_fut + 0.5 * math.hypot(other_mv.length_m + 0.8, other_mv.width_m + 0.5) + 0.55
            other_stationary = abs(ospd) < 0.30
            for ds in (1.0, 2.5, 4.5, 7.0, 10.0, 13.0):
                s_q = min(path.total_length, ego_s + ds)
                ex, ey, _, eh, _, _ = path.sample_at_s(s_q)
                if abs(ex - ox) > oth_r_sum or abs(ey - oy) > oth_r_sum:
                    continue
                ego_q = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 0.6, width=mv.width_m + 0.4)
                clr_q = obb_distance(ego_q, other_obb_now)
                if clr_q <= 0.45:
                    dist_q = math.hypot(ex - ox, ey - oy)
                    if rel_x < -0.25 and (clr_q >= clr_now - 0.05 or dist_q > dist_now + 0.25):
                        continue
                    # ALWAYS brake for stationary/ahead peers (prevents rear-ending stalled peers even if higher priority!)
                    if should_yield or ds <= 6.5 or other_stationary or rel_x > 0.2:
                        stop_d = max(0.0, ds - 0.5 * mv.length_m - 1.8)
                        if best_stop is None or stop_d < best_stop:
                            best_stop = stop_d
                            dyn_npc_stop = False
                        if abs(angle_diff(oyaw, ego_yaw)) > math.radians(120.0):
                            head_on_fleet = True
                        if abs(ospd) < 0.15 and (other_goal.force_hold or other_mv._stopped_duration >= 2.5) and ds <= 10.0:
                            parked_fleet_block = True
                    break

            if should_yield and ospd > 0.3:
                ovx = ospd * math.cos(oyaw)
                ovy = ospd * math.sin(oyaw)
                for t in (0.6, 1.4, 2.4, 3.6):
                    s_ego = min(path.total_length, ego_s + ego_pred_v * t)
                    ex, ey, _, eh, _, _ = path.sample_at_s(s_ego)
                    ocx = ox + ovx * t
                    ocy = oy + ovy * t
                    if abs(ex - ocx) > oth_r_sum or abs(ey - ocy) > oth_r_sum:
                        continue
                    ego_fut = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 0.8, width=mv.width_m + 0.5)
                    oth_fut = OBB2D(
                        cx=ocx,
                        cy=ocy,
                        yaw=oyaw,
                        length=other_mv.length_m + 0.8,
                        width=other_mv.width_m + 0.5,
                    )
                    if obb_distance(ego_fut, oth_fut) <= 0.45:
                        stop_d = max(0.0, (s_ego - ego_s) - 0.5 * mv.length_m - 2.2)
                        if best_stop is None or stop_d < best_stop:
                            best_stop = stop_d
                            dyn_npc_stop = False
                        break

        return best_stop, head_on_fleet, parked_fleet_block, dyn_npc_stop

    def compute_controls(
        self,
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        goals: Mapping[str, VehicleGoal],
        dt: float,
    ) -> dict[str, VehicleControl]:
        """Compute TC/ABS-supervised controls for every vehicle in the fleet."""
        dt_eff = clamp(dt, 0.01, 0.35)
        controls: dict[str, VehicleControl] = {}

        for vid, st in states.items():
            mv = self.vehicles.get(vid)
            if mv is None:
                controls[vid] = VehicleControl(brake=1.0, gear=GearMode.PARKING)
                continue

            goal = goals.get(vid, VehicleGoal(force_hold=True))
            obs = observations.get(vid)
            ego_x, ego_y = float(st.pose.pos_x), float(st.pose.pos_y)
            ego_yaw = metacar_ori_z_to_yaw(float(st.pose.ori_z))
            speed = float(st.speed_mps)
            actual_gear = st.control.gear if st.control else None
            actual_throttle = float(st.control.throttle) if st.control else None
            actual_brake = float(st.control.brake) if st.control else None

            mv._replan_cooldown = max(0.0, mv._replan_cooldown - dt_eff)
            if abs(speed) < 0.18:
                mv._stopped_duration += dt_eff
            else:
                mv._stopped_duration = 0.0
            if mv._last_progress_xy is None or math.hypot(ego_x - mv._last_progress_xy[0], ego_y - mv._last_progress_xy[1]) > 1.2:
                mv._last_progress_xy = (ego_x, ego_y)
                mv.stuck_duration_s = 0.0
            elif not goal.force_hold and goal.goal_xy is not None:
                mv.stuck_duration_s += dt_eff
            else:
                mv.stuck_duration_s = 0.0
            if speed > 1.2:
                mv._reverse_count = 0

            # 1. Explicit hold or no goal assigned (NEVER slam DRIVE while rolling backwards!)
            if goal.force_hold or goal.goal_xy is None:
                if speed < -0.08:
                    lon_out = mv.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        stop_distance=0.0,
                        reverse=True,
                        force_hold=(abs(speed) <= 0.15),
                        hold_duration_sec=0.0,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    settle_br = lon_out.brake if lon_out.brake > 0.005 else (0.08 if abs(speed) > 0.15 else 0.5)
                    controls[vid] = VehicleControl(
                        throttle=0.0,
                        brake=settle_br,
                        steering=0.0,
                        gear=GearMode.REVERSE if abs(speed) > 0.15 else GearMode.PARKING,
                    )
                else:
                    lon_out = mv.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    controls[vid] = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                continue

            # 2. Check arrival at goal (settle cleanly if still rolling backwards)
            dist_goal = math.hypot(goal.goal_xy[0] - ego_x, goal.goal_xy[1] - ego_y)
            if goal.stop_at_goal and dist_goal <= goal.stop_radius_m and abs(speed) <= 0.12:
                lon_out = mv.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                controls[vid] = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                continue

            # Collect static + dynamic obstacles once per vehicle (needed for rear safety & narrow-gate bypass)
            static_obbs, runtime_static_obbs, dynamic_obs = self._collect_static_and_dynamic_obstacles(
                vid, obs, goal.ignore_obstacle_ids
            )

            # 3. Deadlock / berth-realign reverse recovery execution if active
            if mv._reverse_recover_timer > 0.0:
                rev_dist = (
                    math.hypot(ego_x - mv._reverse_start_xy[0], ego_y - mv._reverse_start_xy[1])
                    if mv._reverse_start_xy is not None
                    else 0.0
                )
                rear_obstacles = static_obbs
                if self.warehouse_traffic:
                    rear_obstacles = static_obbs + [o for o, _, _ in dynamic_obs]
                if rev_dist >= 2.8 or self._rear_is_blocked(
                    vid, mv, ego_x, ego_y, ego_yaw, states, rear_obstacles,
                    goal.forbidden_zones if self.warehouse_traffic else (),
                ):
                    mv._reverse_recover_timer = 0.0
                    mv._reverse_start_xy = None
                else:
                    mv._reverse_recover_timer = max(0.0, mv._reverse_recover_timer - dt_eff)
                    # Never slam REVERSE while still rolling forward (protects real MetaCar gearbox & |a| <= 5!)
                    if speed > 0.08:
                        lon_out = mv.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            stop_distance=0.0,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        controls[vid] = VehicleControl(
                            throttle=0.0,
                            brake=lon_out.brake,
                            steering=0.0,
                            gear=GearMode.DRIVE,
                        )
                    else:
                        lon_out = mv.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            speed_limit_mps=1.6,
                            reverse=True,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        reverse_th = lon_out.throttle
                        if self.warehouse_traffic and mv.lon_ctrl._high_torque_1st_gear:
                            # Repeated attempts against a curb must not wind
                            # up a large reverse command before breakaway.
                            reverse_th = min(reverse_th, 0.022 if rev_dist < 0.25 else 0.035)
                            if speed < -1.4:
                                reverse_th = 0.0
                        controls[vid] = VehicleControl(
                            throttle=reverse_th,
                            brake=lon_out.brake,
                            steering=(
                                0.0 if mv.stuck_duration_s > 6.0 and rev_dist < 0.45
                                else mv.lon_ctrl.launch_steering(mv._reverse_steer, speed)
                            ),
                            gear=lon_out.gear,
                        )
                    continue

            # Smoothly brake to rest in REVERSE before shifting back into DRIVE (fixes 15 s zero-brake reverse coast!)
            if speed < -0.08 and mv._reverse_recover_timer <= 0.0:
                lon_out = mv.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    stop_distance=0.0,
                    reverse=True,
                    force_hold=(abs(speed) <= 0.15),
                    hold_duration_sec=0.0,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                settle_br = lon_out.brake if lon_out.brake > 0.005 else (0.06 if abs(speed) > 0.15 else 0.5)
                controls[vid] = VehicleControl(
                    throttle=0.0,
                    brake=settle_br,
                    steering=0.0,
                    gear=GearMode.REVERSE if abs(speed) > 0.15 else GearMode.PARKING,
                )
                continue

            # 4. Refresh dynamic road-graph route + narrow-gate offsets when goal/blocks/parked-cars change
            parked_fleet_obbs: list[OBB2D] = []
            for other_id, other_st in states.items():
                if other_id == vid:
                    continue
                other_mv = self.vehicles.get(other_id)
                other_goal = goals.get(other_id, VehicleGoal())
                if other_mv is None or abs(float(other_st.speed_mps)) > 0.15:
                    continue
                # Include explicitly parked fleet cars, stopped peers (>=2.5s), OR stalled nearby cars when bypassing!
                other_is_stopped_peer = other_mv._stopped_duration >= 2.5
                if not other_goal.force_hold and not other_is_stopped_peer and mv._reverse_count == 0:
                    continue
                ox, oy = float(other_st.pose.pos_x), float(other_st.pose.pos_y)
                if math.hypot(ox - goal.goal_xy[0], oy - goal.goal_xy[1]) <= 3.5:
                    continue
                if not other_goal.force_hold and math.hypot(ox - ego_x, oy - ego_y) > 18.0:
                    continue
                parked_fleet_obbs.append(
                    OBB2D(
                        cx=ox,
                        cy=oy,
                        yaw=metacar_ori_z_to_yaw(float(other_st.pose.ori_z)),
                        length=other_mv.length_m + 0.8,
                        width=other_mv.width_m + 0.5,
                    )
                )

            # Detect newly discovered parked NPC vehicles from obs.visible_objects / obs.obstacles near ego!
            runtime_sig = 0
            for robb in runtime_static_obbs:
                if abs(robb.cx - ego_x) <= 28.0 and abs(robb.cy - ego_y) <= 28.0:
                    runtime_sig ^= hash((int(round(robb.cx * 0.5)), int(round(robb.cy * 0.5))))

            block_sig = (
                len(goal.blocked_roads),
                len(goal.blocked_lanes),
                len(goal.forbidden_zones) + 100 * len(parked_fleet_obbs),
                runtime_sig,
            )
            goal_moved = (
                mv._last_goal_xy is None
                or math.hypot(goal.goal_xy[0] - mv._last_goal_xy[0], goal.goal_xy[1] - mv._last_goal_xy[1]) > 1.5
            )
            off_path = (
                mv.active_path is None
                or len(mv.active_path) < 2
                or mv.active_path.project(ego_x, ego_y, hint_index=mv._last_path_idx, search_window=80).distance > 5.0
            )
            if (goal_moved or block_sig != mv._last_block_sig or off_path) and mv._replan_cooldown <= 0.0:
                base_path, road_ids = self.road_graph.plan_route(
                    start_xy=(ego_x, ego_y),
                    goal_xy=goal.goal_xy,
                    start_yaw=ego_yaw,
                    blocked_roads=goal.blocked_roads,
                    blocked_lanes=goal.blocked_lanes,
                    forbidden_zones=goal.forbidden_zones,
                )
                bypass_obbs = list(static_obbs) + parked_fleet_obbs
                mv.active_path, mv.narrow_gate_ranges = apply_narrow_gate_offsets_with_zones(
                    base_path,
                    static_obbs=bypass_obbs,
                    ego_width_m=mv.width_m,
                    hard_borders=self.road_graph.hard_borders,
                    lateral_margin_m=0.34,
                    border_margin_m=0.22,
                    max_shift_m=4.2 if parked_fleet_obbs else 3.2,
                    road_graph=self.road_graph,
                )
                mv.active_road_ids = road_ids
                mv._last_goal_xy = goal.goal_xy
                mv._last_block_sig = block_sig
                mv._last_path_idx = None
                mv._replan_cooldown = 0.6

            path = mv.active_path
            assert path is not None

            # 5. Spatial-indexed cached-numpy lane matcher (eliminates 300-600 Vector2->ndarray copies/tick!)
            lane_match = None
            if self.static_data.roads:
                lane_match = self.road_graph.match_ego_to_lane(ego_x, ego_y, ego_yaw_rad=ego_yaw)

            ego_proj_now = path.project(ego_x, ego_y, hint_index=mv._last_path_idx, search_window=80)
            ego_s_pre = ego_proj_now.s
            in_narrow_gate = any((g_lo - 4.0) <= ego_s_pre <= (g_hi + 2.0) for g_lo, g_hi in mv.narrow_gate_ranges)

            if dt_eff > 0.08:
                # Compensate 3-5 Hz RPC latency: half-step pose prediction + wider lookahead + damped Stanley
                lead_t = min(0.14, 0.45 * dt_eff)
                pred_x = ego_x + speed * math.cos(ego_yaw) * lead_t
                pred_y = ego_y + speed * math.sin(ego_yaw) * lead_t
                mv.lat_ctrl.lcfg.min_lookahead = (
                    2.5 if in_narrow_gate else max(mv._base_min_lookahead, abs(speed) * dt_eff * 2.6 + 2.8)
                )
                mv.lat_ctrl.lcfg.k_stanley = mv._base_k_stanley * clamp(0.08 / dt_eff, 0.38, 1.0)
            else:
                pred_x, pred_y = ego_x, ego_y
                mv.lat_ctrl.lcfg.min_lookahead = 2.5 if in_narrow_gate else mv._base_min_lookahead
                mv.lat_ctrl.lcfg.k_stanley = mv._base_k_stanley

            lat_out = mv.lat_ctrl.compute(
                ego_x=pred_x,
                ego_y=pred_y,
                ego_yaw_rad=ego_yaw,
                speed=speed,
                path=path,
                dt=dt_eff,
                lane_match=lane_match,
            )
            mv._last_path_idx = lat_out.path_index
            ego_s = ego_proj_now.s if dt_eff > 0.08 else lat_out.path_s
            rem_path = max(0.0, path.total_length - ego_s)

            # Smooth steering rate limiter at 3-5 Hz when moving fast (prevents bang-bang swerving off road!)
            steer_cmd = float(lat_out.steering)
            if mv.stuck_duration_s > 1.0 or dt_eff > 0.055:
                steer_cmd = mv.lon_ctrl.launch_steering(steer_cmd, speed)
            if dt_eff > 0.08 and abs(speed) > 2.8:
                max_ds = clamp(1.9 * dt_eff, 0.18, 0.42)
                steer_cmd = clamp(steer_cmd, mv._prev_steer_cmd - max_ds, mv._prev_steer_cmd + max_ds)
            mv._prev_steer_cmd = steer_cmd

            # 6. Aggregate all safety stop distances (goal, geofence, traffic lights, static/dynamic conflicts)
            stop_candidates: list[float] = []
            extra_speed_caps: list[float] = []
            if goal.stop_at_goal:
                standoff = max(0.0, goal.stop_radius_m - 1.2) if goal.stop_radius_m > 2.5 else 0.0
                eff_goal_d = dist_goal if (rem_path < 1.5 and dist_goal > goal.stop_radius_m) else min(dist_goal, rem_path)
                stop_candidates.append(max(0.0, eff_goal_d - standoff))

            sl_stop_dist: float | None = None
            if goal.stop_line_hold_point is not None:
                hx, hy = goal.stop_line_hold_point
                h_proj = path.project(hx, hy, hint_index=lat_out.path_index, search_window=160)
                if h_proj.s >= path.total_length - 0.1:
                    ex_end, ey_end, _, h_end, _, _ = path.sample_at_s(path.total_length)
                    dx_sl, dy_sl = hx - ex_end, hy - ey_end
                    extra_fwd = dx_sl * math.cos(h_end) + dy_sl * math.sin(h_end)
                    lat_sl = abs(-dx_sl * math.sin(h_end) + dy_sl * math.cos(h_end))
                    if extra_fwd >= -0.5 and lat_sl < 6.0:
                        sl_s = path.total_length + max(0.0, extra_fwd)
                        sl_stop_dist = max(0.0, sl_s - ego_s - 0.5 * mv.length_m - 1.2)
                        stop_candidates.append(sl_stop_dist)
                elif h_proj.distance < 6.0 and h_proj.s >= ego_s:
                    sl_stop_dist = max(0.0, h_proj.s - ego_s - 0.5 * mv.length_m - 1.2)
                    stop_candidates.append(sl_stop_dist)

            geo_stop = self._compute_geofence_stop_distance(
                ego_x, ego_y, ego_yaw, mv.length_m, mv.width_m, path, ego_s, goal.forbidden_zones
            )
            if geo_stop is not None:
                stop_candidates.append(geo_stop)

            tl_stop: float | None = None
            if goal.obey_traffic_lights and obs is not None and obs.traffic_signals:
                tl_stop, tl_cap = self._evaluate_traffic_signal_stop(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    speed,
                    mv.length_m,
                    path,
                    ego_s,
                    obs.traffic_signals,
                    dt_eff=dt_eff,
                    ego_idx=lat_out.path_index,
                )
                if tl_stop is not None:
                    stop_candidates.append(tl_stop)
                if tl_cap is not None:
                    extra_speed_caps.append(tl_cap)

            # Proactive forward static obstacle collision guard along planned path (eliminates trailing-cone Catch-22
            # and ds in (2.2, 3.63] HOLD black hole!)
            static_block = False
            static_search_r = max(16.0, speed * 3.0 + 10.0)
            ego_r_stat = 0.5 * math.hypot(mv.length_m, mv.width_m)
            ego_obb_now = OBB2D(cx=ego_x, cy=ego_y, yaw=ego_yaw, length=mv.length_m, width=mv.width_m)
            nearby_static: list[tuple[OBB2D, float, float, float, float]] = []
            for sobb in static_obbs:
                dx_s = sobb.cx - ego_x
                dy_s = sobb.cy - ego_y
                if abs(dx_s) > static_search_r or abs(dy_s) > static_search_r:
                    continue
                dist_now = math.hypot(dx_s, dy_s)
                if dist_now > static_search_r:
                    continue
                r_sum = ego_r_stat + 0.5 * math.hypot(sobb.length, sobb.width) + 0.35
                rel_x, _ = world_to_ego(sobb.cx, sobb.cy, ego_x, ego_y, ego_yaw)
                clr_now = obb_distance(ego_obb_now, sobb) if dist_now <= r_sum + 1.0 else (dist_now - r_sum)
                nearby_static.append((sobb, rel_x, dist_now, clr_now, r_sum))
            if nearby_static:
                max_probe_ds = max(6.5, (speed * speed) / 3.4 + speed * dt_eff * 1.5 + 3.0)
                ds = 0.8
                while ds <= max_probe_ds:
                    sq = min(path.total_length, ego_s + ds)
                    px, py, _, ph, _, _ = path.sample_at_s(sq)
                    probe_obb = OBB2D(cx=px, cy=py, yaw=ph, length=mv.length_m, width=mv.width_m)
                    clr_thresh = 0.22 if ds <= 2.0 else 0.16
                    hit = False
                    for sobb, rel_x, dist_now, clr_now, r_sum in nearby_static:
                        if abs(px - sobb.cx) > r_sum or abs(py - sobb.cy) > r_sum:
                            continue
                        clr_q = obb_distance(probe_obb, sobb)
                        if clr_q < clr_thresh:
                            # Never trap ego for an already-passed trailing obstacle when moving forward increases separation!
                            if rel_x < -0.15 and (
                                clr_q >= clr_now - 0.02 or math.hypot(px - sobb.cx, py - sobb.cy) > dist_now + 0.12
                            ):
                                continue
                            hit = True
                            break
                    if hit:
                        stop_cand = max(0.0, ds - 0.5 * mv.length_m - 1.0)
                        stop_candidates.append(stop_cand)
                        if stop_cand <= 0.65:
                            static_block = True
                        break
                    ds += 1.25

            dyn_stop, head_on_fleet, parked_fleet_block, dyn_npc_stop = self._predict_conflict_stop(
                vid, mv, ego_x, ego_y, ego_yaw, speed, goal, path, ego_s, states, goals, dynamic_obs
            )
            if dyn_stop is not None:
                stop_candidates.append(dyn_stop)
            if parked_fleet_block and abs(speed) < 0.25 and mv._replan_cooldown <= 0.0:
                mv.active_path = None

            boundary_block = False
            if not self.road_graph.is_inside_map(ego_x, ego_y, margin=5.5):
                x0, x1, y0, y1 = self.road_graph.map_bounds
                cx_map, cy_map = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                heading_outward = (
                    (ego_x - cx_map) * math.cos(ego_yaw) + (ego_y - cy_map) * math.sin(ego_yaw)
                ) > 0.0
                if heading_outward:
                    boundary_block = True
                    stop_candidates.append(0.0)

            ang_to_goal = math.atan2(goal.goal_xy[1] - ego_y, goal.goal_xy[0] - ego_x)
            goal_heading_err = angle_diff(ang_to_goal, ego_yaw)
            passed_close_goal = (
                goal.stop_at_goal
                and dist_goal < 9.5
                and dist_goal > goal.stop_radius_m + 0.2
                and abs(goal_heading_err) > math.radians(68.0)
            )
            if passed_close_goal:
                stop_candidates.append(0.0)

            stop_dist = min(stop_candidates) if stop_candidates else None

            # Deadlock & physical-stall recovery trigger (never reverse while legitimately waiting at red light,
            # moving NPC, or roundabout stop-line hold!)
            red_light_waiting = tl_stop is not None and tl_stop <= 4.0
            stop_line_waiting = sl_stop_dist is not None and sl_stop_dist <= 2.2
            dyn_npc_waiting = dyn_npc_stop and dyn_stop is not None and dyn_stop <= 3.5
            if red_light_waiting or stop_line_waiting or dyn_npc_waiting:
                mv.stuck_duration_s = 0.0
            geo_block = (geo_stop is not None and geo_stop <= 0.35) and (not stop_line_waiting)
            wide_overshoot = (
                goal.stop_at_goal
                and dist_goal > goal.stop_radius_m + 0.2
                and (
                    (rem_path <= 1.2)
                    or (dist_goal < 10.0 and abs(goal_heading_err) > math.radians(52.0))
                )
            )
            stalled = (
                not red_light_waiting
                and not stop_line_waiting
                and not dyn_npc_waiting
                and abs(speed) < 0.25
                and dist_goal > goal.stop_radius_m + 0.2
                and (static_block or head_on_fleet or parked_fleet_block or geo_block or boundary_block or wide_overshoot)
            )
            if stalled:
                mv._stall_timer += dt_eff
                if mv._stall_timer >= (0.6 if (wide_overshoot or boundary_block) else 1.8):
                    mv._stall_timer = 0.0
                    mv._hold_stall_timer = 0.0
                    mv._reverse_count += 1
                    if not self._rear_is_blocked(vid, mv, ego_x, ego_y, ego_yaw, states, static_obbs):
                        mv._reverse_start_xy = (ego_x, ego_y)
                        if wide_overshoot or boundary_block:
                            mv._reverse_recover_timer = 3.4
                            mv._reverse_steer = 0.85 if goal_heading_err > 0.0 else -0.85
                        else:
                            mv._reverse_recover_timer = 3.2
                            sign = -1.0 if (mv._reverse_count % 2 == 1) else 1.0
                            mv._reverse_steer = sign * (0.55 if abs(steer_cmd) < 0.2 else (0.55 if steer_cmd >= 0.0 else -0.55))
                    mv.active_path = None
                    mv._replan_cooldown = 0.0
            else:
                mv._stall_timer = 0.0

            # Universal non-red-light HOLD watchdog (eliminates any unforeseen permanent PARKING freeze!)
            hold_stalled = (
                not red_light_waiting
                and not stop_line_waiting
                and not dyn_npc_waiting
                and abs(speed) < 0.14
                and dist_goal > goal.stop_radius_m + 0.35
                and stop_dist is not None
                and stop_dist <= 2.2
            )
            if hold_stalled:
                mv._hold_stall_timer += dt_eff
                if mv._hold_stall_timer >= 3.8:
                    mv._hold_stall_timer = 0.0
                    mv._reverse_count += 1
                    if not self._rear_is_blocked(vid, mv, ego_x, ego_y, ego_yaw, states, static_obbs):
                        mv._reverse_start_xy = (ego_x, ego_y)
                        mv._reverse_recover_timer = 3.2
                        sign = -1.0 if (mv._reverse_count % 2 == 1) else 1.0
                        mv._reverse_steer = sign * 0.60
                    mv.active_path = None
                    mv._replan_cooldown = 0.0
            else:
                mv._hold_stall_timer = 0.0

            # General physical-stall detector (e.g. wedged against an unmapped curb/post while commanding drive!)
            phys_stalled = (
                not red_light_waiting
                and not stop_line_waiting
                and not dyn_npc_waiting
                and abs(speed) < 0.14
                and mv.lon_ctrl.state != LongitudinalState.HOLD
                and dist_goal > goal.stop_radius_m + 0.5
                and (stop_dist is None or stop_dist > 2.2)
            )
            if phys_stalled:
                mv._phys_stall_timer += dt_eff
                if mv._phys_stall_timer >= 2.6:
                    mv._phys_stall_timer = 0.0
                    mv._reverse_count += 1
                    if not self._rear_is_blocked(vid, mv, ego_x, ego_y, ego_yaw, states, static_obbs):
                        mv._reverse_start_xy = (ego_x, ego_y)
                        mv._reverse_recover_timer = 3.0
                        sign = -1.0 if (mv._reverse_count % 2 == 1) else 1.0
                        mv._reverse_steer = sign * 0.55
                    mv.active_path = None
                    mv._replan_cooldown = 0.0
            else:
                mv._phys_stall_timer = 0.0

            # 7. Speed envelope (scene limit + SpeedZones + narrow gates + sharp 90° turns + signal approach + curvature)
            eff_speed_limit = self._compute_zone_speed_limit(path, ego_s, goal.speed_limit_mps)
            for cap in extra_speed_caps:
                eff_speed_limit = min(eff_speed_limit, cap)
            # Slow down smoothly before and through narrow water-barrier gates / slaloms (<= 2.6 m/s inside!)
            for g_lo, g_hi in mv.narrow_gate_ranges:
                if g_lo - 18.0 <= ego_s <= g_hi:
                    if g_lo <= ego_s <= g_hi:
                        gate_cap = 2.6
                    else:
                        gate_cap = math.sqrt(2.6 * 2.6 + 2.0 * 1.35 * max(0.0, g_lo - ego_s))
                    eff_speed_limit = min(eff_speed_limit, gate_cap)
                    break

            # Proactive sharp-turn heading-change speed ramp (prevents wide-out off-road at 90° intersections!)
            _, _, _, h0_path, _, _ = path.sample_at_s(ego_s)
            if self.warehouse_traffic:
                # The loaded fleet can take over 40 m to slow for a 90° turn.
                # Limit the approach even before the short curvature preview.
                eff_speed_limit = min(eff_speed_limit, 8.5)
                for ahead in (6.0, 12.0, 18.0, 25.0, 32.0, 40.0, 50.0):
                    if ahead > rem_path + 5.0:
                        break
                    heading = path.sample_at_s(min(path.total_length, ego_s + ahead))[3]
                    if abs(angle_diff(heading, h0_path)) > math.radians(42.0):
                        eff_speed_limit = min(eff_speed_limit, math.sqrt(2.8**2 + 1.5 * max(0., ahead - 8.0)))
                        break
            for ds_turn in (5.0, 10.0, 16.0, 22.0):
                sq_t = min(path.total_length, ego_s + ds_turn)
                if sq_t <= ego_s + 2.0:
                    break
                _, _, _, hq_path, _, _ = path.sample_at_s(sq_t)
                d_hdg = abs(angle_diff(hq_path, h0_path))
                if d_hdg >= math.radians(65.0):
                    v_turn = math.sqrt(2.6 * 2.6 + 2.0 * 1.45 * max(0.0, ds_turn - 4.0))
                    eff_speed_limit = min(eff_speed_limit, v_turn)
                elif d_hdg > math.radians(35.0):
                    v_turn = math.sqrt(3.2 * 3.2 + 2.0 * 1.45 * max(0.0, ds_turn - 4.0))
                    eff_speed_limit = min(eff_speed_limit, v_turn)
            if abs(steer_cmd) > 0.55:
                v_steer = max(2.4, 4.2 - 3.6 * (abs(steer_cmd) - 0.55))
                eff_speed_limit = min(eff_speed_limit, v_steer)

            max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 20.0, path.total_length))
            _, _, _, _, _, slope_rad = path.sample_at_s(ego_s)

            lon_out = mv.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=eff_speed_limit,
                max_abs_curvature=max_curv,
                stop_distance=stop_dist,
                slope_rad=slope_rad,
                hold_duration_sec=0.0,
                steering_cmd=steer_cmd,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )

            vc = VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=steer_cmd,
                gear=lon_out.gear,
            )
            if (self.warehouse_traffic and phys_stalled and mv._phys_stall_timer > 0.8
                    and mv.lon_ctrl._high_torque_1st_gear and abs(speed) < 0.08
                    and actual_gear == vc.gear == GearMode.DRIVE
                    and vc.brake == 0.0 and (actual_brake or 0.0) < 0.01
                    and 0.006 <= vc.throttle < 0.018 and not lon_out.tc_active
                    and mv.lon_ctrl._inst_accel < 0.35 and mv.lon_ctrl._estimated_accel < 0.35
                    and eff_speed_limit > 1.0 and (stop_dist is None or stop_dist > 5.0)
                    and dyn_stop is None and not nearby_static and not goal.stop_line_hold_point
                    and not self._rear_is_blocked(vid, mv, ego_x, ego_y, ego_yaw, states, static_obbs)):
                # At 15 Hz the normal 0.0095 launch limit can leave a
                # stationary vehicle cycling DRIVE/REVERSE indefinitely.
                vc.steering = clamp(vc.steering, -0.08, 0.08)
                vc.throttle = max(vc.throttle, min(0.018, 0.009 + 0.007 * (mv._phys_stall_timer - 0.8)))
                mv.lon_ctrl._prev_throttle = vc.throttle
                if mv.lon_ctrl._recent_throttles:
                    mv.lon_ctrl._recent_throttles[-1] = vc.throttle
            if vc.throttle > 0.0 and vc.brake > 0.0:
                vc.throttle = 0.0
            controls[vid] = vc

        return controls
