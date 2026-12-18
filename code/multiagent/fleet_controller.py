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
    LongitudinalController,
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
from .road_graph import DynamicRoadGraph, apply_narrow_gate_offsets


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
        self.lat_ctrl = LateralController(veh_cfg, lat_cfg)
        self.lon_ctrl = LongitudinalController(veh_cfg, lon_cfg)

        self.active_path: ReferencePath | None = None
        self.active_road_ids: list[str] = []
        self._last_goal_xy: tuple[float, float] | None = None
        self._last_block_sig: tuple[int, int, int] = (0, 0, 0)
        self._replan_cooldown: float = 0.0
        self._stall_timer: float = 0.0
        self._reverse_recover_timer: float = 0.0
        self._reverse_steer: float = 0.0

    def reset(self) -> None:
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.active_path = None
        self.active_road_ids = []
        self._last_goal_xy = None
        self._replan_cooldown = 0.0
        self._stall_timer = 0.0
        self._reverse_recover_timer = 0.0


class FleetMotionController:
    """Coordinated multi-vehicle trajectory tracker with TC/ABS, geofences, signals, and collision avoidance."""

    def __init__(
        self,
        static_data: MultiVehicleSceneStaticData,
        road_graph: DynamicRoadGraph,
        default_speed_mps: float = 5.3,
        speed_zones: Sequence[SpeedZone] = (),
        non_collidable_object_ids: set[str] | None = None,
    ) -> None:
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
    ) -> tuple[list[OBB2D], list[tuple[OBB2D, float, float]]]:
        """Return `(static_obbs, dynamic_obbs_with_vel)` around vehicle `vid`."""
        static_obbs: list[OBB2D] = [
            obb for oid, obb in self._fixed_static_obbs if oid not in ignore_ids and oid not in self.non_collidable_ids
        ]
        dynamic_list: list[tuple[OBB2D, float, float]] = []

        if obs is None:
            return static_obbs, dynamic_list

        # 1. Observed task/parked/moving objects
        seen_positions: list[tuple[float, float]] = []
        for item in obs.visible_objects or []:
            if item.position is None:
                continue
            oid = str(item.object_id)
            otype = (item.object_type or "").lower()
            if oid in ignore_ids or oid in self.non_collidable_ids:
                continue
            if otype in ("signal", "berth", "intersection", "beacon", "waypoint", "must_pass", "checkpoint"):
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

        return static_obbs, dynamic_list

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
    ) -> float | None:
        """Return required stop distance before an active red/yellow/expiring-green stop line."""
        if not signals or not self.static_data.roads:
            return None

        sig_by_road = {str(s.road_id): s for s in signals}
        best_stop: float | None = None

        for rd in self.static_data.roads:
            rid = str(rd.id)
            sig = sig_by_road.get(rid)
            if sig is None:
                continue
            sl_pts = rd.stop_line or []
            if not sl_pts:
                continue
            sx = sum(float(p.x) for p in sl_pts) / len(sl_pts)
            sy = sum(float(p.y) for p in sl_pts) / len(sl_pts)
            proj = path.project(sx, sy)
            rel_s = proj.s - ego_s
            if proj.distance > 6.0 or rel_s < 0.5 or rel_s > 45.0:
                continue

            # Check heading alignment with road direction so cross-road stop lines are ignored
            rd_yaw = math.atan2(float(rd.end_pos.y) - float(rd.begin_pos.y), float(rd.end_pos.x) - float(rd.begin_pos.x))
            if abs(angle_diff(rd_yaw, ego_yaw)) > math.radians(65.0):
                continue

            nose_dist = max(0.0, rel_s - 0.5 * ego_len)
            must_stop = False
            if sig.color in ("red", "yellow"):
                must_stop = True
            elif sig.color == "green":
                # Pre-stop if green will turn yellow before vehicle nose crosses the stop line!
                eta = nose_dist / max(ego_speed, 2.0)
                if float(sig.seconds_until_change) < eta + 1.1:
                    must_stop = True

            if must_stop:
                stop_target = max(0.0, nose_dist - 1.5)
                if best_stop is None or stop_target < best_stop:
                    best_stop = stop_target

        return best_stop

    def _compute_zone_speed_limit(
        self,
        path: ReferencePath,
        ego_s: float,
        base_limit_mps: float,
    ) -> float:
        """Proactively lower speed limit ahead of any SpeedZone (e.g., 15 km/h zone)."""
        if not self.speed_zones:
            return base_limit_mps
        eff_limit = base_limit_mps
        # Look ahead 0..24 m along planned path
        for ds in (0.0, 4.0, 8.0, 14.0, 20.0, 26.0):
            s_q = min(path.total_length, ego_s + ds)
            px, py, _, _, _, _ = path.sample_at_s(s_q)
            for sz in self.speed_zones:
                ex, ey = world_to_ego(px, py, sz.obb.cx, sz.obb.cy, sz.obb.yaw)
                if abs(ex) <= 0.5 * sz.obb.length + 1.5 and abs(ey) <= 0.5 * sz.obb.width + 1.5:
                    # Kinematic decel ramp so vehicle enters zone already <= sz.limit_mps
                    v_ramp = math.sqrt(sz.limit_mps * sz.limit_mps + 2.0 * 1.45 * max(0.0, ds - 2.0))
                    eff_limit = min(eff_limit, v_ramp)
        return eff_limit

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
        best_stop: float | None = None
        for ds in (0.0, 1.5, 3.0, 5.0, 7.5, 10.0, 13.0, 16.0):
            s_q = min(path.total_length, ego_s + ds)
            px, py, _, ph, _, _ = path.sample_at_s(s_q)
            probe_obb = OBB2D(cx=px, cy=py, yaw=ph, length=ego_len + 0.6, width=ego_w + 0.4)
            for z in forbidden_zones:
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
    ) -> tuple[float | None, bool]:
        """Predict spatiotemporal conflicts with other controlled cars and dynamic traffic.

        Returns `(stop_distance_or_None, head_on_with_fleet_car)`.
        """
        best_stop: float | None = None
        head_on_fleet = False
        ego_pred_v = max(ego_speed, 2.0)

        # 1. Dynamic NPC traffic (dyn_cross_w, dyn_rb_bike, dyn_h0_bike, pedestrians, etc.)
        for dyn_obb, vx, vy in dynamic_obs:
            for t in (0.0, 0.5, 1.0, 1.5, 2.2, 3.0, 4.0, 5.0):
                s_ego = min(path.total_length, ego_s + ego_pred_v * t)
                ex, ey, _, eh, _, _ = path.sample_at_s(s_ego)
                ego_fut = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 1.0, width=mv.width_m + 0.5)
                dyn_fut = OBB2D(
                    cx=dyn_obb.cx + vx * t,
                    cy=dyn_obb.cy + vy * t,
                    yaw=dyn_obb.yaw,
                    length=dyn_obb.length + 0.6,
                    width=dyn_obb.width + 0.5,
                )
                if obb_distance(ego_fut, dyn_fut) <= 0.35:
                    stop_d = max(0.0, (s_ego - ego_s) - 0.5 * mv.length_m - 2.5)
                    if best_stop is None or stop_d < best_stop:
                        best_stop = stop_d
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
            # Immediate proximity safety ALWAYS applies regardless of priority
            other_obb_now = OBB2D(cx=ox, cy=oy, yaw=oyaw, length=other_mv.length_m + 0.6, width=other_mv.width_m + 0.4)
            for ds in (1.0, 2.5, 4.5, 7.0, 10.0):
                s_q = min(path.total_length, ego_s + ds)
                ex, ey, _, eh, _, _ = path.sample_at_s(s_q)
                ego_q = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 0.6, width=mv.width_m + 0.4)
                if obb_distance(ego_q, other_obb_now) <= 0.45:
                    if should_yield or ds <= 6.5:
                        stop_d = max(0.0, ds - 0.5 * mv.length_m - 1.8)
                        if best_stop is None or stop_d < best_stop:
                            best_stop = stop_d
                        if abs(angle_diff(oyaw, ego_yaw)) > math.radians(120.0):
                            head_on_fleet = True
                    break

            if should_yield and ospd > 0.3:
                ovx = ospd * math.cos(oyaw)
                ovy = ospd * math.sin(oyaw)
                for t in (0.6, 1.4, 2.4, 3.6):
                    s_ego = min(path.total_length, ego_s + ego_pred_v * t)
                    ex, ey, _, eh, _, _ = path.sample_at_s(s_ego)
                    ego_fut = OBB2D(cx=ex, cy=ey, yaw=eh, length=mv.length_m + 0.8, width=mv.width_m + 0.5)
                    oth_fut = OBB2D(
                        cx=ox + ovx * t,
                        cy=oy + ovy * t,
                        yaw=oyaw,
                        length=other_mv.length_m + 0.8,
                        width=other_mv.width_m + 0.5,
                    )
                    if obb_distance(ego_fut, oth_fut) <= 0.45:
                        stop_d = max(0.0, (s_ego - ego_s) - 0.5 * mv.length_m - 2.2)
                        if best_stop is None or stop_d < best_stop:
                            best_stop = stop_d
                        break

        return best_stop, head_on_fleet

    def compute_controls(
        self,
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        goals: Mapping[str, VehicleGoal],
        dt: float,
    ) -> dict[str, VehicleControl]:
        """Compute TC/ABS-supervised controls for every vehicle in the fleet."""
        dt_eff = clamp(dt, 0.01, 0.15)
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

            mv._replan_cooldown = max(0.0, mv._replan_cooldown - dt_eff)

            # 1. Explicit hold or no goal assigned
            if goal.force_hold or goal.goal_xy is None:
                lon_out = mv.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                )
                controls[vid] = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                continue

            # 2. Check arrival at goal
            dist_goal = math.hypot(goal.goal_xy[0] - ego_x, goal.goal_xy[1] - ego_y)
            if goal.stop_at_goal and dist_goal <= goal.stop_radius_m and abs(speed) <= 0.12:
                lon_out = mv.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                )
                controls[vid] = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                continue

            # 3. Deadlock / berth-realign reverse recovery execution if active
            if mv._reverse_recover_timer > 0.0:
                mv._reverse_recover_timer = max(0.0, mv._reverse_recover_timer - dt_eff)
                # Never slam REVERSE while still rolling forward (protects real MetaCar gearbox & |a| <= 5!)
                if speed > 0.08:
                    lon_out = mv.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        stop_distance=0.0,
                        actual_gear=actual_gear,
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
                        speed_limit_mps=1.4,
                        reverse=True,
                        actual_gear=actual_gear,
                    )
                    controls[vid] = VehicleControl(
                        throttle=lon_out.throttle,
                        brake=lon_out.brake,
                        steering=mv._reverse_steer,
                        gear=lon_out.gear,
                    )
                continue

            # Smoothly settle to rest before shifting from REVERSE back into DRIVE (keeps |a| <= 5!)
            if speed < -0.08 and mv._reverse_recover_timer <= 0.0:
                lon_out = mv.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                )
                controls[vid] = VehicleControl(
                    throttle=0.0,
                    brake=lon_out.brake,
                    steering=0.0,
                    gear=GearMode.REVERSE,
                )
                continue

            # 4. Collect obstacles and refresh dynamic road-graph route + narrow-gate offsets when needed
            static_obbs, dynamic_obs = self._collect_static_and_dynamic_obstacles(vid, obs, goal.ignore_obstacle_ids)
            block_sig = (len(goal.blocked_roads), len(goal.blocked_lanes), len(goal.forbidden_zones))
            goal_moved = (
                mv._last_goal_xy is None
                or math.hypot(goal.goal_xy[0] - mv._last_goal_xy[0], goal.goal_xy[1] - mv._last_goal_xy[1]) > 1.5
            )
            off_path = (
                mv.active_path is None
                or len(mv.active_path) < 2
                or mv.active_path.project(ego_x, ego_y).distance > 6.0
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
                mv.active_path = apply_narrow_gate_offsets(
                    base_path,
                    static_obbs=static_obbs,
                    ego_width_m=mv.width_m,
                    hard_borders=self.road_graph.hard_borders,
                )
                mv.active_road_ids = road_ids
                mv._last_goal_xy = goal.goal_xy
                mv._last_block_sig = block_sig
                mv._replan_cooldown = 0.6

            path = mv.active_path
            assert path is not None

            # 5. Lateral control with lane-border clamping
            lane_match = None
            if self.static_data.roads:
                lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

            lat_out = mv.lat_ctrl.compute(
                ego_x=ego_x,
                ego_y=ego_y,
                ego_yaw_rad=ego_yaw,
                speed=speed,
                path=path,
                dt=dt_eff,
                lane_match=lane_match,
            )
            ego_s = lat_out.path_s
            rem_path = max(0.0, path.total_length - ego_s)

            # 6. Aggregate all safety stop distances (goal, geofence, traffic lights, static/dynamic conflicts)
            stop_candidates: list[float] = []
            if goal.stop_at_goal:
                # When a standoff stop_radius_m > 2.5 m is requested (e.g. scanning a roadblock at 7 m
                # or reading a signal at 4 m), brake to rest at standoff distance instead of driving into the object!
                standoff = max(0.0, goal.stop_radius_m - 1.2) if goal.stop_radius_m > 2.5 else 0.0
                # Use dist_goal when rem_path collapsed prematurely due to lateral overshoot near a tight turn!
                eff_goal_d = dist_goal if (rem_path < 1.5 and dist_goal > goal.stop_radius_m) else min(dist_goal, rem_path)
                stop_candidates.append(max(0.0, eff_goal_d - standoff))

            if goal.stop_line_hold_point is not None:
                hx, hy = goal.stop_line_hold_point
                h_proj = path.project(hx, hy)
                if h_proj.distance < 6.0 and h_proj.s >= ego_s:
                    stop_candidates.append(max(0.0, h_proj.s - ego_s - 0.5 * mv.length_m - 0.8))

            geo_stop = self._compute_geofence_stop_distance(
                ego_x, ego_y, ego_yaw, mv.length_m, mv.width_m, path, ego_s, goal.forbidden_zones
            )
            if geo_stop is not None:
                stop_candidates.append(geo_stop)

            if goal.obey_traffic_lights and obs is not None and obs.traffic_signals:
                tl_stop = self._evaluate_traffic_signal_stop(
                    ego_x, ego_y, ego_yaw, speed, mv.length_m, path, ego_s, obs.traffic_signals
                )
                if tl_stop is not None:
                    stop_candidates.append(tl_stop)

            # Forward static obstacle collision guard
            ego_probe = OBB2D(
                cx=ego_x + 0.9 * math.cos(ego_yaw),
                cy=ego_y + 0.9 * math.sin(ego_yaw),
                yaw=ego_yaw,
                length=mv.length_m,
                width=mv.width_m,
            )
            static_block = False
            for sobb in static_obbs:
                if math.hypot(sobb.cx - ego_x, sobb.cy - ego_y) > 12.0:
                    continue
                if obb_distance(ego_probe, sobb) < 0.30:
                    static_block = True
                    stop_candidates.append(0.0)
                    break

            dyn_stop, head_on_fleet = self._predict_conflict_stop(
                vid, mv, ego_x, ego_y, ego_yaw, speed, goal, path, ego_s, states, goals, dynamic_obs
            )
            if dyn_stop is not None:
                stop_candidates.append(dyn_stop)

            # Map boundary safety guard (prevent >1.0m out-of-bounds zero-out without blocking perimeter corners!)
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
            goal_heading_err = angle_diff(ang_to_goal, ego_yaw)  # +left, -right
            # If vehicle already passed beside/past a close stop target, brake immediately so reverse-realign engages
            passed_close_goal = (
                goal.stop_at_goal
                and dist_goal < 9.5
                and dist_goal > goal.stop_radius_m + 0.2
                and abs(goal_heading_err) > math.radians(68.0)
            )
            if passed_close_goal:
                stop_candidates.append(0.0)

            stop_dist = min(stop_candidates) if stop_candidates else None

            # Deadlock & lateral-overshoot recovery trigger (static obstacle, head-on, geofence/boundary pin, or overshoot)
            geo_block = geo_stop is not None and geo_stop <= 0.35
            wide_overshoot = (
                goal.stop_at_goal
                and dist_goal > goal.stop_radius_m + 0.2
                and (
                    (rem_path <= 1.2)
                    or (dist_goal < 10.0 and abs(goal_heading_err) > math.radians(52.0))
                )
            )
            stalled = (
                abs(speed) < 0.25
                and dist_goal > goal.stop_radius_m + 0.2
                and (static_block or head_on_fleet or geo_block or boundary_block or wide_overshoot)
            )
            if stalled:
                mv._stall_timer += dt_eff
                if mv._stall_timer >= (0.6 if (wide_overshoot or boundary_block) else 2.0):
                    mv._stall_timer = 0.0
                    if wide_overshoot or boundary_block:
                        # Reverse while steering so nose swings straight toward goal_xy!
                        # In MetaCar (steering > 0 = wheels right), v < 0 + steering > 0 increases CCW yaw (nose swings left).
                        mv._reverse_recover_timer = 3.2
                        mv._reverse_steer = 0.85 if goal_heading_err > 0.0 else -0.85
                    else:
                        mv._reverse_recover_timer = 1.8
                        mv._reverse_steer = -0.45 if lat_out.steering >= 0.0 else 0.45
                    mv.active_path = None
            else:
                mv._stall_timer = 0.0

            # 7. Speed envelope (scene limit + SpeedZones + curvature) -> TC/ABS LongitudinalController!
            eff_speed_limit = self._compute_zone_speed_limit(path, ego_s, goal.speed_limit_mps)
            # Slow cleanly when threading tight narrow gates (shifted path)
            max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 18.0, path.total_length))
            _, _, _, _, _, slope_rad = path.sample_at_s(ego_s)

            lon_out = mv.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=eff_speed_limit,
                max_abs_curvature=max_curv,
                stop_distance=stop_dist,
                slope_rad=slope_rad,
                steering_cmd=lat_out.steering,
                actual_gear=actual_gear,
            )

            vc = VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear,
            )
            if vc.throttle > 0.0 and vc.brake > 0.0:
                vc.throttle = 0.0
            controls[vid] = vc

        return controls
