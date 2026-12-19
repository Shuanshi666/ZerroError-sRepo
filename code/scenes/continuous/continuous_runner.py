"""Continuous Scenarios 1~5 Unified Dispatcher (连续场景 1~5 统一调度器).

Design guarantees:
1. Zero modifications to `code/core/` and `code/scenes/elements/e01~e27` (all 27 full-score
   standalone controllers remain bit-identical to baseline).
2. Full TC/ABS/STM state + gear continuity (`copy_full_state_from`) via `RobustLongitudinalController`
   across sub-scene transitions (eliminates 2nd-gear kickdown `+8.8..+12.6 m/s^2` spikes,
   `0.0040 > 0.004` stalls, and ABS dump-to-zero sawtooth).
3. Continuous-mode hardened subclasses for high-speed intersection approach (`十字路口通行`),
   tight-gap multi-obstacle lane change (`车辆变道`), high-speed emergency stop (`车辆紧急停止`),
   and `SlopeFollowStopController` (`上下坡跟车`).
4. Clean sub-scene restart detection (no false double-init on normal sub-scene change) and NEVER
   invokes `skip_level()`.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
from typing import Type

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    ObstacleType,
    SceneStaticData,
    SimCarMsg,
    TrafficLightState,
    VehicleControl,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalController,
    LongitudinalState,
    OBB2D,
    ReferencePath,
    SingleVehicleRunner,
    VehicleConfig,
    check_adjacent_lane_gap,
    clamp,
    deg_to_rad,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    generate_lateral_offset_path,
    match_ego_to_lane,
    metacar_ori_z_to_yaw,
    obb_distance,
    parse_speed_limit_signs,
    project_obstacles,
    wrap_angle,
)
from robust_longitudinal import RobustLongitudinalController  # noqa: E402

# Read-only imports of the 27 full-score single-element controllers
from scenes.elements.e01_straight import StraightController  # noqa: E402
from scenes.elements.e02_stop import StopController  # noqa: E402
from scenes.elements.e03_follow import FollowController  # noqa: E402
from scenes.elements.e04_emergency_stop import EmergencyStopController  # noqa: E402
from scenes.elements.e05_right_angle_turn import RightAngleTurnController  # noqa: E402
from scenes.elements.e06_u_turn import UTurnController  # noqa: E402
from scenes.elements.e07_continuous_turn import ContinuousTurnController  # noqa: E402
from scenes.elements.e08_circular_turn import CircularTurnController  # noqa: E402
from scenes.elements.e09_speed_limit import SpeedLimitController  # noqa: E402
from scenes.elements.e10_ramp import RampController  # noqa: E402
from scenes.elements.e11_lane_change import LaneChangeController, LaneChangeState  # noqa: E402
from scenes.elements.e12_auxiliary_road import AuxiliaryRoadController  # noqa: E402
from scenes.elements.e13_roundabout import RoundaboutController  # noqa: E402
from scenes.elements.e14_left_overtake import LeftOvertakeController  # noqa: E402
from scenes.elements.e15_complex_overtake import ComplexOvertakeController  # noqa: E402
from scenes.elements.e16_slope_parking import SlopeParkingController  # noqa: E402
from scenes.elements.e17_t_junction import TJunctionController  # noqa: E402
from scenes.elements.e18_crossroad import CrossroadController  # noqa: E402
from scenes.elements.e19_unprotected_left import UnprotectedLeftController  # noqa: E402
from scenes.elements.e20_pedestrian_right import PedestrianRightController  # noqa: E402
from scenes.elements.e21_vertical_parking import VerticalParkingController  # noqa: E402
from scenes.elements.e22_parallel_parking import ParallelParkingController  # noqa: E402
from scenes.elements.e23_irregular_parking import IrregularParkingController  # noqa: E402
from scenes.elements.e24_slope_bay_parking import SlopeBayParkingController  # noqa: E402
from scenes.elements.e25_green_no_entry import GreenNoEntryController  # noqa: E402
from scenes.elements.e26_merge_in import MergeInController  # noqa: E402
from scenes.elements.e27_cut_out import CutOutController  # noqa: E402

logger = logging.getLogger(__name__)

_NON_BLOCKING_LC_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)


class SlopeFollowStopController(BaseSceneController):
    """Specialized controller for Continuous Scene 5 Element #7: 上下坡跟车 (15 deg slope follow + 5m stop)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig(
            vehicle=VehicleConfig(max_speed_mps=45.0 / 3.6, default_cruise_margin_mps=0.8),
            lateral=LateralConfig(
                k_lookahead=0.60,
                min_lookahead=3.5,
                max_lookahead=18.0,
                pure_pursuit_weight=0.60,
                lane_border_margin=0.25,
            ),
            longitudinal=LongitudinalConfig(
                max_accel_target=2.4,
                accel_guard_start=2.0,
                accel_guard_hard=3.0,
                comfort_decel=1.55,
                max_lat_accel=1.8,
                precision_stop_enter_dist=10.0,
                precision_stop_tol=0.14,
            ),
        )
        super().__init__(cfg)
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._active_speed_limit: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self._active_speed_limit = None

    def step(self, msg: SimCarMsg, frames: list[CameraFrame], dt: float) -> VehicleControl:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
        path = self.ref_path
        pose = msg.pose_gnss
        ego_x, ego_y = float(pose.pos_x), float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )
        ego_s = lat_out.path_s

        # Fuse MetaCar wrapped ori_y pitch with path slope
        pitch_rad = -wrap_angle(deg_to_rad(float(pose.ori_y)))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)
        slope_rad = pitch_rad if abs(pitch_rad) > 0.03 else path_slope

        sign_lim = parse_speed_limit_signs(msg.obstacles, path, ego_s)
        if sign_lim is not None:
            self._active_speed_limit = sign_lim
        eff_limit = min(self.config.vehicle.max_speed_mps, self._active_speed_limit or self.config.vehicle.max_speed_mps)

        projected = project_obstacles(msg.obstacles, path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

        stop_dist: float | None = None
        lead_dist: float | None = None
        lead_speed: float | None = None
        if lead is not None:
            lead_dist = lead.gap
            lead_speed = lead.lead_speed
            if lead.lead_speed <= 0.30 and lead.gap <= 18.0:
                stop_dist = max(0.0, lead.gap - 5.0)
                lead_dist = None
                lead_speed = None

        max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 18.0, path.total_length))
        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=eff_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
        )
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


class ContinuousCrossroadController(CrossroadController):
    """Continuous-scene CrossroadController with stale-green protection, high-speed approach cap & robust ABS."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._refresh_reference_path(msg)
        if len(path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        dt_eff = max(dt, 1e-3)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )
        ego_s = lat_out.path_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        lookahead_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 30.0, path.total_length))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)

        projected = project_obstacles(
            msg.obstacles,
            path=path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
            traffic_light_groups=msg.traffic_light_groups,
        )
        lead = find_lead_vehicle(projected, ego_speed=speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        turn_intent = self._infer_turn_intent(path, ego_s)
        tl_decision = self._tl_monitor.evaluate(
            traffic_light_groups=msg.traffic_light_groups,
            path=path,
            ego_s=ego_s,
            ego_speed=speed,
            dt=dt_eff,
            projected_obstacles=projected,
            roads=roads,
            current_road_id=lane_match.road.id if lane_match is not None else None,
            turn_intent=turn_intent,
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        stop_dist: float | None = None
        stale_green_stop = False
        approach_cap: float | None = self._active_speed_limit

        if tl_decision.stop_line_s is not None:
            dist_to_line = tl_decision.stop_line_s - (ego_s + 0.5 * ego_len)
            if tl_decision.should_stop and tl_decision.stop_distance is not None:
                stop_dist = min(tl_decision.stop_distance, max(0.0, dist_to_line - 1.6))
            elif tl_decision.light_state == TrafficLightState.GREEN and dist_to_line > 2.0:
                rem = tl_decision.remaining_time
                # Proactive stale-green guard: if green will expire before ego crosses stop line,
                # begin braking immediately instead of arriving at 16 m/s right as red appears!
                if rem is not None:
                    eta_to_line = dist_to_line / max(speed, 4.5)
                    if rem < eta_to_line + 1.8 and dist_to_line <= 78.0:
                        stale_green_stop = True
                        stop_dist = max(0.0, dist_to_line - 1.8)
                    elif rem < 6.0 and dist_to_line <= 75.0:
                        cap = 11.5
                        approach_cap = min(approach_cap, cap) if approach_cap is not None else cap
            # Moderate high-speed entry into any un-cleared signalized intersection so stopping is effortless
            if 0.0 < dist_to_line <= 75.0 and not tl_decision.should_stop and not stale_green_stop:
                cap = 13.5
                approach_cap = min(approach_cap, cap) if approach_cap is not None else cap

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.5)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        conflict_stop = self._predict_intersection_conflict_stop(
            msg.obstacles,
            path=path,
            ego_s=ego_s,
            ego_x=ego_x,
            ego_y=ego_y,
            ego_speed=speed,
        )
        if conflict_stop is not None:
            self._conflict_yielding = True
            self._conflict_clear_timer = 0.0
            self._conflict_stop_s = ego_s + conflict_stop
        elif self._conflict_yielding:
            self._conflict_clear_timer += dt_eff
            if self._conflict_clear_timer >= 0.40:
                self._conflict_yielding = False
                self._conflict_stop_s = None

        if self._conflict_yielding and self._conflict_stop_s is not None:
            c_dist = max(0.0, self._conflict_stop_s - ego_s)
            stop_dist = c_dist if stop_dist is None else min(stop_dist, c_dist)

        force_hold = (
            ((tl_decision.should_stop or stale_green_stop) and stop_dist is not None and stop_dist <= 0.30 and speed <= 0.20)
            or (self._conflict_yielding and stop_dist is not None and stop_dist <= 0.35 and speed <= 0.20)
        )

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=approach_cap,
            max_abs_curvature=lookahead_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            force_hold=force_hold,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
        )

        state_sig = f"{turn_intent}|{tl_decision.reason}|sg={stale_green_stop}|{tl_decision.light_state}|c={self._conflict_yielding}"
        if state_sig != self._last_log_state:
            logger.info(
                "ContinuousCrossroad intent=%s tl=%s(%s, rem=%s, sl_s=%s) sg=%s stop_dist=%s ego_s=%.1f v=%.1f",
                turn_intent,
                tl_decision.reason,
                tl_decision.light_state.name if tl_decision.light_state else "None",
                f"{tl_decision.remaining_time:.1f}" if tl_decision.remaining_time is not None else "-",
                f"{tl_decision.stop_line_s:.1f}" if tl_decision.stop_line_s is not None else "-",
                stale_green_stop,
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
                speed,
            )
            self._last_log_state = state_sig

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=turn_intent == "left",
            right_blinker_on=turn_intent == "right",
        )


class ContinuousLaneChangeController(LaneChangeController):
    """Continuous-scene LaneChangeController supporting dense/tight-gap obstacles & short zones (Scene 5)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self._wait_timer: float = 0.0
        self._planned_s_trans: float = 14.0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._wait_timer = 0.0
        self._planned_s_trans = 14.0

    def _compute_s_transition(
        self,
        speed: float,
        rem_lane: float,
        rem_to_end: float,
        lead_gap: float | None,
    ) -> float:
        avail = min(rem_lane, max(7.2, rem_to_end - 1.5))
        if lead_gap is not None and lead_gap < 18.0:
            avail = min(avail, max(6.8, lead_gap + 2.2))
        nominal = max(speed, 3.8) * 1.95
        return clamp(min(22.0, nominal, avail), 6.8, 22.0)

    def _trajectory_obb_clear(
        self,
        cand_path: ReferencePath,
        s_len: float,
        ego_len: float,
        ego_w: float,
        obstacles: list,
        ego_x: float,
        ego_y: float,
        min_clearance: float = 0.38,
    ) -> bool:
        """Verify 2D OBB clearance along the entire candidate lane-change S-curve."""
        n_samples = max(6, int(math.ceil(min(s_len + 3.0, cand_path.total_length) / 1.5)))
        obs_obbs: list[OBB2D] = []
        for obs in obstacles:
            if obs.type in _NON_BLOCKING_LC_TYPES:
                continue
            if math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) > s_len + 14.0:
                continue
            obs_obbs.append(
                OBB2D(
                    cx=float(obs.pos_x),
                    cy=float(obs.pos_y),
                    yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
                    length=max(float(obs.length), 0.7),
                    width=max(float(obs.width), 0.7),
                )
            )
        if not obs_obbs:
            return True

        check_end = min(s_len + 2.0, cand_path.total_length)
        for i in range(1, n_samples + 1):
            sq = check_end * (i / n_samples)
            px, py, _, ph, _, _ = cand_path.sample_at_s(sq)
            ego_obb = OBB2D(cx=px, cy=py, yaw=ph, length=ego_len, width=ego_w)
            for o_obb in obs_obbs:
                if obb_distance(ego_obb, o_obb) < min_clearance:
                    return False
        return True

    def _dense_gap_is_safe(
        self,
        projected_base: list,
        speed: float,
        lane_w: float,
        ego_len: float,
        ego_w: float,
        base_lane_path: ReferencePath,
        base_proj_s: float,
        base_proj_d: float,
        s_trans: float,
        obstacles: list,
        ego_x: float,
        ego_y: float,
    ) -> bool:
        """Adaptive tight-gap check for densely spaced obstacles in adjacent lane."""
        target_d = self._lc_target_d if abs(self._lc_target_d) > 1.0 else (self._lc_direction * lane_w)
        half_band = 0.55 * lane_w

        for po in projected_base:
            if not (po.is_vehicle or po.is_vulnerable or po.is_static_hazard):
                continue
            if abs(po.d - target_d) > half_band:
                continue
            half_sum = 0.5 * (ego_len + max(po.obstacle.length, 0.8))
            is_static_or_slow = abs(po.lon_speed) < 1.2
            if po.rel_s >= 0.0:
                gap = po.rel_s - half_sum
                req_front = max(1.8, 0.28 * speed + 1.1) if is_static_or_slow else max(3.2, 0.45 * speed + 2.0)
                if gap < req_front:
                    return False
                closing = speed - po.lon_speed
                if closing > 0.2 and (gap / closing) < (1.1 if is_static_or_slow else 1.45):
                    return False
            else:
                gap = (-po.rel_s) - half_sum
                req_rear = max(1.6, 0.25 * speed + 0.9) if is_static_or_slow else max(3.4, 0.55 * max(speed, po.lon_speed) + 2.0)
                if gap < req_rear:
                    return False
                closing = po.lon_speed - speed
                if closing > 0.2 and (gap / closing) < (1.1 if is_static_or_slow else 1.45):
                    return False

        # Verify actual S-curve 2D OBB clearance against all nearby obstacles
        cand = generate_lateral_offset_path(
            base_path=base_lane_path,
            s_start=base_proj_s,
            s_transition=s_trans,
            target_d=self._lc_target_d,
            start_d=base_proj_d,
            s_hold=max(base_lane_path.total_length - base_proj_s, 30.0),
            s_return=None,
            lane_match=None,
        )
        return self._trajectory_obb_clear(cand, s_trans, ego_len, ego_w, obstacles, ego_x, ego_y, min_clearance=0.36)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else self.config.vehicle.width
        dt_eff = max(dt, 1e-3)

        self._init_lane_goal(ego_x, ego_y, ego_yaw, msg)
        if self.route_path is None or len(self.route_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        base_lane_path = (
            self.initial_lane_path
            if self.initial_lane_path is not None and len(self.initial_lane_path) >= 2
            else self.route_path
        )
        base_proj = base_lane_path.project(ego_x, ego_y)
        lane_w = max(lane_match.lane.width, 3.5) if lane_match is not None else 3.5

        rem_to_end = float("inf")
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            rem_to_end = math.hypot(float(ep.x) - ego_x, float(ep.y) - ego_y)

        projected_base = project_obstacles(
            msg.obstacles,
            path=base_lane_path,
            ego_s=base_proj.s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_cur = find_lead_vehicle(projected_base, ego_speed=speed, ego_length=ego_len, cfg=self.config.perception)
        rem_lane = max(base_lane_path.total_length - base_proj.s, 12.0)
        cand_s_trans = self._compute_s_transition(speed, rem_lane, rem_to_end, lead_cur.gap if lead_cur else None)

        if self.state == LaneChangeState.WAIT_DASHED:
            self._wait_timer += dt_eff
            crossable = True
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable

            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            dense_ok = False
            if crossable and not gap_status.is_safe:
                tight_situation = (
                    self._wait_timer >= 0.70
                    or rem_to_end <= 34.0
                    or (lead_cur is not None and lead_cur.gap <= 15.0)
                )
                if tight_situation:
                    dense_ok = self._dense_gap_is_safe(
                        projected_base,
                        speed,
                        lane_w,
                        ego_len,
                        ego_w,
                        base_lane_path,
                        base_proj.s,
                        base_proj.d,
                        cand_s_trans,
                        msg.obstacles,
                        ego_x,
                        ego_y,
                    )
            if crossable and (gap_status.is_safe or dense_ok):
                self._planned_s_trans = cand_s_trans
                self.state = LaneChangeState.SIGNAL_PREP
                self._signal_timer = 0.0

        elif self.state == LaneChangeState.SIGNAL_PREP:
            self._signal_timer += dt_eff
            crossable = True
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable
            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            still_ok = gap_status.is_safe or self._dense_gap_is_safe(
                projected_base,
                speed,
                lane_w,
                ego_len,
                ego_w,
                base_lane_path,
                base_proj.s,
                base_proj.d,
                self._planned_s_trans,
                msg.obstacles,
                ego_x,
                ego_y,
            )
            prep_dur = 0.14 if (rem_to_end <= 26.0 or self._wait_timer >= 0.70) else 0.20
            if not crossable or not still_ok:
                self.state = LaneChangeState.WAIT_DASHED
                self._signal_timer = 0.0
            elif self._signal_timer >= prep_dur:
                s_trans = self._compute_s_transition(speed, rem_lane, rem_to_end, lead_cur.gap if lead_cur else None)
                self._planned_s_trans = s_trans
                self.active_lc_path = generate_lateral_offset_path(
                    base_path=base_lane_path,
                    s_start=base_proj.s,
                    s_transition=s_trans,
                    target_d=self._lc_target_d,
                    start_d=base_proj.d,
                    s_hold=max(base_lane_path.total_length - base_proj.s, 40.0),
                    s_return=None,
                    lane_match=None,
                )
                self._lc_end_s = base_proj.s + s_trans
                self.lat_ctrl.reset(keep_calibration=True)
                self.state = LaneChangeState.CHANGING
                logger.info(
                    "ContinuousLaneChange: SIGNAL_PREP -> CHANGING (dir=%+d, target_d=%.2f, s_trans=%.1f, rem_end=%.1f)",
                    self._lc_direction,
                    self._lc_target_d,
                    s_trans,
                    rem_to_end,
                )

        elif self.state == LaneChangeState.CHANGING:
            reached_target_lane = (
                abs(base_proj.d - self._lc_target_d) < 0.40
                or base_proj.s >= self._lc_end_s + 2.0
            )
            if reached_target_lane:
                self.state = LaneChangeState.FOLLOW_TARGET
                self.lat_ctrl.reset(keep_calibration=True)
                logger.info("ContinuousLaneChange: CHANGING -> FOLLOW_TARGET (d=%.2f, target_d=%.2f)", base_proj.d, self._lc_target_d)

        if self.state in (LaneChangeState.WAIT_DASHED, LaneChangeState.SIGNAL_PREP):
            track_path = base_lane_path
            guard_match = lane_match
        elif self.state == LaneChangeState.CHANGING and self.active_lc_path is not None:
            track_path = self.active_lc_path
            guard_match = None
        else:
            if self.target_lane_path is not None and len(self.target_lane_path) >= 2:
                track_path = self.target_lane_path
            elif self.active_lc_path is not None and len(self.active_lc_path) >= 2:
                track_path = self.active_lc_path
            else:
                track_path = self.route_path
            guard_match = lane_match

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=track_path,
            dt=dt,
            lane_match=guard_match,
        )
        ego_s = lat_out.path_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=track_path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        max_curv = track_path.max_abs_curvature_ahead(ego_s, min(ego_s + 28.0, track_path.total_length))
        _, _, _, _, _, path_slope = track_path.sample_at_s(ego_s)

        projected_track = project_obstacles(
            msg.obstacles,
            path=track_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_lat_margin = 1.15 if self.state == LaneChangeState.CHANGING else None
        lead = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=ego_len,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )

        speed_limit = self._active_speed_limit
        if self.state == LaneChangeState.CHANGING:
            lc_cap = 5.0 if self._planned_s_trans < 11.5 else 11.5
            speed_limit = min(speed_limit, lc_cap) if speed_limit is not None else lc_cap
        elif self.state in (LaneChangeState.WAIT_DASHED, LaneChangeState.SIGNAL_PREP):
            # Active gap seeking: moderate speed when approaching tight checkpoint so we slide cleanly into gaps
            if rem_to_end <= 30.0 or self._wait_timer >= 0.70:
                seek_cap = 3.8
                speed_limit = min(speed_limit, seek_cap) if speed_limit is not None else seek_cap

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            slope_rad=path_slope,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
        )

        blinker_active = self.state in (LaneChangeState.SIGNAL_PREP, LaneChangeState.CHANGING)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=blinker_active and self._lc_direction > 0,
            right_blinker_on=blinker_active and self._lc_direction < 0,
        )


class ContinuousEmergencyStopController(EmergencyStopController):
    """Continuous-scene EmergencyStopController with non-sawtooth ABS & high-speed entry margin."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._ensure_path(msg)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )

        lead_dist = None
        lead_speed = None
        stop_distance = None
        speed_limit = self.config.vehicle.max_speed_mps

        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

            if lead is not None:
                obs = lead.obstacle
                center_dist = math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y)
                lead_len = float(obs.length) if obs.length > 0.5 else self.config.vehicle.length
                safe_center_target = max(self.TARGET_CENTER_DIST, 0.5 * (ego_len + lead_len) + 0.30)

                if lead.lead_speed <= 0.45 or (lead.lead_speed < 2.0 and center_dist < 22.0):
                    self._lead_stopped = True
                elif lead.lead_speed >= 1.8 and center_dist > 8.5:
                    self._lead_stopped = False
                    self._locked_hold = False

                if self._lead_stopped:
                    remaining = min(center_dist - safe_center_target, lead.gap - 0.30)
                    stop_distance = max(0.0, remaining)
                    if (
                        (remaining <= self.config.longitudinal.precision_stop_tol and abs(speed) <= 0.10)
                        or remaining <= 0.0
                        or lead.gap <= 0.30
                    ):
                        self._locked_hold = True
                else:
                    lead_dist = lead.gap
                    lead_speed = lead.lead_speed
                    if lead.gap < 28.0:
                        speed_limit = min(speed_limit, max(lead.lead_speed + 2.5, 10.5))

        s_end = min(lat_out.path_s + max(18.0, 1.8 * abs(speed)), path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_distance,
            slope_rad=slope_rad,
            force_hold=self._locked_hold,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
        )

        steering = 0.0 if (lon_out.state == LongitudinalState.HOLD and abs(speed) < 0.1) else lat_out.steering
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=steering,
            gear=lon_out.gear,
        )


# Ordered from MOST SPECIFIC to MOST GENERAL so compound names always match the exact controller!
_ELEMENT_MATCH_RULES: tuple[tuple[tuple[str, ...], Type[BaseSceneController]], ...] = (
    # Special continuous-only & compound slope / parking / intersection names first
    (("上下坡跟车", "slope_follow", "slopefollow"), SlopeFollowStopController),
    (("斜坡泊车", "slope_bay", "slopebay", "e24"), SlopeBayParkingController),
    (("上下坡驻车", "上下坡", "slope_park", "slopepark", "e16"), SlopeParkingController),
    (("绿灯禁行", "green_no_entry", "greennoentry", "e25"), GreenNoEntryController),
    (("无保护左转", "unprotected_left", "e19"), UnprotectedLeftController),
    (("有行人右转", "行人右转", "pedestrian_right", "e20"), PedestrianRightController),
    (("异形车道泊车", "异形泊车", "irregular_park", "e23"), IrregularParkingController),
    (("垂直车道泊车", "垂直泊车", "vertical_park", "e21"), VerticalParkingController),
    (("平行车道泊车", "平行泊车", "侧方泊车", "parallel_park", "e22"), ParallelParkingController),
    (("复杂路况超车", "复杂超车", "complex_overtake", "e15"), ComplexOvertakeController),
    (("左侧车道超车", "左侧超车", "left_overtake", "e14"), LeftOvertakeController),
    (("车辆紧急停止", "紧急停止", "急停", "emergency_stop", "e04"), EmergencyStopController),
    (("连续环形转弯", "环形转弯", "circular_turn", "e08"), CircularTurnController),
    (("连续转弯", "continuous_turn", "e07"), ContinuousTurnController),
    (("直角转弯", "right_angle", "e05"), RightAngleTurnController),
    (("u型弯", "u_turn", "uturn", "掉头", "e06"), UTurnController),
    (("丁字路口", "t_junction", "tjunction", "e17"), TJunctionController),
    (("十字路口", "crossroad", "e18"), CrossroadController),
    (("环岛", "roundabout", "e13"), RoundaboutController),
    (("辅路", "auxiliary", "e12"), AuxiliaryRoadController),
    (("匝道", "ramp", "e10"), RampController),
    (("车辆汇入", "汇入", "merge_in", "e26"), MergeInController),
    (("车辆切出", "切出", "局部路径规划", "cut_out", "e27"), CutOutController),
    (("车辆变道", "变道", "lane_change", "e11"), LaneChangeController),
    (("限速行驶", "限速", "speed_limit", "e09"), SpeedLimitController),
    (("车辆跟随", "跟车", "follow", "e03"), FollowController),
    (("车辆停止", "定点停止", "stop", "e02"), StopController),
    (("车辆直行", "直行", "straight", "e01"), StraightController),
)

# Continuous-mode subclass overrides (all are subclasses of their element controller so isinstance() holds!)
_CONTINUOUS_OVERRIDES: dict[Type[BaseSceneController], Type[BaseSceneController]] = {
    CrossroadController: ContinuousCrossroadController,
    LaneChangeController: ContinuousLaneChangeController,
    EmergencyStopController: ContinuousEmergencyStopController,
}

_PARKING_ELEMENT_CLASSES = (
    VerticalParkingController,
    ParallelParkingController,
    IrregularParkingController,
    SlopeBayParkingController,
)


def resolve_element_controller_cls(sub_scene_name: str) -> Type[BaseSceneController]:
    """Resolve a MetaCar `sub_scene_name` (Chinese or English) to its matching element controller class."""
    norm = (sub_scene_name or "").strip().lower().replace(" ", "")
    for keywords, cls in _ELEMENT_MATCH_RULES:
        for kw in keywords:
            if kw in norm:
                return cls
    logger.warning("Unknown continuous sub_scene_name='%s'; falling back to StraightController.", sub_scene_name)
    return StraightController


def _get_lon_ctrl(ctrl: BaseSceneController | None) -> LongitudinalController | None:
    if ctrl is None:
        return None
    for attr in ("lon_ctrl", "lon"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LongitudinalController):
            return val
    return None


def _get_lat_ctrl(ctrl: BaseSceneController | None) -> LateralController | None:
    if ctrl is None:
        return None
    for attr in ("lat_ctrl", "lat"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LateralController):
            return val
    return None


def _upgrade_lon_ctrl_to_robust(ctrl: BaseSceneController) -> None:
    """Upgrade a sub-scene controller's LongitudinalController instance to RobustLongitudinalController."""
    for attr in ("lon_ctrl", "lon"):
        cur = getattr(ctrl, attr, None)
        if isinstance(cur, LongitudinalController) and not isinstance(cur, RobustLongitudinalController):
            rob = RobustLongitudinalController(cur.vcfg, cur.cfg)
            rob.copy_full_state_from(cur)
            setattr(ctrl, attr, rob)
    parking = getattr(ctrl, "parking", None)
    if parking is not None:
        for pattr in ("lon_ctrl", "lon"):
            pcur = getattr(parking, pattr, None)
            if isinstance(pcur, LongitudinalController) and not isinstance(pcur, RobustLongitudinalController):
                prob = RobustLongitudinalController(pcur.vcfg, pcur.cfg)
                prob.copy_full_state_from(pcur)
                setattr(parking, pattr, prob)


def _transfer_plant_and_calibration(
    old_ctrl: BaseSceneController | None,
    new_ctrl: BaseSceneController,
) -> None:
    """Copy FULL learned TC/ABS/STM/gear state & lateral yaw calibration seamlessly across sub-scenes."""
    old_lon = _get_lon_ctrl(old_ctrl)
    new_lon = _get_lon_ctrl(new_ctrl)
    if old_lon is not None and new_lon is not None:
        if isinstance(new_lon, RobustLongitudinalController):
            new_lon.copy_full_state_from(old_lon)
        else:
            new_lon.copy_plant_identification_from(old_lon)
            for attr in (
                "_in_high_gear",
                "_ever_in_high_gear",
                "_prev_speed",
                "_prev_throttle",
                "_prev_brake",
                "_estimated_accel",
                "_inst_accel",
                "_prev_inst_accel",
                "_accel_throttle_cmd",
            ):
                if hasattr(old_lon, attr) and hasattr(new_lon, attr):
                    setattr(new_lon, attr, getattr(old_lon, attr))

    # Also propagate plant-ID to ParkingController's internal lon_ctrl if present
    parking = getattr(new_ctrl, "parking", None)
    if old_lon is not None and parking is not None:
        for pattr in ("lon_ctrl", "lon"):
            plon = getattr(parking, pattr, None)
            if isinstance(plon, RobustLongitudinalController):
                plon.copy_full_state_from(old_lon)
            elif isinstance(plon, LongitudinalController):
                plon.copy_plant_identification_from(old_lon)

    old_lat = _get_lat_ctrl(old_ctrl)
    new_lat = _get_lat_ctrl(new_ctrl)
    if old_lat is not None and new_lat is not None:
        for attr in ("_yaw_sign", "_yaw_offset", "_calibrated", "_prev_steering"):
            if hasattr(old_lat, attr) and hasattr(new_lat, attr):
                setattr(new_lat, attr, getattr(old_lat, attr))


class ContinuousSceneController(BaseSceneController):
    """Unified controller for Continuous Scenarios 1~5 dispatching dynamically to e01~e27."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or CoreConfig())
        self._active_name: str = ""
        self._active_ctrl: BaseSceneController | None = None
        self._prev_ego_xy: tuple[float, float] | None = None
        self._prev_used_time: float | None = None
        self._prev_steer_out: float = 0.0

    @property
    def active_controller(self) -> BaseSceneController | None:
        return self._active_ctrl

    @property
    def active_sub_scene(self) -> str:
        return self._active_name

    def _activate_sub_scene(self, sub_scene_name: str, reason: str = "switch") -> None:
        base_cls = resolve_element_controller_cls(sub_scene_name)
        eff_cls = _CONTINUOUS_OVERRIDES.get(base_cls, base_cls)
        new_ctrl = eff_cls()
        _upgrade_lon_ctrl_to_robust(new_ctrl)
        if self.static_data is not None:
            new_ctrl.on_start(self.static_data)
            _upgrade_lon_ctrl_to_robust(new_ctrl)
        _transfer_plant_and_calibration(self._active_ctrl, new_ctrl)
        logger.info(
            "ContinuousDispatcher [%s]: '%s' -> %s (full TC/ABS/STM state transferred)",
            reason,
            sub_scene_name,
            eff_cls.__name__,
        )
        self._active_name = sub_scene_name
        self._active_ctrl = new_ctrl
        # Reset per-sub-scene used_time tracker so switching to a new sub-scene whose timer starts at 0.0
        # never falsely triggers `[auto_restart_detected]` on frame 0!
        self._prev_used_time = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._active_name = ""
        self._active_ctrl = None
        self._prev_ego_xy = None
        self._prev_used_time = None
        self._prev_steer_out = 0.0

        if static_data.sub_scenes:
            first_name = static_data.sub_scenes[0].name
            logger.info(
                "ContinuousScene static sub_scenes (%d): %s",
                len(static_data.sub_scenes),
                [s.name for s in static_data.sub_scenes],
            )
            self._activate_sub_scene(first_name, reason="start")
        else:
            self._activate_sub_scene("车辆直行", reason="default")

    def on_sub_scene_change(self, old_name: str, new_name: str) -> None:
        if new_name and new_name != self._active_name:
            self._activate_sub_scene(new_name, reason=f"change:{old_name}->{new_name}")

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        sub_name = msg.scene_status.sub_scene_name if msg.scene_status else ""
        if sub_name and (self._active_ctrl is None or sub_name != self._active_name):
            self._activate_sub_scene(sub_name, reason="msg_sync")

        # Detect sub-scene restart / teleport (ego jumped > 8 m in one frame or used_time reset backwards)
        pose = msg.pose_gnss
        ego_xy = (float(pose.pos_x), float(pose.pos_y))
        used_t = float(msg.scene_status.used_time) if msg.scene_status else 0.0
        restarted = False
        if self._prev_ego_xy is not None:
            jump = math.hypot(ego_xy[0] - self._prev_ego_xy[0], ego_xy[1] - self._prev_ego_xy[1])
            if jump > 8.0 and sub_name == self._active_name:
                restarted = True
        if self._prev_used_time is not None and used_t + 1.0 < self._prev_used_time and sub_name == self._active_name:
            restarted = True

        self._prev_ego_xy = ego_xy
        self._prev_used_time = used_t

        if restarted and self._active_name:
            self._activate_sub_scene(self._active_name, reason="auto_restart_detected")
            self._prev_used_time = used_t

        assert self._active_ctrl is not None
        res = self._active_ctrl.step(msg, frames, dt)
        vc = res[0] if isinstance(res, tuple) else res

        # High-speed steering slew guard on non-parking elements to prevent -5.2 m/s^2 tire-scrub spikes
        speed = abs(float(msg.main_vehicle.speed))
        dt_eff = max(dt, 1e-3)
        if speed > 5.0 and not isinstance(self._active_ctrl, _PARKING_ELEMENT_CLASSES):
            max_ds = (2.2 if speed > 6.0 else 3.0) * dt_eff
            vc.steering = clamp(vc.steering, self._prev_steer_out - max_ds, self._prev_steer_out + max_ds)
        self._prev_steer_out = float(vc.steering)

        if vc.throttle > 0.0 and vc.brake > 0.0:
            vc.throttle = 0.0
        return vc


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(ContinuousSceneController()).run()


if __name__ == "__main__":
    main()
