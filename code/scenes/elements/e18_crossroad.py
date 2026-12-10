"""Element 18: Signalized Crossroad Navigation (十字路口通行).

Navigates a signalized four-way intersection with other traffic participants:
- Infers turn intent (left / right / straight) from the planned route.
- Uses `evaluate_traffic_light` to stop strictly inside the 0~3 m stop zone on
  red/yellow lights or blocked green intersections (green-light-no-entry).
- Runs 2D predictive conflict checks against cross/oncoming vehicles and VRUs
  inside the intersection.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import CameraFrame, ObstacleInfo, SceneStaticData, SimCarMsg, VehicleControl

from core import (
    BaseSceneController,
    CoreConfig,
    LateralController,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    TrafficLightMonitor,
    angle_diff,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    evaluate_traffic_light,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    match_ego_to_lane,
    obstacle_world_velocity,
    parse_speed_limit_signs,
    project_obstacles,
)
from core.perception import VEHICLE_OBSTACLE_TYPES, VULNERABLE_OBSTACLE_TYPES

logger = logging.getLogger(__name__)


def _build_crossroad_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.48
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.lane_border_margin = 0.30
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.longitudinal.comfort_decel = 1.8
    cfg.longitudinal.precision_stop_enter_dist = 10.0
    cfg.longitudinal.precision_stop_tol = 0.15
    # Center the target stop point inside the required 0~3 m red-light stop zone
    cfg.perception.red_light_stop_target_dist = 1.4
    cfg.perception.yellow_stop_time_threshold = 2.5
    return cfg


class CrossroadController(BaseSceneController):
    """Scene controller for Element 18: Signalized Crossroad."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_crossroad_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.ref_path: ReferencePath | None = None
        self._traj_sig: tuple[int, float, float, float, float] | None = None
        self._active_speed_limit: float | None = None
        self._conflict_yielding: bool = False
        self._conflict_clear_timer: float = 0.0
        self._conflict_stop_s: float | None = None
        self._tl_monitor = TrafficLightMonitor(allow_synced_circular=False, only_first_light=True)
        self._last_log_state: str = ""

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self._traj_sig = None
        self._active_speed_limit = None
        self._conflict_yielding = False
        self._conflict_clear_timer = 0.0
        self._conflict_stop_s = None
        self._tl_monitor.reset()
        self._last_log_state = ""

    def _refresh_reference_path(self, msg: SimCarMsg) -> ReferencePath:
        # Keep the full static_data.route once loaded so short dynamic msg.trajectory
        # snippets do not truncate lookahead or destabilize stop-line arc-length tracking.
        if self.ref_path is not None and len(self.ref_path) >= 5:
            pose = msg.pose_gnss
            if self.ref_path.project(float(pose.pos_x), float(pose.pos_y)).distance <= 12.0:
                return self.ref_path
        if msg.trajectory and len(msg.trajectory) >= 2:
            p0 = msg.trajectory[0]
            p1 = msg.trajectory[-1]
            sig = (len(msg.trajectory), round(p0.x, 2), round(p0.y, 2), round(p1.x, 2), round(p1.y, 2))
            if sig != self._traj_sig or self.ref_path is None:
                self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
                self._traj_sig = sig
        elif self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
        return self.ref_path

    @staticmethod
    def _infer_turn_intent(path: ReferencePath, ego_s: float) -> str:
        """Infer straight / left / right turn intent across the upcoming intersection."""
        _, _, _, h0, _, _ = path.sample_at_s(ego_s)
        _, _, _, h1, _, _ = path.sample_at_s(min(ego_s + 38.0, path.total_length))
        dh = angle_diff(h1, h0)
        if dh > math.radians(28.0):
            return "left"
        if dh < -math.radians(28.0):
            return "right"
        return "straight"

    def _predict_intersection_conflict_stop(
        self,
        obstacles: list[ObstacleInfo],
        path: ReferencePath,
        ego_s: float,
        ego_x: float,
        ego_y: float,
        ego_speed: float,
    ) -> float | None:
        """Detect cross/oncoming vehicle or VRU conflicts inside the crossroad."""
        v_eval = max(ego_speed, 4.5)
        horizon = 4.0
        step_dt = 0.25
        n_steps = int(horizon / step_dt)

        best_stop: float | None = None
        for obs in obstacles:
            is_veh = obs.type in VEHICLE_OBSTACLE_TYPES
            is_vru = obs.type in VULNERABLE_OBSTACLE_TYPES
            if not (is_veh or is_vru):
                continue

            dist_now = math.hypot(obs.pos_x - ego_x, obs.pos_y - ego_y)
            if dist_now > 50.0:
                continue

            obs_speed = math.hypot(obs.vel_x, obs.vel_y)
            if obs_speed < 0.3 and dist_now > 14.0:
                continue

            obs_proj = path.project(obs.pos_x, obs.pos_y)
            vx_w, vy_w = obstacle_world_velocity(obs)
            obs_heading = math.atan2(vy_w, vx_w) if obs_speed > 0.3 else metacar_ori_z_to_yaw(obs.ori_z)
            hdg_diff = abs(angle_diff(obs_heading, obs_proj.heading))
            # Same-lane ahead vehicles are handled by find_lead_vehicle; skip vehicles behind going same direction
            if hdg_diff < math.radians(25.0):
                continue

            safety_radius = (
                0.5 * (self.config.vehicle.length + max(obs.length, 4.2)) + 1.6
                if is_veh
                else 0.5 * self.config.vehicle.length + 2.2
            )

            for k in range(1, n_steps + 1):
                t = k * step_dt
                s_ego_t = min(ego_s + v_eval * t, path.total_length)
                ex_t, ey_t, _, _, _, _ = path.sample_at_s(s_ego_t)
                ox_t = obs.pos_x + vx_w * t
                oy_t = obs.pos_y + vy_w * t

                if math.hypot(ex_t - ox_t, ey_t - oy_t) < safety_radius:
                    stop_d = max(0.0, s_ego_t - ego_s - safety_radius - 2.2)
                    if best_stop is None or stop_d < best_stop:
                        best_stop = stop_d
                    break

        return best_stop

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
            ego_length=self.config.vehicle.length,
        )
        lead = find_lead_vehicle(
            projected,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
        )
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
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
        )

        # Combine traffic light stop, VRU stop, and cross/oncoming conflict stop
        stop_dist: float | None = None
        if tl_decision.should_stop and tl_decision.stop_distance is not None:
            stop_dist = tl_decision.stop_distance

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * self.config.vehicle.length - 2.5)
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
            (tl_decision.should_stop and tl_decision.stop_distance is not None and tl_decision.stop_distance <= 0.25 and speed <= 0.20)
            or (self._conflict_yielding and stop_dist is not None and stop_dist <= 0.35 and speed <= 0.20)
        )

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self._active_speed_limit,
            max_abs_curvature=lookahead_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            force_hold=force_hold,
        )

        state_sig = f"{turn_intent}|{tl_decision.reason}|{tl_decision.light_state}|c={self._conflict_yielding}"
        if state_sig != self._last_log_state:
            logger.info(
                "Crossroad intent=%s tl=%s(%s, rem=%s, sl_s=%s) stop_dist=%s ego_s=%.1f",
                turn_intent,
                tl_decision.reason,
                tl_decision.light_state.name if tl_decision.light_state else "None",
                f"{tl_decision.remaining_time:.1f}" if tl_decision.remaining_time is not None else "-",
                f"{tl_decision.stop_line_s:.1f}" if tl_decision.stop_line_s is not None else "-",
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(CrossroadController()).run()


if __name__ == "__main__":
    main()
