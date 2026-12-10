"""Element 17: Unsignalized T-Junction Navigation (丁字路口通行).

Navigates an unsignalized T-junction with cross and oncoming traffic by running
2D predictive conflict detection (closest point of approach over a 4.5 s horizon),
yielding smoothly before conflict zones with debounce hysteresis, signaling turns,
and accelerating cleanly once clear.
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
    angle_diff,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    match_ego_to_lane,
    parse_speed_limit_signs,
    project_obstacles,
)
from core.perception import VEHICLE_OBSTACLE_TYPES, VULNERABLE_OBSTACLE_TYPES

logger = logging.getLogger(__name__)


def _build_t_junction_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.48
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.lane_border_margin = 0.30
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.longitudinal.comfort_decel = 1.8
    return cfg


class TJunctionController(BaseSceneController):
    """Scene controller for Element 17: Unsignalized T-Junction."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_t_junction_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.ref_path: ReferencePath | None = None
        self._traj_sig: tuple[int, float, float, float, float] | None = None
        self._active_speed_limit: float | None = None
        self._yielding: bool = False
        self._clear_timer: float = 0.0
        self._yield_stop_s: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self._traj_sig = None
        self._active_speed_limit = None
        self._yielding = False
        self._clear_timer = 0.0
        self._yield_stop_s = None

    def _refresh_reference_path(self, msg: SimCarMsg) -> ReferencePath:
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

    def _predict_junction_conflict_stop(
        self,
        obstacles: list[ObstacleInfo],
        path: ReferencePath,
        ego_s: float,
        ego_x: float,
        ego_y: float,
        ego_speed: float,
    ) -> float | None:
        """Predict 2D trajectory conflicts with cross/oncoming traffic over a 4.5 s horizon.

        Returns a safe stop distance (meters) before the conflict point, or None if clear.
        """
        v_eval = max(ego_speed, 4.5)  # Evaluate as if proceeding at >= 4.5 m/s
        horizon = 4.5
        step_dt = 0.25
        n_steps = int(horizon / step_dt)

        best_stop_dist: float | None = None
        for obs in obstacles:
            is_veh = obs.type in VEHICLE_OBSTACLE_TYPES
            is_vru = obs.type in VULNERABLE_OBSTACLE_TYPES
            if not (is_veh or is_vru):
                continue

            dist_now = math.hypot(obs.pos_x - ego_x, obs.pos_y - ego_y)
            if dist_now > 55.0:
                continue

            obs_speed = math.hypot(obs.vel_x, obs.vel_y)
            if obs_speed < 0.3 and dist_now > 15.0:
                continue

            # Filter out vehicles moving in the exact same direction directly behind ego
            obs_proj = path.project(obs.pos_x, obs.pos_y)
            obs_heading = math.atan2(obs.vel_y, obs.vel_x) if obs_speed > 0.3 else metacar_ori_z_to_yaw(obs.ori_z)
            hdg_diff = abs(angle_diff(obs_heading, obs_proj.heading))
            if obs_proj.s < ego_s - 2.0 and hdg_diff < math.radians(25.0):
                continue

            safety_radius = (
                0.5 * (self.config.vehicle.length + max(obs.length, 4.2)) + 1.8
                if is_veh
                else 0.5 * self.config.vehicle.length + 2.2
            )

            for k in range(1, n_steps + 1):
                t = k * step_dt
                s_ego_t = min(ego_s + v_eval * t, path.total_length)
                ex_t, ey_t, _, _, _, _ = path.sample_at_s(s_ego_t)
                ox_t = obs.pos_x + obs.vel_x * t
                oy_t = obs.pos_y + obs.vel_y * t

                if math.hypot(ex_t - ox_t, ey_t - oy_t) < safety_radius:
                    # Stop safely before the predicted conflict arc-length
                    conflict_s = s_ego_t
                    stop_d = max(0.0, conflict_s - ego_s - safety_radius - 2.5)
                    if best_stop_dist is None or stop_d < best_stop_dist:
                        best_stop_dist = stop_d
                    break

        return best_stop_dist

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
        _, _, _, h_now, _, path_slope = path.sample_at_s(ego_s)
        _, _, _, h_ahead, _, _ = path.sample_at_s(min(ego_s + 26.0, path.total_length))
        turn_delta = angle_diff(h_ahead, h_now)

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

        # Predictive cross/oncoming conflict detection with hysteresis debounce
        conflict_stop = self._predict_junction_conflict_stop(
            msg.obstacles,
            path=path,
            ego_s=ego_s,
            ego_x=ego_x,
            ego_y=ego_y,
            ego_speed=speed,
        )
        if conflict_stop is not None:
            self._yielding = True
            self._clear_timer = 0.0
            self._yield_stop_s = ego_s + conflict_stop
        elif self._yielding:
            self._clear_timer += dt_eff
            if self._clear_timer >= 0.45:
                self._yielding = False
                self._yield_stop_s = None

        stop_dist: float | None = None
        if self._yielding and self._yield_stop_s is not None:
            stop_dist = max(0.0, self._yield_stop_s - ego_s)
        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * self.config.vehicle.length - 2.5)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        # Moderate approach speed near sharp T-junction turn for safe yielding
        speed_limit = self._active_speed_limit
        if lookahead_curv > 0.030:
            junc_cap = 9.0
            speed_limit = min(speed_limit, junc_cap) if speed_limit is not None else junc_cap

        force_hold = self._yielding and stop_dist is not None and stop_dist <= 0.35 and speed <= 0.25

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=lookahead_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            force_hold=force_hold,
        )

        left_blinker = turn_delta > math.radians(22.0)
        right_blinker = turn_delta < -math.radians(22.0)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=left_blinker,
            right_blinker_on=right_blinker,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(TJunctionController()).run()


if __name__ == "__main__":
    main()
