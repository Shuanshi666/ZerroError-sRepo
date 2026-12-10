"""Element 09: Speed-limit driving (限速行驶).

Scoring requirements:
- Complete within 200 s without crossing lane lines (line crossing deducts 20 pts).
- Recognize SPEED_LIMIT_SIGN obstacles via extra_info (e.g., 'SpeedLimit|20').
- Overspeed deducts 20 * (v_max - v_limit): decelerate ahead of lower-limit signs
  and only accelerate after passing higher-limit signs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metacar import CameraFrame, ObstacleType, SceneStaticData, SimCarMsg, VehicleControl

from core import (
    BaseSceneController,
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    VehicleConfig,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    match_ego_to_lane,
    parse_speed_limit_signs,
    parse_speed_limit_text,
    project_obstacles,
)


def build_config() -> CoreConfig:
    """Create tuned configuration for zero-overspeed sign-aware driving."""
    return CoreConfig(
        vehicle=VehicleConfig(
            max_speed_mps=60.0 / 3.6,
            default_cruise_margin_mps=0.9,  # ~3.2 km/h safety margin below posted limit
        ),
        lateral=LateralConfig(
            k_lookahead=0.55,
            min_lookahead=3.6,
            max_lookahead=20.0,
            lane_border_margin=0.22,
            border_repulsion_gain=0.25,
        ),
        longitudinal=LongitudinalConfig(
            max_accel_target=3.0,
            accel_guard_start=2.2,
            accel_guard_hard=3.2,
            comfort_decel=1.8,
            max_lat_accel=2.0,
        ),
    )


class SpeedLimitController(BaseSceneController):
    """Predictive speed-limit controller with proactive pre-sign braking."""

    PRE_BRAKE_DECEL = 1.8  # m/s^2 comfortable pre-sign deceleration for zero overspeed
    PRE_BRAKE_BUFFER_M = 8.0  # meters before sign to finish decelerating
    SIGN_LOOKAHEAD_M = 90.0

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or build_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._active_limit_mps: float = self.config.vehicle.max_speed_mps
        self._last_passed_sign_s: float = -1e9

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(static_data=static_data, spacing=0.5, smooth_window=5)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self._active_limit_mps = self.config.vehicle.max_speed_mps
        self._last_passed_sign_s = -1e9

    def _ensure_path(self, msg: SimCarMsg) -> ReferencePath:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(
                msg=msg,
                static_data=self.static_data,
                spacing=0.5,
                smooth_window=5,
            )
        return self.ref_path

    def _resolve_speed_limit(
        self,
        msg: SimCarMsg,
        path: ReferencePath,
        ego_s: float,
        ego_speed: float,
    ) -> float:
        """Update active posted limit and proactively lower target before upcoming slower signs."""
        if not msg.obstacles:
            return self._active_limit_mps

        if len(path) < 2:
            parsed = parse_speed_limit_signs(msg.obstacles)
            if parsed is not None:
                self._active_limit_mps = parsed
            return self._active_limit_mps

        margin = self.config.vehicle.default_cruise_margin_mps
        effective_limit = self._active_limit_mps

        # Track most recently passed sign (rel_s <= 0.5 m) and upcoming slower signs
        for obs in msg.obstacles:
            if obs.type not in (ObstacleType.SPEED_LIMIT_SIGN, ObstacleType.TRAFFIC_SIGN):
                continue
            kmh = parse_speed_limit_text(obs.extra_info)
            if kmh is None:
                continue
            limit_mps = kmh / 3.6
            proj = path.project(float(obs.pos_x), float(obs.pos_y))
            rel_s = proj.s - ego_s

            # Passed sign updates the active zone speed limit
            if -35.0 <= rel_s <= 0.5 and proj.s >= self._last_passed_sign_s - 1.0:
                self._last_passed_sign_s = proj.s
                self._active_limit_mps = limit_mps
                effective_limit = min(effective_limit, limit_mps)
            # Upcoming lower speed limit: brake early so v <= v_limit before crossing sign
            elif 0.5 < rel_s <= self.SIGN_LOOKAHEAD_M and limit_mps < effective_limit:
                v_target = max(0.0, limit_mps - margin)
                d_brake = (
                    max(0.0, ego_speed * ego_speed - v_target * v_target)
                    / (2.0 * self.PRE_BRAKE_DECEL)
                    + self.PRE_BRAKE_BUFFER_M
                )
                if rel_s <= d_brake:
                    effective_limit = min(effective_limit, limit_mps)

        # Cross-check with core parser when no passed sign has been recorded yet
        if self._last_passed_sign_s < -1e8:
            fallback = parse_speed_limit_signs(
                msg.obstacles,
                path=path,
                ego_s=ego_s,
                lookahead=30.0,
                lookbehind=20.0,
            )
            if fallback is not None and fallback < effective_limit:
                effective_limit = fallback

        return effective_limit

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

        speed_limit_mps = self._resolve_speed_limit(msg, path, lat_out.path_s, abs(speed))

        lead_dist = None
        lead_speed = None
        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed

        s_end = min(lat_out.path_s + max(20.0, 2.0 * abs(speed)), path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit_mps,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            slope_rad=slope_rad,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(SpeedLimitController()).run()


if __name__ == "__main__":
    main()
