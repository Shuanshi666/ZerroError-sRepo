"""Element 16: Uphill/Downhill Slope Spot Parking (上下坡驻车).

Executes precision spot stopping on a 15-degree uphill or downhill slope using
`pose_gnss` pitch angle fused with path grade for gravity feedforward, targeting
<= 0.10 m stopping error (strictly inside the 0.20 m zero-penalty threshold) and
holding zero velocity/acceleration for >= 5.2 s without rollback or creep.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import CameraFrame, SceneStaticData, SimCarMsg, VehicleControl

from core import (
    BaseSceneController,
    CoreConfig,
    LateralController,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    clamp,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    match_ego_to_lane,
    parse_speed_limit_signs,
    project_obstacles,
    wrap_angle,
)

logger = logging.getLogger(__name__)


def _build_slope_parking_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 50.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.50
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.lane_border_margin = 0.30

    # Precision slope stopping & anti-rollback parameters
    cfg.longitudinal.comfort_decel = 1.8
    cfg.longitudinal.precision_stop_enter_dist = 14.0
    cfg.longitudinal.precision_stop_tol = 0.07
    cfg.longitudinal.precision_stop_speed_tol = 0.05
    cfg.longitudinal.hold_duration_sec = 5.3
    cfg.longitudinal.hold_brake_flat = 0.55
    cfg.longitudinal.hold_brake_slope_extra = 0.45  # Up to 1.00 brake on 15 deg slope
    cfg.longitudinal.slope_throttle_gain = 0.14
    cfg.longitudinal.slope_brake_gain = 0.14
    return cfg


class SlopeParkingController(BaseSceneController):
    """Scene controller for Element 16: Uphill/Downhill Slope Spot Parking."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_slope_parking_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.ref_path: ReferencePath | None = None
        self._target_stop_s: float | None = None
        self._pitch_sign: float = -1.0  # Calibrated dynamically from path grade / vel_z
        self._pitch_calibrated: bool = False
        self._locked_hold: bool = False
        self._active_speed_limit: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.4, smooth_window=5)
        self._target_stop_s = self._resolve_target_stop_s(self.ref_path, static_data)
        self._pitch_sign = -1.0
        self._pitch_calibrated = False
        self._locked_hold = False
        self._active_speed_limit = None

    @staticmethod
    def _resolve_target_stop_s(path: ReferencePath | None, static_data: SceneStaticData | None) -> float | None:
        if path is None or len(path) < 2:
            return None
        if static_data is not None and static_data.sub_scenes:
            ep = static_data.sub_scenes[0].end_point
            if ep is not None:
                return float(path.project(float(ep.x), float(ep.y)).s)
        return float(path.total_length)

    def _estimate_slope_rad(self, msg: SimCarMsg, path_slope: float, speed: float) -> float:
        """Fuse wrapped `pose_gnss` pitch angle (`ori_y`) with 3D path slope (+ = uphill)."""
        # MetaCar/Unity Euler angles may wrap into [0, 360), e.g., 359.9 deg = -0.1 deg or 345 deg = -15 deg!
        gnss_pitch = wrap_angle(deg_to_rad(float(msg.pose_gnss.ori_y)))
        gnss_valid = abs(gnss_pitch) <= math.radians(32.0)

        # Calibrate pitch sign once when on a clear slope or moving with vertical velocity
        if gnss_valid and abs(gnss_pitch) > math.radians(2.0):
            if abs(path_slope) > math.radians(2.0):
                self._pitch_sign = 1.0 if (gnss_pitch * path_slope) >= 0.0 else -1.0
                self._pitch_calibrated = True
            elif not self._pitch_calibrated and speed > 1.0 and abs(msg.pose_gnss.vel_z) > 0.1:
                vel_slope = math.atan2(float(msg.pose_gnss.vel_z), max(speed, 0.5))
                self._pitch_sign = 1.0 if (gnss_pitch * vel_slope) >= 0.0 else -1.0
                self._pitch_calibrated = True

        signed_gnss_slope = self._pitch_sign * gnss_pitch if gnss_valid else 0.0
        if abs(path_slope) > math.radians(1.5):
            if gnss_valid and abs(signed_gnss_slope) > math.radians(1.5):
                fused = 0.35 * signed_gnss_slope + 0.65 * path_slope
            else:
                fused = path_slope
        elif gnss_valid and abs(signed_gnss_slope) > math.radians(1.5):
            fused = signed_gnss_slope
        else:
            fused = path_slope
        return clamp(fused, -math.radians(22.0), math.radians(22.0))

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.4, smooth_window=5)
            self._target_stop_s = self._resolve_target_stop_s(self.ref_path, self.static_data)
        if self.ref_path is None or len(self.ref_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.8, steering=0.0)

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
            path=self.ref_path,
            dt=dt,
            lane_match=lane_match,
        )
        ego_s = lat_out.path_s

        _, _, _, _, _, path_slope = self.ref_path.sample_at_s(ego_s)
        slope_rad = self._estimate_slope_rad(msg, path_slope, speed)

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=self.ref_path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        target_s = self._target_stop_s if self._target_stop_s is not None else self.ref_path.total_length
        raw_stop_dist = target_s - ego_s
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            _, _, _, path_h, _, _ = self.ref_path.sample_at_s(ego_s)
            raw_stop_dist = (float(ep.x) - ego_x) * math.cos(path_h) + (float(ep.y) - ego_y) * math.sin(path_h)

        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        projected = project_obstacles(
            msg.obstacles,
            path=self.ref_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead = find_lead_vehicle(
            projected,
            ego_speed=speed,
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        # Ignore stationary vehicles parked PAST the stop line for min_follow_gap (5.5 m),
        # while still enforcing a hard 0.35 m bumper safety clearance (prevents stopping 2.8 m
        # short of the stop line and rolling backwards down the 15-deg slope!).
        lead_dist = None
        lead_speed = None
        safe_lead_stop = None
        if lead is not None:
            safe_lead_stop = max(0.0, lead.gap - 0.35)
            if lead.lead_speed > 0.5 and raw_stop_dist > 15.0:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed

        stop_dist = max(0.0, raw_stop_dist)
        if safe_lead_stop is not None:
            stop_dist = min(stop_dist, safe_lead_stop)

        # Lock into firm HOLD as soon as we arrive within tolerance (never overshoot or roll back!)
        lock_v_tol = 0.28 if slope_rad > math.radians(5.0) else 0.15
        lock_d_tol = 0.12 if slope_rad > math.radians(5.0) else 0.10
        if raw_stop_dist <= lock_d_tol and abs(speed) <= lock_v_tol:
            self._locked_hold = True
        elif raw_stop_dist <= 0.02:
            self._locked_hold = True
        elif safe_lead_stop is not None and safe_lead_stop <= 0.05:
            self._locked_hold = True

        max_curv = self.ref_path.max_abs_curvature_ahead(ego_s, min(ego_s + 24.0, self.ref_path.total_length))

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self._active_speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
            force_hold=self._locked_hold,
            hold_duration_sec=self.config.longitudinal.hold_duration_sec,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=0.0 if (self._locked_hold or speed < -0.05) else lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(SlopeParkingController()).run()


if __name__ == "__main__":
    main()
