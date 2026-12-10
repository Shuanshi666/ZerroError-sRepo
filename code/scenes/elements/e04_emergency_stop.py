"""Element 04: Emergency stop behind lead vehicle (车辆紧急停止).

Scoring requirements:
- Complete within 100 s without crossing lane lines or colliding.
- Follow lead vehicle; when lead vehicle stops, come to a full stop at 5.0 m from
  the lead vehicle's center point with v = 0, a = 0 and hold >= 5 s.
- Position error > 0.2 m deducts points.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metacar import CameraFrame, SceneStaticData, SimCarMsg, VehicleControl

from core import (
    BaseSceneController,
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalController,
    LongitudinalState,
    PerceptionConfig,
    ReferencePath,
    SingleVehicleRunner,
    VehicleConfig,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    match_ego_to_lane,
    project_obstacles,
)


def build_config() -> CoreConfig:
    """Create tuned configuration for car following + precision 5 m emergency stop."""
    return CoreConfig(
        vehicle=VehicleConfig(
            max_speed_mps=60.0 / 3.6,
            default_cruise_margin_mps=0.8,
        ),
        lateral=LateralConfig(
            k_lookahead=0.55,
            min_lookahead=3.6,
            max_lookahead=20.0,
            lane_border_margin=0.22,
        ),
        longitudinal=LongitudinalConfig(
            max_accel_target=3.0,
            accel_guard_start=2.2,
            accel_guard_hard=3.2,
            comfort_decel=1.8,
            min_follow_gap=6.5,
            follow_time_headway=1.35,
            precision_stop_enter_dist=12.0,
            precision_stop_tol=0.08,
            precision_stop_speed_tol=0.05,
            hold_duration_sec=5.3,
            hold_brake_flat=0.45,
        ),
        perception=PerceptionConfig(
            same_lane_lateral_margin=1.75,
            lead_vehicle_lookahead=80.0,
        ),
    )


class EmergencyStopController(BaseSceneController):
    """Follows lead vehicle, then precision-stops 5.0 m behind lead center and holds >= 5 s."""

    TARGET_CENTER_DIST = 5.0  # meters from lead vehicle center point
    LEAD_STOP_SPEED_THRESH = 0.35  # m/s

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or build_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._lead_stopped: bool = False
        self._locked_hold: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(static_data=static_data, spacing=0.4, smooth_window=5)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self._lead_stopped = False
        self._locked_hold = False

    def _ensure_path(self, msg: SimCarMsg) -> ReferencePath:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(
                msg=msg,
                static_data=self.static_data,
                spacing=0.4,
                smooth_window=5,
            )
        return self.ref_path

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

        lead_dist = None
        lead_speed = None
        stop_distance = None

        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

            if lead is not None:
                obs = lead.obstacle
                center_dist = math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y)
                # Ensure target center distance never causes bumper contact
                lead_len = float(obs.length) if obs.length > 0.5 else self.config.vehicle.length
                safe_center_target = max(self.TARGET_CENTER_DIST, 0.5 * (ego_len + lead_len) + 0.25)

                if lead.lead_speed <= self.LEAD_STOP_SPEED_THRESH or (lead.lead_speed < 1.5 and center_dist < 14.0):
                    self._lead_stopped = True
                elif lead.lead_speed >= 1.5 and center_dist > 7.5:
                    self._lead_stopped = False
                    self._locked_hold = False

                if self._lead_stopped:
                    # Precision stop at 5.0 m from lead vehicle center point without bumper contact
                    remaining = min(center_dist - safe_center_target, lead.gap - 0.25)
                    stop_distance = max(0.0, remaining)
                    if (
                        (remaining <= self.config.longitudinal.precision_stop_tol and abs(speed) <= 0.10)
                        or remaining <= 0.0
                        or lead.gap <= 0.25
                    ):
                        self._locked_hold = True
                else:
                    lead_dist = lead.gap
                    lead_speed = lead.lead_speed

        s_end = min(lat_out.path_s + max(18.0, 1.8 * abs(speed)), path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self.config.vehicle.max_speed_mps,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_distance,
            slope_rad=slope_rad,
            force_hold=self._locked_hold,
        )

        steering = 0.0 if (lon_out.state == LongitudinalState.HOLD and abs(speed) < 0.1) else lat_out.steering
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(EmergencyStopController()).run()


if __name__ == "__main__":
    main()
