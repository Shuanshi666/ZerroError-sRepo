"""Element 03: Adaptive vehicle following (车辆跟随).

Scoring requirements:
- Complete within 100 s without crossing lane lines or colliding.
- Lead vehicle travels at variable speed; maintain >= 5.0 m gap throughout (< 5 m deducts 20 pts).
- Target standstill / low-speed gap uses a 7.5 m safety margin to prevent transient < 5 m dips.
"""

from __future__ import annotations

import logging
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
    """Create tuned configuration for safe variable-speed car following."""
    return CoreConfig(
        vehicle=VehicleConfig(
            max_speed_mps=60.0 / 3.6,
            default_cruise_margin_mps=0.8,
        ),
        lateral=LateralConfig(
            k_lookahead=0.60,
            min_lookahead=3.8,
            max_lookahead=20.0,
            lane_border_margin=0.22,
        ),
        longitudinal=LongitudinalConfig(
            max_accel_target=3.0,
            accel_guard_start=2.2,
            accel_guard_hard=3.2,
            comfort_decel=1.9,
            min_follow_gap=7.5,  # safe margin well above 5.0 m penalty threshold
            follow_time_headway=1.35,
            ttc_emergency=2.0,
        ),
        perception=PerceptionConfig(
            same_lane_lateral_margin=1.75,
            lead_vehicle_lookahead=80.0,
        ),
    )


class FollowController(BaseSceneController):
    """Adaptive Cruise Control (ACC) style following controller with >= 5 m hard safety buffer."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or build_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(static_data=static_data, spacing=0.5, smooth_window=5)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()

    def _ensure_path(self, msg: SimCarMsg) -> ReferencePath:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(
                msg=msg,
                static_data=self.static_data,
                spacing=0.5,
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
        force_hold = False

        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed
                # If lead slows to near standstill, enforce a clean stop buffer >= 6.5 m
                if lead.lead_speed <= 0.4 and lead.gap <= 14.0:
                    stop_distance = max(0.0, lead.gap - 6.5)
                    if lead.gap <= 6.6 and abs(speed) <= 0.15:
                        force_hold = True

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
            force_hold=force_hold,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(FollowController()).run()


if __name__ == "__main__":
    main()
