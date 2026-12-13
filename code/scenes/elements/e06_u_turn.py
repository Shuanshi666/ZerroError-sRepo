"""Element 06: U-turn (U型弯).

Scoring requirements:
- Complete within 100 s.
- Crossing lane lines deducts 20 pts.
- Tightened lookahead + low lateral acceleration budget to guarantee zero inner/outer line crossing.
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
    """Create tuned configuration for tight U-turn tracking without corner cutting."""
    return CoreConfig(
        vehicle=VehicleConfig(
            max_speed_mps=60.0 / 3.6,
            default_cruise_margin_mps=0.8,
        ),
        lateral=LateralConfig(
            k_lookahead=0.40,
            min_lookahead=2.6,
            max_lookahead=14.0,
            k_stanley=0.80,
            k_heading=0.72,
            pure_pursuit_weight=0.55,
            curvature_ff_gain=0.95,
            max_steer_rate=2.4,
            lane_border_margin=0.24,
            border_repulsion_gain=0.25,
        ),
        longitudinal=LongitudinalConfig(
            max_accel_target=3.0,
            accel_guard_start=2.2,
            accel_guard_hard=3.2,
            comfort_decel=1.8,
            max_lat_accel=1.9,  # balanced cornering speed without corner cutting
        ),
    )


class UTurnController(BaseSceneController):
    """Tight-lookahead, low-lateral-acceleration controller for U-turns."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or build_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(static_data=static_data, spacing=0.4, smooth_window=7, smooth_passes=2)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()

    def _ensure_path(self, msg: SimCarMsg) -> ReferencePath:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(
                msg=msg,
                static_data=self.static_data,
                spacing=0.4,
                smooth_window=7,
                smooth_passes=2,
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
        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed

        s_end = min(lat_out.path_s + max(24.0, 2.4 * abs(speed)), path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self.config.vehicle.max_speed_mps,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            slope_rad=slope_rad,
            steering_cmd=lat_out.steering,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(UTurnController()).run()


if __name__ == "__main__":
    main()
