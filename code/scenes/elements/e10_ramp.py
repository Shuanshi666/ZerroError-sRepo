"""Element 10: Ramp Driving (匝道行驶).

Exits the main lane onto a ramp and reaches the destination while strictly
avoiding lane-line crossings, obeying curvature/sign speed limits, and keeping
longitudinal acceleration within |a| <= 5.0 m/s^2.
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

logger = logging.getLogger(__name__)


def _build_ramp_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.vehicle.default_cruise_margin_mps = 0.8
    cfg.lateral.pure_pursuit_weight = 0.50
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.lane_border_margin = 0.32
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.longitudinal.comfort_decel = 1.8
    return cfg


class RampController(BaseSceneController):
    """Scene controller for Element 10: Ramp Driving."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_ramp_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._traj_sig: tuple[int, float, float, float, float] | None = None
        self._active_speed_limit: float | None = None
        self._prev_road_id: str | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self._traj_sig = None
        self._active_speed_limit = None
        self._prev_road_id = None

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

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._refresh_reference_path(msg)
        if len(path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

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

        # Speed limit sign parsing (sticky once seen)
        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        # Curvature and grade lookahead for smooth ramp deceleration
        lookahead_dist = max(24.0, min(42.0, 2.2 * max(speed, 5.0)))
        max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + lookahead_dist, path.total_length))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)

        # Obstacles and lead vehicle safety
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

        lead_dist = lead.gap if lead is not None else None
        lead_speed = lead.lead_speed if lead is not None else None
        stop_dist: float | None = None
        if vrus:
            nearest_vru = vrus[0]
            vru_stop = max(0.0, nearest_vru.rel_s - 0.5 * self.config.vehicle.length - 2.5)
            stop_dist = vru_stop

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self._active_speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_dist,
            slope_rad=path_slope,
        )

        # Turn signal during ramp diverge/merge transitions
        _, _, _, h_now, _, _ = path.sample_at_s(ego_s)
        _, _, _, h_ahead, _, _ = path.sample_at_s(min(ego_s + 22.0, path.total_length))
        heading_delta = angle_diff(h_ahead, h_now)
        road_changed = False
        if lane_match is not None:
            if self._prev_road_id is not None and lane_match.road.id != self._prev_road_id:
                road_changed = True
            self._prev_road_id = lane_match.road.id

        left_blinker = heading_delta > math.radians(15.0) and (max_curv > 0.015 or road_changed)
        right_blinker = heading_delta < -math.radians(15.0) and (max_curv > 0.015 or road_changed)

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
    SingleVehicleRunner(RampController()).run()


if __name__ == "__main__":
    main()
