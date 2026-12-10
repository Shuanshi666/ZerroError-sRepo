"""Element 02: Precision stop (车辆停止).

Scoring requirements:
- Complete within 100 s without crossing lane lines or colliding.
- Bring vehicle center to the stop line / end point with v = 0, a = 0 and hold >= 5 s.
- Position error e > 0.2 m deducts 10 * (e - 0.2).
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
    ReferencePath,
    SingleVehicleRunner,
    VehicleConfig,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    match_ego_to_lane,
    points_to_array,
    project_obstacles,
)


def build_config() -> CoreConfig:
    """Create tuned configuration for precision stopping at target center point."""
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
            comfort_decel=1.7,
            precision_stop_enter_dist=12.0,
            precision_stop_tol=0.08,
            precision_stop_speed_tol=0.05,
            hold_duration_sec=5.3,
            hold_brake_flat=0.45,
        ),
    )


class StopController(BaseSceneController):
    """Precision stopping controller targeting vehicle center at stop line / end point."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or build_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._stop_line_s: float | None = None
        self._target_stop_s: float | None = None
        self._locked_hold: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(static_data=static_data, spacing=0.4, smooth_window=5)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self._stop_line_s = self._find_static_stop_line_s(static_data, self.ref_path)
        self._target_stop_s = None
        self._locked_hold = False

    @staticmethod
    def _find_static_stop_line_s(
        static_data: SceneStaticData,
        path: ReferencePath,
    ) -> float | None:
        """Project the nearest upcoming road stop line onto the reference path."""
        if len(path) < 2 or not static_data.roads:
            return None
        best_s: float | None = None
        for road in static_data.roads:
            if not road.stop_line:
                continue
            pts = points_to_array(road.stop_line)
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            proj = path.project(cx, cy)
            if proj.distance <= 3.5 and proj.s >= 5.0:
                if best_s is None or proj.s < best_s:
                    best_s = proj.s
        return best_s

    def _ensure_path(self, msg: SimCarMsg) -> ReferencePath:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(
                msg=msg,
                static_data=self.static_data,
                spacing=0.4,
                smooth_window=5,
            )
            if self.static_data is not None and self._stop_line_s is None:
                self._stop_line_s = self._find_static_stop_line_s(self.static_data, self.ref_path)
        return self.ref_path

    def _resolve_target_stop_s(self, msg: SimCarMsg, path: ReferencePath) -> float:
        """Resolve authoritative stop arc-length: end_point -> stop_line -> path end."""
        if self._target_stop_s is not None:
            return self._target_stop_s

        if msg.scene_status is not None and msg.scene_status.end_point is not None and len(path) >= 2:
            ep = msg.scene_status.end_point
            ep_proj = path.project(float(ep.x), float(ep.y))
            self._target_stop_s = ep_proj.s
            return self._target_stop_s

        if self._stop_line_s is not None:
            self._target_stop_s = self._stop_line_s
            return self._target_stop_s

        self._target_stop_s = path.total_length
        return self._target_stop_s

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

        target_s = self._resolve_target_stop_s(msg, path)
        remaining_s = target_s - lat_out.path_s

        # Use direct signed longitudinal projection to end_point so we are never truncated
        # when static_data.route ends earlier than scene_status.end_point
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            _, _, _, path_h, _, _ = path.sample_at_s(lat_out.path_s)
            remaining_s = (float(ep.x) - ego_x) * math.cos(path_h) + (float(ep.y) - ego_y) * math.sin(path_h)

        lead_dist = None
        lead_speed = None
        safe_lead_stop = None
        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                # Hard bumper clearance so we NEVER collide with the opponent car parked past the stop line,
                # while not letting min_follow_gap (5.5 m) stop us meters short of the stop line.
                safe_lead_stop = max(0.0, lead.gap - 0.35)
                if lead.lead_speed > 0.5 and remaining_s > 15.0:
                    lead_dist = lead.gap
                    lead_speed = lead.lead_speed

        stop_distance = max(0.0, remaining_s)
        if safe_lead_stop is not None:
            stop_distance = min(stop_distance, safe_lead_stop)

        if (remaining_s <= self.config.longitudinal.precision_stop_tol and abs(speed) <= 0.12) or remaining_s <= 0.0:
            self._locked_hold = True
        if safe_lead_stop is not None and safe_lead_stop <= 0.05:
            self._locked_hold = True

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
    SingleVehicleRunner(StopController()).run()


if __name__ == "__main__":
    main()
