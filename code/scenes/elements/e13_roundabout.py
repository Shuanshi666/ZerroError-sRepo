"""Element 13: Roundabout Entry & Exit (环岛驶入、驶出).

Navigates roundabout approach, circulating ring, and exit with proactive
curvature-based speed limiting, circulating traffic yield logic, exit turn
signaling, and strict lane-border protection.
"""

from __future__ import annotations

import logging
import math
import sys
from enum import Enum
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


class RoundaboutState(Enum):
    APPROACH = "APPROACH"
    IN_RING = "IN_RING"
    EXITING = "EXITING"
    POST_ROUNDABOUT = "POST_ROUNDABOUT"


def _build_roundabout_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.45
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.curvature_ff_gain = 1.0
    cfg.lateral.lane_border_margin = 0.32
    cfg.longitudinal.max_lat_accel = 1.75  # Keeps sharp R=4.5m entry <= 2.8 m/s (no tire-scrub -6 m/s^2 spike!)
    cfg.longitudinal.comfort_decel = 1.8
    return cfg


class RoundaboutController(BaseSceneController):
    """Scene controller for Element 13: Roundabout Entry & Exit."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_roundabout_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._traj_sig: tuple[int, float, float, float, float] | None = None
        self.state: RoundaboutState = RoundaboutState.APPROACH
        self._active_speed_limit: float | None = None
        self._ring_entered_s: float = 0.0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=7, smooth_passes=2)
        self._traj_sig = None
        self.state = RoundaboutState.APPROACH
        self._active_speed_limit = None
        self._ring_entered_s = 0.0

    def _refresh_reference_path(self, msg: SimCarMsg) -> ReferencePath:
        # Keep the full StaticRoute when available so curvature lookahead sees the sharp roundabout
        # entry corner 35+ m in advance (instead of being truncated by short local msg.trajectory!).
        if self.ref_path is not None and len(self.ref_path) >= 2 and self.static_data and self.static_data.route:
            return self.ref_path
        if msg.trajectory and len(msg.trajectory) >= 2:
            p0 = msg.trajectory[0]
            p1 = msg.trajectory[-1]
            sig = (len(msg.trajectory), round(p0.x, 2), round(p0.y, 2), round(p1.x, 2), round(p1.y, 2))
            if sig != self._traj_sig or self.ref_path is None:
                self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=7, smooth_passes=2)
                self._traj_sig = sig
        elif self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=7, smooth_passes=2)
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

        # Inspect curvature profile for roundabout state machine
        local_curv = abs(lat_out.curvature)
        near_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 12.0, path.total_length))
        far_curv = path.max_abs_curvature_ahead(
            min(ego_s + 12.0, path.total_length),
            min(ego_s + 28.0, path.total_length),
        )
        lookahead_dist = max(36.0, 4.0 * abs(speed))
        lookahead_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + lookahead_dist, path.total_length))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)

        if self.state == RoundaboutState.APPROACH:
            if local_curv > 0.025 or near_curv > 0.032:
                self.state = RoundaboutState.IN_RING
                self._ring_entered_s = ego_s
        elif self.state == RoundaboutState.IN_RING:
            if ego_s - self._ring_entered_s > 10.0 and far_curv < 0.015:
                self.state = RoundaboutState.EXITING
        elif self.state == RoundaboutState.EXITING:
            if local_curv < 0.012 and near_curv < 0.012:
                self.state = RoundaboutState.POST_ROUNDABOUT

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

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

        stop_dist: float | None = None
        if vrus:
            stop_dist = max(0.0, vrus[0].rel_s - 0.5 * self.config.vehicle.length - 2.5)

        # Yield to circulating traffic when approaching roundabout entry
        if self.state == RoundaboutState.APPROACH and lookahead_curv > 0.028:
            for po in projected:
                if not po.is_vehicle:
                    continue
                if 0.0 < po.rel_s < 20.0 and abs(po.d) < 4.5 and po.speed > 1.0:
                    if po.ttc < 3.2:
                        entry_stop = max(0.0, po.rel_s - 7.0)
                        stop_dist = entry_stop if stop_dist is None else min(stop_dist, entry_stop)

        speed_limit = self._active_speed_limit
        if self.state in (RoundaboutState.IN_RING, RoundaboutState.EXITING):
            ring_cap = 9.0  # ~32 km/h cap inside roundabout
            speed_limit = min(speed_limit, ring_cap) if speed_limit is not None else ring_cap

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=lookahead_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            steering_cmd=lat_out.steering,
        )

        # Signal right when exiting the roundabout
        right_blinker = self.state == RoundaboutState.EXITING
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=False,
            right_blinker_on=right_blinker,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(RoundaboutController()).run()


if __name__ == "__main__":
    main()
