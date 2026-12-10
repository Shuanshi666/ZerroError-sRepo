"""Element 12: Auxiliary Road Entry & Exit (辅路驶入、驶出).

Enters and exits a barrier-separated auxiliary road along the planned route,
maintaining strict border clearance, turn signaling at diverge/merge transitions,
safe gap checking on re-entry, and smooth acceleration within |a| <= 5.0 m/s^2.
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


def _build_aux_road_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.48
    cfg.lateral.k_stanley = 0.72
    cfg.lateral.lane_border_margin = 0.34
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.longitudinal.comfort_decel = 1.8
    return cfg


class AuxiliaryRoadController(BaseSceneController):
    """Scene controller for Element 12: Auxiliary Road Entry & Exit."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_aux_road_config())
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

        # Track whether we are transitioning between main road and auxiliary road
        road_transition = False
        if lane_match is not None:
            if self._prev_road_id is not None and lane_match.road.id != self._prev_road_id:
                road_transition = True
            self._prev_road_id = lane_match.road.id

        # Detect upcoming diverge/merge S-curve along route
        proj_now = path.project(ego_x, ego_y)
        ego_s_est = proj_now.s
        _, _, _, h_now, _, _ = path.sample_at_s(ego_s_est)
        _, _, _, h_mid, _, _ = path.sample_at_s(min(ego_s_est + 12.0, path.total_length))
        _, _, _, h_far, _, _ = path.sample_at_s(min(ego_s_est + 24.0, path.total_length))
        dh_mid = angle_diff(h_mid, h_now)
        dh_far = angle_diff(h_far, h_now)
        in_transition_zone = abs(dh_mid) > math.radians(8.0) or abs(dh_far) > math.radians(10.0) or road_transition

        # Disable lane-border repulsion only if path intentionally crosses a dashed opening
        guard_match = lane_match
        if lane_match is not None and in_transition_zone:
            if dh_mid > 0.0 and lane_match.left_crossable:
                guard_match = None
            elif dh_mid < 0.0 and lane_match.right_crossable:
                guard_match = None

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=guard_match,
        )
        ego_s = lat_out.path_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        lookahead = max(22.0, min(38.0, 2.0 * max(speed, 5.0)))
        max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + lookahead, path.total_length))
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

        # Merge conflict check during auxiliary-to-main transitions
        stop_dist: float | None = None
        if vrus:
            stop_dist = max(0.0, vrus[0].rel_s - 0.5 * self.config.vehicle.length - 2.5)

        if in_transition_zone:
            for po in projected:
                if not po.is_vehicle:
                    continue
                if -8.0 <= po.rel_s <= 22.0 and 1.2 <= abs(po.d) <= 4.2:
                    if po.ttc < 2.8 or (po.rel_s < 0.0 and po.lon_speed > speed + 1.5 and abs(po.rel_s) < 12.0):
                        yield_stop = max(0.0, 6.0)
                        stop_dist = yield_stop if stop_dist is None else min(stop_dist, yield_stop)

        speed_limit = self._active_speed_limit
        if in_transition_zone:
            merge_cap = 11.0
            speed_limit = min(speed_limit, merge_cap) if speed_limit is not None else merge_cap

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
        )

        left_blinker = in_transition_zone and dh_mid > math.radians(7.0)
        right_blinker = in_transition_zone and dh_mid < -math.radians(7.0)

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
    SingleVehicleRunner(AuxiliaryRoadController()).run()


if __name__ == "__main__":
    main()
