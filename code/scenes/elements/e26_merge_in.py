"""Scene 26: Ramp / Auxiliary Lane Merge-In (车辆汇入).

Safely merge from an on-ramp / auxiliary lane into the main road:
- Stay strictly within ramp lane markings before the merge zone (avoid -20 line penalty).
- Evaluate main-road traffic gaps with `check_adjacent_lane_gap` and adjust speed to
  merge smoothly when front/rear gaps and TTC are safe.
- Keep |a| <= 5.0 m/s^2 while maintaining high cruise efficiency once merged.
"""

from __future__ import annotations

import logging
import sys
from enum import Enum
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LaneMatch,
    LateralController,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    check_adjacent_lane_gap,
    clamp,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    generate_lateral_offset_path,
    match_ego_to_lane,
    parse_speed_limit_signs,
    project_obstacles,
)

logger = logging.getLogger(__name__)


class MergeState(Enum):
    """State machine for ramp-to-main-road merge."""

    RAMP_APPROACH = "RAMP_APPROACH"
    GAP_SEARCH = "GAP_SEARCH"
    MERGING = "MERGING"
    MAIN_CRUISE = "MAIN_CRUISE"


class MergeInController(BaseSceneController):
    """Controller for Scene 26: safe gap-seeking merge from ramp into main road."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        cfg.perception.lane_change_front_gap = 10.0
        cfg.perception.lane_change_rear_gap = 12.0
        cfg.perception.lane_change_ttc_min = 3.0
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self.active_path: ReferencePath | None = None
        self.merge_state: MergeState = MergeState.RAMP_APPROACH
        self._merge_dir: int = 1  # +1 = merge left (standard right-side on-ramp), -1 = merge right
        self._merge_end_s: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.active_path = self.ref_path
        self.lat.reset()
        self.lon.reset()
        self.merge_state = MergeState.RAMP_APPROACH
        self._merge_dir = 1
        self._merge_end_s = None

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate
            if self.active_path is None or len(self.active_path) < 2:
                self.active_path = candidate

    def _detect_merge_direction(self, lane_match: LaneMatch | None) -> int:
        if lane_match is None:
            return self._merge_dir
        if lane_match.left_crossable and not lane_match.right_crossable:
            return 1
        if lane_match.right_crossable and not lane_match.left_crossable:
            return -1
        if lane_match.lane.left_lane_id and not lane_match.lane.right_lane_id:
            return 1
        if lane_match.lane.right_lane_id and not lane_match.lane.left_lane_id:
            return -1
        return self._merge_dir

    def _route_already_enters_adjacent_lane(
        self,
        ego_s: float,
        lane_match: LaneMatch | None,
    ) -> bool:
        """Check whether `self.ref_path` itself already transitions into the target lane ahead."""
        if self.ref_path is None or lane_match is None:
            return True
        roads = self.static_data.roads if self.static_data else []
        if not roads:
            return True
        probe_s = min(ego_s + 28.0, self.ref_path.total_length)
        px, py, _, ph, _, _ = self.ref_path.sample_at_s(probe_s)
        ahead_match = match_ego_to_lane(px, py, roads, ego_yaw_rad=ph)
        if ahead_match is None:
            return True
        return ahead_match.lane.id != lane_match.lane.id or ahead_match.road.id != lane_match.road.id

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        self._refresh_path_if_needed(msg)
        if self.ref_path is None or len(self.ref_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.4, steering=0.0, gear=GearMode.DRIVE)

        pose = msg.pose_gnss
        ego_x, ego_y = float(pose.pos_x), float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        ego_len = float(msg.main_vehicle.length) or self.config.vehicle.length

        path_for_proj = self.active_path if (self.active_path is not None and len(self.active_path) >= 2) else self.ref_path
        proj = path_for_proj.project(ego_x, ego_y, hint_index=self.lat._last_index)
        ego_s = proj.s
        _, _, _, _, _, slope_rad = path_for_proj.sample_at_s(ego_s)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        lane_width = float(lane_match.lane.width) if (lane_match and lane_match.lane.width > 2.2) else 3.5

        projected = project_obstacles(msg.obstacles, path_for_proj, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        sign_limit = parse_speed_limit_signs(msg.obstacles, path_for_proj, ego_s)
        speed_limit = min(sign_limit, self.config.vehicle.max_speed_mps) if sign_limit else self.config.vehicle.max_speed_mps

        stop_dist: float | None = None
        border_crossable = False
        if lane_match is not None:
            self._merge_dir = self._detect_merge_direction(lane_match)
            border_crossable = (
                lane_match.left_crossable if self._merge_dir > 0 else lane_match.right_crossable
            )

        if self.merge_state == MergeState.RAMP_APPROACH:
            if border_crossable:
                self.merge_state = MergeState.GAP_SEARCH

        if self.merge_state == MergeState.GAP_SEARCH:
            gap = check_adjacent_lane_gap(
                projected,
                direction=self._merge_dir,
                ego_speed=speed,
                lane_width=lane_width,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            if gap.is_safe and border_crossable:
                trans_len = clamp(max(16.0, speed * 2.4), 16.0, 28.0)
                if not self._route_already_enters_adjacent_lane(ego_s, lane_match):
                    self.active_path = generate_lateral_offset_path(
                        self.ref_path,
                        s_start=ego_s,
                        s_transition=trans_len,
                        target_d=float(self._merge_dir) * lane_width,
                        start_d=proj.d,
                        s_hold=1000.0,
                        s_return=None,
                    )
                    self.lat.reset()
                self._merge_end_s = ego_s + trans_len
                self.merge_state = MergeState.MERGING
            else:
                # Modulate speed to open a safe gap without rushing the end of the ramp
                speed_limit = min(speed_limit, 9.0)
                rem_to_end = max(0.0, path_for_proj.total_length - ego_s)
                if rem_to_end < 28.0:
                    stop_dist = max(0.0, rem_to_end - 8.0)

        elif self.merge_state == MergeState.MERGING:
            if self._merge_end_s is not None and ego_s >= self._merge_end_s:
                self.merge_state = MergeState.MAIN_CRUISE

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.8)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        track_path = self.active_path if (self.active_path is not None and len(self.active_path) >= 2) else self.ref_path
        max_curv = track_path.max_abs_curvature_ahead(ego_s, ego_s + max(18.0, speed * 2.2))

        # Disable border clamping during the active dashed-line merge transition
        active_lane_match = None if self.merge_state == MergeState.MERGING else lane_match

        lat_out = self.lat.compute(
            ego_x,
            ego_y,
            ego_yaw,
            speed,
            track_path,
            dt=dt,
            lane_match=active_lane_match,
        )
        lon_out = self.lon.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead else None,
            lead_speed=lead.lead_speed if lead else None,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
        )

        blinker_active = self.merge_state in (MergeState.GAP_SEARCH, MergeState.MERGING)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=(blinker_active and self._merge_dir > 0),
            right_blinker_on=(blinker_active and self._merge_dir < 0),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(MergeInController()).run()


if __name__ == "__main__":
    main()
