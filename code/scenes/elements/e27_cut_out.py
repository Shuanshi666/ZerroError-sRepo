"""Scene 27: Obstacle Avoidance Cut-Out (车辆切出).

Plan a smooth local trajectory to avoid static obstacles/cones ahead and cut out
into the target adjacent lane:
- Reaching the end of the original lane does NOT count as complete; once cut out,
  remain in the target lane (`s_return=None`).
- Verify adjacent-lane safety with `check_adjacent_lane_gap` before crossing dashed lines.
- Strictly avoid solid/side/middle line violations and keep |a| <= 5.0 m/s^2.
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
    ProjectedObstacle,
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


class CutOutState(Enum):
    """State machine for static-obstacle cut-out into target lane."""

    LANE_KEEP = "LANE_KEEP"
    PREPARE_CUT_OUT = "PREPARE_CUT_OUT"
    CUTTING_OUT = "CUTTING_OUT"
    TARGET_LANE_CRUISE = "TARGET_LANE_CRUISE"


class CutOutController(BaseSceneController):
    """Controller for Scene 27: cut out around static obstacle/cones into target lane."""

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
        self.cut_state: CutOutState = CutOutState.LANE_KEEP
        self._cut_dir: int = 1  # +1 = left, -1 = right
        self._cut_end_s: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.active_path = self.ref_path
        self.lat.reset()
        self.lon.reset()
        self.cut_state = CutOutState.LANE_KEEP
        self._cut_dir = 1
        self._cut_end_s = None

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate
            if self.active_path is None or len(self.active_path) < 2:
                self.active_path = candidate

    def _find_blocking_static_hazard(
        self,
        projected: list[ProjectedObstacle],
        lookahead: float = 55.0,
    ) -> ProjectedObstacle | None:
        """Find nearest static hazard or stopped vehicle blocking the current lane."""
        best: ProjectedObstacle | None = None
        for po in projected:
            is_blocking = po.is_static_hazard or (po.is_vehicle and po.speed <= 0.6)
            if not is_blocking:
                continue
            if po.rel_s <= 0.5 or po.rel_s > lookahead:
                continue
            half_obs_w = 0.5 * max(po.obstacle.width, 0.5)
            if abs(po.d) > self.config.perception.same_lane_lateral_margin + half_obs_w * 0.5:
                continue
            if best is None or po.rel_s < best.rel_s:
                best = po
        return best

    def _choose_cut_out_direction(
        self,
        lane_match: LaneMatch | None,
        projected: list[ProjectedObstacle],
        ego_speed: float,
        lane_width: float,
        ego_len: float,
    ) -> int:
        """Select a legal, crossable adjacent lane (+1 = left, -1 = right) for cut-out."""
        candidates: list[int] = []
        if lane_match is not None:
            if lane_match.left_crossable and lane_match.lane.left_lane_id:
                candidates.append(1)
            if lane_match.right_crossable and lane_match.lane.right_lane_id:
                candidates.append(-1)
            if not candidates:
                if lane_match.left_crossable:
                    candidates.append(1)
                if lane_match.right_crossable:
                    candidates.append(-1)
        if not candidates:
            candidates = [1, -1]

        for direction in candidates:
            gap = check_adjacent_lane_gap(
                projected,
                direction=direction,
                ego_speed=ego_speed,
                lane_width=lane_width,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            if gap.is_safe:
                return direction
        return candidates[0]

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

        track_path = self.active_path if (self.active_path is not None and len(self.active_path) >= 2) else self.ref_path
        proj = track_path.project(ego_x, ego_y, hint_index=self.lat._last_index)
        ego_s = proj.s
        _, _, _, _, _, slope_rad = track_path.sample_at_s(ego_s)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        lane_width = float(lane_match.lane.width) if (lane_match and lane_match.lane.width > 2.2) else 3.5

        projected = project_obstacles(msg.obstacles, track_path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        sign_limit = parse_speed_limit_signs(msg.obstacles, track_path, ego_s)
        speed_limit = min(sign_limit, self.config.vehicle.max_speed_mps) if sign_limit else self.config.vehicle.max_speed_mps
        stop_dist: float | None = None

        if self.cut_state in (CutOutState.LANE_KEEP, CutOutState.PREPARE_CUT_OUT):
            hazard = self._find_blocking_static_hazard(projected, lookahead=55.0)
            if hazard is not None:
                self.cut_state = CutOutState.PREPARE_CUT_OUT
                self._cut_dir = self._choose_cut_out_direction(lane_match, projected, speed, lane_width, ego_len)
                gap = check_adjacent_lane_gap(
                    projected,
                    direction=self._cut_dir,
                    ego_speed=speed,
                    lane_width=lane_width,
                    ego_length=ego_len,
                    cfg=self.config.perception,
                )
                hazard_bumper_gap = max(
                    0.0,
                    hazard.rel_s - 0.5 * (ego_len + max(hazard.obstacle.length, 0.8)),
                )

                if gap.is_safe and hazard_bumper_gap <= 42.0:
                    # Plan smooth quintic cut-out trajectory staying permanently in the target lane
                    ref_proj = self.ref_path.project(ego_x, ego_y)
                    trans_len = clamp(max(13.0, speed * 2.0), 13.0, max(13.0, hazard_bumper_gap - 4.0))
                    self.active_path = generate_lateral_offset_path(
                        self.ref_path,
                        s_start=ref_proj.s,
                        s_transition=trans_len,
                        target_d=float(self._cut_dir) * lane_width,
                        start_d=ref_proj.d,
                        s_hold=1000.0,
                        s_return=None,
                    )
                    self.lat.reset()
                    self._cut_end_s = ref_proj.s + trans_len + 2.0
                    self.cut_state = CutOutState.CUTTING_OUT
                    track_path = self.active_path
                    logger.info(
                        "Initiated cut-out to %s lane (d=%.2f m, trans=%.1f m)",
                        "LEFT" if self._cut_dir > 0 else "RIGHT",
                        float(self._cut_dir) * lane_width,
                        trans_len,
                    )
                else:
                    # Wait smoothly behind obstacle until adjacent lane gap clears
                    stop_dist = max(0.0, hazard_bumper_gap - 7.5)
                    speed_limit = min(speed_limit, 9.0)

        elif self.cut_state == CutOutState.CUTTING_OUT:
            if self._cut_end_s is not None and ego_s >= self._cut_end_s:
                self.cut_state = CutOutState.TARGET_LANE_CRUISE

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.8)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        # Re-project lead along the active cut-out path if we just switched paths
        if self.cut_state == CutOutState.CUTTING_OUT:
            proj_active = track_path.project(ego_x, ego_y, hint_index=self.lat._last_index)
            ego_s = proj_active.s
            projected_active = project_obstacles(msg.obstacles, track_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected_active, speed, ego_length=ego_len, cfg=self.config.perception)

        max_curv = track_path.max_abs_curvature_ahead(ego_s, ego_s + max(18.0, speed * 2.2))

        # Disable lane-border clamping while crossing the dashed line during CUTTING_OUT
        active_lane_match = None if self.cut_state == CutOutState.CUTTING_OUT else lane_match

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

        blinker_active = self.cut_state in (CutOutState.PREPARE_CUT_OUT, CutOutState.CUTTING_OUT)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=(blinker_active and self._cut_dir > 0),
            right_blinker_on=(blinker_active and self._cut_dir < 0),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(CutOutController()).run()


if __name__ == "__main__":
    main()
