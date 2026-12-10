"""Element 15: Complex Multi-Vehicle Overtake (复杂路况超车).

Performs safe left-lane overtaking in dense multi-vehicle traffic by continuously
evaluating adjacent lane gaps (`check_adjacent_lane_gap`), supporting pre-cross
abort if an approaching vehicle closes rapidly, passing convoys cleanly, and
verifying a safe return gap before merging back into the target lane.
"""

from __future__ import annotations

import logging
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
    check_adjacent_lane_gap,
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


class ComplexOvertakeState(Enum):
    CRUISE_FOLLOW = "CRUISE_FOLLOW"
    WAIT_LEFT_GAP = "WAIT_LEFT_GAP"
    CHANGE_LEFT = "CHANGE_LEFT"
    PASSING = "PASSING"
    RETURN_RIGHT = "RETURN_RIGHT"


def _build_complex_overtake_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.55
    cfg.lateral.lane_border_margin = 0.30
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.perception.lane_change_front_gap = 7.5
    cfg.perception.lane_change_rear_gap = 9.5
    cfg.perception.lane_change_ttc_min = 2.4
    return cfg


class ComplexOvertakeController(BaseSceneController):
    """Scene controller for Element 15: Complex Multi-Vehicle Overtake."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_complex_overtake_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.base_path: ReferencePath | None = None
        self.active_path: ReferencePath | None = None
        self.state: ComplexOvertakeState = ComplexOvertakeState.CRUISE_FOLLOW

        self._lane_width: float = 3.5
        self._target_offset_d: float = 3.5
        self._lc_end_s: float = 0.0
        self._gap_stable_time: float = 0.0
        self._active_speed_limit: float | None = None
        self._cooldown_sec: float = 0.0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.base_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self.active_path = self.base_path
        self.state = ComplexOvertakeState.CRUISE_FOLLOW
        self._lane_width = 3.5
        self._target_offset_d = 3.5
        self._lc_end_s = 0.0
        self._gap_stable_time = 0.0
        self._active_speed_limit = None
        self._cooldown_sec = 0.0

    def _abort_to_original_lane(self, ego_base_s: float, ego_base_d: float, rem_route: float, speed: float) -> None:
        s_ret = max(11.0, min(24.0, max(speed, 4.0) * 2.2))
        self.active_path = generate_lateral_offset_path(
            base_path=self.base_path,
            s_start=ego_base_s,
            s_transition=s_ret,
            target_d=0.0,
            start_d=ego_base_d,
            s_hold=max(rem_route, 40.0),
            s_return=None,
            lane_match=None,
        )
        self._lc_end_s = ego_base_s + s_ret
        self._gap_stable_time = 0.0
        self.lat_ctrl.reset(keep_calibration=True)
        self.state = ComplexOvertakeState.RETURN_RIGHT

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        if self.base_path is None or len(self.base_path) < 2:
            self.base_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
            self.active_path = self.base_path
        if self.base_path is None or len(self.base_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        dt_eff = max(dt, 1e-3)
        if self._cooldown_sec > 0.0:
            self._cooldown_sec = max(0.0, self._cooldown_sec - dt_eff)

        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        if lane_match is not None and lane_match.lane.width >= 2.8:
            self._lane_width = float(lane_match.lane.width)

        base_proj = self.base_path.project(ego_x, ego_y)
        ego_base_s = base_proj.s
        ego_base_d = base_proj.d
        rem_route = self.base_path.total_length - ego_base_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=self.base_path, ego_s=ego_base_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        v_cruise_nom = (
            self._active_speed_limit if self._active_speed_limit is not None else self.config.vehicle.max_speed_mps
        ) - self.config.vehicle.default_cruise_margin_mps

        projected_base = project_obstacles(
            msg.obstacles,
            path=self.base_path,
            ego_s=ego_base_s,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
        )
        lead_base = find_lead_vehicle(
            projected_base,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
        )

        # Evaluate left-lane gap relative to base path
        left_gap = check_adjacent_lane_gap(
            projected_base,
            direction=+1,
            ego_speed=speed,
            lane_width=self._lane_width,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
        )

        # State transitions
        if self.state == ComplexOvertakeState.CRUISE_FOLLOW:
            min_rem_for_overtake = 16.0 if (lead_base is not None and lead_base.lead_speed < 0.8) else 22.0
            trigger_gap = max(18.0, min(28.0, 2.2 * max(speed, 0.0) + 10.0))
            ready_to_initiate = speed >= 1.0 or (lead_base is not None and lead_base.gap < 15.0)
            if (
                self._cooldown_sec <= 0.0
                and lead_base is not None
                and ready_to_initiate
                and lead_base.gap < trigger_gap
                and (lead_base.lead_speed < v_cruise_nom - 1.0 or lead_base.gap < 18.0)
                and rem_route > min_rem_for_overtake
            ):
                self.state = ComplexOvertakeState.WAIT_LEFT_GAP
                self._gap_stable_time = 0.0
                logger.info(
                    "ComplexOvertake: CRUISE_FOLLOW -> WAIT_LEFT_GAP (gap=%.1f, lead_v=%.2f, rem=%.1f)",
                    lead_base.gap,
                    lead_base.lead_speed,
                    rem_route,
                )

        elif self.state == ComplexOvertakeState.WAIT_LEFT_GAP:
            if lead_base is None or lead_base.gap > 45.0 or rem_route <= 14.0:
                self.state = ComplexOvertakeState.CRUISE_FOLLOW
                self._gap_stable_time = 0.0
            else:
                left_ok = (
                    lane_match.left_crossable
                    if (lane_match is not None and lane_match.projection.distance <= 2.5)
                    else True
                )
                if left_ok and left_gap.is_safe:
                    self._gap_stable_time += dt_eff
                else:
                    self._gap_stable_time = 0.0

                # Brief continuous safe gap confirmation before committing
                if self._gap_stable_time >= 0.15:
                    s_trans = max(11.0, min(26.0, max(speed, 4.0) * 2.3, max(10.0, 0.45 * rem_route)))
                    self._target_offset_d = self._lane_width
                    self.active_path = generate_lateral_offset_path(
                        base_path=self.base_path,
                        s_start=ego_base_s,
                        s_transition=s_trans,
                        target_d=self._target_offset_d,
                        start_d=ego_base_d,
                        s_hold=max(rem_route, 60.0),
                        s_return=None,
                        lane_match=None,
                    )
                    self._lc_end_s = ego_base_s + s_trans
                    self._gap_stable_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.CHANGE_LEFT
                    logger.info(
                        "ComplexOvertake: WAIT_LEFT_GAP -> CHANGE_LEFT (target_d=%.2f, s_trans=%.1f, front=%.1f, rear=%.1f)",
                        self._target_offset_d,
                        s_trans,
                        left_gap.front_gap,
                        left_gap.rear_gap,
                    )

        elif self.state == ComplexOvertakeState.CHANGE_LEFT:
            # Abort if a fast vehicle closes in the left lane before we cross the lane divider
            if ego_base_d < 0.35 * self._lane_width and not left_gap.is_safe and left_gap.min_ttc < 2.0:
                self._abort_to_original_lane(ego_base_s, ego_base_d, rem_route, speed)
                logger.info("ComplexOvertake: CHANGE_LEFT -> ABORT RETURN_RIGHT")
            elif abs(ego_base_d - self._target_offset_d) < 0.45 or ego_base_s >= self._lc_end_s + 2.0:
                self.state = ComplexOvertakeState.PASSING
                self._gap_stable_time = 0.0
                logger.info("ComplexOvertake: CHANGE_LEFT -> PASSING (d=%.2f, rem=%.1f)", ego_base_d, rem_route)

        elif self.state == ComplexOvertakeState.PASSING:
            # Check right-lane (original target lane) gap from current left-lane path perspective
            active_ref = self.active_path if self.active_path is not None else self.base_path
            proj_active = active_ref.project(ego_x, ego_y)
            projected_active = project_obstacles(
                msg.obstacles,
                path=active_ref,
                ego_s=proj_active.s,
                ego_speed=speed,
                ego_length=self.config.vehicle.length,
            )
            # In 3-lane dense traffic, if blocked in the 1st passing lane and a 2nd left lane is free & crossable, shift left again
            lead_in_passing = find_lead_vehicle(
                projected_active,
                ego_speed=speed,
                ego_length=self.config.vehicle.length,
                cfg=self.config.perception,
            )
            if (
                self._target_offset_d < 1.5 * self._lane_width
                and lead_in_passing is not None
                and lead_in_passing.gap < 18.0
                and lead_in_passing.lead_speed < v_cruise_nom - 1.5
                and rem_route > 30.0
                and lane_match is not None
                and lane_match.left_crossable
            ):
                left2_gap = check_adjacent_lane_gap(
                    projected_active,
                    direction=+1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=self.config.vehicle.length,
                    cfg=self.config.perception,
                )
                if left2_gap.is_safe:
                    s_trans2 = max(11.0, min(24.0, max(speed, 4.0) * 2.2))
                    self._target_offset_d = 2.0 * self._lane_width
                    self.active_path = generate_lateral_offset_path(
                        base_path=self.base_path,
                        s_start=ego_base_s,
                        s_transition=s_trans2,
                        target_d=self._target_offset_d,
                        start_d=ego_base_d,
                        s_hold=max(rem_route, 60.0),
                        s_return=None,
                        lane_match=None,
                    )
                    self._lc_end_s = ego_base_s + s_trans2
                    self._gap_stable_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.CHANGE_LEFT
                    logger.info("ComplexOvertake: PASSING -> CHANGE_LEFT (2nd left lane, target_d=%.2f)", self._target_offset_d)

            if self.state == ComplexOvertakeState.PASSING:
                right_gap = check_adjacent_lane_gap(
                    projected_active,
                    direction=-1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=self.config.vehicle.length,
                    cfg=self.config.perception,
                )
                right_ok = (
                    lane_match.right_crossable
                    if (lane_match is not None and lane_match.projection.distance <= 2.5)
                    else True
                )

                # Verify no slow vehicle immediately ahead in the right lane that would force immediate braking
                orig_lane_clear_ahead = right_gap.front_gap >= 10.0 or rem_route < 35.0
                if right_ok and right_gap.is_safe and orig_lane_clear_ahead:
                    self._gap_stable_time += dt_eff
                else:
                    self._gap_stable_time = 0.0

                urgent_return = rem_route < 22.0 and right_gap.front_gap > 2.5 and right_gap.rear_gap > 2.5
                if self._gap_stable_time >= 0.20 or (rem_route < 32.0 and right_ok and right_gap.is_safe) or (urgent_return and right_ok):
                    next_d = max(0.0, self._target_offset_d - self._lane_width)
                    s_ret = max(10.0, min(24.0, max(speed, 4.0) * 2.2, max(8.0, 0.70 * rem_route)))
                    self._target_offset_d = next_d
                    self.active_path = generate_lateral_offset_path(
                        base_path=self.base_path,
                        s_start=ego_base_s,
                        s_transition=s_ret,
                        target_d=next_d,
                        start_d=ego_base_d,
                        s_hold=max(rem_route, 60.0),
                        s_return=None,
                        lane_match=None,
                    )
                    self._lc_end_s = ego_base_s + s_ret
                    self._gap_stable_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.RETURN_RIGHT
                    logger.info("ComplexOvertake: PASSING -> RETURN_RIGHT (next_d=%.2f, rem=%.1f)", next_d, rem_route)

        elif self.state == ComplexOvertakeState.RETURN_RIGHT:
            if abs(ego_base_d - self._target_offset_d) < 0.40 or ego_base_s >= self._lc_end_s + 2.0:
                if self._target_offset_d > 0.5:
                    # Still in middle lane of a 3-lane overtake; continue passing/returning to base lane
                    self.state = ComplexOvertakeState.PASSING
                    self._gap_stable_time = 0.0
                else:
                    self.active_path = self.base_path
                    self.lat_ctrl.reset(keep_calibration=True)
                    self._cooldown_sec = 1.5
                    self.state = ComplexOvertakeState.CRUISE_FOLLOW
                    logger.info("ComplexOvertake: RETURN_RIGHT -> CRUISE_FOLLOW (d=%.2f)", ego_base_d)

        # Select tracking path and border guard
        track_path = self.active_path if self.active_path is not None else self.base_path
        guard_match = (
            lane_match
            if self.state in (ComplexOvertakeState.CRUISE_FOLLOW, ComplexOvertakeState.WAIT_LEFT_GAP, ComplexOvertakeState.PASSING)
            else None
        )

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=track_path,
            dt=dt,
            lane_match=guard_match,
        )
        ego_s = lat_out.path_s

        max_curv = track_path.max_abs_curvature_ahead(ego_s, min(ego_s + 28.0, track_path.total_length))
        _, _, _, _, _, path_slope = track_path.sample_at_s(ego_s)

        projected_track = project_obstacles(
            msg.obstacles,
            path=track_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
        )
        lead_lat_margin = 1.25 if self.state == ComplexOvertakeState.CHANGE_LEFT else None
        lead_track = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )
        vrus = find_vulnerable_road_users(projected_track, cfg=self.config.perception)
        stop_dist = max(0.0, vrus[0].rel_s - 0.5 * self.config.vehicle.length - 2.5) if vrus else None

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=self._active_speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_track.gap if lead_track is not None else None,
            lead_speed=lead_track.lead_speed if lead_track is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
        )

        left_blinker = self.state in (ComplexOvertakeState.WAIT_LEFT_GAP, ComplexOvertakeState.CHANGE_LEFT)
        right_blinker = self.state == ComplexOvertakeState.RETURN_RIGHT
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
    SingleVehicleRunner(ComplexOvertakeController()).run()


if __name__ == "__main__":
    main()
