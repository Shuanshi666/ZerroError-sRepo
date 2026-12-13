"""Element 14: Left-Lane Overtake (左侧车道超车).

Overtakes a slower lead vehicle via the left high-speed lane using smooth
quintic offset trajectories (`generate_lateral_offset_path`) and returns cleanly
to the original/destination lane before the endpoint.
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
    clamp,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    generate_lateral_offset_path,
    match_ego_to_lane,
    parse_speed_limit_signs,
    project_obstacles,
)

logger = logging.getLogger(__name__)


class OvertakeState(Enum):
    CRUISE_FOLLOW = "CRUISE_FOLLOW"
    CHANGE_LEFT = "CHANGE_LEFT"
    PASSING = "PASSING"
    RETURN_RIGHT = "RETURN_RIGHT"
    POST_OVERTAKE = "POST_OVERTAKE"


def _build_left_overtake_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.55
    cfg.lateral.lane_border_margin = 0.30
    cfg.longitudinal.max_lat_accel = 2.4
    cfg.perception.lane_change_front_gap = 6.5
    cfg.perception.lane_change_rear_gap = 7.5
    cfg.perception.lane_change_ttc_min = 2.0
    return cfg


class LeftOvertakeController(BaseSceneController):
    """Scene controller for Element 14: Left-Lane Overtake."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_left_overtake_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.base_path: ReferencePath | None = None
        self.active_path: ReferencePath | None = None
        self.state: OvertakeState = OvertakeState.CRUISE_FOLLOW

        self._target_obs_id: int | None = None
        self._lane_width: float = 3.5
        self._lc_end_s: float = 0.0
        self._active_s_ret: float = 16.0
        self._nearly_passed: bool = False
        self._active_speed_limit: float | None = None
        self._completed_pass: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.base_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self.active_path = self.base_path
        self.state = OvertakeState.CRUISE_FOLLOW
        self._target_obs_id = None
        self._lane_width = 3.5
        self._lc_end_s = 0.0
        self._active_s_ret = 16.0
        self._nearly_passed = False
        self._active_speed_limit = None
        self._completed_pass = False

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

        # State machine transitions
        if self.state == OvertakeState.CRUISE_FOLLOW:
            min_rem_for_overtake = 14.0 if (lead_base is not None and lead_base.lead_speed < 0.8) else 18.0
            trigger_gap = max(29.0, min(36.0, 2.8 * max(speed, 0.0) + 18.0))
            ready_to_initiate = speed >= 0.7 or (lead_base is not None and lead_base.gap < 14.0)
            if (
                lead_base is not None
                and ready_to_initiate
                and lead_base.gap < trigger_gap
                and (lead_base.lead_speed < v_cruise_nom - 1.0 or lead_base.gap < 16.0)
                and rem_route > min_rem_for_overtake
            ):
                left_ok = (
                    lane_match.left_crossable
                    if (lane_match is not None and lane_match.projection.distance <= 2.5)
                    else True
                )
                left_gap = check_adjacent_lane_gap(
                    projected_base,
                    direction=+1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=self.config.vehicle.length,
                    cfg=self.config.perception,
                )
                if left_ok and left_gap.is_safe:
                    # Prefer a smooth 22 m quintic lane change whenever gap & route permit so curvature
                    # stays low (~0.045 rad/m) and never stalls MetaCar's 1st->2nd gear upshift at 4.8 m/s.
                    desired_s_trans = max(speed * 2.6, min(22.0, 0.80 * lead_base.gap))
                    s_trans = max(12.0, min(22.0, desired_s_trans, max(12.0, 0.42 * rem_route)))
                    self.active_path = generate_lateral_offset_path(
                        base_path=self.base_path,
                        s_start=ego_base_s,
                        s_transition=s_trans,
                        target_d=self._lane_width,
                        start_d=ego_base_d,
                        s_hold=max(rem_route, 60.0),
                        s_return=None,
                        lane_match=None,
                    )
                    self._target_obs_id = lead_base.obstacle.id
                    self._lc_end_s = ego_base_s + s_trans
                    self._completed_pass = False
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = OvertakeState.CHANGE_LEFT
                    logger.info(
                        "LeftOvertake: CRUISE_FOLLOW -> CHANGE_LEFT (gap=%.1f, lead_v=%.2f, rem=%.1f, s_trans=%.1f)",
                        lead_base.gap,
                        lead_base.lead_speed,
                        rem_route,
                        s_trans,
                    )

        elif self.state == OvertakeState.CHANGE_LEFT:
            if abs(ego_base_d - self._lane_width) < 0.45 or ego_base_s >= self._lc_end_s + 2.0:
                self.state = OvertakeState.PASSING
                logger.info("LeftOvertake: CHANGE_LEFT -> PASSING (d=%.2f, rem=%.1f)", ego_base_d, rem_route)

        elif self.state == OvertakeState.PASSING:
            passed_target = True
            self._nearly_passed = True
            for po in projected_base:
                if not (po.is_vehicle or po.is_static_hazard):
                    continue
                if abs(po.d) <= 0.55 * self._lane_width:
                    # Still alongside or behind a vehicle in original lane
                    clear_rear = 0.5 * (self.config.vehicle.length + max(po.obstacle.length, 4.5)) + 1.5
                    if po.rel_s > -clear_rear and po.rel_s < 12.0:
                        passed_target = False
                        if po.rel_s > -0.5:
                            self._nearly_passed = False
                        break
                    if self._target_obs_id is not None and po.obstacle.id == self._target_obs_id and po.rel_s > -clear_rear:
                        passed_target = False
                        if po.rel_s > -0.5:
                            self._nearly_passed = False
                        break

            right_ok = (
                lane_match.right_crossable
                if (lane_match is not None and lane_match.projection.distance <= 2.5)
                else True
            )
            # Check original lane gap from left lane perspective (direction = -1)
            if self.active_path is not None:
                proj_active = self.active_path.project(ego_x, ego_y)
                projected_active = project_obstacles(
                    msg.obstacles,
                    path=self.active_path,
                    ego_s=proj_active.s,
                    ego_speed=speed,
                    ego_length=self.config.vehicle.length,
                )
                right_gap = check_adjacent_lane_gap(
                    projected_active,
                    direction=-1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=self.config.vehicle.length,
                    cfg=self.config.perception,
                )
            else:
                right_gap = check_adjacent_lane_gap(
                    projected_base,
                    direction=0,
                    ego_speed=speed,
                    lane_width=0.0,
                    ego_length=self.config.vehicle.length,
                    cfg=self.config.perception,
                )

            # Once we have clearly passed the slower vehicle, allow prompt return with safe bumper gaps
            # (we are faster than the overtaken car so rear_gap >= 3.0 m is safe and crisp).
            return_safe = (
                right_gap.is_safe
                or (
                    passed_target
                    and right_gap.front_gap >= 5.0
                    and right_gap.rear_gap >= 2.2
                    and right_gap.min_ttc >= 1.6
                )
            )
            # Only force returning without passing right before the finish line if there is clear room
            # ahead in the destination lane (prevents cutting back behind the slow car 25 m too early!).
            urgent_return = (
                (passed_target and rem_route < 18.0 and right_gap.front_gap > 2.5 and right_gap.rear_gap > 2.0)
                or (not passed_target and rem_route < 11.0 and right_gap.front_gap > 4.5 and right_gap.rear_gap > 2.5)
            )
            if (passed_target and right_ok and return_safe) or (urgent_return and right_ok):
                # Size return length so the lane return finishes cleanly BEFORE the endpoint (leaving
                # straight settling room when rem_route permits, and never extending past the endpoint!).
                if rem_route >= 14.0:
                    s_ret = max(10.0, min(16.0, max(speed, 4.5) * 1.45, 0.72 * rem_route))
                else:
                    s_ret = max(8.0, min(11.0, 0.78 * rem_route))
                self.active_path = generate_lateral_offset_path(
                    base_path=self.base_path,
                    s_start=ego_base_s,
                    s_transition=s_ret,
                    target_d=0.0,
                    start_d=ego_base_d,
                    s_hold=max(rem_route, 60.0),
                    s_return=None,
                    lane_match=None,
                )
                self._lc_end_s = ego_base_s + s_ret
                self._active_s_ret = s_ret
                self._completed_pass = passed_target
                self.lat_ctrl.reset(keep_calibration=True)
                self.state = OvertakeState.RETURN_RIGHT
                logger.info(
                    "LeftOvertake: PASSING -> RETURN_RIGHT (passed=%s, rem=%.1f, s_ret=%.1f, fg=%.1f, rg=%.1f)",
                    passed_target,
                    rem_route,
                    s_ret,
                    right_gap.front_gap,
                    right_gap.rear_gap,
                )

        elif self.state == OvertakeState.RETURN_RIGHT:
            if abs(ego_base_d) < 0.40 or ego_base_s >= self._lc_end_s + 2.0:
                self.active_path = self.base_path
                self.lat_ctrl.reset(keep_calibration=True)
                self.state = OvertakeState.POST_OVERTAKE if self._completed_pass else OvertakeState.CRUISE_FOLLOW
                logger.info("LeftOvertake: RETURN_RIGHT -> %s (d=%.2f)", self.state.value, ego_base_d)

        # Select tracking path and border guard
        track_path = self.active_path if self.active_path is not None else self.base_path
        guard_match = lane_match if self.state in (OvertakeState.CRUISE_FOLLOW, OvertakeState.PASSING, OvertakeState.POST_OVERTAKE) else None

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
        lead_lat_margin = 1.25 if self.state == OvertakeState.CHANGE_LEFT else None
        lead_track = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )

        # Manage overtaking & return cornering speed:
        # - While still catching/passing the slower car (_nearly_passed=False), keep brisk overtaking
        #   speed (up to 13.2 m/s) so we clear it early with generous remaining distance for RETURN_RIGHT!
        # - Once our rear bumper is nearly past the overtaken car (_nearly_passed=True) and during
        #   RETURN_RIGHT, smoothly moderate cornering speed to match s_ret so we return dead-center
        #   and straightened BEFORE the endpoint (never overshooting the finish zone!).
        eff_speed_limit = self._active_speed_limit
        state_cap: float | None = None
        if self.state == OvertakeState.PASSING:
            if self._nearly_passed and rem_route < 30.0:
                state_cap = clamp(6.6 + (rem_route - 10.0) * (2.2 / 20.0), 6.4, 8.8)
            else:
                state_cap = 11.8
        elif self.state == OvertakeState.RETURN_RIGHT:
            # Match return speed to the planned quintic return length s_ret so lateral error stays < 0.20 m.
            state_cap = clamp(0.52 * self._active_s_ret, 5.8, 7.6)
        elif self.state == OvertakeState.POST_OVERTAKE and rem_route < 10.0:
            state_cap = 7.5
        if state_cap is not None:
            eff_speed_limit = min(eff_speed_limit, state_cap) if eff_speed_limit is not None else state_cap

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=eff_speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_track.gap if lead_track is not None else None,
            lead_speed=lead_track.lead_speed if lead_track is not None else None,
            slope_rad=path_slope,
            steering_cmd=lat_out.steering,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=self.state == OvertakeState.CHANGE_LEFT,
            right_blinker_on=self.state == OvertakeState.RETURN_RIGHT,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(LeftOvertakeController()).run()


if __name__ == "__main__":
    main()
