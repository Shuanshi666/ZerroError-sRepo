"""Element 11: Lane Change (车辆变道).

Changes lanes smoothly to the destination lane only across dashed (crossable)
lane markings using `generate_lateral_offset_path`, activates the appropriate
turn signal, checks adjacent lane gaps, and avoids solid-line violations.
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
    build_reference_path,
    check_adjacent_lane_gap,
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


class LaneChangeState(Enum):
    WAIT_DASHED = "WAIT_DASHED"
    SIGNAL_PREP = "SIGNAL_PREP"
    CHANGING = "CHANGING"
    FOLLOW_TARGET = "FOLLOW_TARGET"


def _build_lane_change_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 60.0 / 3.6
    cfg.lateral.pure_pursuit_weight = 0.55
    cfg.lateral.lane_border_margin = 0.30
    cfg.longitudinal.max_lat_accel = 2.0
    cfg.perception.lane_change_front_gap = 7.5
    cfg.perception.lane_change_rear_gap = 9.0
    cfg.perception.lane_change_ttc_min = 2.4
    return cfg


class LaneChangeController(BaseSceneController):
    """Scene controller for Element 11: Lane Change."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or _build_lane_change_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)

        self.route_path: ReferencePath | None = None
        self.initial_lane_path: ReferencePath | None = None
        self.target_lane_path: ReferencePath | None = None
        self.active_lc_path: ReferencePath | None = None
        self.state: LaneChangeState = LaneChangeState.WAIT_DASHED

        self._initial_lane_id: str | None = None
        self._target_lane_id: str | None = None
        self._lc_direction: int = 0  # +1 left, -1 right
        self._lc_target_d: float = 0.0
        self._lc_end_s: float = 0.0
        self._signal_timer: float = 0.0
        self._active_speed_limit: float | None = None
        self._initialized_lanes: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.route_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self.initial_lane_path = None
        self.target_lane_path = None
        self.active_lc_path = None
        self.state = LaneChangeState.WAIT_DASHED
        self._initial_lane_id = None
        self._target_lane_id = None
        self._lc_direction = 0
        self._lc_target_d = 0.0
        self._lc_end_s = 0.0
        self._signal_timer = 0.0
        self._active_speed_limit = None
        self._initialized_lanes = False

    def _init_lane_goal(self, ego_x: float, ego_y: float, ego_yaw: float, msg: SimCarMsg) -> None:
        if self._initialized_lanes:
            return
        if self.route_path is None or len(self.route_path) < 2:
            self.route_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
        if self.route_path is None or len(self.route_path) < 2:
            return

        roads = self.static_data.roads if self.static_data else []
        ego_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        # Determine destination point from live scene_status, sub_scenes, or route end
        end_x = float(self.route_path.points[-1, 0])
        end_y = float(self.route_path.points[-1, 1])
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            end_x, end_y = float(ep.x), float(ep.y)
        elif self.static_data and self.static_data.sub_scenes:
            ep = self.static_data.sub_scenes[0].end_point
            if ep is not None:
                end_x, end_y = float(ep.x), float(ep.y)

        end_match = match_ego_to_lane(end_x, end_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        if ego_match is not None and len(ego_match.lane.path_points) >= 2:
            # Verify matched lane direction aligns with ego_yaw (never track opposite-direction lane!)
            lane_hdg = ego_match.projection.heading
            if math.cos(lane_hdg - ego_yaw) < 0.0:
                self.state = LaneChangeState.FOLLOW_TARGET
                self._initialized_lanes = True
                return

            self._initial_lane_id = ego_match.lane.id
            self.initial_lane_path = build_reference_path(ego_match.lane.path_points, spacing=0.5, smooth_window=5)
            end_proj = self.initial_lane_path.project(end_x, end_y)
            lane_w = max(ego_match.lane.width, 3.5)

            if end_match is not None:
                self._target_lane_id = end_match.lane.id
                if len(end_match.lane.path_points) >= 2 and math.cos(end_match.projection.heading - ego_yaw) > 0.3:
                    self.target_lane_path = build_reference_path(end_match.lane.path_points, spacing=0.5, smooth_window=5)

            # Compute exact lateral offset from initial lane to destination lane centerline
            exact_d = float(end_proj.d)
            if self.target_lane_path is not None and len(self.target_lane_path) >= 2:
                tgt_ego_proj = self.target_lane_path.project(ego_x, ego_y)
                s_ref = min(tgt_ego_proj.s + 12.0, self.target_lane_path.total_length)
                tx, ty, _, _, _, _ = self.target_lane_path.sample_at_s(s_ref)
                ref_proj = self.initial_lane_path.project(tx, ty)
                if abs(ref_proj.d) >= 1.4:
                    exact_d = float(ref_proj.d)

            if abs(exact_d) >= 1.4:
                self._lc_direction = 1 if exact_d > 0.0 else -1
                # Use exact lane-center lateral distance (handles 3.5 m, 3.75 m, 4.0 m lanes cleanly!)
                self._lc_target_d = exact_d
            elif ego_match.lane.left_lane_id and ego_match.lane.left_lane_id == self._target_lane_id:
                self._lc_direction = 1
                self._lc_target_d = lane_w
            elif ego_match.lane.right_lane_id and ego_match.lane.right_lane_id == self._target_lane_id:
                self._lc_direction = -1
                self._lc_target_d = -lane_w
            else:
                # Route already stays in same lane or geometry handles it
                self.state = LaneChangeState.FOLLOW_TARGET
        else:
            self.state = LaneChangeState.FOLLOW_TARGET

        logger.info(
            "LaneChange init: state=%s dir=%+d target_d=%.2f init_lane=%s tgt_lane=%s end=(%.2f,%.2f)",
            self.state.value,
            self._lc_direction,
            self._lc_target_d,
            self._initial_lane_id,
            self._target_lane_id,
            end_x,
            end_y,
        )
        self._initialized_lanes = True

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)

        self._init_lane_goal(ego_x, ego_y, ego_yaw, msg)

        if self.route_path is None or len(self.route_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        base_lane_path = self.initial_lane_path if self.initial_lane_path is not None and len(self.initial_lane_path) >= 2 else self.route_path
        base_proj = base_lane_path.project(ego_x, ego_y)
        lane_w = max(lane_match.lane.width, 3.5) if lane_match is not None else 3.5

        projected_base = project_obstacles(
            msg.obstacles,
            path=base_lane_path,
            ego_s=base_proj.s,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
        )

        # State transitions
        if self.state == LaneChangeState.WAIT_DASHED:
            crossable = False
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable
            else:
                crossable = True

            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=self.config.vehicle.length,
                cfg=self.config.perception,
            )
            if crossable and gap_status.is_safe:
                self.state = LaneChangeState.SIGNAL_PREP
                self._signal_timer = 0.0

        elif self.state == LaneChangeState.SIGNAL_PREP:
            self._signal_timer += max(dt, 1e-3)
            crossable = True
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable
            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=self.config.vehicle.length,
                cfg=self.config.perception,
            )
            if not crossable or not gap_status.is_safe:
                self.state = LaneChangeState.WAIT_DASHED
                self._signal_timer = 0.0
            elif self._signal_timer >= 0.20:
                rem_lane = max(base_lane_path.total_length - base_proj.s, 15.0)
                s_trans = max(11.0, min(26.0, max(speed, 4.5) * 2.2, 0.55 * rem_lane))
                self.active_lc_path = generate_lateral_offset_path(
                    base_path=base_lane_path,
                    s_start=base_proj.s,
                    s_transition=s_trans,
                    target_d=self._lc_target_d,
                    start_d=base_proj.d,
                    s_hold=max(base_lane_path.total_length - base_proj.s, 40.0),
                    s_return=None,
                    lane_match=None,  # Already verified crossable dashed border
                )
                self._lc_end_s = base_proj.s + s_trans
                self.lat_ctrl.reset(keep_calibration=True)
                self.state = LaneChangeState.CHANGING
                logger.info(
                    "LaneChange: SIGNAL_PREP -> CHANGING (dir=%+d, target_d=%.2f, s_trans=%.1f)",
                    self._lc_direction,
                    self._lc_target_d,
                    s_trans,
                )

        elif self.state == LaneChangeState.CHANGING:
            # Wait until ego actually centers inside the target lane (NOT merely crossing the midpoint!)
            reached_target_lane = (
                abs(base_proj.d - self._lc_target_d) < 0.40
                or base_proj.s >= self._lc_end_s + 2.0
            )
            if reached_target_lane:
                self.state = LaneChangeState.FOLLOW_TARGET
                self.lat_ctrl.reset(keep_calibration=True)
                logger.info("LaneChange: CHANGING -> FOLLOW_TARGET (d=%.2f, target_d=%.2f)", base_proj.d, self._lc_target_d)

        # Select tracking path and border guard
        if self.state in (LaneChangeState.WAIT_DASHED, LaneChangeState.SIGNAL_PREP):
            track_path = base_lane_path
            guard_match = lane_match
        elif self.state == LaneChangeState.CHANGING and self.active_lc_path is not None:
            track_path = self.active_lc_path
            guard_match = None  # Intentionally crossing verified dashed line
        else:
            # Follow destination lane centerline directly (NOT self.route_path, which in MetaCar
            # can still lie on the original lane and pull the car back onto the lane divider!).
            if self.target_lane_path is not None and len(self.target_lane_path) >= 2:
                track_path = self.target_lane_path
            elif self.active_lc_path is not None and len(self.active_lc_path) >= 2:
                track_path = self.active_lc_path
            else:
                track_path = self.route_path
            guard_match = lane_match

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

        # Speed limit and lead vehicle safety along active tracking path
        sign_limit = parse_speed_limit_signs(msg.obstacles, path=track_path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        max_curv = track_path.max_abs_curvature_ahead(ego_s, min(ego_s + 28.0, track_path.total_length))
        _, _, _, _, _, path_slope = track_path.sample_at_s(ego_s)

        projected_track = project_obstacles(
            msg.obstacles,
            path=track_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
        )
        lead_lat_margin = 1.15 if self.state == LaneChangeState.CHANGING else None
        lead = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=self.config.vehicle.length,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )

        # Slightly moderate speed during active lateral transition for crisp tracking
        speed_limit = self._active_speed_limit
        if self.state == LaneChangeState.CHANGING:
            lc_cap = 13.5
            speed_limit = min(speed_limit, lc_cap) if speed_limit is not None else lc_cap

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            slope_rad=path_slope,
        )

        signaling = self.state in (LaneChangeState.SIGNAL_PREP, LaneChangeState.CHANGING)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=signaling and self._lc_direction > 0,
            right_blinker_on=signaling and self._lc_direction < 0,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(LaneChangeController()).run()


if __name__ == "__main__":
    main()
