"""Scene 19: Unprotected Left Turn (无保护左转).

Signalized intersection with dense oncoming straight traffic:
- Stop within 0~3 m before the stop line on red/yellow light.
- On green light, predict oncoming straight vehicles' arrival and clearance windows
  at the conflict zone and only commit to the left turn when a safe time gap exists.
- Strictly avoid lane-line crossing and keep |a| <= 5.0 m/s^2.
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

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
    ObstacleInfo,
    SceneStaticData,
    SimCarMsg,
    TrafficLightState,
    VehicleControl,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralController,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    TrafficLightMonitor,
    angle_diff,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    evaluate_traffic_light,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    match_ego_to_lane,
    obstacle_world_velocity,
    parse_speed_limit_signs,
    project_obstacles,
)
from core.perception import VEHICLE_OBSTACLE_TYPES  # noqa: E402

logger = logging.getLogger(__name__)


class LeftTurnState(Enum):
    """State machine for unprotected left turn."""

    APPROACH = "APPROACH"
    WAIT_LIGHT = "WAIT_LIGHT"
    WAIT_GAP = "WAIT_GAP"
    COMMIT_TURN = "COMMIT_TURN"
    POST_TURN = "POST_TURN"


class UnprotectedLeftController(BaseSceneController):
    """Controller for Scene 19: signalized unprotected left turn across oncoming traffic."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        cfg.perception.red_light_stop_target_dist = 1.5
        cfg.perception.yellow_stop_time_threshold = 2.5
        cfg.longitudinal.max_lat_accel = 2.0
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self.turn_state: LeftTurnState = LeftTurnState.APPROACH

        self._conflict_center: tuple[float, float] | None = None
        self._conflict_s_start: float | None = None
        self._conflict_s_end: float | None = None
        self._approach_heading: float | None = None
        self._gap_clear_timer: float = 0.0
        self._tl_monitor = TrafficLightMonitor(allow_synced_circular=False, only_first_light=True)
        self._last_log_state: str = ""

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.lat.reset()
        self.lon.reset()
        self.turn_state = LeftTurnState.APPROACH
        self._gap_clear_timer = 0.0
        self._tl_monitor.reset()
        self._last_log_state = ""
        self._analyze_left_turn_geometry()

    def _analyze_left_turn_geometry(self) -> None:
        """Locate the high-curvature left-turn conflict zone along the reference path."""
        if self.ref_path is None or len(self.ref_path) < 5:
            return
        curv = self.ref_path.curvatures
        # Positive curvature corresponds to left turn (CCW)
        left_indices = [i for i, k in enumerate(curv) if k > 0.025]
        if left_indices:
            i0 = left_indices[0]
            i1 = left_indices[-1]
            im = left_indices[len(left_indices) // 2]
            self._conflict_s_start = float(self.ref_path.s[i0])
            self._conflict_s_end = float(self.ref_path.s[i1])
            self._conflict_center = (
                float(self.ref_path.points[im, 0]),
                float(self.ref_path.points[im, 1]),
            )
            pre_idx = max(0, i0 - 4)
            self._approach_heading = float(self.ref_path.headings[pre_idx])

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate
            self._analyze_left_turn_geometry()

    def _is_oncoming_gap_safe(
        self,
        obstacles: list[ObstacleInfo],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_speed: float,
    ) -> bool:
        """Predict oncoming straight vehicles' conflict arrival/exit time windows."""
        if self._conflict_center is not None:
            cx, cy = self._conflict_center
        else:
            cx = ego_x + 14.0 * math.cos(ego_yaw)
            cy = ego_y + 14.0 * math.sin(ego_yaw)

        approach_yaw = self._approach_heading if self._approach_heading is not None else ego_yaw
        oncoming_yaw = approach_yaw + math.pi

        # Estimated time for ego to cross and clear the oncoming lanes
        dist_to_clear = math.hypot(cx - ego_x, cy - ego_y) + 9.0
        eff_turn_speed = max(ego_speed, 4.2)
        t_ego_clear = dist_to_clear / eff_turn_speed + 1.4
        safety_margin = 1.6

        for obs in obstacles:
            if obs.type not in VEHICLE_OBSTACLE_TYPES:
                continue
            vx_w, vy_w = obstacle_world_velocity(obs)
            obs_speed = math.hypot(vx_w, vy_w)
            obs_yaw = math.atan2(vy_w, vx_w) if obs_speed > 0.6 else metacar_ori_z_to_yaw(obs.ori_z)

            # Oncoming straight vehicle travels roughly opposite to ego's approach heading
            if abs(angle_diff(obs_yaw, oncoming_yaw)) > math.radians(65.0):
                continue

            # Stationary vehicles (e.g. stopped behind the opposite stop line) must NOT deadlock
            # unprotected left turn unless they physically obstruct our left-turn curve.
            if obs_speed < 0.35:
                if self.ref_path is not None:
                    p_obs = self.ref_path.project(obs.pos_x, obs.pos_y)
                    if (
                        self._conflict_s_start is not None
                        and self._conflict_s_end is not None
                        and (self._conflict_s_start - 1.0) <= p_obs.s <= (self._conflict_s_end + 1.0)
                        and abs(p_obs.d) <= 2.1
                    ):
                        return False
                continue

            # Vector from obstacle to conflict center projected onto obstacle heading
            dx = cx - obs.pos_x
            dy = cy - obs.pos_y
            along = dx * math.cos(obs_yaw) + dy * math.sin(obs_yaw)
            lateral = abs(-dx * math.sin(obs_yaw) + dy * math.cos(obs_yaw))

            # Ignore vehicles far laterally from the conflict zone or already well past it
            if lateral > 8.5 or along < -(obs.length + 5.0) or along > 75.0:
                continue

            # Moving vehicle already inside or immediately entering conflict zone
            if along <= 7.0:
                return False

            # Predict arrival and exit window of moving oncoming vehicle
            v_pred = max(obs_speed, 1.5)
            t_arrive = max(0.0, (along - 0.5 * obs.length - 3.5) / v_pred)
            t_exit = (along + 0.5 * obs.length + 5.0) / v_pred
            if t_arrive < (t_ego_clear + safety_margin) and t_exit > -0.3:
                return False

        return True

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

        proj = self.ref_path.project(ego_x, ego_y, hint_index=self.lat._last_index)
        ego_s = proj.s
        _, _, _, _, _, slope_rad = self.ref_path.sample_at_s(ego_s)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        road_id = lane_match.road.id if lane_match else None

        projected = project_obstacles(msg.obstacles, self.ref_path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        # Evaluate left-turn traffic light (handles dedicated left arrow AND circular/unprotected straight green)
        tl_dec = self._tl_monitor.evaluate(
            msg.traffic_light_groups,
            self.ref_path,
            ego_s,
            speed,
            dt=max(dt, 1e-3),
            projected_obstacles=None,  # Oncoming conflict is handled directly by _is_oncoming_gap_safe
            roads=roads,
            current_road_id=road_id,
            turn_intent="left",
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        # Determine stop distance from traffic light, oncoming gap, and VRUs
        stop_dist: float | None = None
        if tl_dec.should_stop and tl_dec.stop_distance is not None:
            stop_dist = tl_dec.stop_distance
            if self.turn_state in (LeftTurnState.APPROACH, LeftTurnState.WAIT_GAP):
                self.turn_state = LeftTurnState.WAIT_LIGHT
        else:
            # Check whether we are approaching the left-turn conflict zone
            in_pre_conflict = (
                self._conflict_s_start is not None
                and -2.0 <= (self._conflict_s_start - ego_s) <= 22.0
            )
            past_conflict = self._conflict_s_end is not None and ego_s > self._conflict_s_end + 2.0

            if past_conflict:
                self.turn_state = LeftTurnState.POST_TURN
            elif self.turn_state != LeftTurnState.COMMIT_TURN and in_pre_conflict:
                gap_safe = self._is_oncoming_gap_safe(msg.obstacles, ego_x, ego_y, ego_yaw, speed)
                if gap_safe:
                    self._gap_clear_timer += dt
                else:
                    self._gap_clear_timer = 0.0

                if self._gap_clear_timer >= 0.25:
                    self.turn_state = LeftTurnState.COMMIT_TURN
                else:
                    self.turn_state = LeftTurnState.WAIT_GAP
                    wait_s = (self._conflict_s_start - 1.8) if self._conflict_s_start is not None else ego_s
                    stop_dist = max(0.0, wait_s - (ego_s + 0.5 * ego_len))
            elif self.turn_state == LeftTurnState.WAIT_LIGHT:
                self.turn_state = LeftTurnState.APPROACH

        # Always yield to vulnerable road users on the path
        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.8)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        # Speed limit and curve preview
        sign_limit = parse_speed_limit_signs(msg.obstacles, self.ref_path, ego_s)
        speed_limit = min(sign_limit, self.config.vehicle.max_speed_mps) if sign_limit else self.config.vehicle.max_speed_mps
        if self.turn_state == LeftTurnState.WAIT_GAP:
            speed_limit = min(speed_limit, 6.0)
        elif self.turn_state == LeftTurnState.COMMIT_TURN:
            speed_limit = min(speed_limit, 9.5)

        max_curv = self.ref_path.max_abs_curvature_ahead(ego_s, ego_s + max(18.0, speed * 2.2))

        lat_out = self.lat.compute(
            ego_x,
            ego_y,
            ego_yaw,
            speed,
            self.ref_path,
            dt=dt,
            lane_match=lane_match if self.turn_state != LeftTurnState.COMMIT_TURN else None,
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

        blinker_left = self.turn_state in (
            LeftTurnState.WAIT_LIGHT,
            LeftTurnState.WAIT_GAP,
            LeftTurnState.COMMIT_TURN,
        ) or (self._conflict_s_start is not None and 0.0 <= self._conflict_s_start - ego_s <= 35.0)

        state_sig = f"{self.turn_state.value}|{tl_dec.reason}|{tl_dec.light_state}"
        if state_sig != self._last_log_state:
            logger.info(
                "UnprotectedLeft state=%s tl=%s(%s, rem=%s, stop=%s) ego_s=%.1f",
                self.turn_state.value,
                tl_dec.reason,
                tl_dec.light_state.name if tl_dec.light_state else "None",
                f"{tl_dec.remaining_time:.1f}" if tl_dec.remaining_time is not None else "-",
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
            )
            self._last_log_state = state_sig

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=blinker_left,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(UnprotectedLeftController()).run()


if __name__ == "__main__":
    main()
