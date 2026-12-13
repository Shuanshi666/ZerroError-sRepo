"""Scene 20: Right Turn with Pedestrians (有行人右转).

Signalized right turn with vulnerable road users (pedestrians/cyclists):
- Touching a pedestrian results in 0 points; strictly yield to all VRUs near the
  crosswalk or right-turn corridor using `find_vulnerable_road_users` plus short-horizon
  motion prediction.
- Stop within 0~3 m before the stop line on red/yellow light.
- Strictly avoid lane-line crossing and keep |a| <= 5.0 m/s^2.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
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
from core.perception import VULNERABLE_OBSTACLE_TYPES  # noqa: E402

logger = logging.getLogger(__name__)


class PedestrianRightController(BaseSceneController):
    """Controller for Scene 20: signalized right turn with strict VRU yielding."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        # Wide enough VRU corridor to catch crossing pedestrians without freezing for stationary sidewalk bystanders
        cfg.perception.pedestrian_lateral_margin = 2.8
        cfg.perception.pedestrian_lookahead = 28.0
        cfg.perception.red_light_stop_target_dist = 1.5
        cfg.longitudinal.max_lat_accel = 2.0
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None

        self._turn_s_start: float | None = None
        self._turn_s_end: float | None = None
        self._vru_hold_timer: float = 0.0
        self._tl_monitor = TrafficLightMonitor(allow_synced_circular=False, only_first_light=True)
        self._last_log_state: str = ""

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.lat.reset()
        self.lon.reset()
        self._vru_hold_timer = 0.0
        self._tl_monitor.reset()
        self._last_log_state = ""
        self._locate_right_turn_zone()

    def _locate_right_turn_zone(self) -> None:
        if self.ref_path is None or len(self.ref_path) < 5:
            return
        # Negative curvature corresponds to right turn (CW)
        right_indices = [i for i, k in enumerate(self.ref_path.curvatures) if k < -0.025]
        if right_indices:
            self._turn_s_start = float(self.ref_path.s[right_indices[0]])
            self._turn_s_end = float(self.ref_path.s[right_indices[-1]])

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate
            self._locate_right_turn_zone()

    def _compute_vru_stop_distance(
        self,
        msg: SimCarMsg,
        ego_s: float,
        ego_len: float,
        projected: list,
    ) -> float | None:
        """Compute conservative stop distance for any current or predicted VRU conflict."""
        assert self.ref_path is not None
        min_stop: float | None = None

        # 1. Direct corridor check via core.perception.find_vulnerable_road_users
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)
        for vru in vrus:
            # Ignore completely stationary pedestrians safely off the roadway on the sidewalk
            if vru.speed < 0.15 and abs(vru.d) > 2.05:
                continue
            d_stop = max(0.0, vru.rel_s - 0.5 * ego_len - 4.0)
            min_stop = d_stop if min_stop is None else min(min_stop, d_stop)

        # 2. Short-horizon constant-velocity prediction (0.5s ~ 3.0s) for crossing VRUs
        for obs in msg.obstacles:
            if obs.type not in VULNERABLE_OBSTACLE_TYPES:
                continue
            vx_w, vy_w = obstacle_world_velocity(obs)
            obs_spd = math.hypot(vx_w, vy_w)
            if obs_spd < 0.15:
                continue
            for t_pred in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                px = obs.pos_x + vx_w * t_pred
                py = obs.pos_y + vy_w * t_pred
                p_proj = self.ref_path.project(px, py)
                rel_s = p_proj.s - ego_s
                if -1.0 <= rel_s <= 24.0 and abs(p_proj.d) <= 2.4:
                    d_stop = max(0.0, rel_s - 0.5 * ego_len - 4.0)
                    min_stop = d_stop if min_stop is None else min(min_stop, d_stop)
                    break

        return min_stop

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

        projected = project_obstacles(
            msg.obstacles,
            self.ref_path,
            ego_s,
            speed,
            ego_length=ego_len,
            traffic_light_groups=msg.traffic_light_groups,
        )
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

        # Evaluate right-turn traffic light (handles dedicated right arrow AND circular full-disc green)
        tl_dec = self._tl_monitor.evaluate(
            msg.traffic_light_groups,
            self.ref_path,
            ego_s,
            speed,
            dt=max(dt, 1e-3),
            projected_obstacles=projected,
            roads=roads,
            current_road_id=road_id,
            turn_intent="right",
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        stop_dist: float | None = None
        if tl_dec.should_stop and tl_dec.stop_distance is not None:
            stop_dist = tl_dec.stop_distance

        # Strict VRU yielding with short release hysteresis
        vru_stop = self._compute_vru_stop_distance(msg, ego_s, ego_len, projected)
        force_hold = False
        if vru_stop is not None:
            self._vru_hold_timer = 0.55
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)
            if vru_stop <= 0.4 and speed <= 0.3:
                force_hold = True
        elif self._vru_hold_timer > 0.0:
            self._vru_hold_timer = max(0.0, self._vru_hold_timer - dt)
            if speed <= 0.3:
                force_hold = True

        # Speed envelope: gentle through the right-turn / crosswalk zone
        sign_limit = parse_speed_limit_signs(msg.obstacles, self.ref_path, ego_s)
        speed_limit = min(sign_limit, self.config.vehicle.max_speed_mps) if sign_limit else self.config.vehicle.max_speed_mps
        near_right_turn = (
            self._turn_s_start is not None
            and self._turn_s_end is not None
            and (self._turn_s_start - 12.0) <= ego_s <= (self._turn_s_end + 8.0)
        )
        if near_right_turn:
            speed_limit = min(speed_limit, 5.8)

        max_curv = self.ref_path.max_abs_curvature_ahead(ego_s, ego_s + max(16.0, speed * 2.0))

        lat_out = self.lat.compute(
            ego_x,
            ego_y,
            ego_yaw,
            speed,
            self.ref_path,
            dt=dt,
            lane_match=lane_match,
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
            force_hold=force_hold,
        )

        blinker_right = near_right_turn or (
            self._turn_s_start is not None and 0.0 <= self._turn_s_start - ego_s <= 35.0
        )

        state_sig = f"{tl_dec.reason}|{tl_dec.light_state}|vru={vru_stop is not None}|lead={lead is not None}"
        if state_sig != self._last_log_state:
            logger.info(
                "PedestrianRight tl=%s(%s, rem=%s) vru_stop=%s lead_gap=%s stop_dist=%s ego_s=%.1f",
                tl_dec.reason,
                tl_dec.light_state.name if tl_dec.light_state else "None",
                f"{tl_dec.remaining_time:.1f}" if tl_dec.remaining_time is not None else "-",
                f"{vru_stop:.2f}" if vru_stop is not None else "None",
                f"{lead.gap:.2f}" if lead is not None else "None",
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
            )
            self._last_log_state = state_sig

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            right_blinker_on=blinker_right,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(PedestrianRightController()).run()


if __name__ == "__main__":
    main()
