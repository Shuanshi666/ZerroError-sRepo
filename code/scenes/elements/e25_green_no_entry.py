"""Scene 25: Green Light No Entry (绿灯禁行).

Intersection with congested/blocked exit beyond the stop line:
- Entering the intersection on green when the exit is blocked deducts 20 * v.
- Uses `evaluate_traffic_light` and `check_green_light_intersection_blockage` to
  confirm the exit is completely clear before crossing the stop line.
- Stops within 0~3 m before the stop line on red/yellow light or blocked green exit.
- Keeps |a| <= 5.0 m/s^2 and avoids lane-line crossing.
"""

from __future__ import annotations

import logging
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
    check_green_light_intersection_blockage,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    evaluate_traffic_light,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    match_ego_to_lane,
    parse_speed_limit_signs,
    points_to_array,
    project_obstacles,
)

logger = logging.getLogger(__name__)


class GreenNoEntryController(BaseSceneController):
    """Controller for Scene 25: green-light-no-entry intersection blockage avoidance."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        cfg.perception.red_light_stop_target_dist = 1.0
        cfg.perception.green_blockage_check_dist = 52.0
        cfg.perception.green_blockage_speed_thresh = 1.8
        cfg.perception.green_blockage_min_gap = 48.0
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._tl_monitor = TrafficLightMonitor(allow_synced_circular=False, only_first_light=True)
        self._waiting_for_clear: bool = False
        self._clear_confirm_timer: float = 0.0
        self._last_log_state: str = ""

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.lat.reset()
        self.lon.reset()
        self._tl_monitor.reset()
        self._waiting_for_clear = False
        self._clear_confirm_timer = 0.0
        self._last_log_state = ""

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate

    def _find_upcoming_stop_line_s(self, msg: SimCarMsg, ego_s: float) -> float | None:
        """Locate the arc length of the closest upcoming stop line along the reference path."""
        if self.ref_path is None or len(self.ref_path) < 2:
            return None
        roads = self.static_data.roads if self.static_data else []
        best_s: float | None = None

        for group in msg.traffic_light_groups:
            for light in group.traffic_lights:
                sl_s: float | None = None
                for road in roads:
                    if road.id == light.road_id and road.stop_line:
                        pts = points_to_array(road.stop_line)
                        sl_s = self.ref_path.project(float(pts[:, 0].mean()), float(pts[:, 1].mean())).s
                        break
                if sl_s is None:
                    sl_s = self.ref_path.project(light.position.x, light.position.y).s
                if ego_s - 0.5 <= sl_s <= ego_s + 80.0:
                    if best_s is None or sl_s < best_s:
                        best_s = sl_s
        return best_s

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
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        tl_dec = self._tl_monitor.evaluate(
            msg.traffic_light_groups,
            self.ref_path,
            ego_s,
            speed,
            dt=max(dt, 1e-3),
            projected_obstacles=projected,
            roads=roads,
            current_road_id=road_id,
            turn_intent="straight",
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        # Explicit secondary blockage check with hysteresis before releasing on GREEN
        stop_line_s = tl_dec.stop_line_s
        front_bumper_s = ego_s + 0.5 * ego_len
        before_stop_line = stop_line_s is not None and (stop_line_s - front_bumper_s) > -0.3

        stop_dist: float | None = None
        force_hold = False

        if tl_dec.should_stop and tl_dec.stop_distance is not None:
            stop_dist = tl_dec.stop_distance
            if tl_dec.reason == "green_intersection_blocked":
                self._waiting_for_clear = True
                self._clear_confirm_timer = 0.0
            if tl_dec.stop_distance <= 0.25 and speed <= 0.20:
                force_hold = True
        elif before_stop_line and stop_line_s is not None and tl_dec.light_state == TrafficLightState.GREEN:
            blocked = check_green_light_intersection_blockage(
                projected, stop_line_s, self.config.perception, path=self.ref_path
            )
            target_stop = max(0.0, (stop_line_s - front_bumper_s) - self.config.perception.red_light_stop_target_dist)
            if blocked:
                self._waiting_for_clear = True
                self._clear_confirm_timer = 0.0
                stop_dist = target_stop
                if target_stop <= 0.25 and speed <= 0.20:
                    force_hold = True
            elif self._waiting_for_clear:
                # Confirm exit remains clear briefly before crossing the stop line.
                # Only hold PARKING if already at standstill near the line — never slam a gently rolling
                # vehicle into 1-frame PARKING -> 9-frame NEUTRAL after the light is already GREEN & clear!
                self._clear_confirm_timer += dt
                if self._clear_confirm_timer < 0.15:
                    stop_dist = target_stop
                    if target_stop <= 0.12 and speed <= 0.05:
                        force_hold = True
                else:
                    self._waiting_for_clear = False
        else:
            self._waiting_for_clear = False
            self._clear_confirm_timer = 0.0

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.8)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        sign_limit = parse_speed_limit_signs(msg.obstacles, self.ref_path, ego_s)
        speed_limit = min(sign_limit, self.config.vehicle.max_speed_mps) if sign_limit else self.config.vehicle.max_speed_mps
        max_curv = self.ref_path.max_abs_curvature_ahead(ego_s, ego_s + max(18.0, speed * 2.2))

        lat_out = self.lat.compute(
            ego_x,
            ego_y,
            ego_yaw,
            speed,
            self.ref_path,
            dt=dt,
            lane_match=lane_match,
        )
        act_gear = msg.main_vehicle.gear if msg.main_vehicle else None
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
            actual_gear=act_gear,
        )

        state_sig = f"{tl_dec.reason}|{tl_dec.light_state}|wait={self._waiting_for_clear}"
        if state_sig != self._last_log_state:
            logger.info(
                "GreenNoEntry tl=%s(%s, rem=%s, sl_s=%s) stop_dist=%s ego_s=%.1f",
                tl_dec.reason,
                tl_dec.light_state.name if tl_dec.light_state else "None",
                f"{tl_dec.remaining_time:.1f}" if tl_dec.remaining_time is not None else "-",
                f"{tl_dec.stop_line_s:.1f}" if tl_dec.stop_line_s is not None else "-",
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
            )
            self._last_log_state = state_sig

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(GreenNoEntryController()).run()


if __name__ == "__main__":
    main()
