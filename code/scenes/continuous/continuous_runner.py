"""Continuous Scenarios 1~5 Unified Dispatcher (连续场景 1~5 统一调度器).

Design guarantees:
1. Zero modifications to `code/scenes/elements/e01~e27` (all 27 full-score controllers are reused
   read-only via dynamic name resolution, resilient to competition reordering of sub-scenes).
2. Seamless TC/ABS plant-ID & lateral yaw-calibration handoff across sub-scene transitions so every
   sub-scene keeps |a| <= 5.0 m/s^2 for the +10 acceleration bonus.
3. Dedicated `SlopeFollowStopController` for Continuous Scene 5 Element #7 ("上下坡跟车": 15 deg
   slope following >= 5 m + exact 5.0 m stop behind halted lead car for 5 s).
4. Automatic sub-scene teleport/restart detection (re-initializes current element cleanly without
   losing TC/ABS identification) and NEVER invokes `skip_level()` (preserving full time bonus).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
from typing import Type

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import CameraFrame, SceneStaticData, SimCarMsg, VehicleControl  # noqa: E402

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalController,
    ReferencePath,
    SingleVehicleRunner,
    VehicleConfig,
    deg_to_rad,
    extract_reference_path,
    find_lead_vehicle,
    match_ego_to_lane,
    metacar_ori_z_to_yaw,
    parse_speed_limit_signs,
    project_obstacles,
    wrap_angle,
)

# Read-only imports of the 27 full-score single-element controllers
from scenes.elements.e01_straight import StraightController  # noqa: E402
from scenes.elements.e02_stop import StopController  # noqa: E402
from scenes.elements.e03_follow import FollowController  # noqa: E402
from scenes.elements.e04_emergency_stop import EmergencyStopController  # noqa: E402
from scenes.elements.e05_right_angle_turn import RightAngleTurnController  # noqa: E402
from scenes.elements.e06_u_turn import UTurnController  # noqa: E402
from scenes.elements.e07_continuous_turn import ContinuousTurnController  # noqa: E402
from scenes.elements.e08_circular_turn import CircularTurnController  # noqa: E402
from scenes.elements.e09_speed_limit import SpeedLimitController  # noqa: E402
from scenes.elements.e10_ramp import RampController  # noqa: E402
from scenes.elements.e11_lane_change import LaneChangeController  # noqa: E402
from scenes.elements.e12_auxiliary_road import AuxiliaryRoadController  # noqa: E402
from scenes.elements.e13_roundabout import RoundaboutController  # noqa: E402
from scenes.elements.e14_left_overtake import LeftOvertakeController  # noqa: E402
from scenes.elements.e15_complex_overtake import ComplexOvertakeController  # noqa: E402
from scenes.elements.e16_slope_parking import SlopeParkingController  # noqa: E402
from scenes.elements.e17_t_junction import TJunctionController  # noqa: E402
from scenes.elements.e18_crossroad import CrossroadController  # noqa: E402
from scenes.elements.e19_unprotected_left import UnprotectedLeftController  # noqa: E402
from scenes.elements.e20_pedestrian_right import PedestrianRightController  # noqa: E402
from scenes.elements.e21_vertical_parking import VerticalParkingController  # noqa: E402
from scenes.elements.e22_parallel_parking import ParallelParkingController  # noqa: E402
from scenes.elements.e23_irregular_parking import IrregularParkingController  # noqa: E402
from scenes.elements.e24_slope_bay_parking import SlopeBayParkingController  # noqa: E402
from scenes.elements.e25_green_no_entry import GreenNoEntryController  # noqa: E402
from scenes.elements.e26_merge_in import MergeInController  # noqa: E402
from scenes.elements.e27_cut_out import CutOutController  # noqa: E402

logger = logging.getLogger(__name__)


class SlopeFollowStopController(BaseSceneController):
    """Specialized controller for Continuous Scene 5 Element #7: 上下坡跟车 (15 deg slope follow + 5m stop)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig(
            vehicle=VehicleConfig(max_speed_mps=45.0 / 3.6, default_cruise_margin_mps=0.8),
            lateral=LateralConfig(
                k_lookahead=0.60,
                min_lookahead=3.5,
                max_lookahead=18.0,
                pure_pursuit_weight=0.60,
                lane_border_margin=0.25,
            ),
            longitudinal=LongitudinalConfig(
                max_accel_target=2.4,
                accel_guard_start=2.0,
                accel_guard_hard=3.0,
                comfort_decel=1.55,
                max_lat_accel=1.8,
                precision_stop_enter_dist=10.0,
                precision_stop_tol=0.14,
            ),
        )
        super().__init__(cfg)
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ref_path: ReferencePath | None = None
        self._active_speed_limit: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = extract_reference_path(None, static_data, spacing=0.5, smooth_window=5)
        self._active_speed_limit = None

    def step(self, msg: SimCarMsg, frames: list[CameraFrame], dt: float) -> VehicleControl:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
        path = self.ref_path
        pose = msg.pose_gnss
        ego_x, ego_y = float(pose.pos_x), float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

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

        # Fuse MetaCar wrapped ori_y pitch with path slope
        pitch_rad = -wrap_angle(deg_to_rad(float(pose.ori_y)))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)
        slope_rad = pitch_rad if abs(pitch_rad) > 0.03 else path_slope

        sign_lim = parse_speed_limit_signs(msg.obstacles, path, ego_s)
        if sign_lim is not None:
            self._active_speed_limit = sign_lim
        eff_limit = min(self.config.vehicle.max_speed_mps, self._active_speed_limit or self.config.vehicle.max_speed_mps)

        projected = project_obstacles(msg.obstacles, path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

        stop_dist: float | None = None
        lead_dist: float | None = None
        lead_speed: float | None = None
        if lead is not None:
            lead_dist = lead.gap
            lead_speed = lead.lead_speed
            # When lead vehicle stops on slope, stop precisely 5.0 m behind its rear bumper (+/-0.2m rule!)
            if lead.lead_speed <= 0.30 and lead.gap <= 18.0:
                stop_dist = max(0.0, lead.gap - 5.0)
                lead_dist = None
                lead_speed = None

        max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 18.0, path.total_length))
        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=eff_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
        )
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


# Ordered from MOST SPECIFIC to MOST GENERAL so compound names always match the exact controller!
_ELEMENT_MATCH_RULES: tuple[tuple[tuple[str, ...], Type[BaseSceneController]], ...] = (
    # Special continuous-only & compound slope / parking / intersection names first
    (("上下坡跟车", "slope_follow", "slopefollow"), SlopeFollowStopController),
    (("斜坡泊车", "slope_bay", "slopebay", "e24"), SlopeBayParkingController),
    (("上下坡驻车", "上下坡", "slope_park", "slopepark", "e16"), SlopeParkingController),
    (("绿灯禁行", "green_no_entry", "greennoentry", "e25"), GreenNoEntryController),
    (("无保护左转", "unprotected_left", "e19"), UnprotectedLeftController),
    (("有行人右转", "行人右转", "pedestrian_right", "e20"), PedestrianRightController),
    (("异形车道泊车", "异形泊车", "irregular_park", "e23"), IrregularParkingController),
    (("垂直车道泊车", "垂直泊车", "vertical_park", "e21"), VerticalParkingController),
    (("平行车道泊车", "平行泊车", "侧方泊车", "parallel_park", "e22"), ParallelParkingController),
    (("复杂路况超车", "复杂超车", "complex_overtake", "e15"), ComplexOvertakeController),
    (("左侧车道超车", "左侧超车", "left_overtake", "e14"), LeftOvertakeController),
    (("车辆紧急停止", "紧急停止", "急停", "emergency_stop", "e04"), EmergencyStopController),
    (("连续环形转弯", "环形转弯", "circular_turn", "e08"), CircularTurnController),
    (("连续转弯", "continuous_turn", "e07"), ContinuousTurnController),
    (("直角转弯", "right_angle", "e05"), RightAngleTurnController),
    (("u型弯", "u_turn", "uturn", "掉头", "e06"), UTurnController),
    (("丁字路口", "t_junction", "tjunction", "e17"), TJunctionController),
    (("十字路口", "crossroad", "e18"), CrossroadController),
    (("环岛", "roundabout", "e13"), RoundaboutController),
    (("辅路", "auxiliary", "e12"), AuxiliaryRoadController),
    (("匝道", "ramp", "e10"), RampController),
    (("车辆汇入", "汇入", "merge_in", "e26"), MergeInController),
    (("车辆切出", "切出", "局部路径规划", "cut_out", "e27"), CutOutController),
    (("车辆变道", "变道", "lane_change", "e11"), LaneChangeController),
    (("限速行驶", "限速", "speed_limit", "e09"), SpeedLimitController),
    (("车辆跟随", "跟车", "follow", "e03"), FollowController),
    (("车辆停止", "定点停止", "stop", "e02"), StopController),
    (("车辆直行", "直行", "straight", "e01"), StraightController),
)


def resolve_element_controller_cls(sub_scene_name: str) -> Type[BaseSceneController]:
    """Resolve a MetaCar `sub_scene_name` (Chinese or English) to its matching element controller class."""
    norm = (sub_scene_name or "").strip().lower().replace(" ", "")
    for keywords, cls in _ELEMENT_MATCH_RULES:
        for kw in keywords:
            if kw in norm:
                return cls
    logger.warning("Unknown continuous sub_scene_name='%s'; falling back to StraightController.", sub_scene_name)
    return StraightController


def _get_lon_ctrl(ctrl: BaseSceneController | None) -> LongitudinalController | None:
    if ctrl is None:
        return None
    for attr in ("lon_ctrl", "lon"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LongitudinalController):
            return val
    return None


def _get_lat_ctrl(ctrl: BaseSceneController | None) -> LateralController | None:
    if ctrl is None:
        return None
    for attr in ("lat_ctrl", "lat"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LateralController):
            return val
    return None


def _transfer_plant_and_calibration(
    old_ctrl: BaseSceneController | None,
    new_ctrl: BaseSceneController,
) -> None:
    """Copy learned MetaCar TC/ABS plant identification & lateral yaw calibration seamlessly across sub-scenes."""
    old_lon = _get_lon_ctrl(old_ctrl)
    new_lon = _get_lon_ctrl(new_ctrl)
    if old_lon is not None and new_lon is not None:
        new_lon.copy_plant_identification_from(old_lon)
        # Preserve previous speed / throttle continuity to prevent a frame-0 step discontinuity
        for attr in ("_prev_speed", "_prev_throttle", "_prev_brake", "_est_accel"):
            if hasattr(old_lon, attr) and hasattr(new_lon, attr):
                setattr(new_lon, attr, getattr(old_lon, attr))

    old_lat = _get_lat_ctrl(old_ctrl)
    new_lat = _get_lat_ctrl(new_ctrl)
    if old_lat is not None and new_lat is not None:
        for attr in ("_yaw_sign", "_yaw_offset", "_calibrated", "_prev_steering"):
            if hasattr(old_lat, attr) and hasattr(new_lat, attr):
                setattr(new_lat, attr, getattr(old_lat, attr))


class ContinuousSceneController(BaseSceneController):
    """Unified controller for Continuous Scenarios 1~5 dispatching dynamically to e01~e27."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or CoreConfig())
        self._active_name: str = ""
        self._active_ctrl: BaseSceneController | None = None
        self._prev_ego_xy: tuple[float, float] | None = None
        self._prev_used_time: float | None = None

    @property
    def active_controller(self) -> BaseSceneController | None:
        return self._active_ctrl

    @property
    def active_sub_scene(self) -> str:
        return self._active_name

    def _activate_sub_scene(self, sub_scene_name: str, reason: str = "switch") -> None:
        cls = resolve_element_controller_cls(sub_scene_name)
        new_ctrl = cls()
        if self.static_data is not None:
            new_ctrl.on_start(self.static_data)
        _transfer_plant_and_calibration(self._active_ctrl, new_ctrl)
        logger.info(
            "ContinuousDispatcher [%s]: '%s' -> %s (TC/ABS plant-ID transferred)",
            reason,
            sub_scene_name,
            cls.__name__,
        )
        self._active_name = sub_scene_name
        self._active_ctrl = new_ctrl

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._active_name = ""
        self._active_ctrl = None
        self._prev_ego_xy = None
        self._prev_used_time = None

        if static_data.sub_scenes:
            first_name = static_data.sub_scenes[0].name
            logger.info(
                "ContinuousScene static sub_scenes (%d): %s",
                len(static_data.sub_scenes),
                [s.name for s in static_data.sub_scenes],
            )
            self._activate_sub_scene(first_name, reason="start")
        else:
            self._activate_sub_scene("车辆直行", reason="default")

    def on_sub_scene_change(self, old_name: str, new_name: str) -> None:
        if new_name and new_name != self._active_name:
            self._activate_sub_scene(new_name, reason=f"change:{old_name}->{new_name}")

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        sub_name = msg.scene_status.sub_scene_name if msg.scene_status else ""
        if sub_name and (self._active_ctrl is None or sub_name != self._active_name):
            self._activate_sub_scene(sub_name, reason="msg_sync")

        # Detect sub-scene restart / teleport (ego jumped > 8 m in one frame or used_time reset backwards)
        pose = msg.pose_gnss
        ego_xy = (float(pose.pos_x), float(pose.pos_y))
        used_t = float(msg.scene_status.used_time) if msg.scene_status else 0.0
        restarted = False
        if self._prev_ego_xy is not None:
            jump = math.hypot(ego_xy[0] - self._prev_ego_xy[0], ego_xy[1] - self._prev_ego_xy[1])
            if jump > 8.0 and sub_name == self._active_name:
                restarted = True
        if self._prev_used_time is not None and used_t + 1.0 < self._prev_used_time and sub_name == self._active_name:
            restarted = True

        self._prev_ego_xy = ego_xy
        self._prev_used_time = used_t

        if restarted and self._active_name:
            self._activate_sub_scene(self._active_name, reason="auto_restart_detected")

        assert self._active_ctrl is not None
        res = self._active_ctrl.step(msg, frames, dt)
        return res[0] if isinstance(res, tuple) else res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(ContinuousSceneController()).run()


if __name__ == "__main__":
    main()
