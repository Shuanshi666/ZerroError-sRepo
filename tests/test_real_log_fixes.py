"""Comprehensive regression tests reproducing every real-machine failure from `logs/`.

Covers:
1. `RobustLongitudinalController`:
   - Non-oscillatory proportional ABS on 2-frame lagged high-gain MetaCar brakes (no red-light overshoot, |a| <= 4.75)
   - Standstill launch under high steering tire scrub on 320 m/s^2/th MetaCar 1st gear (no 0.02..0.08 m/s creep!)
   - Full 2nd-gear state transfer across sub-scene switches (zero +8..+12 m/s^2 kickdown spikes!)
   - Low-rate (3-8 Hz) multiagent single-tick throttle guard (never jumps to th=0.988)
2. Continuous Scenarios (`code/scenes/continuous/continuous_runner.py`):
   - Sub-scene switch preserves 2nd-gear state and does NOT fire false `[auto_restart_detected]`
   - `ContinuousCrossroadController`: proactive stale-green early braking before stop line
   - `ContinuousLaneChangeController`: Scene 5 tight-gap dense multi-obstacle lane change (no v=0 deadlock)
   - `ContinuousEmergencyStopController`: high-speed entry behind stopped lead stops cleanly with |a| <= 5.0
3. VLA Tasks (`code/scenes/vla/`):
   - Real-log OCR repair (`井且`, `147培训套地`, `锦汇华座B栋`, `的时间内` split)
   - Compass (`东/南/西/北`) and multi-unit (`一单元/二单元`) doorway candidate ranking
   - Smooth tangent Hermite departure arc eliminates 60 deg full-lock spawn kink
   - Self-healing doorway probe fallback advances to next candidate + auto-restart detection on `used_time` drop
4. Warehouse Logistics & Multiagent (`code/multiagent/`, `code/scenes/warehouse_logistics/`):
   - Large-map roundabout (`size=0, roads=[]`) dynamically infers outer radius >= 29 m and blocks ring/entry roads
   - Hidden `lv0` (`position=None`) signal discovery via legal-road coverage sweep
   - Low-rate (4 Hz) traffic light stop-line obedience including empty `stop_line` lane-exit fallback
   - `apply_narrow_gate_offsets_with_zones` strictly clamps inside hard yellow borders and returns gate s-ranges
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
import unittest

import numpy as np

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from metacar import (
    BorderInfo,
    BuildingInfo,
    DrivingType,
    GearMode,
    LaneInfo,
    LineType,
    MainVehicleInfo,
    ObstacleInfo,
    ObstacleType,
    PoseGnss,
    RoadInfo,
    SceneStaticData,
    SceneStatus,
    SensorInfo,
    SimCarMsg,
    SubSceneInfo,
    TrafficLightGroupInfo,
    TrafficLightInfo,
    TrafficLightState,
    TrafficSignType,
    Vector2,
    Vector3,
    VLAExtension,
)
from metacar_multiagent import (
    MultiVehicleSceneStaticData,
    ScenarioSharedTaskObject,
    ScenarioTaskDefinition,
    ScenarioTrafficSignalState,
    ScenarioUncertaintyRegion,
    ScenarioVehicleInfo,
)

from core import CoreConfig, OBB2D, build_reference_path
from multiagent.fleet_controller import FleetMotionController
from multiagent.road_graph import DynamicRoadGraph, apply_narrow_gate_offsets_with_zones
from robust_longitudinal import RobustLongitudinalController
from scenes.continuous.continuous_runner import (
    ContinuousCrossroadController,
    ContinuousEmergencyStopController,
    ContinuousLaneChangeController,
    ContinuousSceneController,
)
from scenes.vla.vla_perception import normalize_vla_ocr_text, parse_navigation_instruction
from scenes.vla.vla_planner import compute_building_entrance_candidates, plan_vla_grid_path
from scenes.vla.vla_text_navigation import VLANavState, VLATextNavigationController
from scenes.warehouse_logistics.warehouse_coordinator import WarehouseLogisticsCoordinator


def _make_straight_road(
    rid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lanes_y: tuple[float, ...] = (0.0,),
    lane_width: float = 3.5,
    stop_line: list[Vector2] | None = None,
    border_type: LineType = LineType.SIDE_LINE,
) -> RoadInfo:
    n = max(6, int(math.hypot(x1 - x0, y1 - y0) / 4.0) + 1)
    dx, dy = x1 - x0, y1 - y0
    norm = max(1e-6, math.hypot(dx, dy))
    nx, ny = -dy / norm, dx / norm
    lanes: list[LaneInfo] = []
    for idx, off in enumerate(lanes_y):
        pts = [
            Vector2(
                x0 + dx * i / (n - 1) + off * nx,
                y0 + dy * i / (n - 1) + off * ny,
            )
            for i in range(n)
        ]
        lb_type = border_type if idx == len(lanes_y) - 1 else LineType.DASH_LINE
        rb_type = border_type if idx == 0 else LineType.DASH_LINE
        lb = BorderInfo(
            borderType=lb_type,
            pathPoint=[Vector2(p.x + 0.5 * lane_width * nx, p.y + 0.5 * lane_width * ny) for p in pts],
        )
        rb = BorderInfo(
            borderType=rb_type,
            pathPoint=[Vector2(p.x - 0.5 * lane_width * nx, p.y - 0.5 * lane_width * ny) for p in pts],
        )
        lanes.append(
            LaneInfo(
                id=f"{rid}_L{idx}",
                LeftBorder=lb,
                RightBorder=rb,
                leftLane=f"{rid}_L{idx + 1}" if idx + 1 < len(lanes_y) else "",
                rightLane=f"{rid}_L{idx - 1}" if idx > 0 else "",
                width=lane_width,
                pathPoint=pts,
            )
        )
    return RoadInfo(
        id=rid,
        beginPos=Vector3(x0, y0, 0.0),
        endPos=Vector3(x1, y1, 0.0),
        drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
        trafficSign=TrafficSignType.NO_SIGN,
        stopLine=stop_line or [],
        predecessor=[],
        successor=[],
        laneData=lanes,
    )


def _make_sim_msg(
    x: float,
    y: float,
    yaw_rad: float,
    speed: float,
    gear: GearMode = GearMode.DRIVE,
    obstacles: list[ObstacleInfo] | None = None,
    tl_groups: list[TrafficLightGroupInfo] | None = None,
    sub_scene: str = "",
    used_time: float = 0.0,
    end_pt: Vector3 | None = None,
) -> SimCarMsg:
    return SimCarMsg(
        Trajectory=[],
        PoseGnss=PoseGnss(
            posX=x,
            posY=y,
            posZ=0.0,
            velX=speed * math.cos(yaw_rad),
            velY=speed * math.sin(yaw_rad),
            velZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=-math.degrees(yaw_rad),
        ),
        DataMainVehicle=MainVehicleInfo(
            mainVehicleId=0,
            speed=speed,
            gear=gear,
            throttle=0.0,
            brake=0.0,
            steering=0.0,
            length=4.8,
            width=2.0,
            height=1.5,
            Signal_Light_LeftBlinker=False,
            Signal_Light_RightBlinker=False,
            Signal_Light_DoubleFlash=False,
            Signal_Light_BrakeLight=False,
            Signal_Light_FrontLight=False,
        ),
        Sensor=SensorInfo(egoRGBCams=[], v2xCams=[]),
        ObstacleEntryList=obstacles or [],
        TrafficLightStateLists=tl_groups or [],
        SceneStatus=SceneStatus(SubSceneName=sub_scene, UsedTime=used_time, TimeLimit=1000.0, EndPoint=end_pt),
    )


def _make_car_obs(oid: int, x: float, y: float, vx: float = 0.0) -> ObstacleInfo:
    return ObstacleInfo(
        id=oid,
        type=ObstacleType.CAR,
        posX=x,
        posY=y,
        posZ=0.0,
        velX=vx,
        velY=0.0,
        velZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=0.0,
        length=4.6,
        width=2.0,
        height=1.5,
        RedundantValue="",
    )


def _make_building(bid: str, name: str, x: float, y: float, length: float = 40.0, width: float = 16.0) -> BuildingInfo:
    return BuildingInfo(
        id=bid,
        displayName=name,
        posX=x,
        posY=y,
        posZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=0.0,
        length=length,
        width=width,
        height=16.0,
    )


class TestRobustLongitudinalController(unittest.TestCase):
    def test_high_gain_lagged_abs_no_sawtooth_and_no_red_light_overshoot(self) -> None:
        cfg = CoreConfig()
        lon = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True
        lon._in_high_gear = True
        lon._ever_in_high_gear = True

        dt = 0.033
        v = 16.0
        pos = 0.0
        target_stop = 58.0
        br_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        max_abs_a = 0.0
        for _ in range(420):
            rem = max(0.0, target_stop - pos)
            out = lon.compute(ego_speed=v, dt=dt, speed_limit_mps=16.5, stop_distance=rem, actual_gear=GearMode.DRIVE)
            br_eff = br_pipe[0]
            br_pipe.append(out.brake)
            if out.gear == GearMode.PARKING and v < 0.25:
                v_new = 0.0
            else:
                decel = 52.0 * br_eff + 0.08 * v
                v_new = max(0.0, v - decel * dt)
            a_real = (v_new - v) / dt
            max_abs_a = max(max_abs_a, abs(a_real))
            pos += 0.5 * (v + v_new) * dt
            v = v_new
            if v <= 0.01 and rem < 3.0:
                break

        self.assertLessEqual(v, 0.05, "Vehicle failed to stop cleanly before stop line")
        self.assertLessEqual(pos, target_stop + 0.5, f"Overshot stop line: pos={pos:.2f} > {target_stop:.2f}")
        self.assertGreaterEqual(pos, target_stop - 4.0, f"Stopped way too early: pos={pos:.2f}")
        self.assertLessEqual(max_abs_a, 4.75, f"Brake spike exceeded safety budget: {max_abs_a:.2f} m/s^2")

    def test_standstill_high_steer_launch_no_creeping_stall(self) -> None:
        cfg = CoreConfig()
        lon = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True

        dt = 0.033
        v = 0.0
        th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        max_abs_a = 0.0
        for _ in range(180):  # ~6.0 s
            out = lon.compute(
                ego_speed=v,
                dt=dt,
                speed_limit_mps=7.5,
                steering_cmd=0.85,
                actual_gear=GearMode.DRIVE,
            )
            th_eff = th_pipe[0]
            th_pipe.append(out.throttle)
            drive_a = max(0.0, 320.0 * max(0.0, th_eff - 0.0025))
            scrub = 0.35 + 0.06 * v
            v_new = max(0.0, v + (drive_a - scrub) * dt)
            max_abs_a = max(max_abs_a, abs((v_new - v) / dt))
            v = v_new

        self.assertGreaterEqual(v, 2.5, f"Vehicle stalled/crept at high steering: v={v:.2f} m/s")
        self.assertLessEqual(max_abs_a, 4.75, f"Launch spike exceeded limit: {max_abs_a:.2f} m/s^2")

    def test_15hz_delayed_launch(self) -> None:
        cfg = CoreConfig()
        for steer in (0.0, 0.85):
            with self.subTest(steer=steer):
                lon = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
                lon._high_torque_1st_gear = True
                v = 0.0
                pipeline = deque([0.0, 0.0])
                for _ in range(90):
                    out = lon.compute(
                        ego_speed=v, dt=1 / 15, speed_limit_mps=7.5, steering_cmd=steer,
                        actual_gear=GearMode.DRIVE, actual_throttle=pipeline[0],
                    )
                    pipeline.append(out.throttle)
                    accel = max(0.0, 320 * (pipeline.popleft() - 0.0025)) - 0.35 - 0.06 * v
                    self.assertLessEqual(abs(accel), 5.0)
                    v = max(0.0, v + accel / 15)
                    if v >= 3.4:
                        break
                self.assertGreater(v, 2.5)

    def test_low_speed_second_gear_reconfirmation_and_parking_reset(self) -> None:
        cfg = CoreConfig()
        lon = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
        lon._high_torque_1st_gear = lon._ever_in_high_gear = True
        for _ in range(30):
            if lon._prev_throttle >= 0.010:
                break
            lon.compute(ego_speed=1.8, dt=1 / 15, speed_limit_mps=6.0,
                        actual_gear=GearMode.DRIVE, actual_throttle=lon._prev_throttle)
        self.assertGreaterEqual(lon._prev_throttle, 0.010)
        for frame in range(8):
            out = lon.compute(ego_speed=1.8, dt=1 / 15, speed_limit_mps=6.0,
                              actual_gear=GearMode.DRIVE, actual_throttle=lon._prev_throttle)
            self.assertEqual(lon._latched_low_v_high_gear, frame >= 5)
        self.assertTrue(lon._in_high_gear)
        self.assertGreaterEqual(out.throttle, 0.045)
        self.assertLessEqual(out.throttle, 0.22)
        lon.compute(ego_speed=0.0, dt=1 / 15, actual_gear=GearMode.PARKING)
        self.assertFalse(lon._in_high_gear)
        self.assertFalse(lon._latched_low_v_high_gear)

    def test_full_2nd_gear_state_transfer_no_kickdown_spike(self) -> None:
        cfg = CoreConfig()
        src = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
        src._high_torque_1st_gear = True
        src._high_gain_brake = True
        src._in_high_gear = True
        src._ever_in_high_gear = True
        src._estimated_accel = 1.2
        src._inst_accel = 1.1
        src._prev_speed = 5.0
        src._prev_throttle = 0.14
        src._accel_throttle_cmd = 0.14
        src._dyn_brake_scale = 0.85

        dst = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal)
        dst.copy_full_state_from(src)
        self.assertTrue(dst._in_high_gear)
        self.assertTrue(dst._ever_in_high_gear)
        self.assertAlmostEqual(dst._estimated_accel, 1.2)
        self.assertAlmostEqual(dst._dyn_brake_scale, 0.85)

        out = dst.compute(ego_speed=5.05, dt=0.033, speed_limit_mps=15.0, actual_gear=GearMode.DRIVE)
        self.assertLess(out.throttle, 0.35, f"Unexpected 2nd-gear kickdown spike: th={out.throttle:.3f}")

    def test_low_rate_multiagent_throttle_guard(self) -> None:
        cfg = CoreConfig()
        lon = RobustLongitudinalController(cfg.vehicle, cfg.longitudinal, low_rate_mode=True, disable_kickdown_probe=True)
        out = lon.compute(ego_speed=1.0, dt=0.25, speed_limit_mps=10.0, actual_gear=GearMode.DRIVE)
        self.assertLessEqual(out.throttle, 0.35)


class TestContinuousRealLogFixes(unittest.TestCase):
    def test_continuous_subscene_switch_no_double_reinit_and_state_preserved(self) -> None:
        road = _make_straight_road("R0", 0.0, 0.0, 200.0, 0.0)
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(51)]
        sd = SceneStaticData(
            route=route,
            roads=[road],
            sub_scenes=[
                SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(100.0, 0.0, 0.0)),
                SubSceneInfo(SubSceneName="十字路口通行", StartPoint=Vector3(100.0, 0.0, 0.0), EndPoint=Vector3(200.0, 0.0, 0.0)),
            ],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)
        self.assertIsInstance(ctrl.active_controller.lon_ctrl, RobustLongitudinalController)

        # Simulate having reached 2nd gear in sub-scene 1
        lon1 = ctrl.active_controller.lon_ctrl
        lon1._high_torque_1st_gear = True
        lon1._in_high_gear = True
        lon1._ever_in_high_gear = True
        ctrl._prev_used_time = 25.0

        # Switch to sub-scene 2 ("十字路口通行") with used_time resetting to 0.5 -> must preserve 2nd gear & NOT double re-init!
        msg = _make_sim_msg(105.0, 0.0, 0.0, 10.0, sub_scene="十字路口通行", used_time=0.5, end_pt=Vector3(200.0, 0.0, 0.0))
        ctrl.step(msg, [], 0.033)
        self.assertIsInstance(ctrl.active_controller, ContinuousCrossroadController)
        self.assertTrue(ctrl.active_controller.lon_ctrl._in_high_gear)
        self.assertTrue(ctrl.active_controller.lon_ctrl._ever_in_high_gear)

    def test_continuous_crossroad_stale_green_early_stop(self) -> None:
        road = _make_straight_road(
            "R_cross",
            0.0,
            0.0,
            160.0,
            0.0,
            stop_line=[Vector2(80.0, -2.0), Vector2(80.0, 2.0)],
        )
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(41)]
        sd = SceneStaticData(
            route=route,
            roads=[road],
            sub_scenes=[SubSceneInfo(SubSceneName="十字路口通行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(160.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousCrossroadController()
        ctrl.on_start(sd)

        tlg = TrafficLightGroupInfo(
            id="tlg_1",
            trafficLightState=[
                TrafficLightInfo(
                    id="tl_1",
                    roadId="R_cross",
                    Position=Vector3(85.0, 0.0, 4.0),
                    turnLeftState=TrafficLightState.GREEN,
                    turnLeftRemainder=1.2,
                    turnRightState=TrafficLightState.GREEN,
                    turnRightRemainder=1.2,
                    straightState=TrafficLightState.GREEN,
                    straightRemainder=1.2,
                )
            ],
        )
        # 50 m before stop line at 15.5 m/s (eta=3.2 s), green has only 1.2 s remaining!
        msg = _make_sim_msg(27.6, 0.0, 0.0, 15.5, tl_groups=[tlg], sub_scene="十字路口通行")
        vc = ctrl.step(msg, [], 0.033)
        self.assertGreater(vc.brake, 0.0, "Stale green (rem=1.2s < eta=3.2s) must brake immediately")
        self.assertEqual(vc.throttle, 0.0)

    def test_continuous_lane_change_scene5_tight_gap_no_deadlock(self) -> None:
        road = _make_straight_road("R_lc", 0.0, 0.0, 140.0, 0.0, lanes_y=(0.0, 3.5))
        # Route shifts from right lane (y=0) to left lane (y=3.5) with endPoint on left lane (Scene 5 lane change!)
        route = [Vector3(float(x), 0.0 if x < 36.0 else 3.5, 0.0) for x in range(0, 141, 4)]
        end_pt = Vector3(58.0, 3.5, 0.0)
        sd = SceneStaticData(
            route=route,
            roads=[road],
            sub_scenes=[SubSceneInfo(SubSceneName="车辆变道", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=end_pt)],
            vla_extension=None,
        )
        ctrl = ContinuousLaneChangeController()
        ctrl.on_start(sd)
        # Ego at x=20 on right lane (y=0); blocker ahead at x=46 on right lane;
        # dense static cars on left lane (y=3.5) at x=12 and x=45 leaving tight gap!
        obs = [
            _make_car_obs(1, 46.0, 0.0, 0.0),
            _make_car_obs(2, 12.0, 3.5, 0.0),
            _make_car_obs(3, 45.0, 3.5, 0.0),
        ]
        x, y, yaw, v = 20.0, 0.0, 0.0, 4.0
        dt = 0.05
        max_y = 0.0
        for _ in range(200):
            msg = _make_sim_msg(x, y, yaw, v, obstacles=obs, sub_scene="车辆变道", end_pt=end_pt)
            vc = ctrl.step(msg, [], dt)
            a = 3.5 * vc.throttle - 4.0 * vc.brake - 0.06 * v
            v = max(0.0, v + a * dt)
            delta = -vc.steering * math.radians(32.0)
            yaw += (v / 2.8) * math.tan(delta) * dt
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            max_y = max(max_y, y)
            if x > 42.0 and y > 2.5:
                break

        self.assertGreater(max_y, 2.2, f"Failed to change into tight-gap left lane (max_y={max_y:.2f})")
        self.assertGreater(x, 34.0, f"Stalled before entering tight gap (x={x:.2f})")

    def test_continuous_emergency_stop_high_speed_ramp_entry(self) -> None:
        road = _make_straight_road("R_es", 0.0, 0.0, 120.0, 0.0)
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(31)]
        sd = SceneStaticData(
            route=route,
            roads=[road],
            sub_scenes=[SubSceneInfo(SubSceneName="车辆紧急停止", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(120.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousEmergencyStopController()
        ctrl.on_start(sd)
        ctrl.lon_ctrl._high_torque_1st_gear = True
        ctrl.lon_ctrl._high_gain_brake = True
        ctrl.lon_ctrl._in_high_gear = True

        x, v = 10.0, 10.5
        lead_x = 40.0
        dt = 0.033
        br_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        max_abs_a = 0.0
        for _ in range(240):
            lead = _make_car_obs(10, lead_x, 0.0, 0.0)
            msg = _make_sim_msg(x, 0.0, 0.0, v, obstacles=[lead], sub_scene="车辆紧急停止")
            vc = ctrl.step(msg, [], dt)
            br_eff = br_pipe[0]
            br_pipe.append(vc.brake)
            if vc.gear == GearMode.PARKING and v < 0.25:
                v_new = 0.0
            else:
                a = 6.0 * vc.throttle - 48.0 * br_eff - 0.08 * v
                v_new = max(0.0, v + a * dt)
            max_abs_a = max(max_abs_a, abs((v_new - v) / dt))
            x += 0.5 * (v + v_new) * dt
            v = v_new
            if v <= 0.01 and lead_x - x < 12.0:
                break

        center_dist = lead_x - x
        gap = (lead_x - 2.3) - (x + 2.4)
        self.assertGreater(gap, 0.25, f"Collided or too close to lead car: gap={gap:.2f} m")
        self.assertLessEqual(center_dist, 6.2, f"Stopped too far from e04 target (<=6m): center_dist={center_dist:.2f} m")
        self.assertLessEqual(max_abs_a, 5.0, f"Emergency stop accel exceeded 5.0: {max_abs_a:.2f}")


class TestVLARealLogFixes(unittest.TestCase):
    def test_vla_ocr_repair_and_split_all_real_logs(self) -> None:
        buildings = [
            _make_building("1", "锦汇华庭B栋", 60.0, 20.0),
            _make_building("2", "锦汇华庭A栋", 10.0, 20.0),
            _make_building("3", "147培训基地", -40.0, 30.0, 30.0, 18.0),
            _make_building("4", "阳光超市", 40.0, -30.0, 25.0, 15.0),
        ]
        samples = [
            ("请在3分钟的时间内将车开至锦汇华庭B栋一单元门口并且规范停放", "锦汇华庭B栋", 180.0),
            ("请在3分钟时间限制内将车开至147培训套地西入口井且规范停放", "147培训基地", 180.0),
            ("请在2分钟时间内将车开至锦汇华座B栋一单元门口井且规范停放", "锦汇华庭B栋", 120.0),
            ("请在180秒的时间内将车开至阳光超市东入口并且规范停放", "阳光超市", 180.0),
        ]
        for raw, exp_bldg, exp_sec in samples:
            cleaned = normalize_vla_ocr_text(raw, buildings)
            parsed = parse_navigation_instruction(cleaned)
            self.assertIsNotNone(parsed, f"Failed to parse: {raw} -> {cleaned}")
            self.assertIn(exp_bldg, parsed.target_building_query, f"Expected {exp_bldg} in {parsed.target_building_query}")
            self.assertAlmostEqual(parsed.time_limit_s or 0.0, exp_sec, delta=1.0)

    def test_vla_compass_and_unit_doorway_candidates(self) -> None:
        bldg = _make_building("1", "147培训基地", 50.0, 50.0, 40.0, 16.0)
        # Confirmed MetaCar axes: -X = West (西), +X = East (东), +Y = North (北), -Y = South (南)
        west_cands = compute_building_entrance_candidates(bldg, ego_x=0.0, ego_y=50.0, location_phrase="147培训基地西入口")
        self.assertGreaterEqual(len(west_cands), 2)
        self.assertLess(west_cands[0][0], bldg.pos_x - 15.0, f"West entrance should be -X: {west_cands[0]}")

        east_cands = compute_building_entrance_candidates(bldg, ego_x=100.0, ego_y=50.0, location_phrase="147培训基地东入口")
        self.assertGreater(east_cands[0][0], bldg.pos_x + 15.0, f"East entrance should be +X: {east_cands[0]}")

        unit_cands = compute_building_entrance_candidates(bldg, ego_x=40.0, ego_y=20.0, location_phrase="锦汇华庭B栋一单元门口")
        self.assertGreaterEqual(len(unit_cands), 4, "Multi-unit building must produce multiple ranked doorway candidates")

    def test_vla_hermite_departure_arc_eliminates_spawn_kink(self) -> None:
        path = plan_vla_grid_path(
            start_xy=(0.0, 0.0),
            goal_xy=(25.0, 43.0),
            buildings=[],
            regions=[],
            obstacles=[],
            ego_yaw=0.0,
        )
        self.assertGreater(len(path), 10)
        _, _, _, h0, _, _ = path.sample_at_s(0.5)
        self.assertLess(abs(h0), math.radians(15.0), f"Spawn departure heading kinked: {math.degrees(h0):.1f} deg")

    def test_vla_self_healing_doorway_fallback_and_auto_restart(self) -> None:
        bldg = _make_building("1", "锦汇华庭B栋", 30.0, 0.0, 20.0, 12.0)
        sd = SceneStaticData(
            route=[],
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="VLA文本导航", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(30.0, 0.0, 0.0))],
            vla_extension=VLAExtension(BuildingInfos=[bldg], Regions=[]),
        )
        ctrl = VLATextNavigationController(
            instruction_override="请在3分钟的时间内将车开至锦汇华庭B栋一单元门口并且规范停放",
            doorway_probe_hold_s=2.5,
        )
        ctrl.on_start(sd)
        ctrl.state = VLANavState.HOLD_DONE
        ctrl.goal_xy = (16.0, 0.0)
        # `_doorway_candidates` holds remaining backup facades after candidate[0] was attempted
        ctrl._doorway_candidates = [(30.0, -10.0), (44.0, 0.0)]
        ctrl._hold_done_elapsed = 0.0
        ctrl._prev_used_time = 20.0

        # Hold for > 2.5 s -> should advance to 2nd doorway candidate (30.0, -10.0) and enter NAVIGATE!
        for i in range(60):
            msg = _make_sim_msg(16.0, 0.0, 0.0, 0.0, gear=GearMode.PARKING, used_time=20.5 + i * 0.05)
            ctrl.step(msg, [], 0.05)
            if ctrl.state == VLANavState.NAVIGATE:
                break
        self.assertEqual(ctrl.state, VLANavState.NAVIGATE, "Should self-heal by advancing to next doorway candidate")
        self.assertEqual(ctrl.goal_xy, (30.0, -10.0))

        # Auto-restart: used_time drops sharply back to 0.2 s -> resets cleanly
        msg_reset = _make_sim_msg(0.0, 0.0, 0.0, 0.0, gear=GearMode.DRIVE, used_time=0.2)
        ctrl.step(msg_reset, [], 0.05)
        self.assertAlmostEqual(ctrl._prev_used_time or 0.0, 0.2, delta=0.1)


class TestWarehouseAndMultiagentRealLogFixes(unittest.TestCase):
    def test_warehouse_large_map_roundabout_radius_inference_and_no_unauthorized_entry(self) -> None:
        rx, ry = -83.0, -129.0
        roads: list[RoadInfo] = []
        for k in range(12):
            a0 = 2.0 * math.pi * k / 12.0
            a1 = 2.0 * math.pi * (k + 1) / 12.0
            roads.append(
                _make_straight_road(
                    f"R_ring_{k}",
                    rx + 26.0 * math.cos(a0),
                    ry + 26.0 * math.sin(a0),
                    rx + 26.0 * math.cos(a1),
                    ry + 26.0 * math.sin(a1),
                )
            )
        for k in range(24):
            y_off = -60.0 + 10.0 * k
            roads.append(_make_straight_road(f"R_grid_{k}", -140.0, y_off, 40.0, y_off))

        vehicles = [
            ScenarioVehicleInfo(vehicle_id="Truck_1", display_name="Truck", role="transporter", length_m=6.2, width_m=2.5, height_m=2.4, maximum_speed_mps=15.0),
            ScenarioVehicleInfo(vehicle_id="Patrol_1", display_name="Patrol", role="signal", length_m=4.6, width_m=1.9, height_m=1.5, maximum_speed_mps=15.0),
        ]
        static_data = MultiVehicleSceneStaticData(
            coordinate_system="world",
            roads=roads,
            vehicles=vehicles,
            static_objects=[],
            traffic_signal_approaches=[],
        )
        rb_obj = ScenarioSharedTaskObject(
            object_id="el_mwrizovo0r4o5",
            object_type="roundabout",
            state="idle",
            position=Vector3(rx, ry, 0.0),
            length_m=0.0,
            width_m=0.0,
            road_ids=[],
        )
        sig_hidden = ScenarioSharedTaskObject(
            object_id="Signal_A",
            object_type="signal",
            state="open",
            information_level="lv0",
            information_level_index=0,
            position=None,
            uncertainty_region=ScenarioUncertaintyRegion(center=Vector3(-50.0, 20.0, 0.0), radius_m=55.0),
        )
        task_def = ScenarioTaskDefinition(
            scenario_id="wh_real",
            scenario_name="Warehouse Real",
            api_version="1.0",
            problem_type="warehouse_logistics",
            instance_seed=42,
            coordinate_system="world",
            control_mode="multi_vehicle",
            observation_model="partial",
            shared_task_objects=[rb_obj, sig_hidden],
        )

        coord = WarehouseLogisticsCoordinator()
        coord.on_start(None, static_data, task_def)  # type: ignore[arg-type]

        self.assertGreaterEqual(coord._roundabout_radius_m, 29.0)
        for k in range(12):
            self.assertIn(f"R_ring_{k}", coord._roundabout_road_ids)

        sweep_pt = coord._get_search_target_for_hidden_object(
            "Patrol_1",
            sig_hidden,
            (-100.0, 0.0),
            set(coord._roundabout_road_ids),
            [],
        )
        self.assertIsNotNone(sweep_pt)
        assert sweep_pt is not None
        self.assertGreater(math.hypot(sweep_pt[0] - rx, sweep_pt[1] - ry), coord._roundabout_radius_m)

    def test_multiagent_low_rate_traffic_light_no_stop_line_overshoot(self) -> None:
        road = _make_straight_road("R_tl", 0.0, 0.0, 80.0, 0.0, stop_line=[])
        vinfo = ScenarioVehicleInfo(
            vehicle_id="V1", display_name="V1", role="signal", length_m=4.8, width_m=2.0, height_m=1.5, maximum_speed_mps=15.0
        )
        sd = MultiVehicleSceneStaticData(
            coordinate_system="world",
            roads=[road],
            vehicles=[vinfo],
            static_objects=[],
            traffic_signal_approaches=[],
        )
        rg = DynamicRoadGraph([road])
        fleet = FleetMotionController(sd, rg)
        path = build_reference_path(np.array([[0.0, 0.0, 0.0], [80.0, 0.0, 0.0]]), spacing=0.5)

        red_sig = ScenarioTrafficSignalState(
            road_id="R_tl",
            signal_group="EW",
            color="red",
            cycle_elapsed_seconds=5.0,
            seconds_until_change=10.0,
        )
        stop_d, _ = fleet._evaluate_traffic_signal_stop(
            ego_x=45.0, ego_y=0.0, ego_yaw=0.0, ego_speed=10.0, ego_len=4.8,
            path=path, ego_s=45.0, signals=[red_sig], dt_eff=0.25,
        )
        self.assertIsNotNone(stop_d, "Must stop for red signal even when rd.stop_line is empty")
        assert stop_d is not None
        self.assertLess(stop_d, 35.0 - 2.4 - 2.0, "Must leave generous standoff margin before stop line at 4 Hz")

        green_exp = ScenarioTrafficSignalState(
            road_id="R_tl",
            signal_group="EW",
            color="green",
            cycle_elapsed_seconds=18.0,
            seconds_until_change=2.0,
        )
        stop_g, _ = fleet._evaluate_traffic_signal_stop(
            ego_x=45.0, ego_y=0.0, ego_yaw=0.0, ego_speed=10.0, ego_len=4.8,
            path=path, ego_s=45.0, signals=[green_exp], dt_eff=0.25,
        )
        self.assertIsNotNone(stop_g, "Expiring green at 4 Hz must trigger proactive stop")

    def test_narrow_gate_strictly_respects_hard_yellow_borders(self) -> None:
        base_pts = np.array([[float(x), 0.0, 0.0] for x in range(0, 61, 2)], dtype=np.float64)
        base_path = build_reference_path(base_pts, spacing=0.5)
        left_border = np.array([[0.0, 2.2], [60.0, 2.2]], dtype=np.float64)
        right_border = np.array([[0.0, -2.2], [60.0, -2.2]], dtype=np.float64)
        barrier = OBB2D(cx=30.0, cy=0.3, yaw=0.0, length=2.0, width=1.2)

        shifted, zones = apply_narrow_gate_offsets_with_zones(
            base_path,
            static_obbs=[barrier],
            ego_width_m=2.0,
            hard_borders=[left_border, right_border],
            border_margin_m=0.24,
        )
        self.assertGreaterEqual(len(zones), 1, "Must report narrow gate slowdown zone")
        max_abs_y = float(np.max(np.abs(shifted.points[:, 1])))
        self.assertLessEqual(max_abs_y, 1.00, f"Shifted path violated hard yellow border: max|y|={max_abs_y:.2f}")


if __name__ == "__main__":
    unittest.main()
