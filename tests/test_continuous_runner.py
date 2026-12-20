"""Tests for Continuous Scenarios 1~5 unified dispatcher (continuous_runner.py)."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from metacar import (
    BorderInfo,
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
)

from core import OBB2D, ReferencePath, build_reference_path, match_ego_to_lane, metacar_ori_z_to_yaw, obb_distance
from scenes.continuous.continuous_runner import (
    ContinuousCircularTurnController,
    ContinuousComplexOvertakeController,
    ContinuousContinuousTurnController,
    ContinuousCrossroadController,
    ContinuousLaneChangeController,
    ContinuousSceneController,
    SlopeFollowStopController,
    _CompactRoadProxy,
    _FastReferencePath,
    _TelemetryAwareRobustLon,
    _get_lat_ctrl,
    _get_lon_ctrl,
    resolve_element_controller_cls,
)
from scenes.elements.e15_complex_overtake import ComplexOvertakeState
from scenes.elements.e01_straight import StraightController
from scenes.elements.e03_follow import FollowController
from scenes.elements.e04_emergency_stop import EmergencyStopController
from scenes.elements.e05_right_angle_turn import RightAngleTurnController
from scenes.elements.e07_continuous_turn import ContinuousTurnController
from scenes.elements.e08_circular_turn import CircularTurnController
from scenes.elements.e10_ramp import RampController
from scenes.elements.e11_lane_change import LaneChangeController
from scenes.elements.e12_auxiliary_road import AuxiliaryRoadController
from scenes.elements.e13_roundabout import RoundaboutController
from scenes.elements.e14_left_overtake import LeftOvertakeController
from scenes.elements.e15_complex_overtake import ComplexOvertakeController
from scenes.elements.e17_t_junction import TJunctionController
from scenes.elements.e18_crossroad import CrossroadController
from scenes.elements.e21_vertical_parking import VerticalParkingController
from scenes.elements.e22_parallel_parking import ParallelParkingController
from scenes.elements.e25_green_no_entry import GreenNoEntryController
from scenes.elements.e27_cut_out import CutOutController


def _make_grid_roads(n_roads: int = 500, pts_per_lane: int = 60) -> list[RoadInfo]:
    roads: list[RoadInfo] = []
    for r in range(n_roads):
        x0 = (r % 25) * 120.0
        y0 = (r // 25) * 120.0
        lanes: list[LaneInfo] = []
        for li in range(2):
            pts = [Vector2(x0 + i * 2.0, y0 + li * 3.8) for i in range(pts_per_lane)]
            lb = BorderInfo(
                borderType=LineType.DASH_LINE if li == 0 else LineType.SIDE_LINE,
                pathPoint=[Vector2(p.x, p.y + 1.9) for p in pts],
            )
            rb = BorderInfo(
                borderType=LineType.SIDE_LINE if li == 0 else LineType.DASH_LINE,
                pathPoint=[Vector2(p.x, p.y - 1.9) for p in pts],
            )
            lanes.append(
                LaneInfo(
                    id=f"{r}_{li}",
                    LeftBorder=lb,
                    RightBorder=rb,
                    leftLane=f"{r}_{li + 1}" if li == 0 else "",
                    rightLane=f"{r}_{li - 1}" if li == 1 else "",
                    width=3.8,
                    pathPoint=pts,
                )
            )
        roads.append(
            RoadInfo(
                id=str(r),
                beginPos=Vector3(x0, y0, 0.0),
                endPos=Vector3(x0 + (pts_per_lane - 1) * 2.0, y0, 0.0),
                drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
                trafficSign=TrafficSignType.NO_SIGN,
                stopLine=[Vector2(x0 + 118.0, y0 - 2.0), Vector2(x0 + 118.0, y0 + 5.8)],
                predecessor=[],
                successor=[],
                laneData=lanes,
            )
        )
    return roads


def _make_msg(
    x: float,
    y: float = 0.0,
    speed: float = 10.0,
    used_t: float = 0.0,
    sub_scene: str = "车辆直行",
    end_pt: Vector3 | None = None,
    act_throttle: float = 0.0,
    act_brake: float = 0.0,
    act_steer: float = 0.0,
    ori_y_deg: float = 0.0,
    ori_z_deg: float = 0.0,
    obstacles: list[ObstacleInfo] | None = None,
    tl_groups: list[TrafficLightGroupInfo] | None = None,
    route: list[Vector3] | None = None,
    gear: GearMode = GearMode.DRIVE,
    vel_x: float | None = None,
    vel_y: float = 0.0,
) -> SimCarMsg:
    vx = speed if vel_x is None else vel_x
    return SimCarMsg(
        Trajectory=route or [],
        PoseGnss=PoseGnss(
            posX=x,
            posY=y,
            posZ=0.0,
            velX=vx,
            velY=vel_y,
            velZ=0.0,
            oriX=0.0,
            oriY=ori_y_deg,
            oriZ=ori_z_deg,
        ),
        DataMainVehicle=MainVehicleInfo(
            mainVehicleId=0,
            speed=speed,
            gear=gear,
            throttle=act_throttle,
            brake=act_brake,
            steering=act_steer,
            length=4.81,
            width=2.18,
            height=1.55,
            Signal_Light_LeftBlinker=False,
            Signal_Light_RightBlinker=False,
            Signal_Light_DoubleFlash=False,
            Signal_Light_BrakeLight=False,
            Signal_Light_FrontLight=False,
        ),
        Sensor=SensorInfo(egoRGBCams=[], v2xCams=[]),
        ObstacleEntryList=obstacles or [],
        TrafficLightStateLists=tl_groups or [],
        SceneStatus=SceneStatus(
            SubSceneName=sub_scene,
            UsedTime=used_t,
            TimeLimit=480.0,
            EndPoint=end_pt,
        ),
    )


class TestContinuousDispatcher(unittest.TestCase):
    def test_all_continuous_scene_1_to_5_element_names_resolve_accurately(self) -> None:
        expected_map = {
            "直角转弯": RightAngleTurnController,
            "车辆变道": LaneChangeController,
            "车辆直行": StraightController,
            "连续转弯": ContinuousTurnController,
            "垂直泊车": VerticalParkingController,
            "垂直车道泊车": VerticalParkingController,
            "环岛驶入、驶出": RoundaboutController,
            "左侧车道超车": LeftOvertakeController,
            "车辆跟随": FollowController,
            "平行车道泊车": ParallelParkingController,
            "十字路口通行": CrossroadController,
            "匝道行驶": RampController,
            "复杂路况超车": ComplexOvertakeController,
            "车辆紧急停止": EmergencyStopController,
            "辅路驶入、驶出": AuxiliaryRoadController,
            "车辆切出": CutOutController,
            "车辆切出：局部路径规划": CutOutController,
            "连续环形转弯": CircularTurnController,
            "绿灯禁行": GreenNoEntryController,
            "上下坡跟车": SlopeFollowStopController,
            "丁字路口通行": TJunctionController,
        }
        for name, expected_cls in expected_map.items():
            with self.subTest(sub_scene_name=name):
                self.assertIs(resolve_element_controller_cls(name), expected_cls)

    def test_plant_id_handoff_and_restart_detection(self) -> None:
        route = [Vector3(float(i * 2), 0.0, 0.0) for i in range(60)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[
                SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(50.0, 0.0, 0.0)),
                SubSceneInfo(SubSceneName="上下坡跟车", StartPoint=Vector3(50.0, 0.0, 0.0), EndPoint=Vector3(100.0, 0.0, 0.0)),
            ],
            vla_extension=None,
        )
        disp = ContinuousSceneController()
        disp.on_start(sd)
        self.assertIsInstance(disp.active_controller, StraightController)

        # Simulate learned MetaCar high-torque plant identification on first sub-scene
        lon1 = _get_lon_ctrl(disp.active_controller)
        assert lon1 is not None
        lon1._high_torque_1st_gear = True
        lon1._tc_1st_gain_scale = 0.82

        # Switch to sub-scene 2 -> verify plant ID is seamlessly inherited!
        disp.on_sub_scene_change("车辆直行", "上下坡跟车")
        self.assertIsInstance(disp.active_controller, SlopeFollowStopController)
        lon2 = _get_lon_ctrl(disp.active_controller)
        assert lon2 is not None
        self.assertTrue(lon2._high_torque_1st_gear)
        self.assertAlmostEqual(lon2._tc_1st_gain_scale, 0.82)

        # Verify teleport/restart detection resets sub-scene controller cleanly while preserving plant ID
        ctrl_before = disp.active_controller
        disp.step(
            _make_msg(70.0, speed=3.0, used_t=12.0, sub_scene="上下坡跟车", end_pt=Vector3(100.0, 0.0, 0.0), route=route),
            [],
            0.05,
        )
        # Sudden jump back to x=50.0 (20 m teleport restart!)
        disp.step(
            _make_msg(50.0, speed=3.0, used_t=12.05, sub_scene="上下坡跟车", end_pt=Vector3(100.0, 0.0, 0.0), route=route),
            [],
            0.05,
        )
        self.assertIsNot(disp.active_controller, ctrl_before)
        lon3 = _get_lon_ctrl(disp.active_controller)
        assert lon3 is not None
        self.assertTrue(lon3._high_torque_1st_gear)

    def test_spatial_proxy_500_roads_4720_route_benchmark_and_bit_exact_lane_match(self) -> None:
        roads = _make_grid_roads(n_roads=500, pts_per_lane=60)
        route = [Vector3(float(i), 0.25 * math.sin(i * 0.02), 0.0) for i in range(4720)]
        obs = [
            ObstacleInfo(
                id=i,
                type=ObstacleType.CAR,
                posX=40.0 + i * 30.0,
                posY=3.8 * (i % 2),
                posZ=0.0,
                velX=5.0,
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
            for i in range(25)
        ]
        # Far-away traffic light group + nearby traffic light group
        tlg = [
            TrafficLightGroupInfo(
                id="tl_near",
                trafficLightState=[
                    TrafficLightInfo(
                        id="l0",
                        roadId="0",
                        Position=Vector3(118.0, 0.0, 4.0),
                        turnLeftState=TrafficLightState.GREEN,
                        turnLeftRemainder=8.0,
                        turnRightState=TrafficLightState.GREEN,
                        turnRightRemainder=8.0,
                        straightState=TrafficLightState.GREEN,
                        straightRemainder=8.0,
                    )
                ],
            )
        ]

        # Test even in the worst-case unsliced 4720-pt route configuration
        sd = SceneStaticData(route=route, roads=roads, sub_scenes=[], vla_extension=None)
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        step_times_ms: list[float] = []
        for f in range(80):
            x = 12.0 + f * 2.5
            y = 0.25 * math.sin(x * 0.02)
            msg = _make_msg(
                x=x,
                y=y,
                speed=12.0,
                used_t=f * 0.0333,
                sub_scene="车辆直行",
                end_pt=Vector3(400.0, 0.0, 0.0),
                act_throttle=0.10,
                obstacles=obs,
                tl_groups=tlg,
            )
            t0 = time.perf_counter()
            vc = ctrl.step(msg, [], 0.0333)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertFalse(vc.throttle > 0.0 and vc.brake > 0.0)

            # Verify bit-exact lane matching vs scanning all 500 roads
            if f % 8 == 0:
                assert ctrl.spatial_proxy is not None
                self.assertLess(len(ctrl.spatial_proxy.roads), 25)
                lm_full = match_ego_to_lane(x, y, roads, ego_yaw_rad=0.0)
                lm_prox = match_ego_to_lane(x, y, ctrl.spatial_proxy.roads, ego_yaw_rad=0.0)
                self.assertIsNotNone(lm_full)
                self.assertIsNotNone(lm_prox)
                assert lm_full is not None and lm_prox is not None
                self.assertEqual(lm_prox.road.id, lm_full.road.id)
                self.assertEqual(lm_prox.lane.id, lm_full.lane.id)
                self.assertAlmostEqual(lm_prox.projection.s, lm_full.projection.s, places=9)
                self.assertAlmostEqual(lm_prox.projection.d, lm_full.projection.d, places=9)
                self.assertEqual(lm_prox.left_crossable, lm_full.left_crossable)
                self.assertEqual(lm_prox.right_crossable, lm_full.right_crossable)

        avg_ms = sum(step_times_ms) / len(step_times_ms)
        self.assertLess(avg_ms, 5.0, f"Spatial proxy step() too slow on 500 roads + 4720-pt route: avg={avg_ms:.2f} ms")

        # Verify _FastReferencePath unhinted project() is mathematically bit-exact on a looped 1200-pt curve
        t_arr = np.linspace(0.0, 4.0 * math.pi, 1200)
        loop_pts = np.column_stack([80.0 * np.sin(t_arr), 60.0 * np.sin(2.0 * t_arr), np.zeros_like(t_arr)])
        plain_rp = build_reference_path(loop_pts, spacing=0.5)
        fast_rp = _FastReferencePath.from_reference_path(plain_rp)
        for qx, qy in ((0.0, 0.0), (52.0, 41.0), (-75.0, -25.0), (15.0, -58.0), (120.0, 10.0)):
            p_plain = plain_rp.project(qx, qy)
            p_fast = fast_rp.project(qx, qy)
            self.assertEqual(p_fast.index, p_plain.index)
            self.assertAlmostEqual(p_fast.s, p_plain.s, places=9)
            self.assertAlmostEqual(p_fast.d, p_plain.d, places=9)

    def test_spatial_proxy_includes_distant_endpoint_and_traffic_light_roads(self) -> None:
        roads = _make_grid_roads(n_roads=300, pts_per_lane=40)
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(100)]
        sd = SceneStaticData(
            route=route,
            roads=roads,
            sub_scenes=[
                SubSceneInfo(SubSceneName="车辆变道", StartPoint=Vector3(10.0, 0.0, 0.0), EndPoint=Vector3(180.0, 3.8, 0.0)),
                SubSceneInfo(SubSceneName="十字路口通行", StartPoint=Vector3(180.0, 3.8, 0.0), EndPoint=Vector3(280.0, 3.8, 0.0)),
            ],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)
        self.assertIsInstance(ctrl.active_controller, ContinuousLaneChangeController)

        # Ego at x=15 on road 0, end_point 165 m ahead at x=180 on road 1 (adjacent lane y=3.8)!
        msg_lc = _make_msg(
            x=15.0,
            y=0.0,
            speed=6.0,
            used_t=1.0,
            sub_scene="车辆变道",
            end_pt=Vector3(180.0, 3.8, 0.0),
        )
        ctrl.step(msg_lc, [], 0.033)
        lc_ctrl = ctrl.active_controller
        assert isinstance(lc_ctrl, ContinuousLaneChangeController)
        # Destination lane at x=180 (165 m away) must have been resolved cleanly!
        self.assertEqual(lc_ctrl._target_lane_id, "1_1")
        self.assertEqual(lc_ctrl._lc_direction, 1)

        # Switch to crossroad where a nearby traffic light references road "2"
        tlg = [
            TrafficLightGroupInfo(
                id="g_cross",
                trafficLightState=[
                    TrafficLightInfo(
                        id="tl_2",
                        roadId="2",
                        Position=Vector3(358.0, 0.0, 4.0),
                        turnLeftState=TrafficLightState.RED,
                        turnLeftRemainder=10.0,
                        turnRightState=TrafficLightState.RED,
                        turnRightRemainder=10.0,
                        straightState=TrafficLightState.RED,
                        straightRemainder=10.0,
                    )
                ],
            )
        ]
        msg_cr = _make_msg(
            x=200.0,
            y=0.0,
            speed=10.0,
            used_t=0.5,
            sub_scene="十字路口通行",
            end_pt=Vector3(380.0, 0.0, 0.0),
            tl_groups=tlg,
        )
        ctrl.step(msg_cr, [], 0.033)
        self.assertIsInstance(ctrl.active_controller, ContinuousCrossroadController)
        assert ctrl.spatial_proxy is not None
        self.assertIn("2", {r.id for r in ctrl.spatial_proxy.roads})

    def test_25_frame_actuator_lag_prevents_throttle_runaway_and_overspeed(self) -> None:
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(500)]
        roads = _make_grid_roads(n_roads=10, pts_per_lane=60)
        sd = SceneStaticData(
            route=route,
            roads=roads,
            sub_scenes=[SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(1900.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        # Simulate high-gear cruising at 12.8 m/s with 25 frames (~0.83 s) of actuator queue lag
        lon = _get_lon_ctrl(ctrl.active_controller)
        assert lon is not None
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True
        lon._in_high_gear = True
        lon._ever_in_high_gear = True
        lon._prev_speed = 12.8

        lag_frames = 25
        th_pipe: deque[float] = deque([0.0] * lag_frames, maxlen=lag_frames)
        br_pipe: deque[float] = deque([0.0] * lag_frames, maxlen=lag_frames)
        st_pipe: deque[float] = deque([0.0] * lag_frames, maxlen=lag_frames)

        x, v, dt = 10.0, 12.8, 0.0333
        max_th = 0.0
        max_v = v
        max_abs_a = 0.0

        for f in range(360):
            act_th, act_br, act_st = th_pipe[0], br_pipe[0], st_pipe[0]
            msg = _make_msg(
                x=x,
                y=0.0,
                speed=v,
                used_t=f * dt,
                sub_scene="车辆直行",
                end_pt=Vector3(1900.0, 0.0, 0.0),
                act_throttle=act_th,
                act_brake=act_br,
                act_steer=act_st,
            )
            vc = ctrl.step(msg, [], dt)
            max_th = max(max_th, vc.throttle)
            th_pipe.append(vc.throttle)
            br_pipe.append(vc.brake)
            st_pipe.append(vc.steering)

            # High-gear MetaCar longitudinal dynamics (aTh=0.98 previously caused +10.7 m/s^2 & 83 km/h)
            a = 12.0 * act_th - 50.0 * act_br - (0.04 * v + 0.0018 * v * v)
            v_new = max(0.0, v + a * dt)
            max_abs_a = max(max_abs_a, abs((v_new - v) / dt))
            x += 0.5 * (v + v_new) * dt
            v = v_new
            max_v = max(max_v, v)

        self.assertLessEqual(max_th, 0.35, f"Throttle ran away under 25-frame lag: max_th={max_th:.3f}")
        self.assertLessEqual(max_v, 60.0 / 3.6, f"Speed breached 60 km/h under lag: max_v={max_v * 3.6:.1f} km/h")
        self.assertLessEqual(max_abs_a, 4.8, f"Acceleration breached 5.0 m/s^2 under lag: {max_abs_a:.2f}")
        self.assertGreaterEqual(ctrl._lag_events, 1, "Lag detector should have flagged sustained 25-frame lag")

    def test_high_speed_frame_drop_no_false_restart_and_true_restart_cleanly_resets_dynamic_state(self) -> None:
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(200)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="连续转弯", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(750.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        lon = _get_lon_ctrl(ctrl.active_controller)
        lat = _get_lat_ctrl(ctrl.active_controller)
        assert lon is not None and lat is not None
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True
        lon._tc_1st_gain_scale = 0.78
        lon._abs_brake_ceiling = 0.086
        lon._in_high_gear = True
        lon._ever_in_high_gear = True
        lat._yaw_sign = 1.0
        lat._yaw_offset = 0.0
        lat._yaw_sign_locked = True
        ctrl._prev_steer_out = -0.35

        # Frame 1: cruising at 20 m/s
        orig_active = ctrl.active_controller
        ctrl.step(_make_msg(100.0, speed=20.0, used_t=10.0, sub_scene="连续转弯"), [], 0.033)
        self.assertIs(ctrl.active_controller, orig_active)

        # Frame 2: high-speed frame drop (dt=0.4s, v=20 m/s, jump=8.5m) -> MUST NOT trigger false restart!
        ctrl.step(_make_msg(108.5, speed=20.0, used_t=10.4, sub_scene="连续转弯"), [], 0.40)
        self.assertIs(ctrl.active_controller, orig_active, "High-speed frame drop falsely triggered auto_restart_detected!")

        # Frame 3: exact real-log Frame 466 replay (dt_ctrl clipped to 0.06s, dt_sim=0.40s, v=22.96 m/s, jump=9.2m)
        ctrl.step(_make_msg(117.7, speed=22.96, used_t=10.8, sub_scene="连续转弯"), [], 0.06)
        self.assertIs(ctrl.active_controller, orig_active, "Clipped dt_ctrl with dt_sim=0.40s falsely triggered restart!")

        # Frame 4: TRUE respawn via used_time reset backwards (10.8s -> 0.05s) at x=0, v=0!
        ctrl.step(_make_msg(0.0, speed=0.0, used_t=0.05, sub_scene="连续转弯"), [], 0.033)
        self.assertIsNot(ctrl.active_controller, orig_active, "True time-reset restart must reinitialize sub-scene!")

        lon_after = _get_lon_ctrl(ctrl.active_controller)
        lat_after = _get_lat_ctrl(ctrl.active_controller)
        assert lon_after is not None and lat_after is not None
        # Plant ID MUST be preserved
        self.assertTrue(lon_after._high_torque_1st_gear)
        self.assertTrue(lon_after._high_gain_brake)
        self.assertAlmostEqual(lon_after._tc_1st_gain_scale, 0.78)
        self.assertAlmostEqual(lon_after._abs_brake_ceiling, 0.086)
        # Dynamic high-speed gear state MUST be reset cleanly for v=0 launch (NOT stale 2nd gear!)
        self.assertFalse(lon_after._in_high_gear)
        self.assertFalse(lon_after._ever_in_high_gear)
        # Yaw sign calibration preserved, steering output cleanly reset (near 0 on straight respawn)
        self.assertTrue(lat_after._yaw_sign_locked)
        self.assertLess(abs(ctrl._prev_steer_out), 0.10)

    def test_global_speed_limit_guard_and_sign_compliance_on_wrapped_elements(self) -> None:
        route = [Vector3(float(i * 4), 0.0, 0.0) for i in range(100)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(380.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        # At 16.5 m/s (59.4 km/h > 58.5 km/h hard cap): MUST cut throttle to 0 and apply gentle trim brake!
        vc_hi = ctrl.step(_make_msg(50.0, speed=16.5, used_t=5.0, sub_scene="车辆直行", act_throttle=0.1), [], 0.033)
        self.assertEqual(vc_hi.throttle, 0.0)
        self.assertGreater(vc_hi.brake, 0.0)

        # Observe a 30 km/h speed limit sign ahead on a fresh controller cruising at 10.0 m/s (36 km/h) -> must brake & zero throttle
        ctrl_sign = ContinuousSceneController()
        ctrl_sign.on_start(sd)
        sign_obs = ObstacleInfo(
            id=99,
            type=ObstacleType.SPEED_LIMIT_SIGN,
            posX=80.0,
            posY=2.5,
            posZ=2.0,
            velX=0.0,
            velY=0.0,
            velZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=0.0,
            length=0.5,
            width=0.5,
            height=2.0,
            RedundantValue="SpeedLimit|30",
        )
        vc_sign = ctrl_sign.step(
            _make_msg(55.0, speed=10.0, used_t=5.5, sub_scene="车辆直行", obstacles=[sign_obs]),
            [],
            0.033,
        )
        self.assertEqual(vc_sign.throttle, 0.0)
        self.assertGreater(vc_sign.brake, 0.0)

    def test_slope_follow_stop_controller_locks_and_releases_cleanly_on_15_deg_slope(self) -> None:
        route = [Vector3(float(i * 2), 0.0, float(i * 2) * math.tan(math.radians(15.0))) for i in range(60)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="上下坡跟车", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(45.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = SlopeFollowStopController()
        ctrl.on_start(sd)

        # Lead vehicle stopped 9.7 m ahead center-to-center (~5.0 m bumper gap) right at stop spot x=45.0
        lead_stopped = ObstacleInfo(
            id=1,
            type=ObstacleType.CAR,
            posX=54.7,
            posY=0.0,
            posZ=0.0,
            velX=0.0,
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
        vc_hold = ctrl.step(
            _make_msg(45.0, speed=0.02, used_t=10.0, sub_scene="上下坡跟车", end_pt=Vector3(45.0, 0.0, 0.0), ori_y_deg=-15.0, obstacles=[lead_stopped]),
            [],
            0.033,
        )
        self.assertTrue(ctrl._locked_hold)
        self.assertEqual(vc_hold.throttle, 0.0)
        self.assertEqual(vc_hold.steering, 0.0)
        self.assertTrue(vc_hold.brake >= 0.45 or vc_hold.gear == GearMode.PARKING)

        # Once lead accelerates away (v=3.0 m/s), hold must cleanly unlock!
        lead_moving = ObstacleInfo(
            id=1,
            type=ObstacleType.CAR,
            posX=60.0,
            posY=0.0,
            posZ=0.0,
            velX=3.0,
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
        ctrl.step(
            _make_msg(45.0, speed=0.0, used_t=15.5, sub_scene="上下坡跟车", end_pt=Vector3(45.0, 0.0, 0.0), ori_y_deg=-15.0, obstacles=[lead_moving]),
            [],
            0.033,
        )
        self.assertFalse(ctrl._locked_hold)

    def test_overtake_subscene_route_slice_tracks_first_pass_checkpoint_distance(self) -> None:
        # Construct a 1200-pt route that loops back over the same (x=300, y=0) region later
        route = [Vector3(float(i), 0.0, 0.0) for i in range(600)] + [
            Vector3(600.0 - float(i), 1.0, 0.0) for i in range(600)
        ]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[
                SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(100.0, 0.0, 0.0)),
                SubSceneInfo(SubSceneName="复杂路况超车", StartPoint=Vector3(100.0, 0.0, 0.0), EndPoint=Vector3(300.0, 0.0, 0.0)),
            ],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)
        ctrl.step(_make_msg(98.0, speed=10.0, used_t=10.0, sub_scene="车辆直行", end_pt=Vector3(100.0, 0.0, 0.0)), [], 0.033)
        ctrl.on_sub_scene_change("车辆直行", "复杂路况超车")
        self.assertIsInstance(ctrl.active_controller, ComplexOvertakeController)
        ov_ctrl = ctrl.active_controller
        assert isinstance(ov_ctrl, ComplexOvertakeController) and ov_ctrl.base_path is not None
        # Sliced overtake base_path should cover ~[70..304] (~234 m), NOT the full 1200 m looped route!
        self.assertLess(ov_ctrl.base_path.total_length, 260.0)
        self.assertGreater(ov_ctrl.base_path.total_length, 210.0)

    def test_bug1_slope_parking_to_tjunction_relaunch_no_violent_spike(self) -> None:
        """Reproduce real-log Scene 5 f=23724..23789: 上下坡驻车 (PARKING on 15 deg) -> 丁字路口通行."""
        self._run_parked_slope_handoff(True)

    def test_tjunction_flat_route_with_live_uphill_pitch(self) -> None:
        self._run_parked_slope_handoff(False)

    def test_tjunction_missing_grade_and_pitch_after_parking(self) -> None:
        self._run_parked_slope_handoff(False, live_pitch=False)

    def _run_parked_slope_handoff(self, has_route_grade: bool, live_pitch: bool = True) -> None:
        slope_deg = 15.0
        tan15 = math.tan(math.radians(slope_deg)) if has_route_grade else 0.0
        # Uphill for x in [0..15 m], then flat crest x in [15..75 m] (matches real x=2387->2402->2462)
        route: list[Vector3] = []
        for i in range(151):
            x = 0.5 * i
            z = x * tan15 if x <= 15.0 else 15.0 * tan15
            route.append(Vector3(x, 0.0, z))

        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[
                SubSceneInfo(SubSceneName="上下坡驻车", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(0.0, 0.0, 0.0)),
                SubSceneInfo(SubSceneName="丁字路口通行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(70.0, 0.0, 15.0 * tan15)),
            ],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        # Simulate end of 上下坡驻车: previously cruised in 2nd gear (_ever_in_high_gear=True), now locked in PARKING!
        lon_prev = _get_lon_ctrl(ctrl.active_controller)
        assert lon_prev is not None
        lon_prev._high_torque_1st_gear = True
        lon_prev._high_gain_brake = True
        lon_prev._ever_in_high_gear = True
        lon_prev._in_high_gear = False

        # Step 3 parked frames in 上下坡驻车 so ContinuousSceneController captures act_gear=PARKING & v=0
        for f in range(3):
            ctrl.step(
                _make_msg(
                    x=0.0,
                    speed=0.0,
                    used_t=25.0 + f * 0.0333,
                    sub_scene="上下坡驻车",
                    end_pt=Vector3(0.0, 0.0, 0.0),
                    ori_y_deg=-slope_deg,
                    act_brake=1.0,
                    gear=GearMode.PARKING,
                ),
                [],
                0.0333,
            )

        # Switch sub-scene via on_sub_scene_change (exact SingleVehicleRunner order!)
        ctrl.on_sub_scene_change("上下坡驻车", "丁字路口通行")
        lon_new = _get_lon_ctrl(ctrl.active_controller)
        assert lon_new is not None
        self.assertTrue(lon_new._high_torque_1st_gear)
        self.assertFalse(lon_new._ever_in_high_gear, "PARKING handoff MUST clear _ever_in_high_gear!")
        self.assertFalse(lon_new._in_high_gear)

        # Closed-loop 15 deg MetaCar 1st/2nd-gear launch (6-frame PARKING->NEUTRAL->DRIVE delay + 2-frame latency)
        dt = 0.0333
        x, v = 0.0, 0.0
        act_gear = GearMode.PARKING
        phys_gear = 1
        shift_frames = 0
        th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        br_pipe: deque[float] = deque([1.0, 1.0], maxlen=2)
        max_abs_a = 0.0
        max_slope_th = 0.0
        min_v = 0.0

        for f in range(250):  # Include the post-crest gear change.
            if f == 180:
                self.assertGreater(x, 16.0, f"Failed to climb in 6 s (x={x:.2f} m)")
            on_hill = x < 15.0
            cur_slope_rad = math.radians(slope_deg) if on_hill else 0.0
            vc = ctrl.step(
                _make_msg(
                    x=x,
                    speed=v,
                    used_t=f * dt,
                    sub_scene="丁字路口通行",
                    end_pt=Vector3(70.0, 0.0, 15.0 * tan15),
                    ori_y_deg=-slope_deg if on_hill and live_pitch else 0.0,
                    act_throttle=th_pipe[0],
                    act_brake=br_pipe[0],
                    gear=act_gear,
                ),
                [],
                dt,
            )
            if act_gear != GearMode.DRIVE:
                self.assertEqual(vc.throttle, 0.0, f"Throttle must stay 0 while shifting gear (act_gear={act_gear})")
            if on_hill and v < 3.0:
                max_slope_th = max(max_slope_th, vc.throttle)

            # MetaCar transmission shift model: PARKING -> NEUTRAL (3 frames) -> DRIVE (3 frames)
            if vc.gear == GearMode.DRIVE and act_gear != GearMode.DRIVE:
                shift_frames += 1
                if shift_frames == 2:
                    act_gear = GearMode.NEUTRAL
                elif shift_frames >= 6:
                    act_gear = GearMode.DRIVE

            act_th = th_pipe[0]
            act_br = br_pipe[0]
            th_pipe.append(vc.throttle)
            br_pipe.append(vc.brake)

            if phys_gear == 1 and v >= 4.90:
                phys_gear = 2

            a_grav = 9.81 * math.sin(cur_slope_rad)
            if act_gear == GearMode.PARKING:
                v_next = 0.0
            else:
                drive_gain = 155.0 if phys_gear == 1 else 16.0
                a_drive = (drive_gain * act_th) if act_gear == GearMode.DRIVE else 0.0
                a_brake = 38.0 * act_br
                a_net = a_drive - a_grav
                if abs(v) < 0.02 and a_brake >= abs(a_net):
                    v_next = 0.0
                else:
                    sign_v = 1.0 if v >= 0.0 else -1.0
                    a_phys = a_net - sign_v * a_brake - 0.10 * v
                    v_next = v + a_phys * dt
                    if act_br > 0.03 and (v * v_next < 0.0):
                        v_next = 0.0
            a_inst = (v_next - v) / dt
            max_abs_a = max(max_abs_a, abs(a_inst))
            v = v_next
            x += v * dt
            min_v = min(min_v, v)

        self.assertLess(max_slope_th, 0.04, f"1st-gear slope throttle jumped too high: {max_slope_th:.3f}")
        self.assertLess(max_abs_a, 4.5, f"Violent slope relaunch acceleration spike: {max_abs_a:.2f} m/s^2")
        self.assertGreater(min_v, -0.15, f"Excessive rollback on 15 deg slope: {min_v:.3f} m/s")
        self.assertGreater(x, 16.0, f"Failed to climb 15 deg uphill smoothly (x={x:.2f} m)")

    def test_bug1b_slope_follow_mid_subscene_parking_relaunch_smooth(self) -> None:
        """Verify mid-sub-scene PARKING->DRIVE relaunch inside SlopeFollowStopController never slams."""
        tan15 = math.tan(math.radians(15.0))
        route = [Vector3(float(i), 0.0, float(i) * tan15) for i in range(80)]
        sd = SceneStaticData(route=route, roads=[], sub_scenes=[], vla_extension=None)
        ctrl = SlopeFollowStopController()
        ctrl.on_start(sd)
        assert isinstance(ctrl.lon_ctrl, _TelemetryAwareRobustLon)
        ctrl.lon_ctrl._high_torque_1st_gear = True
        ctrl.lon_ctrl._high_gain_brake = True
        ctrl.lon_ctrl._ever_in_high_gear = True

        # Stopped in PARKING behind lead at x=45, then lead pulls away
        lead_stopped = ObstacleInfo(
            id=1, type=ObstacleType.CAR, posX=54.7, posY=0.0, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=4.6, width=2.0, height=1.5, RedundantValue="",
        )
        ctrl.step(
            _make_msg(45.0, speed=0.0, used_t=5.0, sub_scene="上下坡跟车", end_pt=Vector3(45.0, 0.0, 0.0), ori_y_deg=-15.0, obstacles=[lead_stopped], gear=GearMode.PARKING, act_brake=1.0),
            [],
            0.0333,
        )
        self.assertFalse(ctrl.lon_ctrl._ever_in_high_gear)

        # Lead pulls away -> first DRIVE frame while actual gear still PARKING -> throttle must stay 0!
        lead_moving = ObstacleInfo(
            id=1, type=ObstacleType.CAR, posX=65.0, posY=0.0, posZ=0.0,
            velX=5.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=4.6, width=2.0, height=1.5, RedundantValue="",
        )
        vc_shift = ctrl.step(
            _make_msg(45.0, speed=0.0, used_t=10.5, sub_scene="上下坡跟车", end_pt=Vector3(45.0, 0.0, 0.0), ori_y_deg=-15.0, obstacles=[lead_moving], gear=GearMode.PARKING, act_brake=1.0),
            [],
            0.0333,
        )
        self.assertEqual(vc_shift.throttle, 0.0)
        # First DRIVE frame once actual gear engages -> bounded 1st-gear slope throttle (<< 0.243!)
        vc_go = ctrl.step(
            _make_msg(45.0, speed=0.0, used_t=10.7, sub_scene="上下坡跟车", end_pt=Vector3(45.0, 0.0, 0.0), ori_y_deg=-15.0, obstacles=[lead_moving], gear=GearMode.DRIVE, act_brake=0.0),
            [],
            0.0333,
        )
        self.assertLessEqual(vc_go.throttle, 0.032)

    def test_bug2a_rev_limiter_478_mps_upshifts_cleanly_in_continuous_turn(self) -> None:
        """Reproduce real-log 连续转弯 4.784 m/s 1st-gear rev-limiter trap and verify clean 1->2 upshift."""
        route = [Vector3(float(i * 2), 0.0, 0.0) for i in range(250)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="连续转弯", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(480.0, 0.0, 0.0))],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)
        self.assertIsInstance(ctrl.active_controller, ContinuousContinuousTurnController)

        # Simulate MetaCar 1st gear with 4.784 m/s rev-limiter + 2-frame kickdown shift into 2nd gear
        dt = 0.0333
        x, v = 0.0, 0.0
        gear_idx = 1  # physical transmission gear (1 or 2)
        kick_frames = 0
        shift_countdown = -1
        th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        br_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        max_abs_a = 0.0
        max_v = 0.0

        for f in range(450):  # 15 s
            vc = ctrl.step(
                _make_msg(
                    x=x,
                    speed=v,
                    used_t=f * dt,
                    sub_scene="连续转弯",
                    end_pt=Vector3(480.0, 0.0, 0.0),
                    act_throttle=th_pipe[0],
                    act_brake=br_pipe[0],
                    gear=GearMode.DRIVE,
                ),
                [],
                dt,
            )
            act_th = th_pipe[0]
            act_br = br_pipe[0]
            th_pipe.append(vc.throttle)
            br_pipe.append(vc.brake)

            if gear_idx == 1:
                if act_th >= 0.85 and v >= 4.70:
                    kick_frames += 1
                    if kick_frames >= 2 and shift_countdown < 0:
                        shift_countdown = 3  # shifts into 2nd gear 3 frames after 2nd kick
                else:
                    kick_frames = 0
                if shift_countdown > 0:
                    shift_countdown -= 1
                elif shift_countdown == 0:
                    gear_idx = 2
                    shift_countdown = -1

            if gear_idx == 1:
                a_drv = 150.0 * act_th
                if v >= 4.784:
                    # Hard 1st-gear rev limiter at 4.784 m/s unless kickdown finishes
                    a_drv = min(a_drv, 0.12 * v)
                a_phys = a_drv - 38.0 * act_br - 0.12 * v
                v_next = max(0.0, min(4.784, v + a_phys * dt))
            else:
                a_phys = 16.0 * act_th - 38.0 * act_br - 0.08 * v
                v_next = max(0.0, v + a_phys * dt)

            a_inst = (v_next - v) / dt
            max_abs_a = max(max_abs_a, abs(a_inst))
            v = v_next
            x += v * dt
            max_v = max(max_v, v)

        lon = _get_lon_ctrl(ctrl.active_controller)
        assert lon is not None
        self.assertEqual(gear_idx, 2, "Must trigger 1->2 upshift out of 4.784 m/s rev limiter!")
        self.assertTrue(lon._in_high_gear)
        self.assertGreater(max_v, 9.5, f"Speed remained trapped at {max_v:.2f} m/s!")
        self.assertLess(max_abs_a, 4.5, f"Rev-limiter upshift spiked acceleration: {max_abs_a:.2f} m/s^2")

    def test_bug2b_circular_turn_low_v_2nd_gear_relatch_and_fast_zero_crossing_completion(self) -> None:
        """Reproduce real-log 环形转弯 (~1385 m, R=10.5..16.5 m loops, v0=1.74 m/s in 2nd gear)."""
        # Build a realistic ~1385 m continuous circular S-loop circuit (R=11 m & R=16.5 m arcs + short connectors)
        pts_xy: list[tuple[float, float]] = []
        cx, cy, h = 0.0, 0.0, 0.0
        ds = 0.5
        segments = [
            (25.0, 0.0),
            (math.pi * 16.5, 1.0 / 16.5),
            (20.0, 0.0),
            (math.pi * 11.5, -1.0 / 11.5),
            (25.0, 0.0),
            (1.5 * math.pi * 16.5, 1.0 / 16.5),
            (25.0, 0.0),
            (1.5 * math.pi * 11.5, -1.0 / 11.5),
            (30.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (25.0, 0.0),
            (1.5 * math.pi * 11.0, -1.0 / 11.0),
            (30.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (30.0, 0.0),
            (1.5 * math.pi * 11.5, -1.0 / 11.5),
            (35.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (30.0, 0.0),
            (1.5 * math.pi * 11.5, -1.0 / 11.5),
            (35.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (30.0, 0.0),
            (1.5 * math.pi * 11.5, -1.0 / 11.5),
            (35.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (40.0, 0.0),
            (2.0 * math.pi * 16.5, -1.0 / 16.5),
            (30.0, 0.0),
            (2.0 * math.pi * 16.5, 1.0 / 16.5),
            (45.0, 0.0),
        ]
        for seg_len, k in segments:
            n_st = max(1, int(round(seg_len / ds)))
            step_l = seg_len / n_st
            for _ in range(n_st):
                pts_xy.append((cx, cy))
                cx += step_l * math.cos(h)
                cy += step_l * math.sin(h)
                h += k * step_l
        pts_xy.append((cx, cy))

        route = [Vector3(px, py, 0.0) for px, py in pts_xy]
        ref_check = build_reference_path(np.array([[p.x, p.y, 0.0] for p in route], dtype=np.float64))
        total_len = ref_check.total_length
        self.assertGreater(total_len, 1300.0)

        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="环形转弯", StartPoint=route[0], EndPoint=route[-1])],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)
        self.assertIsInstance(ctrl.active_controller, ContinuousCircularTurnController)

        # Simulate MetaCar state right after exiting 十字路口 into 环形转弯: v=1.74 m/s in 2nd gear!
        lon = _get_lon_ctrl(ctrl.active_controller)
        assert lon is not None
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True
        lon._ever_in_high_gear = True
        lon._in_high_gear = False  # base core clears _in_high_gear below 3.0 m/s!

        dt = 0.0333
        x, y, yaw, v = 0.0, 0.0, 0.0, 1.74
        wb = 2.85
        max_delta = math.radians(35.0)
        th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        br_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        st_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)

        t_reach_3mps: float | None = None
        t_finish: float | None = None
        max_abs_d = 0.0
        max_abs_a = 0.0
        hint_i = 0

        for f in range(5800):  # up to 193 s
            t_sim = f * dt
            # MetaCar ori_z = -deg(yaw) -> metacar_ori_z_to_yaw(ori_z) == yaw
            ori_z_deg = -math.degrees(yaw)
            vc = ctrl.step(
                _make_msg(
                    x=x,
                    y=y,
                    speed=v,
                    used_t=t_sim,
                    sub_scene="环形转弯",
                    end_pt=route[-1],
                    act_throttle=th_pipe[0],
                    act_brake=br_pipe[0],
                    act_steer=st_pipe[0],
                    ori_z_deg=ori_z_deg,
                    vel_x=v * math.cos(yaw),
                    vel_y=v * math.sin(yaw),
                ),
                [],
                dt,
            )
            act_th, act_br, act_st = th_pipe[0], br_pipe[0], st_pipe[0]
            th_pipe.append(vc.throttle)
            br_pipe.append(vc.brake)
            st_pipe.append(vc.steering)

            # MetaCar 2nd-gear dynamics with realistic tire cornering scrub drag
            a_corner_drag = 1.65 * abs(act_st) * (0.5 + 0.08 * v)
            a_phys = 16.0 * act_th - 36.0 * act_br - 0.07 * v - a_corner_drag
            v_next = max(0.0, v + a_phys * dt)
            a_inst = (v_next - v) / dt
            max_abs_a = max(max_abs_a, abs(a_inst))
            v = v_next

            # MetaCar positive steering = right turn -> delta_yaw = -steer * max_delta
            delta = -act_st * max_delta
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
            yaw += (v / wb) * math.tan(delta) * dt

            if t_reach_3mps is None and v >= 3.0:
                t_reach_3mps = t_sim

            proj = ref_check.project(x, y, hint_index=hint_i, search_window=40)
            hint_i = proj.index
            max_abs_d = max(max_abs_d, abs(proj.d))
            if proj.s >= total_len - 5.0:
                t_finish = t_sim
                break

        self.assertIsNotNone(t_reach_3mps, "Failed to accelerate past 3.0 m/s!")
        assert t_reach_3mps is not None
        self.assertLess(t_reach_3mps, 3.0, f"Low-speed 2nd-gear breakout took too long: {t_reach_3mps:.2f}s")
        self.assertIsNotNone(t_finish, f"CircularTurn timed out! Only reached s={proj.s:.1f}/{total_len:.1f} m")
        assert t_finish is not None
        self.assertLess(t_finish, 165.0, f"CircularTurn too slow ({t_finish:.1f}s vs 200s limit)")
        self.assertLess(max_abs_d, 0.60, f"Lane-line crossing risk on circular turn! max |d|={max_abs_d:.3f} m")
        self.assertLess(max_abs_a, 4.5, f"Comfort accel exceeded on circular turn: {max_abs_a:.2f} m/s^2")

    def test_bug3_complex_overtake_staggered_obstacles_no_deadlock_scene5_seg10(self) -> None:
        """Exact reproduction of Scene 5 Seg 10 复杂路况超车 deadlock at rem=50.3m between Car #3 & Car #4."""
        self._run_staggered_weave(False)

    def test_staggered_third_vehicle_remaining_40m(self) -> None:
        self._run_staggered_weave(True)

    def _run_staggered_weave(self, third_vehicle: bool) -> None:
        # 2-lane road heading -y (s increases as y decreases from -840 to -955):
        # Right lane (base lane, d=0): x = 2995.0; Left lane (passing lane, d=+3.5): x = 2998.5!
        # Wait: heading = -pi/2 (-y) -> left normal = (+cos(0), +sin(0)) = (+1, 0) = +x! Exact match to real CSV!
        ys = [-840.0 - 0.5 * i for i in range(231)]  # -840.0 .. -955.0 (115 m)
        route = [Vector3(2995.0, y, 0.0) for y in ys]

        def _make_lane(lid: str, x_c: float, lb_type: LineType, rb_type: LineType, ll: str, rl: str) -> LaneInfo:
            pts = [Vector2(x_c, y) for y in ys[::4]]
            # Left of -y heading is +x, right is -x
            lb = BorderInfo(borderType=lb_type, pathPoint=[Vector2(x_c + 1.75, y) for y in ys[::4]])
            rb = BorderInfo(borderType=rb_type, pathPoint=[Vector2(x_c - 1.75, y) for y in ys[::4]])
            return LaneInfo(id=lid, LeftBorder=lb, RightBorder=rb, leftLane=ll, rightLane=rl, width=3.5, pathPoint=pts)

        road = RoadInfo(
            id="road_seg10",
            beginPos=Vector3(2995.0, -840.0, 0.0),
            endPos=Vector3(2995.0, -955.0, 0.0),
            drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
            trafficSign=TrafficSignType.NO_SIGN,
            stopLine=[],
            predecessor=[],
            successor=[],
            laneData=[
                _make_lane("r_lane", 2995.0, LineType.DASH_LINE, LineType.SIDE_LINE, "l_lane", ""),
                _make_lane("l_lane", 2998.5, LineType.MIDDLE_LINE, LineType.DASH_LINE, "", "r_lane"),
            ],
        )
        # Car #3 stopped in right lane at (2995.0, -889.8), Car #4 stopped in left lane at (2998.5, -909.9)
        # Heading along -y (-90 deg) corresponds to MetaCar ori_z = +90.0 deg!
        car3 = ObstacleInfo(
            id=3, type=ObstacleType.CAR, posX=2995.0, posY=-889.8, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=90.0,
            length=4.8, width=1.9, height=1.5, RedundantValue="",
        )
        car4 = ObstacleInfo(
            id=4, type=ObstacleType.CAR, posX=2998.5, posY=-909.9, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=90.0,
            length=4.8, width=1.9, height=1.5, RedundantValue="",
        )
        obs_list = [car3, car4]
        if third_vehicle:
            # Estimate from WAIT_LEFT_GAP at 47.7 m remaining with a 9.6 m bumper gap.
            obs_list.append(ObstacleInfo(
                id=5, type=ObstacleType.CAR, posX=2995.0, posY=-921.7, posZ=0.0,
                velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=90.0,
                length=4.8, width=1.9, height=1.5, RedundantValue="",
            ))
        obs_obbs = [
            OBB2D(cx=float(o.pos_x), cy=float(o.pos_y), yaw=metacar_ori_z_to_yaw(float(o.ori_z)), length=4.8, width=1.9)
            for o in obs_list
        ]

        sd = SceneStaticData(
            route=route,
            roads=[road],
            sub_scenes=[SubSceneInfo(SubSceneName="复杂路况超车", StartPoint=route[0], EndPoint=route[-1])],
            vla_extension=None,
        )

        # Scenario A: Dynamic approach from y=-855 at v=8 m/s (full overtake Car #3 -> weave right before Car #4 -> finish!)
        # Scenario B: Starting ALREADY STOPPED at exact real-log frozen pose (2998.54, -899.84, v=0.0, state=PASSING, rem=55m)!
        for scenario in ("dynamic_weave", "frozen_deadlock_recovery"):
            ctrl = ContinuousSceneController()
            ctrl.on_start(sd)
            self.assertIsInstance(ctrl.active_controller, ContinuousComplexOvertakeController)
            ov = ctrl.active_controller
            assert isinstance(ov, ContinuousComplexOvertakeController)

            dt = 0.0333
            wb = 2.85
            max_delta = math.radians(35.0)
            if scenario == "dynamic_weave":
                x, y, yaw, v = 2995.0, -855.0, -0.5 * math.pi, 8.0
            else:
                x, y, yaw, v = 2998.54, -899.84, -0.5 * math.pi, 0.0
                ov.state = ComplexOvertakeState.PASSING
                ov._target_offset_d = 3.5
                assert ov.base_path is not None
                ov.active_path = _FastReferencePath.from_reference_path(
                    build_reference_path(np.array([[2998.5, yy, 0.0] for yy in ys], dtype=np.float64))
                )

            min_obb_clear = float("inf")
            reached_end = False
            act_th, act_br, act_st = 0.0, 0.0, 0.0
            for f in range(900):  # 30 s
                ori_z_deg = -math.degrees(yaw)
                vc = ctrl.step(
                    _make_msg(
                        x=x,
                        y=y,
                        speed=v,
                        used_t=f * dt,
                        sub_scene="复杂路况超车",
                        end_pt=route[-1],
                        act_throttle=act_th,
                        act_brake=act_br,
                        act_steer=act_st,
                        ori_z_deg=ori_z_deg,
                        vel_x=v * math.cos(yaw),
                        vel_y=v * math.sin(yaw),
                        obstacles=obs_list,
                    ),
                    [],
                    dt,
                )
                act_th, act_br, act_st = vc.throttle, vc.brake, vc.steering
                a_phys = 16.0 * vc.throttle - 36.0 * vc.brake - 0.06 * v
                v = max(0.0, v + a_phys * dt)
                delta = -vc.steering * max_delta
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
                yaw += (v / wb) * math.tan(delta) * dt

                ego_obb = OBB2D(cx=x, cy=y, yaw=yaw, length=4.8, width=1.9)
                for o_obb in obs_obbs:
                    min_obb_clear = min(min_obb_clear, obb_distance(ego_obb, o_obb))

                if y <= -945.0:
                    reached_end = True
                    break

            self.assertTrue(reached_end, f"[{scenario}] Stalled before endpoint! Final pos=({x:.2f}, {y:.2f}), state={ov.state}")
            self.assertGreater(min_obb_clear, 0.50, f"[{scenario}] Collision / unsafe clearance: {min_obb_clear:.3f} m")
            self.assertLess(abs(x - 2995.0), 0.70, f"[{scenario}] Did not return to designated right lane! x={x:.2f}")

    def test_bug4_106_roads_500_pts_perf_and_parking_raw_fidelity(self) -> None:
        """Verify < 3.0 ms/frame on 106 curved 500-pt roads + 8 distant TL roads, and raw borders for parking."""
        roads: list[RoadInfo] = []
        for i in range(106):
            gx = (i % 10) * 180.0
            gy = (i // 10) * 180.0
            r_base = 30.0 + (i % 3) * 10.0
            lanes: list[LaneInfo] = []
            for li in range(2):
                r = r_base + li * 3.5
                angles = [k * 1.5 / 500 for k in range(500)]
                pts = [Vector2(gx + r * math.cos(a), gy + r * math.sin(a)) for a in angles]
                lpts = [Vector2(gx + (r - 1.75) * math.cos(a), gy + (r - 1.75) * math.sin(a)) for a in angles]
                rpts = [Vector2(gx + (r + 1.75) * math.cos(a), gy + (r + 1.75) * math.sin(a)) for a in angles]
                lanes.append(
                    LaneInfo(
                        id=f"r{i}_l{li}",
                        LeftBorder=BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=lpts),
                        RightBorder=BorderInfo(borderType=LineType.DASH_LINE, pathPoint=rpts),
                        leftLane="",
                        rightLane="",
                        width=3.5,
                        pathPoint=pts,
                    )
                )
            p0 = lanes[0].path_points[0]
            p1 = lanes[0].path_points[-1]
            roads.append(
                RoadInfo(
                    id=f"road_{i}",
                    beginPos=Vector3(p0.x, p0.y, 0.0),
                    endPos=Vector3(p1.x, p1.y, 0.0),
                    drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
                    trafficSign=TrafficSignType.NO_SIGN,
                    stopLine=[],
                    predecessor=[],
                    successor=[],
                    laneData=lanes,
                )
            )

        route = [Vector3(30.0 * math.cos(i * 0.002), 30.0 * math.sin(i * 0.002), 0.0) for i in range(7232)]
        tl_groups = [
            TrafficLightGroupInfo(
                id=str(k),
                trafficLightState=[
                    TrafficLightInfo(
                        id=str(k),
                        roadId=f"road_{90 + k}",
                        Position=Vector3(1600.0 + k * 50.0, 1600.0, 5.0),
                        turnLeftState=TrafficLightState.GREEN,
                        turnLeftRemainder=10.0,
                        turnRightState=TrafficLightState.GREEN,
                        turnRightRemainder=10.0,
                        straightState=TrafficLightState.GREEN,
                        straightRemainder=10.0,
                    )
                ],
            )
            for k in range(8)
        ]
        obs = [
            ObstacleInfo(
                id=k,
                type=ObstacleType.CAR if k < 15 else (ObstacleType.ROAD_MARK if k < 25 else ObstacleType.PARKING_SLOT),
                posX=30.0 + (k % 5) * 8.0,
                posY=(k // 5) * 8.0,
                posZ=0.0,
                velX=0.0,
                velY=0.0,
                velZ=0.0,
                oriX=0.0,
                oriY=0.0,
                oriZ=0.0,
                length=4.8,
                width=1.9,
                height=1.5,
                RedundantValue="",
            )
            for k in range(30)
        ]
        sd = SceneStaticData(
            route=route,
            roads=roads,
            sub_scenes=[
                SubSceneInfo(SubSceneName="连续转弯", StartPoint=Vector3(30.0, 0.0, 0.0), EndPoint=Vector3(0.0, 30.0, 0.0)),
                SubSceneInfo(SubSceneName="垂直车道泊车", StartPoint=Vector3(30.0, 0.0, 0.0), EndPoint=Vector3(30.0, 5.0, 0.0)),
            ],
            vla_extension=None,
        )
        ctrl = ContinuousSceneController()
        ctrl.on_start(sd)

        step_ms: list[float] = []
        for f in range(60):
            a = f * 0.004
            msg = _make_msg(
                x=30.0 * math.cos(a),
                y=30.0 * math.sin(a),
                speed=6.0,
                used_t=f * 0.0333,
                sub_scene="连续转弯",
                end_pt=Vector3(0.0, 30.0, 0.0),
                ori_z_deg=90.0,
                obstacles=obs,
                tl_groups=tl_groups,
            )
            t0 = time.perf_counter()
            ctrl.step(msg, [], 0.0333)
            step_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = sum(step_ms) / len(step_ms)
        self.assertLess(avg_ms, 3.0, f"Continuous step latency too high: {avg_ms:.2f} ms/frame")
        assert ctrl.spatial_proxy is not None
        # Distant 2km TL roads MUST NOT be dragged into nearby roads on non-TL driving scenes!
        self.assertLessEqual(len(ctrl.spatial_proxy.roads), 6)
        self.assertTrue(all(isinstance(r, _CompactRoadProxy) for r in ctrl.spatial_proxy.roads))

        # Switching to parking MUST disable RDP compression so raw 500-pt bay borders remain intact!
        ctrl.on_sub_scene_change("连续转弯", "垂直车道泊车")
        ctrl.step(
            _make_msg(
                x=30.0,
                y=0.0,
                speed=0.0,
                used_t=0.05,
                sub_scene="垂直车道泊车",
                end_pt=Vector3(30.0, 5.0, 0.0),
                obstacles=obs,
            ),
            [],
            0.0333,
        )
        self.assertTrue(len(ctrl.spatial_proxy.roads) >= 1)
        self.assertFalse(any(isinstance(r, _CompactRoadProxy) for r in ctrl.spatial_proxy.roads))
        self.assertEqual(len(ctrl.spatial_proxy.roads[0].lanes[0].left_border.path_points), 500)


if __name__ == "__main__":
    unittest.main()
