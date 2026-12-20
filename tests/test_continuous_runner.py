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

from core import ReferencePath, build_reference_path, match_ego_to_lane
from scenes.continuous.continuous_runner import (
    ContinuousCrossroadController,
    ContinuousLaneChangeController,
    ContinuousSceneController,
    SlopeFollowStopController,
    _FastReferencePath,
    _get_lat_ctrl,
    _get_lon_ctrl,
    resolve_element_controller_cls,
)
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
) -> SimCarMsg:
    return SimCarMsg(
        Trajectory=route or [],
        PoseGnss=PoseGnss(
            posX=x,
            posY=y,
            posZ=0.0,
            velX=speed,
            velY=0.0,
            velZ=0.0,
            oriX=0.0,
            oriY=ori_y_deg,
            oriZ=ori_z_deg,
        ),
        DataMainVehicle=MainVehicleInfo(
            mainVehicleId=0,
            speed=speed,
            gear=GearMode.DRIVE,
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


if __name__ == "__main__":
    unittest.main()
