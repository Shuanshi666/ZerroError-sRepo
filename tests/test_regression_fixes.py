"""Regression tests reproducing real MetaCar log failures and verifying all fixes.

Covers:
1. MetaCar CW ori_z (+90 deg = -y) lane matching & lane change (e11)
2. Left-lane overtake (e14) & complex multi-vehicle overtake (e15) triggering and returning
3. 15-deg uphill slope spot parking (e16) with a stationary vehicle 7.4 m past the stop line
4. Vertical bay parking (e21) under MetaCar CW ori_z kinematics + endpoint fallback
5. VLA Text Navigation (文字导航): comma-less instruction parsing, building A* navigation,
   empty-slot selection, speed <= 30 km/h, and VLATextOutput emission.
"""

from __future__ import annotations

import math
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from metacar import (  # noqa: E402
    BorderInfo,
    BuildingInfo,
    CameraFrame,
    DrivingType,
    GearMode,
    LaneInfo,
    LineType,
    MainVehicleInfo,
    ObstacleInfo,
    ObstacleType,
    PoseGnss,
    RegionInfo,
    RegionType,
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

from core import (  # noqa: E402
    ABSPhase,
    CoreConfig,
    LongitudinalController,
    LongitudinalState,
    OBB2D,
    ParkingPhase,
    ParkingPlanner,
    ParkingSlot,
    ParkingType,
    ShiftStage,
    TrafficLightMonitor,
    angle_diff,
    build_reference_path,
    find_lead_vehicle,
    infer_parking_slot_from_endpoint,
    is_overhead_gantry_obstacle,
    metacar_ori_z_to_yaw,
    obb_corners,
    obb_distance,
    project_obstacles,
)
from scenes.elements.e02_stop import StopController  # noqa: E402
from scenes.elements.e07_continuous_turn import ContinuousTurnController  # noqa: E402
from scenes.elements.e08_circular_turn import CircularTurnController  # noqa: E402
from scenes.elements.e11_lane_change import LaneChangeController, LaneChangeState  # noqa: E402
from scenes.elements.e13_roundabout import RoundaboutController  # noqa: E402
from scenes.elements.e14_left_overtake import LeftOvertakeController, OvertakeState  # noqa: E402
from scenes.elements.e15_complex_overtake import ComplexOvertakeController, ComplexOvertakeState  # noqa: E402
from scenes.elements.e16_slope_parking import SlopeParkingController  # noqa: E402
from scenes.elements.e18_crossroad import CrossroadController  # noqa: E402
from scenes.elements.e19_unprotected_left import UnprotectedLeftController  # noqa: E402
from scenes.elements.e20_pedestrian_right import PedestrianRightController  # noqa: E402
from scenes.elements.e21_vertical_parking import VerticalParkingController  # noqa: E402
from scenes.elements.e22_parallel_parking import ParallelParkingController  # noqa: E402
from scenes.elements.e23_irregular_parking import IrregularParkingController  # noqa: E402
from scenes.elements.e24_slope_bay_parking import SlopeBayParkingController  # noqa: E402
from scenes.elements.e25_green_no_entry import GreenNoEntryController  # noqa: E402
from scenes.vla.vla_perception import OCRResult, parse_navigation_instruction  # noqa: E402
from scenes.vla.vla_text_navigation import (  # noqa: E402
    VLANavState,
    VLATextNavigationController,
    find_nearest_empty_vla_slot,
    plan_vla_grid_path,
)


def _make_lane(
    lane_id: str,
    x: float,
    y_start: float,
    y_end: float,
    width: float = 3.5,
    left_type: LineType = LineType.DASH_LINE,
    right_type: LineType = LineType.SIDE_LINE,
    left_lane_id: str = "",
    right_lane_id: str = "",
) -> LaneInfo:
    ys = np.linspace(y_start, y_end, 41)
    pts = [Vector2(x, float(y)) for y in ys]
    # Left border in travel direction: when moving -y, left is +x; when moving +y, left is -x
    sign = 1.0 if y_end < y_start else -1.0
    lb = BorderInfo.model_construct(path_points=[Vector2(x + sign * 0.5 * width, float(y)) for y in ys], type=left_type)
    rb = BorderInfo.model_construct(path_points=[Vector2(x - sign * 0.5 * width, float(y)) for y in ys], type=right_type)
    return LaneInfo.model_construct(
        id=lane_id,
        path_points=pts,
        width=width,
        left_border=lb,
        right_border=rb,
        left_lane_id=left_lane_id,
        right_lane_id=right_lane_id,
    )


def _make_msg(
    x: float,
    y: float,
    z: float = 0.0,
    ori_z_deg: float = 90.0,
    ori_y_deg: float = 0.0,
    speed: float = 0.0,
    obstacles: list[ObstacleInfo] | None = None,
    end_point: tuple[float, float, float] | None = None,
    used_time: float = 0.0,
    sub_scene_name: str = "test",
    traffic_light_groups: list[TrafficLightGroupInfo] | None = None,
) -> SimCarMsg:
    pose = PoseGnss.model_construct(
        pos_x=x,
        pos_y=y,
        pos_z=z,
        vel_x=speed,
        vel_y=0.0,
        vel_z=0.0,
        ori_x=0.0,
        ori_y=ori_y_deg,
        ori_z=ori_z_deg,
    )
    mv = MainVehicleInfo.model_construct(
        id=1,
        speed=speed,
        gear=GearMode.DRIVE,
        throttle=0.0,
        brake=0.0,
        steering=0.0,
        length=4.8,
        width=1.9,
        height=1.5,
        left_blinker_on=False,
        right_blinker_on=False,
        hazard_lights_on=False,
        brake_lights_on=False,
        headlights_on=False,
    )
    ep = Vector3(*end_point) if end_point is not None else None
    status = SceneStatus.model_construct(sub_scene_name=sub_scene_name, end_point=ep, time_limit=200.0, used_time=used_time)
    return SimCarMsg.model_construct(
        main_vehicle=mv,
        pose_gnss=pose,
        obstacles=obstacles or [],
        sensor=SensorInfo.model_construct(ego_rgb_cams=[], v2x_cams=[]),
        traffic_light_groups=traffic_light_groups or [],
        scene_status=status,
        trajectory=[],
    )


def _make_obs(
    oid: int,
    otype: ObstacleType,
    x: float,
    y: float,
    ori_z_deg: float = 90.0,
    vx: float = 0.0,
    vy: float = 0.0,
    length: float = 4.5,
    width: float = 1.9,
    extra_info: str | None = None,
    z: float = 0.0,
) -> ObstacleInfo:
    return ObstacleInfo(
        id=oid,
        type=otype,
        posX=x,
        posY=y,
        posZ=z,
        velX=vx,
        velY=vy,
        velZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=ori_z_deg,
        length=length,
        width=width,
        height=1.5,
        RedundantValue=extra_info,
    )


def _step_metacar_kinematics(
    x: float,
    y: float,
    ori_z_deg: float,
    v: float,
    vc,
    dt: float = 0.05,
    slope_rad: float = 0.0,
) -> tuple[float, float, float, float]:
    """Kinematic bicycle plant using EXACT MetaCar CW ori_z and steering convention."""
    yaw = metacar_ori_z_to_yaw(ori_z_deg)
    a_grav = 9.81 * math.sin(slope_rad)
    if vc.gear == GearMode.PARKING:
        a = -math.copysign(min(abs(v) / dt, 10.0), v) if abs(v) > 1e-4 else 0.0
        v_next = 0.0 if abs(v) < 0.25 else v + a * dt
    elif vc.gear == GearMode.REVERSE:
        # Reverse: throttle drives negative v, brake opposes motion
        a_drive = -5.5 * vc.throttle
        a_brake = (8.0 * vc.brake if v < 0.0 else -8.0 * vc.brake) if abs(v) > 1e-3 else 0.0
        a = a_drive + a_brake - a_grav
        if abs(v) <= 0.02 and vc.brake >= 0.4:
            v_next = 0.0
        else:
            v_next = v + a * dt
    else:
        a_drive = 5.5 * vc.throttle
        a_brake = (-8.0 * vc.brake if v > 0.0 else 8.0 * vc.brake) if abs(v) > 1e-3 else 0.0
        a = a_drive + a_brake - a_grav - 0.01 * v
        if abs(v) <= 0.03 and vc.brake >= 0.35 and abs(a_grav) <= 8.0 * vc.brake:
            v_next = 0.0
        else:
            v_next = v + a * dt

    delta = -vc.steering * math.radians(35.0)
    yaw_rate = (v_next / 2.85) * math.tan(delta)
    yaw_next = yaw + yaw_rate * dt
    x_next = x + v_next * math.cos(yaw) * dt
    y_next = y + v_next * math.sin(yaw) * dt
    ori_z_next = (-math.degrees(yaw_next)) % 360.0
    return x_next, y_next, ori_z_next, v_next


class _MockSignboardOCR:
    def __init__(self, text: str) -> None:
        self._text = text

    def recognize(self, image, **kwargs) -> OCRResult:
        return OCRResult(text=self._text, lines=[self._text], detections=[])


class TestRegressionFixes(unittest.TestCase):
    """End-to-end regression tests for real MetaCar failure modes."""

    def test_metacar_cw_heading_lane_change_e11(self) -> None:
        """e11 must match true -y lane (not oncoming +y lane!) and change lanes cleanly."""
        # Ego starts at x=-2.0, y=-2.0 heading -y (ori_z=+90). Target lane is x=+1.5 (left of -y!).
        # Oncoming lane exists at x=+5.5 heading +y (previously matched wrongly by ori_z=+90!).
        lane_r = _make_lane("L_right", -2.0, 0.0, -70.0, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="L_left")
        lane_l = _make_lane("L_left", 1.5, 0.0, -70.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="L_right")
        lane_opp = _make_lane("L_opp", 5.5, -70.0, 0.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)

        road = RoadInfo.model_construct(
            id="R1",
            begin_pos=Vector3(0.0, 0.0, 0.0),
            end_pos=Vector3(0.0, -70.0, 0.0),
            driving_type=DrivingType.MOTOR_VEHICLE_ALLOWED,
            traffic_sign_type=TrafficSignType.NO_SIGN,
            stop_line=[],
            predecessor_ids=[],
            successor_ids=[],
            lanes=[lane_r, lane_l, lane_opp],
        )
        route = [Vector3(1.5, float(y), 0.0) for y in np.linspace(0.0, -60.0, 61)]
        sub = SubSceneInfo.model_construct(name="车辆变道", start_point=Vector3(-2.0, -2.0, 0.0), end_point=Vector3(1.5, -55.0, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = LaneChangeController()
        ctrl.on_start(static)
        x, y, ori_z, v = -2.0, -2.0, 90.0, 0.0
        saw_changing = False
        for k in range(260):
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, end_point=(1.5, -55.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            if ctrl.state == LaneChangeState.CHANGING:
                saw_changing = True
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            # Must NEVER U-turn and drive backwards (+y)!
            self.assertLessEqual(y, -1.5, f"Ego drove backwards to y={y:.2f}!")
            if y <= -54.0:
                break

        self.assertTrue(saw_changing, "LaneChangeController never entered CHANGING state!")
        self.assertLess(abs(x - 1.5), 0.6, f"Did not reach target lane x=1.5 (ended at x={x:.2f})")

    def test_left_overtake_triggers_and_returns_e14(self) -> None:
        """e14 must trigger left overtake on 80m -y road with slow lead car and return to right lane."""
        lane_r = _make_lane("L_slow", -6.0, 0.0, -90.0, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="L_fast")
        lane_l = _make_lane("L_fast", -2.5, 0.0, -90.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="L_slow")
        lane_opp = _make_lane("L_opp", 1.5, -90.0, 0.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)

        road = RoadInfo.model_construct(
            id="R1",
            begin_pos=Vector3(-4.0, 0.0, 0.0),
            end_pos=Vector3(-4.0, -90.0, 0.0),
            driving_type=DrivingType.MOTOR_VEHICLE_ALLOWED,
            traffic_sign_type=TrafficSignType.NO_SIGN,
            stop_line=[],
            predecessor_ids=[],
            successor_ids=[],
            lanes=[lane_r, lane_l, lane_opp],
        )
        route = [Vector3(-6.0, float(y), 0.0) for y in np.linspace(-2.0, -82.0, 81)]
        sub = SubSceneInfo.model_construct(name="左侧车道超车", start_point=Vector3(-6.0, -2.0, 0.0), end_point=Vector3(-6.0, -82.0, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = LeftOvertakeController()
        ctrl.on_start(static)
        x, y, ori_z, v = -6.0, -2.0, 90.0, 0.0
        lead_y = -24.0
        seen_states = set()
        max_left_x = x

        for k in range(420):
            # Slow lead car moving at 2.0 m/s in -y, reporting local vel_x=+2.0 just like MetaCar!
            lead_obs = _make_obs(10, ObstacleType.CAR, x=-6.0, y=lead_y, ori_z_deg=90.0, vx=2.0, vy=0.0)
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, obstacles=[lead_obs], end_point=(-6.0, -82.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            seen_states.add(ctrl.state)
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            lead_y = max(-68.0, lead_y - 2.0 * 0.05)
            max_left_x = max(max_left_x, x)
            if y <= -81.0:
                break

        self.assertIn(OvertakeState.CHANGE_LEFT, seen_states, f"Never triggered CHANGE_LEFT! states={seen_states}")
        self.assertIn(OvertakeState.PASSING, seen_states, f"Never entered PASSING! states={seen_states}")
        self.assertIn(OvertakeState.RETURN_RIGHT, seen_states, f"Never returned right! states={seen_states}")
        self.assertGreater(max_left_x, -3.5, f"Did not move into left lane (max_x={max_left_x:.2f})")
        self.assertLess(abs(x - (-6.0)), 1.0, f"Did not return to target lane x=-6.0 (ended at x={x:.2f})")

    def test_complex_overtake_triggers_and_passes_e15(self) -> None:
        """e15 must actively initiate left-lane overtaking in multi-lane -y traffic."""
        lane_0 = _make_lane("L0", -1.88, 0.0, -155.0, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="L1")
        lane_1 = _make_lane("L1", 1.62, 0.0, -155.0, left_type=LineType.DASH_LINE, right_type=LineType.DASH_LINE, left_lane_id="L2", right_lane_id="L0")
        lane_2 = _make_lane("L2", 5.12, 0.0, -155.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="L1")
        lane_opp = _make_lane("L_opp", 9.0, -155.0, 0.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)

        road = RoadInfo.model_construct(
            id="R1",
            begin_pos=Vector3(0.0, 0.0, 0.0),
            end_pos=Vector3(0.0, -155.0, 0.0),
            driving_type=DrivingType.MOTOR_VEHICLE_ALLOWED,
            traffic_sign_type=TrafficSignType.NO_SIGN,
            stop_line=[],
            predecessor_ids=[],
            successor_ids=[],
            lanes=[lane_0, lane_1, lane_2, lane_opp],
        )
        route = [Vector3(-1.88, float(y), 0.0) for y in np.linspace(-2.0, -150.0, 149)]
        sub = SubSceneInfo.model_construct(name="复杂路况超车", start_point=Vector3(-1.88, -2.0, 0.0), end_point=Vector3(-1.88, -150.0, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = ComplexOvertakeController()
        ctrl.on_start(static)
        x, y, ori_z, v = -1.88, -2.0, 90.0, 0.0
        lead_y = -25.0
        seen_states = set()
        for k in range(360):
            obs_list = [
                _make_obs(20, ObstacleType.CAR, x=-1.88, y=lead_y, ori_z_deg=90.0, vx=2.5, vy=0.0),
                _make_obs(21, ObstacleType.CAR, x=1.62, y=-80.0, ori_z_deg=90.0, vx=5.0, vy=0.0),
            ]
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, obstacles=obs_list, end_point=(-1.88, -150.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            seen_states.add(ctrl.state)
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            lead_y -= 2.5 * 0.05
            if y <= -140.0:
                break

        self.assertIn(ComplexOvertakeState.CHANGE_LEFT, seen_states, f"e15 never entered CHANGE_LEFT! states={seen_states}")
        self.assertIn(ComplexOvertakeState.PASSING, seen_states, f"e15 never entered PASSING! states={seen_states}")

    def test_slope_parking_15deg_with_parked_car_past_stopline_e16(self) -> None:
        """Reproduces SlopeParkingController_latest.csv: 15-deg uphill + car parked 7.4m past stop line."""
        slope_rad = math.radians(15.0)
        ys = np.linspace(-2.0, -82.0, 161)
        zs = (np.abs(ys) - 2.0) * math.tan(slope_rad)
        route = [Vector3(-1.9, float(y), float(z)) for y, z in zip(ys, zs)]
        sub = SubSceneInfo.model_construct(name="上下坡驻车", start_point=Vector3(-1.9, -2.0, 0.0), end_point=Vector3(-1.9, -82.0, float(zs[-1])))
        static = SceneStaticData.model_construct(roads=[], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = SlopeParkingController()
        ctrl.on_start(static)
        x, y, ori_z, v = -1.9, -2.0, 90.0, 0.0
        # Parked obstacle car 7.4m BEYOND the stop line (exact geometry from SlopeParkingController_latest.csv!)
        parked_car = _make_obs(30, ObstacleType.CAR, x=-1.9, y=-89.4, ori_z_deg=90.0, vx=0.0, vy=0.0)

        min_v = 0.0
        max_abs_steer = 0.0
        hold_frames = 0
        for k in range(600):  # 30s
            z = max(0.0, (-y - 2.0)) * math.tan(slope_rad)
            msg = _make_msg(
                x, y, z=z, ori_z_deg=ori_z, ori_y_deg=-15.0, speed=v,
                obstacles=[parked_car], end_point=(-1.9, -82.0, float(zs[-1])), used_time=k * 0.05,
            )
            vc = ctrl.step(msg, [], dt=0.05)
            max_abs_steer = max(max_abs_steer, abs(vc.steering))
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05, slope_rad=slope_rad)
            min_v = min(min_v, v)
            if vc.gear == GearMode.PARKING and abs(v) < 0.05:
                hold_frames += 1
            if hold_frames >= 105:  # >= 5.25s
                break

        stop_err = math.hypot(x - (-1.9), y - (-82.0))
        self.assertGreaterEqual(hold_frames, 100, f"Failed to hold 5s on 15-deg slope (hold_frames={hold_frames}, y={y:.2f}, v={v:.2f})")
        self.assertLessEqual(stop_err, 0.20, f"Slope stop error {stop_err:.3f} m exceeded 0.20 m!")
        self.assertGreaterEqual(min_v, -0.05, f"Slope rollback detected: min_v={min_v:.3f} m/s")
        self.assertLess(max_abs_steer, 0.15, f"Unexpected steering whip on straight slope: {max_abs_steer:.2f}")

    def test_vertical_parking_metacar_cw_ori_z_e21(self) -> None:
        """e21 must plan and reverse-park properly under MetaCar CW ori_z + fallback without PARKING_SLOT."""
        route = [Vector3(-2.0, float(y), 0.0) for y in np.linspace(30.0, -5.0, 71)]
        sub = SubSceneInfo.model_construct(name="垂直车道泊车", start_point=Vector3(-2.0, 30.0, 0.0), end_point=Vector3(-7.0, 0.0, 0.0))
        static = SceneStaticData.model_construct(roads=[], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = VerticalParkingController()
        ctrl.on_start(static)
        # Slot centered at (-7.0, 0.0) with MetaCar ori_z = 0 deg (facing +x toward aisle x=-2)
        slot_obs = _make_obs(1, ObstacleType.PARKING_SLOT, x=-7.0, y=0.0, ori_z_deg=0.0, length=5.5, width=2.6)
        x, y, ori_z, v = -2.0, 20.0, 90.0, 0.0
        seen_phases = set()
        for k in range(700):
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, obstacles=[slot_obs], end_point=(-7.0, 0.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            if ctrl._parking_active:
                seen_phases.add(ctrl.parking.phase)
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            if ctrl.parking.phase == ParkingPhase.DONE:
                break

        self.assertIn(ParkingPhase.APPROACH, seen_phases)
        self.assertIn(ParkingPhase.REVERSE_ARC, seen_phases)
        self.assertIn(ParkingPhase.STRAIGHTEN, seen_phases)
        self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"Did not reach DONE; phases={seen_phases}, pos=({x:.2f},{y:.2f})")
        self.assertLess(math.hypot(x - (-7.0), y - 0.0), 0.85, f"Ended too far from slot: ({x:.2f},{y:.2f})")

        # Also verify endpoint fallback when PARKING_SLOT obstacle is absent
        neighbor_car = _make_obs(2, ObstacleType.CAR, x=-7.0, y=3.0, ori_z_deg=0.0, length=4.6, width=1.9)
        fb = infer_parking_slot_from_endpoint(
            Vector3(-7.0, 0.0, 0.0), ego_x=-2.0, ego_y=8.0, ego_yaw_rad=-math.pi / 2.0,
            obstacles=[neighbor_car], parking_type=ParkingType.VERTICAL,
        )
        self.assertIsNotNone(fb)
        assert fb is not None
        self.assertAlmostEqual(fb.center_x, -7.0, places=2)
        self.assertAlmostEqual(fb.center_y, 0.0, places=2)

    def test_project_obstacles_handles_metacar_local_velocity(self) -> None:
        """project_obstacles must recover true lon_speed when MetaCar sends local vel_x along -y."""
        pts = np.array([[0.0, 0.0, 0.0], [0.0, -80.0, 0.0]], dtype=np.float64)
        path = build_reference_path(pts, spacing=1.0, smooth_passes=0)
        lead_car = _make_obs(1, ObstacleType.CAR, x=0.0, y=-30.0, ori_z_deg=90.0, vx=3.2, vy=0.0)
        proj = project_obstacles([lead_car], path=path, ego_s=5.0, ego_speed=5.0)
        self.assertEqual(len(proj), 1)
        self.assertAlmostEqual(proj[0].lon_speed, 3.2, places=2)

    def test_vla_text_navigation_building_and_empty_slot(self) -> None:
        """End-to-end test of VLA Text Navigation (文字导航): OCR -> VLATextOutput -> A* -> stop / empty slot."""
        # 1. Comma-less OCR and header prefix parsing
        p1 = parse_navigation_instruction("任务说明：在100秒内到达锦汇华庭B栋一单元门口并且全程不得超过30km/h")
        self.assertEqual(p1.time_phrase, "在100秒内")
        self.assertEqual(p1.location_phrase, "锦汇华庭B栋一单元门口")
        self.assertIn("到达", p1.action_phrase)
        self.assertIn("30km/h", p1.action_phrase)
        self.assertAlmostEqual(p1.speed_limit_kmh, 30.0, places=1)

        # 2. Building navigation with an intervening obstacle building requiring A* detour
        bld_blocker = BuildingInfo(id="b_mid", displayName="中央花坛", posX=0.0, posY=-20.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=8.0, width=8.0, height=5.0)
        bld_target = BuildingInfo(id="b1", displayName="锦汇华庭B栋一单元", posX=0.0, posY=-48.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=12.0, width=10.0, height=12.0)
        reg_free = RegionInfo(id="r_free", type=RegionType.NORMAL_PARKING, posX=15.0, posY=-15.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=5.5, width=2.8)
        reg_no = RegionInfo(id="r_no", type=RegionType.RESTRICTED_PARKING, posX=15.0, posY=-5.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=5.5, width=2.8)
        vla_ext = VLAExtension(BuildingInfos=[bld_blocker, bld_target], Regions=[reg_free, reg_no])
        static = SceneStaticData.model_construct(roads=[], route=[], sub_scenes=[], vla_extension=vla_ext)

        # Verify A* avoids blocker building
        path = plan_vla_grid_path((0.0, 0.0), (0.0, -39.0), buildings=[bld_blocker, bld_target], regions=[reg_free, reg_no])
        self.assertGreater(len(path), 5)
        for pt in path.points:
            in_blocker = abs(pt[0] - 0.0) < 3.8 and abs(pt[1] - (-20.0)) < 3.8
            self.assertFalse(in_blocker, f"A* path cut through blocker building at ({pt[0]:.1f}, {pt[1]:.1f})")

        # Run full VLATextNavigationController loop with mock signboard OCR
        mock_ocr = _MockSignboardOCR("在100秒内到达锦汇华庭B栋一单元门口，并且全程不得超过30km/h")
        ctrl = VLATextNavigationController(ocr=mock_ocr, ocr_interval_frames=1)
        ctrl.on_start(static)
        dummy_frame = CameraFrame(id="front_cam", frame=np.full((120, 160, 3), 255, dtype=np.uint8))

        x, y, ori_z, v = 0.0, 0.0, 90.0, 0.0
        max_speed_kmh = 0.0
        last_vla = None
        for k in range(500):
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, used_time=k * 0.05)
            vc, vla_out = ctrl.step(msg, [dummy_frame], dt=0.05)
            if vla_out is not None:
                last_vla = vla_out
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            max_speed_kmh = max(max_speed_kmh, abs(v) * 3.6)
            if ctrl.state == VLANavState.HOLD_DONE:
                break

        self.assertIsNotNone(last_vla)
        assert last_vla is not None and last_vla.text_info is not None
        self.assertEqual(last_vla.text_info.time_phrase, "在100秒内")
        self.assertEqual(last_vla.text_info.location_phrase, "锦汇华庭B栋一单元门口")
        self.assertEqual(ctrl.state, VLANavState.HOLD_DONE, f"VLA did not finish navigation (state={ctrl.state}, pos=({x:.1f},{y:.1f}))")
        self.assertLessEqual(max_speed_kmh, 30.0, f"VLA exceeded 30 km/h: {max_speed_kmh:.2f} km/h")

        # 3. Empty slot selection must ignore restricted region and occupied bay
        occupied_reg = RegionInfo(id="r_occ", type=RegionType.NORMAL_PARKING, posX=10.0, posY=-10.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=5.5, width=2.8)
        occ_car = _make_obs(50, ObstacleType.CAR, x=10.0, y=-10.0, ori_z_deg=0.0)
        slot = find_nearest_empty_vla_slot(0.0, 0.0, [reg_no, occupied_reg, reg_free], [occ_car])
        self.assertIsNotNone(slot)
        assert slot is not None
        self.assertAlmostEqual(slot.center_x, 15.0, places=2)
        self.assertAlmostEqual(slot.center_y, -15.0, places=2)

    def test_lane_change_4m_spacing_reaches_target_lane_e11(self) -> None:
        """Reproduces LaneChangeController_latest.csv: 4.0m lane spacing (-2 -> -6) with route on old lane."""
        lane_0 = _make_lane("0", x=-2.0, y_start=0.0, y_end=-70.0, width=4.0, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="1")
        lane_1 = _make_lane("1", x=-6.0, y_start=0.0, y_end=-70.0, width=4.0, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="0")
        road = RoadInfo.model_construct(id="r0", lanes=[lane_0, lane_1])
        # Route stays on old lane x=-2.0 while end_point is in target lane x=-6.0!
        route = [Vector3(-2.0, float(y), 0.0) for y in np.linspace(-2.0, -52.0, 51)]
        sub = SubSceneInfo.model_construct(name="车辆变道", start_point=Vector3(-2.0, -2.0, 0.0), end_point=Vector3(-6.0, -52.0, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = LaneChangeController()
        ctrl.on_start(static)
        x, y, ori_z, v = -2.0, -2.0, 90.0, 0.0
        obs_list = [
            _make_obs(1, ObstacleType.CAR, x=-2.0, y=-34.0, ori_z_deg=90.0, vx=0.0, vy=0.0),
        ]
        for k in range(360):
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, obstacles=obs_list, end_point=(-6.0, -52.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            if y <= -51.5:
                break

        self.assertEqual(ctrl.state, LaneChangeState.FOLLOW_TARGET, f"Did not complete lane change: state={ctrl.state}")
        self.assertLess(abs(x - (-6.0)), 0.35, f"Did not reach target lane x=-6.0 (ended at x={x:.2f}, y={y:.2f})")
        self.assertLess(math.hypot(x - (-6.0), y - (-52.0)), 1.0, f"Ended too far from end_point: ({x:.2f}, {y:.2f})")

    def test_left_overtake_slow_car_completes_without_early_abort_e14(self) -> None:
        """Reproduces LeftOvertakeController_latest.csv: must pass 3.07 m/s lead car and NOT cut back behind it."""
        lane_left = _make_lane("0", x=1.9, y_start=0.0, y_end=-90.0, width=3.8, left_type=LineType.SIDE_LINE, right_type=LineType.DASH_LINE, right_lane_id="1")
        lane_right = _make_lane("1", x=-1.9, y_start=0.0, y_end=-90.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="0")
        road = RoadInfo.model_construct(id="r0", lanes=[lane_left, lane_right])
        route = [Vector3(-1.9, float(y), 0.0) for y in np.linspace(-2.0, -82.0, 81)]
        sub = SubSceneInfo.model_construct(name="简单超车", start_point=Vector3(-1.9, -2.0, 0.0), end_point=Vector3(-1.9, -82.0, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = LeftOvertakeController()
        ctrl.on_start(static)
        x, y, ori_z, v = -1.9, -2.0, 90.0, 0.0
        lead_y = -24.0
        for k in range(420):
            lead_car = _make_obs(10, ObstacleType.CAR, x=-1.9, y=lead_y, ori_z_deg=90.0, vx=3.07, vy=0.0)
            msg = _make_msg(x, y, ori_z_deg=ori_z, speed=v, obstacles=[lead_car], end_point=(-1.9, -82.0, 0.0), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            x, y, ori_z, v = _step_metacar_kinematics(x, y, ori_z, v, vc, dt=0.05)
            lead_y -= 3.07 * 0.05
            if y <= -80.5:
                break

        self.assertTrue(ctrl._completed_pass or ctrl.state == OvertakeState.POST_OVERTAKE, "e14 failed to pass slow lead car!")
        self.assertLess(y, lead_y - 2.0, f"e14 ended behind/beside lead car: ego_y={y:.1f}, lead_y={lead_y:.1f}")
        self.assertLess(abs(x - (-1.9)), 1.0, f"e14 did not return to right lane: x={x:.2f}")

    def test_slope_parking_unity_wrapped_ori_y_and_high_torque_e16(self) -> None:
        """Reproduces SlopeParkingController_latest.csv: Unity wrapped ori_y (359.9/345 deg) + high-torque 1st gear."""
        slope_rad = math.radians(15.0)
        ys = np.linspace(-2.0, -82.0, 161)
        zs = np.where(ys < -30.0, (-30.0 - ys) * math.tan(slope_rad), 0.0)
        route = [Vector3(-1.9, float(y), float(z)) for y, z in zip(ys, zs)]
        sub = SubSceneInfo.model_construct(name="上下坡驻车", start_point=Vector3(-1.9, -2.0, 0.0), end_point=Vector3(-1.9, -82.0, float(zs[-1])))
        static = SceneStaticData.model_construct(roads=[], route=route, sub_scenes=[sub], vla_extension=None)

        ctrl = SlopeParkingController()
        ctrl.on_start(static)
        x, y, ori_z, v = -1.9, -2.0, 90.0, 0.0
        parked_car = _make_obs(30, ObstacleType.CAR, x=-1.9, y=-89.4, ori_z_deg=90.0, vx=0.0, vy=0.0)
        max_abs_a = 0.0
        hold_frames = 0
        for k in range(800):
            on_slope = y < -30.0
            s_rad = slope_rad if on_slope else 0.0
            z = max(0.0, (-30.0 - y)) * math.tan(slope_rad) if on_slope else 0.0
            ori_y = 345.0 if on_slope else 359.9  # Unity [0, 360) wrapping
            msg = _make_msg(x, y, z=z, ori_z_deg=ori_z, ori_y_deg=ori_y, speed=v, obstacles=[parked_car], end_point=(-1.9, -82.0, float(zs[-1])), used_time=k * 0.05)
            vc = ctrl.step(msg, [], dt=0.05)
            if vc.gear == GearMode.PARKING:
                v, a = 0.0, 0.0
            else:
                gain = 24.0 if abs(v) < 4.8 else 7.0
                a_g = 9.81 * math.sin(s_rad)
                a_brk = 10.0 * vc.brake
                a = gain * vc.throttle - a_g - (a_brk if v >= 0.0 else -a_brk)
                if v <= 0.05 and vc.brake > 0.3 and a_brk > a_g:
                    v, a = 0.0, 0.0
                else:
                    v += a * 0.05
            y -= v * 0.05
            max_abs_a = max(max_abs_a, abs(a))
            if vc.gear == GearMode.PARKING and abs(v) < 0.05:
                hold_frames += 1
            if hold_frames >= 105:
                break

        self.assertGreaterEqual(hold_frames, 100, f"Did not complete 5s hold (hold_frames={hold_frames}, y={y:.2f})")
        self.assertLessEqual(abs(y - (-82.0)), 0.15, f"Slope stop error {abs(y + 82.0):.3f} m exceeded 0.15 m")
        self.assertLess(max_abs_a, 4.8, f"High-torque uphill lunge detected: max|a|={max_abs_a:.2f} m/s^2")

    def test_traffic_light_left_right_green_and_cross_road_filter_e18_e19_e20(self) -> None:
        """Verify circular left/right green recognition, dedicated red arrow obedience, cross-road filtering, and e19/e20."""
        lane_ns = _make_lane("0", x=-1.9, y_start=50.0, y_end=20.0, width=3.6, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)
        road_ns = RoadInfo.model_construct(
            id="r_ns",
            begin_pos=Vector2(-1.9, 50.0),
            end_pos=Vector2(-1.9, 20.0),
            stop_line=[Vector2(-3.7, 20.0), Vector2(-0.1, 20.0)],
            lanes=[lane_ns],
        )
        road_ew = RoadInfo.model_construct(
            id="r_ew",
            begin_pos=Vector2(-30.0, 15.0),
            end_pos=Vector2(10.0, 15.0),
            stop_line=[Vector2(0.0, 17.0), Vector2(0.0, 13.0)],
            lanes=[],
        )
        pts_l = [Vector3(-1.9, float(y), 0.0) for y in np.linspace(50.0, 20.0, 31)]
        for a in np.linspace(math.pi, 1.5 * math.pi, 14)[1:]:
            pts_l.append(Vector3(10.1 + 12.0 * math.cos(a), 20.0 + 12.0 * math.sin(a), 0.0))
        pts_l += [Vector3(float(x), 8.0, 0.0) for x in np.linspace(11.0, 35.0, 25)]
        path_l = build_reference_path(np.array([[p.x, p.y, 0.0] for p in pts_l]), spacing=0.5)

        pts_r = [Vector3(-1.9, float(y), 0.0) for y in np.linspace(50.0, 20.0, 31)]
        for a in np.linspace(0.0, -0.5 * math.pi, 12)[1:]:
            pts_r.append(Vector3(-11.9 + 10.0 * math.cos(a), 20.0 + 10.0 * math.sin(a), 0.0))
        pts_r += [Vector3(float(x), 10.0, 0.0) for x in np.linspace(-13.0, -35.0, 23)]
        path_r = build_reference_path(np.array([[p.x, p.y, 0.0] for p in pts_r]), spacing=0.5)

        # (a) Circular light on own road (straight=GREEN, left/right=RED rem=0) + cross-street RED light
        tl_own = TrafficLightInfo.model_construct(
            id="tl_ns", road_id="r_ns", position=Vector3(-1.9, 20.0, 4.0),
            left_state=TrafficLightState.RED, left_remaining_time=0.0,
            straight_state=TrafficLightState.GREEN, straight_remaining_time=12.0,
            right_state=TrafficLightState.RED, right_remaining_time=0.0,
        )
        tl_cross = TrafficLightInfo.model_construct(
            id="tl_ew", road_id="r_ew", position=Vector3(-1.0, 19.0, 4.0),
            left_state=TrafficLightState.RED, left_remaining_time=15.0,
            straight_state=TrafficLightState.RED, straight_remaining_time=15.0,
            right_state=TrafficLightState.RED, right_remaining_time=15.0,
        )
        grp = [TrafficLightGroupInfo.model_construct(traffic_lights=[tl_cross, tl_own])]

        mon_l = TrafficLightMonitor(allow_synced_circular=True)
        dec_l = mon_l.evaluate(grp, path_l, ego_s=22.0, ego_speed=3.0, roads=[road_ns, road_ew], current_road_id="r_ns", turn_intent="left")
        self.assertFalse(dec_l.should_stop, f"Left circular GREEN blocked: {dec_l}")
        self.assertEqual(dec_l.light_state, TrafficLightState.GREEN)

        mon_r = TrafficLightMonitor(allow_synced_circular=True)
        dec_r = mon_r.evaluate(grp, path_r, ego_s=22.0, ego_speed=3.0, roads=[road_ns, road_ew], current_road_id="r_ns", turn_intent="right")
        self.assertFalse(dec_r.should_stop, f"Right circular GREEN blocked: {dec_r}")
        self.assertEqual(dec_r.light_state, TrafficLightState.GREEN)

        # (b) Dedicated independently ticking RED left arrow while straight=GREEN MUST STOP, then GO on GREEN arrow
        mon_arrow = TrafficLightMonitor(allow_synced_circular=True)
        for l_rem, s_rem in [(14.0, 20.0), (13.5, 19.5), (13.0, 19.0), (12.5, 18.5)]:
            tl_arr = TrafficLightInfo.model_construct(
                id="tl_arr", road_id="r_ns", position=Vector3(-1.9, 20.0, 4.0),
                left_state=TrafficLightState.RED, left_remaining_time=l_rem,
                straight_state=TrafficLightState.GREEN, straight_remaining_time=s_rem,
                right_state=TrafficLightState.GREEN, right_remaining_time=s_rem,
            )
            dec_red = mon_arrow.evaluate([TrafficLightGroupInfo.model_construct(traffic_lights=[tl_arr])], path_l, ego_s=22.0, ego_speed=2.0, dt=0.5, roads=[road_ns], current_road_id="r_ns", turn_intent="left")
        self.assertTrue(dec_red.should_stop, "Dedicated ticking RED left arrow must stop!")
        tl_arr_g = TrafficLightInfo.model_construct(
            id="tl_arr", road_id="r_ns", position=Vector3(-1.9, 20.0, 4.0),
            left_state=TrafficLightState.GREEN, left_remaining_time=12.0,
            straight_state=TrafficLightState.RED, straight_remaining_time=18.0,
            right_state=TrafficLightState.RED, right_remaining_time=18.0,
        )
        dec_go = mon_arrow.evaluate([TrafficLightGroupInfo.model_construct(traffic_lights=[tl_arr_g])], path_l, ego_s=22.0, ego_speed=0.0, dt=0.5, roads=[road_ns], current_road_id="r_ns", turn_intent="left")
        self.assertFalse(dec_go.should_stop, "Dedicated GREEN left arrow must proceed!")

        # (c) e19 UnprotectedLeftController with circular GREEN + stationary opposing vehicle does NOT deadlock
        static_l = SceneStaticData.model_construct(roads=[road_ns, road_ew], route=pts_l, sub_scenes=[SubSceneInfo.model_construct(name="无保护左转", start_point=pts_l[0], end_point=pts_l[-1])], vla_extension=None)
        ctrl_l = UnprotectedLeftController()
        ctrl_l.on_start(static_l)
        x, y, oz, v = -1.9, 32.0, 90.0, 0.0
        opp_stopped = _make_obs(99, ObstacleType.CAR, x=2.0, y=-5.0, ori_z_deg=270.0, vx=0.0, vy=0.0)
        for k in range(360):
            msg = _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=[opp_stopped], end_point=(35.0, 8.0, 0.0), used_time=k * 0.05, traffic_light_groups=grp)
            vc = ctrl_l.step(msg, [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if x > 12.0:
                break
        self.assertGreater(x, 10.0, f"e19 stalled at left turn green! pos=({x:.1f},{y:.1f}), state={ctrl_l.turn_state}")

        # (d) e20 PedestrianRightController with circular GREEN + stationary sidewalk pedestrian proceeds
        static_r = SceneStaticData.model_construct(roads=[road_ns, road_ew], route=pts_r, sub_scenes=[SubSceneInfo.model_construct(name="人行道右转", start_point=pts_r[0], end_point=pts_r[-1])], vla_extension=None)
        ctrl_r = PedestrianRightController()
        ctrl_r.on_start(static_r)
        x, y, oz, v = -1.9, 32.0, 90.0, 0.0
        sidewalk_ped = _make_obs(88, ObstacleType.PEDESTRIAN, x=-5.5, y=19.5, ori_z_deg=0.0, vx=0.0, vy=0.0, length=0.6, width=0.6)
        for k in range(360):
            msg = _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=[sidewalk_ped], end_point=(-35.0, 10.0, 0.0), used_time=k * 0.05, traffic_light_groups=grp)
            vc = ctrl_r.step(msg, [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if x < -12.0:
                break
        self.assertLess(x, -10.0, f"e20 stalled at right turn green! pos=({x:.1f},{y:.1f})")

    def test_vertical_parking_no_yellow_line_no_collision_real_geometry_e21(self) -> None:
        """Reproduces exact VerticalParkingController_latest.csv geometry: zero double-yellow crossing, zero collision."""
        wb, hwb = 2.85, 1.425
        lane = _make_lane("0", x=-2.15, y_start=35.0, y_end=-25.0, width=4.3, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)
        road = RoadInfo.model_construct(id="r0", lanes=[lane])
        route = [Vector3(-2.15, float(y), 0.0) for y in np.linspace(30.0, -15.0, 91)]
        sub = SubSceneInfo.model_construct(name="垂直车道泊车", start_point=Vector3(-2.16, 30.0, 0.0), end_point=Vector3(-7.80, -0.12, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)
        neighbors = [
            _make_obs(1, ObstacleType.CAR, x=-7.80, y=2.60, ori_z_deg=0.0, length=4.6, width=1.9),
            _make_obs(2, ObstacleType.CAR, x=-7.80, y=-2.80, ori_z_deg=0.0, length=4.6, width=1.9),
        ]
        obs_obbs = [OBB2D(o.pos_x, o.pos_y, metacar_ori_z_to_yaw(o.ori_z), o.length, o.width) for o in neighbors]

        for max_steer_deg in (40.0, 35.0):
            ctrl = VerticalParkingController()
            ctrl.on_start(static)
            x, y, oz, v = -2.16, 30.0, 90.0, 0.0
            max_x_corner = -999.0
            min_obs_d = 999.0
            for k in range(850):
                msg = _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=neighbors, end_point=(-7.80, -0.12, 0.0), used_time=k * 0.05)
                vc = ctrl.step(msg, [], dt=0.05)
                yaw = metacar_ori_z_to_yaw(oz)
                rx, ry = x - hwb * math.cos(yaw), y - hwb * math.sin(yaw)
                if vc.gear == GearMode.PARKING:
                    v = 0.0
                elif vc.gear == GearMode.REVERSE:
                    a = -6.0 * vc.throttle + ((8.0 * vc.brake if v < 0.0 else -8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.02 and vc.brake >= 0.35) else (v + a * 0.05)
                else:
                    a = 6.0 * vc.throttle + ((-8.0 * vc.brake if v > 0.0 else 8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.03 and vc.brake >= 0.35) else (v + a * 0.05)
                yn = yaw + (v / wb) * math.tan(-vc.steering * math.radians(max_steer_deg)) * 0.05
                rxn, ryn = rx + v * math.cos(yaw) * 0.05, ry + v * math.sin(yaw) * 0.05
                x, y, oz = rxn + hwb * math.cos(yn), ryn + hwb * math.sin(yn), (-math.degrees(yn)) % 360.0
                if k % 2 == 0:
                    car = OBB2D(x, y, yn, 4.8, 1.9)
                    max_x_corner = max(max_x_corner, float(np.max(obb_corners(car)[:, 0])))
                    for ob in obs_obbs:
                        if math.hypot(x - ob.cx, y - ob.cy) < 7.0:
                            min_obs_d = min(min_obs_d, obb_distance(car, ob))
                if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                    break

            self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"[{max_steer_deg}deg] Did not complete parking")
            self.assertLessEqual(math.hypot(x + 7.80, y + 0.12), 0.16, f"[{max_steer_deg}deg] Final pos err too large")
            self.assertLess(max_x_corner, -0.15, f"[{max_steer_deg}deg] Crossed double yellow x=0! max_x={max_x_corner:.3f}")
            self.assertGreater(min_obs_d, 0.25, f"[{max_steer_deg}deg] Too close / collided with neighbor! min_d={min_obs_d:.3f}")

    def test_irregular_forward_in_and_parallel_parking_safe_e22_e23(self) -> None:
        """Verify forward-in angled parking (e23) and tight parallel parking (e22) stay collision- and line-free."""
        wb, hwb = 2.85, 1.425
        lane = _make_lane("0", x=-2.15, y_start=35.0, y_end=-25.0, width=4.3, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)
        road = RoadInfo.model_construct(id="r0", lanes=[lane])
        route = [Vector3(-2.15, float(y), 0.0) for y in np.linspace(30.0, -15.0, 91)]

        def _sim_center(ctrl, static, obs_list, ep, max_steer_deg):
            ctrl.on_start(static)
            x, y, oz, v = -2.15, 25.0, 90.0, 0.0
            obs_obbs = [OBB2D(o.pos_x, o.pos_y, metacar_ori_z_to_yaw(o.ori_z), o.length, o.width) for o in obs_list if o.type != ObstacleType.PARKING_SLOT]
            max_x, min_d = -999.0, 999.0
            for k in range(850):
                vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs_list, end_point=ep, used_time=k * 0.05), [], dt=0.05)
                yaw = metacar_ori_z_to_yaw(oz)
                rx, ry = x - hwb * math.cos(yaw), y - hwb * math.sin(yaw)
                if vc.gear == GearMode.PARKING:
                    v = 0.0
                elif vc.gear == GearMode.REVERSE:
                    a = -6.0 * vc.throttle + ((8.0 * vc.brake if v < 0.0 else -8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.02 and vc.brake >= 0.35) else (v + a * 0.05)
                else:
                    a = 6.0 * vc.throttle + ((-8.0 * vc.brake if v > 0.0 else 8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.03 and vc.brake >= 0.35) else (v + a * 0.05)
                yn = yaw + (v / wb) * math.tan(-vc.steering * math.radians(max_steer_deg)) * 0.05
                rxn, ryn = rx + v * math.cos(yaw) * 0.05, ry + v * math.sin(yaw) * 0.05
                x, y, oz = rxn + hwb * math.cos(yn), ryn + hwb * math.sin(yn), (-math.degrees(yn)) % 360.0
                if k % 2 == 0:
                    car = OBB2D(x, y, yn, 4.8, 1.9)
                    max_x = max(max_x, float(np.max(obb_corners(car)[:, 0])))
                    for ob in obs_obbs:
                        if math.hypot(x - ob.cx, y - ob.cy) < 7.0:
                            min_d = min(min_d, obb_distance(car, ob))
                if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                    break
            return x, y, max_x, min_d

        # 1) e23 60-deg forward-angled bay -> automatically selects FORWARD-IN (nose-in)
        static_i = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[SubSceneInfo.model_construct(name="异形泊车", start_point=Vector3(-2.15, 25.0, 0.0), end_point=Vector3(-7.80, 0.0, 0.0))], vla_extension=None)
        obs_i = [
            _make_obs(1, ObstacleType.PARKING_SLOT, x=-7.80, y=0.0, ori_z_deg=330.0, length=5.4, width=2.6),
            _make_obs(2, ObstacleType.CAR, x=-7.80, y=3.20, ori_z_deg=330.0, length=4.6, width=1.9),
            _make_obs(3, ObstacleType.CAR, x=-7.80, y=-3.20, ori_z_deg=330.0, length=4.6, width=1.9),
        ]
        ctrl_i = IrregularParkingController()
        xi, yi, max_xi, min_di = _sim_center(ctrl_i, static_i, obs_i, (-7.80, 0.0, 0.0), 35.0)
        self.assertIsNotNone(ctrl_i.parking.plan)
        assert ctrl_i.parking.plan is not None
        self.assertFalse(ctrl_i.parking.plan.entry_reverse, "e23 60-deg forward-angled bay should auto-select forward-in!")
        self.assertEqual(ctrl_i.parking.phase, ParkingPhase.DONE)
        self.assertLessEqual(math.hypot(xi + 7.80, yi), 0.22)
        self.assertLess(max_xi, -0.25)
        self.assertGreater(min_di, 0.20)

        # 2) e22 tight parallel bay between two parked cars
        static_p = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[SubSceneInfo.model_construct(name="平行泊车", start_point=Vector3(-2.15, 25.0, 0.0), end_point=Vector3(-5.15, 0.0, 0.0))], vla_extension=None)
        obs_p = [
            _make_obs(1, ObstacleType.PARKING_SLOT, x=-5.15, y=0.0, ori_z_deg=90.0, length=6.0, width=2.4),
            _make_obs(2, ObstacleType.CAR, x=-5.15, y=6.0, ori_z_deg=90.0, length=4.6, width=1.9),
            _make_obs(3, ObstacleType.CAR, x=-5.15, y=-6.0, ori_z_deg=90.0, length=4.6, width=1.9),
        ]
        ctrl_p = ParallelParkingController()
        xp, yp, max_xp, min_dp = _sim_center(ctrl_p, static_p, obs_p, (-5.15, 0.0, 0.0), 40.0)
        self.assertEqual(ctrl_p.parking.phase, ParkingPhase.DONE)
        self.assertLessEqual(math.hypot(xp + 5.15, yp), 0.20)
        self.assertLess(max_xp, -0.25)
        self.assertGreater(min_dp, 0.05)

    def test_traffic_light_real_metacar_dedicated_arrows_and_no_second_light_stop_e18_e19_e20_e25(self) -> None:
        """Reproduces exact real MetaCar 4-pole far-side crossroad + dedicated arrow phases for e18/e19/e20/e25.

        Verifies:
        1. Dedicated left/right red arrows counting down synced with straight GREEN (`1:L=R6/S=G6 -> 1:L=G10/S=R10`
           and `1:R=R6/S=G6 -> 1:R=G10/S=R10`) MUST STOP before near-side stop line y=+20 (no red-light running!).
        2. Empty `road.stop_line` + far-side SW pole `(-9.67, -20.14)` still resolves near-side stop line y=+20.
        3. After crossing the first entry stop line on GREEN, ego NEVER stops under the 2nd (far-side / exit-side)
           red traffic light (`SE (+20.14, -9.67)`, `NW (-20.23, +9.63)`, or `SW (-9.67, -20.14)`).
        4. `e25 GreenNoEntryController` stops before y=+20 when an intersection exit car blocks green, then clears.
        """
        # Exact 4-corner far-side poles triangulated from live MetaCar logs, with empty road.stop_line!
        def _make_4pole_group(
            l1: tuple[TrafficLightState, float],
            s1: tuple[TrafficLightState, float],
            r1: tuple[TrafficLightState, float],
        ) -> list[TrafficLightGroupInfo]:
            red_long = (TrafficLightState.RED, 16.0)
            tl1 = TrafficLightInfo.model_construct(
                id="tl_1", road_id="1", position=Vector3(-9.67, -20.14, 4.5),
                left_state=l1[0], left_remaining_time=l1[1],
                straight_state=s1[0], straight_remaining_time=s1[1],
                right_state=r1[0], right_remaining_time=r1[1],
            )
            tl4 = TrafficLightInfo.model_construct(
                id="tl_4", road_id="4", position=Vector3(9.67, 20.01, 4.5),
                left_state=l1[0], left_remaining_time=l1[1],
                straight_state=s1[0], straight_remaining_time=s1[1],
                right_state=r1[0], right_remaining_time=r1[1],
            )
            tl3 = TrafficLightInfo.model_construct(
                id="tl_3", road_id="3", position=Vector3(20.14, -9.67, 4.5),
                left_state=red_long[0], left_remaining_time=red_long[1],
                straight_state=red_long[0], straight_remaining_time=red_long[1],
                right_state=red_long[0], right_remaining_time=red_long[1],
            )
            tl6 = TrafficLightInfo.model_construct(
                id="tl_6", road_id="6", position=Vector3(-20.23, 9.63, 4.5),
                left_state=red_long[0], left_remaining_time=red_long[1],
                straight_state=red_long[0], straight_remaining_time=red_long[1],
                right_state=red_long[0], right_remaining_time=red_long[1],
            )
            # Also verify 4 SEPARATE TrafficLightGroupInfo objects (1 light per group) works identically!
            return [
                TrafficLightGroupInfo.model_construct(id="g1", traffic_lights=[tl1]),
                TrafficLightGroupInfo.model_construct(id="g4", traffic_lights=[tl4]),
                TrafficLightGroupInfo.model_construct(id="g3", traffic_lights=[tl3]),
                TrafficLightGroupInfo.model_construct(id="g6", traffic_lights=[tl6]),
            ]

        # Approach road "1" ends at y=+20 with empty stop_line (also test with empty roads=[])
        road_1 = RoadInfo.model_construct(
            id="1",
            begin_pos=Vector2(-2.0, 50.0),
            end_pos=Vector2(-2.0, 20.0),
            stop_line=[],
            lanes=[_make_lane("0", x=-1.86, y_start=50.0, y_end=20.0, width=3.6, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)],
        )

        # (a) e19 UnprotectedLeft: 1:L=R6/S=G6 -> 1:L=G10/S=R10, turning Eastbound toward SE exit pole (+20.14, -9.67)
        pts_l = [Vector3(-1.86, float(y), 0.0) for y in np.linspace(45.0, 20.0, 26)]
        for a in np.linspace(math.pi, 1.5 * math.pi, 22)[1:]:
            pts_l.append(Vector3(19.99 + 21.85 * math.cos(a), 20.0 + 21.85 * math.sin(a), 0.0))
        pts_l += [Vector3(float(x), -1.85, 0.0) for x in np.linspace(20.5, 40.0, 20)]
        static_l = SceneStaticData.model_construct(
            roads=[road_1],
            route=pts_l,
            sub_scenes=[SubSceneInfo.model_construct(name="无保护左转", start_point=pts_l[0], end_point=pts_l[-1])],
            vla_extension=None,
        )
        ctrl_l = UnprotectedLeftController()
        ctrl_l.on_start(static_l)
        x, y, oz, v = -1.86, 40.0, 90.0, 0.0
        min_y_during_red_l = 999.0
        for k in range(420):
            t = k * 0.05
            if t < 5.9:
                rem = max(0.0, 5.9 - t)
                grp = _make_4pole_group((TrafficLightState.RED, rem), (TrafficLightState.GREEN, rem), (TrafficLightState.RED, rem + 10.0))
            else:
                rem = max(0.0, 15.9 - t)
                grp = _make_4pole_group((TrafficLightState.GREEN, rem), (TrafficLightState.RED, rem), (TrafficLightState.RED, rem + 10.0))
            vc = ctrl_l.step(_make_msg(x, y, ori_z_deg=oz, speed=v, end_point=(40.0, -1.85, 0.0), used_time=t, traffic_light_groups=grp), [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if t < 5.85:
                min_y_during_red_l = min(min_y_during_red_l, y)
            if x > 32.0:
                break
        self.assertGreater(min_y_during_red_l, 20.0, f"e19 ran red left arrow! min_y={min_y_during_red_l:.2f} <= 20.0")
        self.assertGreater(x, 28.0, f"e19 stopped under 2nd (SE) red light! final pos=({x:.2f},{y:.2f})")

        # (b) e20 PedestrianRight: 1:R=R6/S=G6 -> 1:R=G10/S=R10, turning Westbound toward NW exit pole (-20.23, +9.63)
        pts_r = [Vector3(-5.6, float(y), 0.0) for y in np.linspace(45.0, 20.0, 26)]
        for a in np.linspace(0.0, -0.5 * math.pi, 16)[1:]:
            pts_r.append(Vector3(-19.1 + 13.5 * math.cos(a), 20.0 + 13.5 * math.sin(a), 0.0))
        pts_r += [Vector3(float(x), 6.5, 0.0) for x in np.linspace(-19.6, -40.0, 22)]
        static_r = SceneStaticData.model_construct(
            roads=[],  # Test pure multi-pole mirror fallback even with empty roads!
            route=pts_r,
            sub_scenes=[SubSceneInfo.model_construct(name="人行道右转", start_point=pts_r[0], end_point=pts_r[-1])],
            vla_extension=None,
        )
        ctrl_r = PedestrianRightController()
        ctrl_r.on_start(static_r)
        x, y, oz, v = -5.6, 40.0, 90.0, 0.0
        min_y_during_red_r = 999.0
        for k in range(420):
            t = k * 0.05
            if t < 5.7:
                rem = max(0.0, 5.7 - t)
                grp = _make_4pole_group((TrafficLightState.RED, rem + 10.0), (TrafficLightState.GREEN, rem), (TrafficLightState.RED, rem))
            else:
                rem = max(0.0, 15.7 - t)
                grp = _make_4pole_group((TrafficLightState.RED, rem + 10.0), (TrafficLightState.RED, rem), (TrafficLightState.GREEN, rem))
            vc = ctrl_r.step(_make_msg(x, y, ori_z_deg=oz, speed=v, end_point=(-40.0, 6.5, 0.0), used_time=t, traffic_light_groups=grp), [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if t < 5.65:
                min_y_during_red_r = min(min_y_during_red_r, y)
            if x < -32.0:
                break
        self.assertGreater(min_y_during_red_r, 20.0, f"e20 ran red right arrow! min_y={min_y_during_red_r:.2f} <= 20.0")
        self.assertLess(x, -28.0, f"e20 stopped under 2nd (NW) red light! final pos=({x:.2f},{y:.2f})")

        # (c) e18 Crossroad straight: red 0..5.9s -> green 5.9..10.5s -> red 10.5s+ while crossing intersection
        pts_s = [Vector3(-5.59, float(y), 0.0) for y in np.linspace(45.0, -40.0, 86)]
        static_s = SceneStaticData.model_construct(
            roads=[],  # Verify multi-pole near-side stop line without road.stop_line
            route=pts_s,
            sub_scenes=[SubSceneInfo.model_construct(name="十字路口通行", start_point=pts_s[0], end_point=pts_s[-1])],
            vla_extension=None,
        )
        ctrl_s = CrossroadController()
        ctrl_s.on_start(static_s)
        x, y, oz, v = -5.59, 40.0, 90.0, 0.0
        min_y_during_red_s = 999.0
        for k in range(420):
            t = k * 0.05
            if t < 5.9:
                rem = max(0.0, 5.9 - t)
                grp = _make_4pole_group((TrafficLightState.RED, rem + 10.0), (TrafficLightState.RED, rem), (TrafficLightState.RED, rem + 10.0))
            elif t < 10.5:
                rem = max(0.0, 10.5 - t)
                grp = _make_4pole_group((TrafficLightState.RED, rem + 10.0), (TrafficLightState.GREEN, rem), (TrafficLightState.RED, rem + 10.0))
            else:
                grp = _make_4pole_group((TrafficLightState.RED, 16.0), (TrafficLightState.RED, 10.0), (TrafficLightState.RED, 16.0))
            # Pass a short msg.trajectory snippet to ensure e18 does not clobber static_data.route!
            short_traj = [Vector3(-5.59, float(yy), 0.0) for yy in np.linspace(y, y - 18.0, 10)]
            msg = _make_msg(x, y, ori_z_deg=oz, speed=v, end_point=(-5.59, -40.0, 0.0), used_time=t, traffic_light_groups=grp)
            msg.trajectory = short_traj
            vc = ctrl_s.step(msg, [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if t < 5.85:
                min_y_during_red_s = min(min_y_during_red_s, y)
            if y < -32.0:
                break
        self.assertGreater(min_y_during_red_s, 20.0, f"e18 ran red light! min_y={min_y_during_red_s:.2f} <= 20.0")
        self.assertLess(y, -28.0, f"e18 stopped under far-side SW pole after entering on green! y={y:.2f}")

        # (d) e25 GreenNoEntry: green 0..6s WITH stopped exit car at y=-18, red 6..9s, clear green 9s+
        ctrl_g = GreenNoEntryController()
        ctrl_g.on_start(static_s)
        x, y, oz, v = -5.59, 40.0, 90.0, 0.0
        min_y_while_blocked = 999.0
        for k in range(520):
            t = k * 0.05
            if t < 6.0:
                rem = max(0.0, 6.0 - t)
                grp = _make_4pole_group((TrafficLightState.RED, 16.0), (TrafficLightState.GREEN, rem), (TrafficLightState.RED, 16.0))
                obs_list = [_make_obs(50, ObstacleType.CAR, x=-5.59, y=-18.0, ori_z_deg=90.0, vx=0.0, vy=0.0)]
            elif t < 9.0:
                rem = max(0.0, 9.0 - t)
                grp = _make_4pole_group((TrafficLightState.RED, 16.0), (TrafficLightState.RED, rem), (TrafficLightState.RED, 16.0))
                obs_list = []
            else:
                grp = _make_4pole_group((TrafficLightState.RED, 16.0), (TrafficLightState.GREEN, 10.0), (TrafficLightState.RED, 16.0))
                obs_list = []
            vc = ctrl_g.step(_make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs_list, end_point=(-5.59, -40.0, 0.0), used_time=t, traffic_light_groups=grp), [], dt=0.05)
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if t < 8.95:
                min_y_while_blocked = min(min_y_while_blocked, y)
            if y < -32.0:
                break
        self.assertGreater(min_y_while_blocked, 20.0, f"e25 entered blocked/red intersection! min_y={min_y_while_blocked:.2f}")
        self.assertLess(y, -28.0, f"e25 stalled at far-side light after clearing! y={y:.2f}")

    def test_irregular_parking_no_curb_climb_all_angles_real_geometry_e23(self) -> None:
        """Reproduces IrregularParkingController_latest.csv: zero curb/step climbing across all bay angles."""
        lane_in = _make_lane("0", x=-2.16, y_start=35.0, y_end=-25.0, width=4.32, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        lane_out = _make_lane("1", x=-6.35, y_start=35.0, y_end=-25.0, width=4.20, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        road = RoadInfo.model_construct(id="r0", lanes=[lane_in, lane_out])

        # 1) Planning check across ALL 72 bay angles (0..355 deg step 5, including near-parallel 85/90/265/270!)
        planner = ParkingPlanner()
        for oz in range(0, 360, 5):
            slot = ParkingSlot(
                center_x=-8.48,
                center_y=-2.04,
                yaw_rad=metacar_ori_z_to_yaw(float(oz)),
                length=5.4,
                width=2.6,
                parking_type=ParkingType.IRREGULAR,
            )
            plan = planner.plan(-6.64, 25.77, metacar_ori_z_to_yaw(93.98), slot, roads=[road], obstacles=[])
            sx, _, syaw = plan.staging_point
            app_min_x = float(np.min(plan.approach_path.points[:, 0]))
            app_max_x = float(np.max(plan.approach_path.points[:, 0]))
            self.assertGreaterEqual(sx, -7.60, f"oz={oz}: staging climbed curb! sx={sx:.2f}")
            self.assertLessEqual(sx, -0.95, f"oz={oz}: staging crossed double yellow! sx={sx:.2f}")
            self.assertGreaterEqual(app_min_x, -7.65, f"oz={oz}: approach climbed curb! min_x={app_min_x:.2f}")
            self.assertLessEqual(app_max_x, -0.80, f"oz={oz}: approach crossed yellow! max_x={app_max_x:.2f}")
            self.assertLess(abs(angle_diff(syaw, -math.pi * 0.5)), math.radians(12.0), f"oz={oz}: bad stage_yaw={math.degrees(syaw):.1f}")

        # 2) Full closed-loop e23 simulation for BOTH reverse-angled (oz=30) and forward-angled (oz=330) bays
        #    with a route bending straight toward the off-road slot center (exact MetaCar quirk!)
        wb, hwb = 2.85, 1.425
        slanted_route = [
            Vector3(float(x), float(y), 0.0)
            for x, y in zip(np.linspace(-6.35, -8.48, 65), np.linspace(30.0, -2.04, 65))
        ]
        for oz, expect_rev in ((30.0, True), (330.0, False)):
            static = SceneStaticData.model_construct(
                roads=[road],
                route=slanted_route,
                sub_scenes=[SubSceneInfo.model_construct(name="异形车道泊车", start_point=Vector3(-6.35, 30.0, 0.0), end_point=Vector3(-8.48, -2.04, 0.0))],
                vla_extension=None,
            )
            slot_obs = _make_obs(1, ObstacleType.PARKING_SLOT, x=-8.48, y=-2.04, ori_z_deg=oz, length=5.4, width=2.6)
            ctrl = IrregularParkingController()
            ctrl.on_start(static)
            x, y, ego_oz, v = -6.35, 30.0, 90.0, 0.0
            min_x_approach = 999.0
            max_x_corner = -999.0
            for k in range(950):
                vc = ctrl.step(
                    _make_msg(x, y, ori_z_deg=ego_oz, speed=v, obstacles=[slot_obs], end_point=(-8.48, -2.04, 0.0), used_time=k * 0.05),
                    [],
                    dt=0.05,
                )
                yaw = metacar_ori_z_to_yaw(ego_oz)
                rx, ry = x - hwb * math.cos(yaw), y - hwb * math.sin(yaw)
                if vc.gear == GearMode.PARKING:
                    v = 0.0
                elif vc.gear == GearMode.REVERSE:
                    a = -6.0 * vc.throttle + ((8.0 * vc.brake if v < 0.0 else -8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.02 and vc.brake >= 0.35) else (v + a * 0.05)
                else:
                    a = 6.0 * vc.throttle + ((-8.0 * vc.brake if v > 0.0 else 8.0 * vc.brake) if abs(v) > 1e-3 else 0.0)
                    v = 0.0 if (abs(v) <= 0.03 and vc.brake >= 0.35) else (v + a * 0.05)
                yn = yaw + (v / wb) * math.tan(-vc.steering * math.radians(35.0)) * 0.05
                rxn, ryn = rx + v * math.cos(yaw) * 0.05, ry + v * math.sin(yaw) * 0.05
                x, y, ego_oz = rxn + hwb * math.cos(yn), ryn + hwb * math.sin(yn), (-math.degrees(yn)) % 360.0
                if (not ctrl._parking_active) or (ctrl.parking.phase == ParkingPhase.APPROACH):
                    min_x_approach = min(min_x_approach, x)
                if k % 2 == 0:
                    car = OBB2D(x, y, yn, 4.8, 1.9)
                    max_x_corner = max(max_x_corner, float(np.max(obb_corners(car)[:, 0])))
                if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                    break

            self.assertIsNotNone(ctrl.parking.plan)
            assert ctrl.parking.plan is not None
            self.assertEqual(ctrl.parking.plan.entry_reverse, expect_rev, f"oz={oz}: unexpected entry_reverse")
            self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"oz={oz}: did not finish parking (pos=({x:.2f},{y:.2f}))")
            self.assertGreater(min_x_approach, -7.85, f"oz={oz}: drove onto curb during approach! min_x={min_x_approach:.2f}")
            self.assertLess(max_x_corner, -0.10, f"oz={oz}: crossed double yellow x=0! max_x={max_x_corner:.2f}")
            self.assertLessEqual(math.hypot(x + 8.48, y + 2.04), 0.22, f"oz={oz}: final pos error too large")

    def test_longitudinal_accel_guard_zero_cut_and_metacar_smoothness(self) -> None:
        """Verify instant zero-cut on accel guard trigger and |a| <= 5.0 m/s^2 on lagged high-torque MetaCar plant."""
        # 1) Regression check for th_cut / br_cut zero-cut bug (previously decayed 1.0->0.8->0.6->0.4->0.2)
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        lon._prev_throttle = 1.0
        lon._accel_throttle_cmd = 1.0
        lon._prev_speed = 4.80
        lon._speed_history.append((0.0, 4.80))
        lon._speed_history.append((0.033, 4.80))
        lon._sim_time = 0.033
        # Sudden +9.0 m/s^2 upshift surge must snap throttle to 0.0 IMMEDIATELY on this single frame!
        out_th = lon.compute(ego_speed=5.10, dt=0.033, speed_limit_mps=16.0)
        self.assertEqual(out_th.throttle, 0.0, f"th_cut failed to snap to 0.0! got {out_th.throttle:.3f}")

        lon.reset()
        lon._prev_brake = 0.30
        lon._prev_speed = 6.00
        lon._speed_history.append((0.0, 6.00))
        lon._speed_history.append((0.033, 6.00))
        lon._sim_time = 0.033
        # Sudden -6.0 m/s^2 brake spike must snap brake to 0.0 IMMEDIATELY on this single frame!
        out_br = lon.compute(ego_speed=5.80, dt=0.033, speed_limit_mps=3.0, stop_distance=15.0)
        self.assertEqual(out_br.brake, 0.0, f"br_cut failed to snap to 0.0! got {out_br.brake:.3f}")

        # 2) Lagged high-torque MetaCar plant (3-frame lag, 380/220/115 1st-gear gain, 36 m/s^2 hydraulic brakes)
        lon.reset()
        dt = 1.0 / 30.0
        x, v = 0.0, 0.0
        th_q = [0.0, 0.0, 0.0]
        br_q = [0.0, 0.0, 0.0]
        max_abs_a = 0.0
        hold_done = False
        target_x = 40.0
        for f in range(900):
            out = lon.compute(ego_speed=v, dt=dt, speed_limit_mps=4.6, stop_distance=max(0.0, target_x - x))
            th_q.append(out.throttle)
            br_q.append(out.brake)
            eff_th = th_q.pop(0)
            eff_br = br_q.pop(0)
            if f < 10:
                a = 0.0
            elif out.gear == GearMode.PARKING:
                a = -v / dt if abs(v) < 0.3 else -3.0
                v = 0.0
            else:
                g1 = 380.0 if v < 0.8 else (220.0 if v < 2.0 else 115.0)
                a_drv = g1 * eff_th
                a_brk = (36.0 * eff_br) if v > 0.02 else 0.0
                drag = (0.25 + 0.005 * v * v) if v > 0.05 else 0.0
                v_next = max(0.0, v + (a_drv - a_brk - drag) * dt)
                a = (v_next - v) / dt
                v = v_next
                x += v * dt
            max_abs_a = max(max_abs_a, abs(a))
            if out.hold_complete:
                hold_done = True
                break

        self.assertTrue(hold_done, "Failed to complete 5s hold on lagged MetaCar plant")
        self.assertLessEqual(abs(target_x - x), 0.15, f"MetaCar lagged stop err {abs(target_x - x):.3f} m > 0.15 m")
        self.assertLess(max_abs_a, 4.8, f"MetaCar lagged peak |a| {max_abs_a:.2f} m/s^2 exceeded 4.8 m/s^2")

    def test_pedestrian_right_ignores_overhead_traffic_light_gantry_e20(self) -> None:
        """Reproduces PedestrianRightController_diag.txt: STATIC#-1 overhead TL gantry must NOT stall right turn."""
        tl_gantry_nw = _make_obs(-1, ObstacleType.STATIC, x=-20.23, y=9.67, ori_z_deg=90.0, length=0.4, width=10.6)
        tl_gantry_ne = _make_obs(-1, ObstacleType.STATIC, x=9.67, y=20.22, ori_z_deg=180.0, length=10.6, width=0.4)
        real_cone = _make_obs(77, ObstacleType.ROAD_OBSTACLE, x=-25.0, y=5.59, ori_z_deg=0.0, length=0.8, width=0.8)
        real_barrier = _make_obs(78, ObstacleType.STATIC, x=-25.0, y=5.59, ori_z_deg=0.0, length=1.2, width=2.2)

        def _make_group(right_s, right_rem, str_s, str_rem):
            return [
                TrafficLightGroupInfo.model_construct(
                    id="0",
                    traffic_lights=[
                        TrafficLightInfo.model_construct(
                            id="0", road_id="1", position=Vector3(-9.67, -20.22, 0.0),
                            left_state=TrafficLightState.RED, left_remaining_time=16.0,
                            straight_state=str_s, straight_remaining_time=str_rem,
                            right_state=right_s, right_remaining_time=right_rem,
                        ),
                        TrafficLightInfo.model_construct(
                            id="1", road_id="4", position=Vector3(9.67, 20.22, 0.0),
                            left_state=TrafficLightState.RED, left_remaining_time=16.0,
                            straight_state=TrafficLightState.RED, straight_remaining_time=16.0,
                            right_state=TrafficLightState.RED, right_remaining_time=16.0,
                        ),
                        TrafficLightInfo.model_construct(
                            id="2", road_id="3", position=Vector3(-20.23, 9.67, 0.0),
                            left_state=TrafficLightState.RED, left_remaining_time=16.0,
                            straight_state=TrafficLightState.RED, straight_remaining_time=16.0,
                            right_state=TrafficLightState.RED, right_remaining_time=16.0,
                        ),
                        TrafficLightInfo.model_construct(
                            id="3", road_id="6", position=Vector3(20.23, -9.67, 0.0),
                            left_state=TrafficLightState.RED, left_remaining_time=16.0,
                            straight_state=TrafficLightState.RED, straight_remaining_time=16.0,
                            right_state=TrafficLightState.RED, right_remaining_time=16.0,
                        ),
                    ],
                )
            ]

        grp0 = _make_group(TrafficLightState.RED, 5.7, TrafficLightState.GREEN, 5.7)
        self.assertTrue(is_overhead_gantry_obstacle(tl_gantry_nw, grp0))
        self.assertTrue(is_overhead_gantry_obstacle(tl_gantry_ne, grp0))
        self.assertFalse(is_overhead_gantry_obstacle(real_cone, grp0))
        self.assertFalse(is_overhead_gantry_obstacle(real_barrier, grp0))

        # Even WITHOUT traffic_light_groups passed, off-lane wide gantry must NOT trigger find_lead_vehicle,
        # while a real in-lane cone/barrier MUST still be detected!
        west_path = build_reference_path([Vector3(float(x), 5.59, 0.0) for x in np.linspace(-5.0, -35.0, 31)])
        proj_gantry = project_obstacles([tl_gantry_nw], west_path, ego_s=5.0, ego_speed=3.0)
        self.assertIsNone(find_lead_vehicle(proj_gantry, ego_speed=3.0))
        proj_real = project_obstacles([tl_gantry_nw, real_barrier], west_path, ego_s=5.0, ego_speed=3.0)
        lead_real = find_lead_vehicle(proj_real, ego_speed=3.0)
        self.assertIsNotNone(lead_real)
        assert lead_real is not None
        self.assertEqual(lead_real.obstacle.id, 78)

        # Full closed-loop e20 right turn with BOTH real STATIC#-1 overhead gantries present
        pts = [Vector3(-5.59, float(y), 0.0) for y in np.linspace(39.27, 20.0, 20)]
        for ang in np.linspace(0.0, -0.5 * math.pi, 18)[1:]:
            pts.append(Vector3(-20.0 + 14.41 * math.cos(ang), 20.0 + 14.41 * math.sin(ang), 0.0))
        pts += [Vector3(float(x), 5.59, 0.0) for x in np.linspace(-20.5, -32.41, 15)]
        static = SceneStaticData.model_construct(
            roads=[],
            route=pts,
            sub_scenes=[SubSceneInfo.model_construct(name="有行人右转", start_point=pts[0], end_point=pts[-1])],
            vla_extension=None,
        )
        ctrl = PedestrianRightController()
        ctrl.on_start(static)
        x, y, oz, v = -5.59, 39.27, 90.0, 0.0
        min_y_red = 999.0
        for k in range(500):
            t = k * 0.05
            if t < 5.7:
                rem = max(0.0, 5.7 - t)
                grp = _make_group(TrafficLightState.RED, rem, TrafficLightState.GREEN, rem)
            else:
                rem = max(0.0, 15.7 - t)
                grp = _make_group(TrafficLightState.GREEN, rem, TrafficLightState.RED, rem)
            vc = ctrl.step(
                _make_msg(
                    x, y, ori_z_deg=oz, speed=v,
                    obstacles=[tl_gantry_nw, tl_gantry_ne],
                    end_point=(-32.41, 5.59, 0.0), used_time=t, traffic_light_groups=grp,
                ),
                [],
                dt=0.05,
            )
            x, y, oz, v = _step_metacar_kinematics(x, y, oz, v, vc, dt=0.05)
            if t < 5.65:
                min_y_red = min(min_y_red, y)
            if math.hypot(x - (-32.41), y - 5.59) < 1.8:
                break
        self.assertGreater(min_y_red, 20.0, f"e20 ran red right arrow! min_y={min_y_red:.2f}")
        self.assertLess(x, -30.0, f"e20 stalled before NW overhead gantry! final pos=({x:.2f},{y:.2f})")

    def test_tc_and_abs_metacar_digital_twin_all_regimes(self) -> None:
        """Verify TC (Launch Control + Spool Cap + STM 1->2 upshift) & ABS (3-phase APPLY/HOLD/RELEASE) keep |a| < 4.5."""
        from collections import deque

        def _run_twin(shift_trigger_frames: int, target_x: float | None = None, reverse: bool = False):
            cfg = CoreConfig()
            lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
            if reverse:
                lon._high_torque_1st_gear = True
                lon._high_gain_brake = True
            dt = 1.0 / 30.0
            v, x, t = 0.0, 0.0, 0.0
            gear_idx = 1
            rev_limited = False
            high_th_frames = 0
            shift_cd = -1
            th_pipe = deque([0.0, 0.0], maxlen=2)
            br_pipe = deque([0.0, 0.0, 0.0], maxlen=3)
            zero_th = 0
            clutch = False
            spool_t = 0.0
            max_abs_a = 0.0
            abs_phases: set[ABSPhase] = set()
            hold_done = False

            n_steps = 900 if target_x is not None else 420
            for f in range(n_steps):
                t += dt
                rem = None
                if target_x is not None:
                    traveled = (-x) if reverse else x
                    rem = max(0.0, target_x - traveled)
                out = lon.compute(
                    ego_speed=v,
                    dt=dt,
                    speed_limit_mps=1.4 if reverse else (60.0 / 3.6),
                    stop_distance=rem,
                    reverse=reverse,
                )
                abs_phases.add(out.abs_phase)
                eff_th = th_pipe[0]
                eff_br = br_pipe[0]
                th_pipe.append(out.throttle)
                br_pipe.append(out.brake)

                if (not reverse) and t < 0.83:
                    v_new = -0.002 if (f % 4 == 0) else (0.002 if (f % 4 == 2) else 0.0)
                    a = (v_new - v) / dt
                    v = v_new
                elif out.gear == GearMode.PARKING:
                    a = (0.0 - v) / dt
                    v = 0.0
                elif out.gear == GearMode.REVERSE:
                    if eff_th > 0.002:
                        spool_t += dt
                        if spool_t >= 0.30:
                            clutch = True
                    else:
                        spool_t = 0.0
                        clutch = False
                    a_drv = (-220.0 * eff_th) if clutch else 0.0
                    a_brk = (38.0 * eff_br) if v < -0.02 else 0.0
                    drag = 0.27 if v < -0.05 else 0.0
                    v_new = v + (a_drv + a_brk + drag) * dt
                    if v < 0.0 and v_new > 0.0 and eff_br > 0.01:
                        v_new = 0.0
                    a = (v_new - v) / dt
                    v = v_new
                    x += v * dt
                else:
                    if v < 3.0:
                        gear_idx = 1
                        rev_limited = False
                    if gear_idx == 1 and rev_limited:
                        if eff_th >= 0.985:
                            high_th_frames += 1
                            if high_th_frames >= shift_trigger_frames and shift_cd < 0:
                                shift_cd = 3
                        else:
                            high_th_frames = 0
                    if shift_cd > 0:
                        shift_cd -= 1
                        if shift_cd == 0:
                            gear_idx = 2
                            rev_limited = False
                            shift_cd = -1
                    if gear_idx == 1 and v < 2.0:
                        if eff_th <= 0.0005:
                            zero_th += 1
                            if zero_th >= 4:
                                clutch = False
                                spool_t = 0.0
                        else:
                            zero_th = 0
                            if not clutch:
                                spool_t += dt
                                if spool_t >= 0.35:
                                    clutch = True
                    else:
                        clutch = True
                    if gear_idx == 1:
                        if v >= 5.10:
                            rev_limited = True
                        elif v < 4.74:
                            rev_limited = False
                        if rev_limited or (not clutch) or shift_cd > 0:
                            a_drv = 0.0
                        else:
                            g1 = 480.0 if v < 0.8 else (420.0 if v < 1.9 else 105.0)
                            a_drv = g1 * eff_th
                    else:
                        a_drv = 15.0 * eff_th
                    a_brk = (38.0 * eff_br) if v > 0.02 else 0.0
                    drag = (0.24 + 0.004 * v * v) if v > 0.05 else 0.0
                    v_new = max(0.0, v + (a_drv - a_brk - drag) * dt)
                    a = (v_new - v) / dt
                    v = v_new
                    x += v * dt
                max_abs_a = max(max_abs_a, abs(a))
                if out.hold_complete:
                    hold_done = True
                    break
            return v, x, gear_idx, max_abs_a, hold_done, abs_phases

        # 1) Launch + clutch spool + 1->2 STM upshift across 1f/2f/3f shift trigger models
        for trig in (1, 2, 3):
            v, _, gear_idx, max_a, _, _ = _run_twin(shift_trigger_frames=trig)
            self.assertEqual(gear_idx, 2, f"STM failed to upshift for trig={trig}f")
            self.assertGreaterEqual(v, 15.0, f"Failed to reach cruise speed for trig={trig}f: v={v:.2f}")
            self.assertLess(max_a, 4.5, f"Peak |a|={max_a:.2f} >= 4.5 m/s^2 for trig={trig}f")

        # 2) Forward acceleration + high-gain 38 m/s^2 hydraulic ABS precision stop @ 45m
        _, x_stop, _, max_a_s, hold_s, phases = _run_twin(shift_trigger_frames=1, target_x=45.0)
        self.assertTrue(hold_s, "Failed 5s hold at 45m on MetaCar twin")
        self.assertLessEqual(abs(45.0 - x_stop), 0.15, f"ABS stop error too large: {abs(45.0 - x_stop):.3f}m")
        self.assertLess(max_a_s, 4.5, f"ABS stop peak |a|={max_a_s:.2f} >= 4.5 m/s^2")
        self.assertIn(ABSPhase.HOLD, phases, "Bosch ABS HOLD phase never engaged during hydraulic braking")

        # 3) Reverse clutch spool-up + precision stop @ 8m
        _, x_rev, _, max_a_r, hold_r, _ = _run_twin(shift_trigger_frames=1, target_x=8.0, reverse=True)
        self.assertTrue(hold_r, "Failed 5s hold in reverse on MetaCar twin")
        self.assertLessEqual(abs(8.0 - (-x_rev)), 0.15, f"Reverse stop error too large: {abs(8.0 + x_rev):.3f}m")
        self.assertLess(max_a_r, 4.5, f"Reverse peak |a|={max_a_r:.2f} >= 4.5 m/s^2")

        # 4) Traffic-stop HOLD anti-chatter against -0.06 m/s WheelCollider micro-bounces
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        lon._high_torque_1st_gear = True
        lon._high_gain_brake = True
        for f in range(90):
            v_meas = -0.06 if (f > 20 and f % 5 == 0) else (0.02 if f > 20 else max(0.0, 0.5 - 0.025 * f))
            out = lon.compute(ego_speed=v_meas, dt=1.0 / 30.0, speed_limit_mps=12.0, lead_distance=5.4, lead_speed=0.0)
            if f > 25:
                self.assertEqual(out.state, LongitudinalState.HOLD)
                self.assertEqual(out.throttle, 0.0)

    def _make_metacar_twin(
        self,
        instant_launch: bool = False,
        shift_trig_frames: int = 2,
        shift_delay_frames: int = 12,
        gear2_gain: float = 35.0,
        max_steer_deg: float = 38.0,
        hill_nonlinear: bool = False,
    ):
        """Return a Round-5-calibrated 30 Hz MetaCar digital-twin stepper."""
        state = {
            "th_pipe": deque([0.0, 0.0], maxlen=2),
            "br_pipe": deque([0.0, 0.0, 0.0], maxlen=3),
            "gear_idx": 1,
            "rev_limited": False,
            "high_th_frames": 0,
            "shift_cd": -1,
            "clutch": False,
            "spool_t": 0.0,
            "zero_th": 0,
            "bounce_sign": 1.0,
            "bad_gear_brake_frames": 0,
            "bad_kick_in_g2": 0,
        }

        def step(x: float, y: float, oz: float, v: float, vc, dt: float = 1.0 / 30.0, t: float = 0.0, slope_rad: float = 0.0):
            eff_th = state["th_pipe"][0]
            eff_br = state["br_pipe"][0]
            state["th_pipe"].append(float(vc.throttle))
            state["br_pipe"].append(float(vc.brake))
            a_grav = 9.81 * math.sin(slope_rad)
            yaw = metacar_ori_z_to_yaw(oz)

            if vc.gear in (GearMode.REVERSE, GearMode.DRIVE) and vc.brake >= 0.50 and abs(v) <= 0.30 and abs(slope_rad) < 0.05:
                state["bad_gear_brake_frames"] += 1

            if (not instant_launch) and t < 0.83 and vc.gear == GearMode.DRIVE:
                v_new = -0.002 if int(round(t / dt)) % 4 == 0 else 0.002
                a = (v_new - v) / dt
                v = v_new
            elif vc.gear == GearMode.PARKING:
                a = (0.0 - v) / dt
                v = 0.0
            elif vc.gear == GearMode.REVERSE:
                if eff_br >= 0.50 and abs(v) < 0.28 and abs(slope_rad) < 0.05:
                    state["bounce_sign"] = -state["bounce_sign"]
                    v_new = state["bounce_sign"] * 0.22
                    a = (v_new - v) / dt
                    v = v_new
                else:
                    if eff_th > 0.002:
                        state["spool_t"] += dt
                        if state["spool_t"] >= 0.25:
                            state["clutch"] = True
                    else:
                        state["spool_t"] = 0.0
                        state["clutch"] = False
                    a_drv = (-220.0 * eff_th) if state["clutch"] else 0.0
                    a_brk = (38.0 * eff_br) if v < -0.02 else ((-38.0 * eff_br) if v > 0.02 else 0.0)
                    drag = 0.27 if v < -0.05 else (-0.27 if v > 0.05 else 0.0)
                    v_new = v + (a_drv - a_grav + a_brk + drag) * dt
                    if v < 0.0 and v_new > 0.0 and eff_br > 0.01 and abs(a_grav) < 38.0 * eff_br:
                        v_new = 0.0
                    a = (v_new - v) / dt
                    v = v_new
            else:
                if v < 3.0 and state["gear_idx"] == 2 and abs(slope_rad) < 0.05:
                    state["gear_idx"] = 1
                    state["rev_limited"] = False
                if state["gear_idx"] == 1 and state["rev_limited"]:
                    if eff_th >= 0.985:
                        state["high_th_frames"] += 1
                        if state["high_th_frames"] >= shift_trig_frames and state["shift_cd"] < 0:
                            state["shift_cd"] = shift_delay_frames
                    else:
                        state["high_th_frames"] = 0
                if state["shift_cd"] > 0:
                    state["shift_cd"] -= 1
                    if state["shift_cd"] == 0:
                        state["gear_idx"] = 2
                        state["rev_limited"] = False
                        state["shift_cd"] = -1
                if state["gear_idx"] == 2 and eff_th >= 0.90:
                    state["bad_kick_in_g2"] += 1
                if state["gear_idx"] == 1 and v < 2.0:
                    if eff_th <= 0.0005:
                        state["zero_th"] += 1
                        if state["zero_th"] >= 4:
                            state["clutch"] = False
                            state["spool_t"] = 0.0
                    else:
                        state["zero_th"] = 0
                        if not state["clutch"]:
                            state["spool_t"] += dt
                            if state["spool_t"] >= (0.18 if instant_launch and t < 0.4 else 0.30):
                                state["clutch"] = True
                else:
                    state["clutch"] = True
                if state["gear_idx"] == 1:
                    if v >= 5.03:
                        state["rev_limited"] = True
                    elif v < 4.74:
                        state["rev_limited"] = False
                    if state["rev_limited"] or (not state["clutch"]):
                        a_drv = 0.0
                    elif hill_nonlinear and slope_rad > 0.08:
                        b = min(1.0, max(0.0, v) / 2.5)
                        dz = 0.0092 * (1.0 - b) + 0.0030 * b
                        gn = 900.0 * (1.0 - b) + 165.0 * b
                        a_drv = max(0.0, gn * (eff_th - dz))
                    else:
                        if instant_launch and v < 0.65:
                            g1 = 1050.0
                        else:
                            g1 = 540.0 if v < 0.9 else (450.0 if v < 1.9 else 130.0)
                        a_drv = g1 * eff_th
                else:
                    a_drv = gear2_gain * eff_th if eff_th < 0.5 else 10.0 * eff_th
                a_brk = (38.0 * eff_br) if v > 0.02 else ((-38.0 * eff_br) if v < -0.02 else 0.0)
                drag = (0.24 + 0.004 * v * v) if v > 0.05 else (-0.24 if v < -0.05 else 0.0)
                v_new = v + (a_drv - a_grav - a_brk - drag) * dt
                if v > 0.0 and v_new < 0.0 and eff_br > 0.01 and abs(a_grav) < 38.0 * eff_br:
                    v_new = 0.0
                elif v < 0.0 and v_new > 0.0 and eff_br > 0.01 and a_drv <= 1e-4:
                    v_new = 0.0
                a = (v_new - v) / dt
                v = v_new

            wb, hwb = 2.85, 1.425
            rx, ry = x - hwb * math.cos(yaw), y - hwb * math.sin(yaw)
            delta = -float(vc.steering) * math.radians(max_steer_deg)
            yn = yaw + (v / wb) * math.tan(delta) * dt
            rxn, ryn = rx + v * math.cos(yaw) * dt, ry + v * math.sin(yaw) * dt
            xn, yn_pos = rxn + hwb * math.cos(yn), ryn + hwb * math.sin(yn)
            return xn, yn_pos, (-math.degrees(yn)) % 360.0, v, a

        return step, state

    def test_round5_vertical_parking_no_wheelcollider_bounce_and_abs_hold_e21(self) -> None:
        """Reproduces Round-4 VerticalParkingController_latest.csv: zero REVERSE+brake=1.0 bounce, |a| < 4.5."""
        lane = _make_lane("0", x=-2.15, y_start=35.0, y_end=-25.0, width=4.3, left_type=LineType.MIDDLE_LINE, right_type=LineType.SIDE_LINE)
        road = RoadInfo.model_construct(id="r0", lanes=[lane])
        route = [Vector3(-2.15, float(y), 0.0) for y in np.linspace(30.0, -15.0, 91)]
        sub = SubSceneInfo.model_construct(name="垂直车道泊车", start_point=Vector3(-2.16, 30.0, 0.0), end_point=Vector3(-7.80, -0.12, 0.0))
        static = SceneStaticData.model_construct(roads=[road], route=route, sub_scenes=[sub], vla_extension=None)
        neighbors = [
            _make_obs(1, ObstacleType.CAR, x=-7.80, y=2.60, ori_z_deg=0.0, length=4.6, width=1.9),
            _make_obs(2, ObstacleType.CAR, x=-7.80, y=-2.80, ori_z_deg=0.0, length=4.6, width=1.9),
        ]
        ctrl = VerticalParkingController()
        ctrl.on_start(static)
        step_twin, st = self._make_metacar_twin(instant_launch=False, max_steer_deg=38.0)
        x, y, oz, v = -2.16, 30.0, 90.0, 0.0
        dt = 1.0 / 30.0
        max_a = 0.0
        for f in range(1500):
            vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=neighbors, end_point=(-7.80, -0.12, 0.0), used_time=f * dt), [], dt=dt)
            x, y, oz, v, a = step_twin(x, y, oz, v, vc, dt=dt, t=f * dt)
            max_a = max(max_a, abs(a))
            if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                break
        self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE)
        self.assertLessEqual(math.hypot(x + 7.80, y + 0.12), 0.16)
        self.assertEqual(st["bad_gear_brake_frames"], 0, "Commanded REVERSE/DRIVE + brake>=0.5 near standstill!")
        self.assertLess(max_a, 4.5, f"e21 MetaCar peak |a|={max_a:.2f} >= 4.5 m/s^2")

    def test_round5_left_overtake_stm_no_catch22_and_completes_before_endpoint_e14(self) -> None:
        """Reproduces Round-4 LeftOvertakeController_latest.csv: no STM Catch-22, completes pass before y=-81.03."""
        lane_r = _make_lane("2", x=-6.0, y_start=250.0, y_end=-250.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="3")
        lane_l = _make_lane("3", x=-2.2, y_start=250.0, y_end=-250.0, width=3.8, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="2")
        road = RoadInfo.model_construct(id="1", begin_pos=Vector2(-3.8, 250), end_pos=Vector2(-3.8, -250), stop_line=[], lanes=[lane_r, lane_l])
        route = [Vector3(-6.0, float(y), 0.0) for y in np.linspace(-2.07, -81.03, 80)]
        static = SceneStaticData.model_construct(
            roads=[road], route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="左侧车道超车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        dt = 1.0 / 30.0
        for delay_f in (6, 12, 13):
            ctrl = LeftOvertakeController()
            ctrl.on_start(static)
            step_twin, st_ot = self._make_metacar_twin(instant_launch=True, shift_trig_frames=2, shift_delay_frames=delay_f, gear2_gain=45.0)
            x, y, oz, v = -6.0, -2.07, 90.0, 0.0
            lead_y = -28.87
            max_a = 0.0
            for f in range(900):
                obs = [_make_obs(-344300, ObstacleType.CAR, x=-6.0, y=lead_y, ori_z_deg=90.0, vx=3.03, vy=0.0, length=4.5, width=1.9)]
                vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs, end_point=(-6.0, -81.03, 0.0), used_time=f * dt), [], dt=dt)
                x, y, oz, v, a = step_twin(x, y, oz, v, vc, dt=dt, t=f * dt)
                lead_y -= 3.03 * dt
                max_a = max(max_a, abs(a))
                if y <= -81.03:
                    break
            self.assertEqual(ctrl.state, OvertakeState.POST_OVERTAKE, f"[delay={delay_f}] Did not finish return before endpoint")
            self.assertTrue(ctrl._completed_pass, f"[delay={delay_f}] Did not pass slow lead car")
            self.assertLessEqual(abs(x - (-6.0)), 0.30, f"[delay={delay_f}] Not centered in right lane: x={x:.2f}")
            self.assertTrue(ctrl.lon_ctrl._in_high_gear, f"[delay={delay_f}] Stuck in _in_high_gear=False Catch-22")
            self.assertEqual(st_ot["bad_kick_in_g2"], 0, f"[delay={delay_f}] Fired 1.000 kickdown into 2nd gear!")
            self.assertLess(max_a, 4.5, f"[delay={delay_f}] Peak |a|={max_a:.2f} >= 4.5 m/s^2")

    def test_round5_slope_bay_parking_10deg_metacar_1st_gear_e24_and_e23(self) -> None:
        """Reproduces Round-4 斜坡泊车 (10.2 deg uphill, 3D obs z, Unity ori_y=349.8 deg) for both e24 and e23."""
        slope_deg = 10.2
        slope_rad = math.radians(slope_deg)
        lane_out = _make_lane("6", x=-10.1, y_start=60.0, y_end=-60.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        lane_in = _make_lane("7", x=-6.3, y_start=60.0, y_end=-60.0, width=3.9, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        road = RoadInfo.model_construct(id="3", begin_pos=Vector2(-8.2, 60.0), end_pos=Vector2(-8.2, -60.0), stop_line=[], lanes=[lane_out, lane_in])
        # Include diluted 2.3 deg StaticRoute z (exact Round-5 MetaCar bug!) to verify 3D obs slope wins!
        ys_rt = np.linspace(35.0, -2.88, 42)
        route = [
            Vector3(-6.35 if y > 2.0 else -10.05, float(y), float(max(0.0, 14.0 - y) * math.tan(math.radians(2.3))))
            for y in ys_rt
        ]
        static = SceneStaticData.model_construct(
            roads=[road], route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="斜坡泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs_slope = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, z=4.6, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, z=2.3, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-10.09, y=-2.84, z=3.5, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        car_obbs = [
            OBB2D(-9.78, -8.97, metacar_ori_z_to_yaw(90.0), 4.0, 1.7),
            OBB2D(-9.78, 3.79, metacar_ori_z_to_yaw(90.0), 4.0, 1.8),
        ]
        dt = 1.0 / 30.0
        for name, ctrl_cls, nl in (
            ("e24_linear", SlopeBayParkingController, False),
            ("e24_nonlinear", SlopeBayParkingController, True),
            ("e23_nonlinear", IrregularParkingController, True),
        ):
            ctrl = ctrl_cls()
            ctrl.on_start(static)
            step_twin, st = self._make_metacar_twin(instant_launch=False, max_steer_deg=38.0, hill_nonlinear=nl)
            x, y, oz, v = -6.35, 35.0, 90.0, 0.0
            max_a = 0.0
            min_clr = 99.0
            for f in range(1600):
                on_slope = y < 14.0
                s_r = slope_rad if on_slope else 0.0
                z = max(0.0, (14.0 - y) * math.tan(slope_rad)) if on_slope else 0.0
                oy = (360.0 - slope_deg) if on_slope else 359.9
                vc = ctrl.step(_make_msg(x, y, z=z, ori_z_deg=oz, ori_y_deg=oy, speed=v, obstacles=obs_slope, end_point=(-10.05, -2.88, 3.5), used_time=f * dt), [], dt=dt)
                x, y, oz, v, a = step_twin(x, y, oz, v, vc, dt=dt, t=f * dt, slope_rad=s_r)
                max_a = max(max_a, abs(a))
                if f % 3 == 0:
                    ego_obb = OBB2D(x, y, metacar_ori_z_to_yaw(oz), 4.5, 1.9)
                    for co in car_obbs:
                        min_clr = min(min_clr, obb_distance(ego_obb, co))
                if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                    break
            self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"[{name}] Did not complete slope bay parking")
            self.assertIsNotNone(ctrl.parking.slot)
            assert ctrl.parking.slot is not None
            self.assertGreater(math.degrees(ctrl.parking.slot.slope_rad), 8.0, f"[{name}] Wrong pitch/slope sign!")
            self.assertLessEqual(math.hypot(x - (-10.09), y - (-2.84)), 0.25, f"[{name}] Final bay pos err too large")
            self.assertGreater(min_clr, 0.05, f"[{name}] Collided with parked neighbor: min_clr={min_clr:.3f}m")
            self.assertEqual(st["bad_gear_brake_frames"], 0)
            self.assertLess(max_a, 4.5, f"[{name}] Slope bay peak |a|={max_a:.2f} >= 4.5 m/s^2")

    def test_round5_instant_launch_and_bumpless_highspeed_cruise(self) -> None:
        """Reproduces Round-4 move@f=2 launch (+5.3 m/s^2) and ACCEL->CRUISE jump (+5.4..+5.8 m/s^2)."""
        dt = 1.0 / 30.0
        # 1) Instant-launch e02_stop precision stop + 5s hold
        route = [Vector3(-1.88, float(y), 0.0) for y in np.linspace(-2.07, -52.07, 101)]
        static = SceneStaticData.model_construct(
            roads=[], route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="定点停车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        ctrl = StopController()
        ctrl.on_start(static)
        step_twin, st = self._make_metacar_twin(instant_launch=True, gear2_gain=35.0)
        x, y, oz, v = -1.88, -2.07, 90.0, 0.0
        max_a = 0.0
        hold_f = 0
        for f in range(900):
            vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, end_point=(-1.88, -52.07, 0.0), used_time=f * dt), [], dt=dt)
            x, y, oz, v, a = step_twin(x, y, oz, v, vc, dt=dt, t=f * dt)
            max_a = max(max_a, abs(a))
            if abs(y - (-52.07)) <= 0.25 and abs(v) <= 0.05:
                hold_f += 1
                if hold_f >= 160:
                    break
        self.assertGreaterEqual(hold_f, 150)
        self.assertLessEqual(abs(y - (-52.07)), 0.15)
        self.assertEqual(st["bad_gear_brake_frames"], 0)
        self.assertLess(max_a, 4.5, f"Instant-launch e02 peak |a|={max_a:.2f} >= 4.5 m/s^2")

        # 2) High-speed ACCEL -> CRUISE bumpless transfer (gear2_gain=45.0, v_limit=10.0 m/s)
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        step_twin2, _ = self._make_metacar_twin(instant_launch=False, gear2_gain=45.0)
        x, y, oz, v = 0.0, 0.0, 90.0, 0.0
        max_a2 = 0.0
        from metacar import VehicleControl
        for f in range(450):
            out = lon.compute(ego_speed=v, dt=dt, speed_limit_mps=10.0)
            vc = VehicleControl(throttle=out.throttle, brake=out.brake, steering=0.0, gear=out.gear)
            x, y, oz, v, a = step_twin2(x, y, oz, v, vc, dt=dt, t=f * dt)
            max_a2 = max(max_a2, abs(a))
        self.assertTrue(lon._in_high_gear)
        self.assertGreaterEqual(v, 9.0)
        self.assertLess(max_a2, 4.5, f"High-speed ACCEL->CRUISE peak |a|={max_a2:.2f} >= 4.5 m/s^2")

    @staticmethod
    def _make_round6_metacar_twin(
        group: int = 2,
        breakaway_th: float | None = None,
        spawn_hold_s: float = 0.10,
        hill_nonlinear: bool = False,
        stay_in_g2_rolling: bool = True,
        tire_scrub: bool = True,
        max_steer_deg: float = 38.0,
        shift_delay_frames: int = 13,
        flywheel_tau: float = 0.075,
    ):
        """Round-6 digital twin calibrated to 24 real MetaCar logs (Group 1/2 breakaway, flywheel lag,
        2nd-gear rolling retention, full-lock lateral tire scrub, and 10.2 deg nonlinear hill)."""
        if breakaway_th is None:
            breakaway_th = 0.0053 if group == 1 else 0.0098
        st = {
            "gear_idx": 1,
            "rev_limited": False,
            "high_th_f": 0,
            "shift_cd": -1,
            "bad_kick_g2": 0,
            "th_pipe": deque([0.0, 0.0], maxlen=2),
            "br_pipe": deque([0.0, 0.0, 0.0], maxlen=3),
            "flywheel_a": 0.0,
            "broken_away": False,
            "spool_frames": 0,
            "max_pos_a": 0.0,
            "max_neg_a": 0.0,
            "max_a": 0.0,
        }

        def step(x: float, y: float, oz: float, v: float, vc, dt: float = 1.0 / 30.0, t: float = 0.0, slope_rad: float = 0.0):
            eff_th = st["th_pipe"][0]
            eff_br = st["br_pipe"][0]
            st["th_pipe"].append(float(vc.throttle))
            st["br_pipe"].append(float(vc.brake))
            yaw = metacar_ori_z_to_yaw(oz)
            a_grav = 9.81 * math.sin(slope_rad)

            if vc.gear == GearMode.PARKING:
                st["flywheel_a"] = 0.0
                v_new = 0.0
                a = (v_new - v) / dt
                v = v_new
                st["broken_away"] = False
            elif vc.gear == GearMode.REVERSE:
                st["flywheel_a"] = 0.0
                a_drv = -200.0 * max(0.0, eff_th - 0.002)
                a_brk = (38.0 * eff_br) if v < -0.02 else ((-38.0 * eff_br) if v > 0.02 else 0.0)
                drag = 0.25 if v < -0.05 else (-0.25 if v > 0.05 else 0.0)
                v_new = v + (a_drv - a_grav + a_brk + drag) * dt
                if v < 0.0 and v_new > 0.0 and eff_br > 0.01 and abs(a_grav) < 38.0 * eff_br:
                    v_new = 0.0
                a = (v_new - v) / dt
                v = v_new
            else:
                if (not st["broken_away"]) and abs(v) < 0.02 and abs(slope_rad) < 0.05:
                    if t < spawn_hold_s or eff_th < breakaway_th:
                        st["spool_frames"] = 0
                        f_idx = int(round(t / dt))
                        if f_idx >= (2 if group == 1 else 5):
                            v_new = -0.002 if (f_idx % 4 == 0) else (0.002 if (f_idx % 4 == 2) else 0.0)
                        else:
                            v_new = 0.0
                        a = (v_new - v) / dt
                        v = v_new
                        return x, y, oz, v, a
                    st["spool_frames"] += 1
                    if st["spool_frames"] >= 3:
                        st["broken_away"] = True

                if (not stay_in_g2_rolling) and v < 3.0 and st["gear_idx"] == 2 and abs(slope_rad) < 0.05:
                    st["gear_idx"] = 1
                    st["rev_limited"] = False
                if abs(v) < 0.02 and eff_br > 0.1:
                    st["gear_idx"] = 1
                    st["broken_away"] = False

                if st["gear_idx"] == 1 and st["rev_limited"]:
                    if eff_th >= 0.985:
                        st["high_th_f"] += 1
                        if st["high_th_f"] >= 2 and st["shift_cd"] < 0:
                            st["shift_cd"] = shift_delay_frames
                    else:
                        st["high_th_f"] = 0
                if st["shift_cd"] > 0:
                    st["shift_cd"] -= 1
                    if st["shift_cd"] == 0:
                        st["gear_idx"] = 2
                        st["rev_limited"] = False
                        st["shift_cd"] = -1
                if st["gear_idx"] == 2 and eff_th >= 0.90:
                    st["bad_kick_g2"] += 1

                if st["gear_idx"] == 1:
                    if v >= 5.03:
                        st["rev_limited"] = True
                    elif v < 4.74:
                        st["rev_limited"] = False
                    if st["rev_limited"]:
                        target_drv = 0.0
                    elif hill_nonlinear and slope_rad > 0.08:
                        b = min(1.0, max(0.0, v) / 2.5)
                        dz = 0.0093 * (1.0 - b) + 0.0032 * b
                        gn = 920.0 * (1.0 - b) + 180.0 * b
                        target_drv = max(0.0, gn * (eff_th - dz))
                    else:
                        g1 = (980.0 if group == 1 else 620.0) if v < 0.75 else (420.0 if v < 1.8 else 155.0)
                        target_drv = g1 * max(0.0, eff_th - (0.0010 if v < 0.8 else 0.0))
                else:
                    g2 = 12.0 if v < 2.5 else 36.0
                    target_drv = g2 * eff_th

                alpha_fw = dt / (flywheel_tau + dt)
                st["flywheel_a"] += alpha_fw * (target_drv - st["flywheel_a"])
                a_drv = st["flywheel_a"]
                a_brk = (38.0 * eff_br) if v > 0.02 else ((-38.0 * eff_br) if v < -0.02 else 0.0)
                drag = (0.26 + 0.004 * v * v) if v > 0.05 else (-0.26 if v < -0.05 else 0.0)
                scrub = (0.34 * v * v * (abs(vc.steering) ** 7.0)) if (tire_scrub and v > 0.5) else 0.0
                v_new = v + (a_drv - a_grav - a_brk - drag - scrub) * dt
                if v > 0.0 and v_new < 0.0 and eff_br > 0.01 and abs(a_grav) < 38.0 * eff_br:
                    v_new = 0.0
                a = (v_new - v) / dt
                v = v_new

            st["max_a"] = max(st["max_a"], abs(a))
            st["max_pos_a"] = max(st["max_pos_a"], a)
            st["max_neg_a"] = min(st["max_neg_a"], a)
            wb, hwb = 2.85, 1.425
            rx, ry = x - hwb * math.cos(yaw), y - hwb * math.sin(yaw)
            delta = -float(vc.steering) * math.radians(max_steer_deg)
            yn = yaw + (v / wb) * math.tan(delta) * dt
            rxn, ryn = rx + v * math.cos(yaw) * dt, ry + v * math.sin(yaw) * dt
            return rxn + hwb * math.cos(yn), ryn + hwb * math.sin(yn), (-math.degrees(yn)) % 360.0, v, a

        return step, st

    def test_round6_metacar_group1_and_group2_launch_no_throttle_surge(self) -> None:
        """Reproduces Round-5 Group-1 (+5.7 m/s^2) and Group-2 (+7.5..+10.5 m/s^2) launch throttle surge."""
        from metacar import VehicleControl

        dt = 1.0 / 30.0
        for grp, bth, hold_s in ((1, 0.0051, 0.10), (1, 0.0055, 0.10), (2, 0.0098, 0.85), (2, 0.0110, 1.10)):
            cfg = CoreConfig()
            lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
            step, st = self._make_round6_metacar_twin(group=grp, breakaway_th=bth, spawn_hold_s=hold_s)
            x, y, oz, v = 0.0, 0.0, 90.0, 0.0
            max_standstill_th = 0.0
            for f in range(420):
                out = lon.compute(ego_speed=v, dt=dt, speed_limit_mps=60.0 / 3.6)
                if v < 0.05:
                    max_standstill_th = max(max_standstill_th, out.throttle)
                vc = VehicleControl(throttle=out.throttle, brake=out.brake, steering=0.0, gear=out.gear)
                x, y, oz, v, _ = step(x, y, oz, v, vc, dt=dt, t=f * dt)
            self.assertLess(max_standstill_th, 0.015, f"[G{grp} bth={bth}] Launch revved throttle to {max_standstill_th:.4f}")
            self.assertEqual(st["gear_idx"], 2, f"[G{grp} bth={bth}] Did not upshift to 2nd gear")
            self.assertEqual(st["bad_kick_g2"], 0, f"[G{grp} bth={bth}] Fired kickdown into 2nd gear")
            self.assertGreaterEqual(v, 14.5, f"[G{grp} bth={bth}] Stalled post-launch: v={v:.2f}")
            self.assertLess(st["max_a"], 4.5, f"[G{grp} bth={bth}] Peak |a|={st['max_a']:.2f} >= 4.5 m/s^2")

    def test_round6_slope_bay_direct_f1183_pullup_with_degraded_tc_scale_e24(self) -> None:
        """Reproduces Round-5 SlopeBayParkingController f=1183 failure pose on 10.2 deg nonlinear hill."""
        slope_deg = 10.2
        slope_rad = math.radians(slope_deg)
        lane_out = _make_lane("6", x=-10.1, y_start=60.0, y_end=-60.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        lane_in = _make_lane("7", x=-6.3, y_start=60.0, y_end=-60.0, width=3.9, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        road = RoadInfo.model_construct(id="3", begin_pos=Vector2(-8.2, 60.0), end_pos=Vector2(-8.2, -60.0), stop_line=[], lanes=[lane_out, lane_in])
        ys_rt = np.linspace(35.0, -2.88, 42)
        route = [Vector3(-6.35 if y > 2.0 else -10.05, float(y), float(max(0.0, 14.0 - y) * math.tan(math.radians(2.3)))) for y in ys_rt]
        static = SceneStaticData.model_construct(
            roads=[road], route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="斜坡泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs_sb = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, z=4.6, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, z=2.3, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-10.09, y=-2.84, z=3.5, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        ctrl = SlopeBayParkingController()
        ctrl.on_start(static)
        dt = 1.0 / 30.0
        # Activate parking, then place vehicle at exact f=1183 pose with degraded _tc_1st_gain_scale=0.72
        ctrl.step(_make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.8, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0), [], dt=dt)
        ctrl.parking.phase = ParkingPhase.STRAIGHTEN
        ctrl.parking._pullup_mode = True
        ctrl.parking.lon._high_torque_1st_gear = True
        ctrl.parking.lon._high_gain_brake = True
        ctrl.parking.lon._tc_1st_gain_scale = 0.72

        step, st = self._make_round6_metacar_twin(group=2, hill_nonlinear=True, max_steer_deg=38.0)
        st["broken_away"] = True
        x, y, oz, v = -9.92, -2.17, 84.7, -0.06
        for f in range(420):
            vc = ctrl.step(_make_msg(x, y, z=3.4, ori_z_deg=oz, ori_y_deg=349.8, speed=v, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=40.0 + f * dt), [], dt=dt)
            x, y, oz, v, _ = step(x, y, oz, v, vc, dt=dt, t=40.0 + f * dt, slope_rad=slope_rad)
            if ctrl.parking.phase == ParkingPhase.DONE:
                break
        self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, "Failed to pull up uphill from f=1183 pose")
        self.assertLessEqual(math.hypot(x - (-10.09), y - (-2.84)), 0.22)
        self.assertLessEqual(abs(oz - 90.0), 4.0)
        self.assertLess(st["max_a"], 4.5, f"Direct f=1183 pull-up peak |a|={st['max_a']:.2f} >= 4.5 m/s^2")

    def test_round6_polygonal_turning_chord_curvature_and_2nd_gear_rolling_e07_e08_e13(self) -> None:
        """Verifies chord curvature eliminates polygonal StaticRoute kinks and turning scenes finish briskly with |a| < 4.5."""
        # 1) Pure mathematical check: chord curvature on noisy R=20m polygonal arc (~1.2m spacing) stays near 0.05 rad/m
        rng = np.random.default_rng(7)
        r_arc = 20.0
        th = np.linspace(0.0, math.pi, 55)
        pts = np.column_stack([r_arc * np.cos(th), r_arc * np.sin(th)])
        pts[1:-1] += rng.uniform(-0.025, 0.025, (len(pts) - 2, 2))
        ref = build_reference_path(pts, spacing=0.35, smooth_window=7, smooth_passes=2)
        mid_k = np.abs(ref.curvatures[12:-12])
        self.assertLess(float(np.max(mid_k)), 0.075, f"Polygonal kink amplified curvature to {float(np.max(mid_k)):.3f} (true=0.050)")
        self.assertGreater(float(np.mean(mid_k)), 0.040)

        # 2) Build synthetic polygonal S-turn (e07), circular turn (e08), and roundabout (e13) routes
        def make_noisy_route(xy: np.ndarray, seed: int) -> list[Vector3]:
            rr = np.random.default_rng(seed)
            out = xy.copy()
            out[1:-1] += rr.uniform(-0.025, 0.025, (len(out) - 2, 2))
            return [Vector3(float(px), float(py), 0.0) for px, py in out]

        # e07: 150m S-bend (R~16m)
        s_e07 = np.linspace(0.0, 150.0, 126)
        xy_e07 = np.column_stack([8.0 * np.sin(2.0 * math.pi * s_e07 / 80.0), -s_e07])
        # e08: 220m circular curve (R=24m, ~1.5 loops/arc)
        ang_e08 = np.linspace(0.0, 220.0 / 24.0, 184)
        xy_e08 = np.column_stack([24.0 * (np.cos(ang_e08) - 1.0), -24.0 * np.sin(ang_e08)])
        # e13: approach straight (-y) -> 270-deg R=18m roundabout arc -> tangent exit (-x) (~160m)
        t_app = np.linspace(0.0, 35.0, 30)
        p_app = np.column_stack([np.zeros_like(t_app), -t_app])
        a_rb = np.linspace(math.pi, 2.5 * math.pi, 72)[1:]
        p_rb = np.column_stack([18.0 + 18.0 * np.cos(a_rb), -35.0 + 18.0 * np.sin(a_rb)])
        t_ex = np.linspace(1.2, 40.0, 33)
        p_ex = np.column_stack([18.0 - t_ex, np.full_like(t_ex, -17.0)])
        xy_e13 = np.vstack([p_app, p_rb, p_ex])

        dt = 1.0 / 30.0
        cases = [
            ("e07", ContinuousTurnController, xy_e07, 1, 42.0),
            ("e08", CircularTurnController, xy_e08, 1, 55.0),
            ("e13", RoundaboutController, xy_e13, 2, 58.0),
        ]
        for tag, cls, xy, grp, max_t in cases:
            route = make_noisy_route(xy, seed=42)
            static = SceneStaticData.model_construct(
                roads=[], route=route,
                sub_scenes=[SubSceneInfo.model_construct(name=tag, start_point=route[0], end_point=route[-1])],
                vla_extension=None,
            )
            ctrl = cls()
            ctrl.on_start(static)
            step, st = self._make_round6_metacar_twin(group=grp, stay_in_g2_rolling=True, tire_scrub=True)
            dx0 = float(route[1].x - route[0].x)
            dy0 = float(route[1].y - route[0].y)
            oz = (-math.degrees(math.atan2(dy0, dx0))) % 360.0
            x, y, v = float(route[0].x), float(route[0].y), 0.0
            done_t = -1.0
            for f in range(2400):
                vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, end_point=(route[-1].x, route[-1].y, 0.0), used_time=f * dt), [], dt=dt)
                x, y, oz, v, _ = step(x, y, oz, v, vc, dt=dt, t=f * dt)
                rp = ctrl.ref_path
                if rp is not None and rp.project(x, y).s >= rp.total_length - 2.0:
                    done_t = f * dt
                    break
            self.assertGreater(done_t, 0.0, f"[{tag}] Timed out without finishing route")
            self.assertLess(done_t, max_t, f"[{tag}] Too slow: {done_t:.1f}s >= {max_t:.1f}s")
            self.assertEqual(st["bad_kick_g2"], 0, f"[{tag}] Fired kickdown into 2nd gear!")
            self.assertLess(st["max_a"], 4.5, f"[{tag}] Peak |a|={st['max_a']:.2f} >= 4.5 m/s^2")

    def test_round6_left_overtake_return_speed_no_endpoint_overshoot_e14(self) -> None:
        """Reproduces Round-5 LeftOvertakeController return overspeed (12.84 m/s -> wall crash)."""
        lane_r = _make_lane("2", x=-6.0, y_start=250.0, y_end=-250.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_lane_id="3")
        lane_l = _make_lane("3", x=-2.2, y_start=250.0, y_end=-250.0, width=3.8, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE, right_lane_id="2")
        road = RoadInfo.model_construct(id="1", begin_pos=Vector2(-3.8, 250), end_pos=Vector2(-3.8, -250), stop_line=[], lanes=[lane_r, lane_l])
        route = [Vector3(-6.0, float(y), 0.0) for y in np.linspace(-2.07, -81.03, 80)]
        static = SceneStaticData.model_construct(
            roads=[road], route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="左侧车道超车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        dt = 1.0 / 30.0
        for lead_v, hold_s in ((2.95, 0.10), (3.03, 0.85)):
            ctrl = LeftOvertakeController()
            ctrl.on_start(static)
            step, st = self._make_round6_metacar_twin(group=1, spawn_hold_s=hold_s, tire_scrub=True)
            x, y, oz, v = -6.0, -2.07, 90.0, 0.0
            lead_y = -29.09
            min_end_d = 999.0
            for f in range(900):
                obs = [_make_obs(-344300, ObstacleType.CAR, x=-6.0, y=lead_y, ori_z_deg=90.0, vx=lead_v, vy=0.0, length=4.0, width=1.8)]
                vc = ctrl.step(_make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs, end_point=(-6.0, -81.03, 0.0), used_time=f * dt), [], dt=dt)
                x, y, oz, v, _ = step(x, y, oz, v, vc, dt=dt, t=f * dt)
                lead_y -= lead_v * dt
                min_end_d = min(min_end_d, math.hypot(x - (-6.0), y - (-81.03)))
                if y <= -81.03:
                    break
            self.assertEqual(ctrl.state, OvertakeState.POST_OVERTAKE, f"[v={lead_v}] Did not complete return before endpoint")
            self.assertTrue(ctrl._completed_pass, f"[v={lead_v}] Did not pass slow lead car")
            self.assertLessEqual(min_end_d, 0.25, f"[v={lead_v}] Missed finish point: min_end_d={min_end_d:.2f}m")
            self.assertLessEqual(v, 9.0, f"[v={lead_v}] Return/exit speed too high: {v:.2f} m/s")
            self.assertEqual(st["bad_kick_g2"], 0, f"[v={lead_v}] Fired kickdown into 2nd gear!")
            self.assertLess(st["max_a"], 4.5, f"[v={lead_v}] Peak |a|={st['max_a']:.2f} >= 4.5 m/s^2")

    def test_round7_clutch_bite_low_revlimit_stm_and_cornering_cbc(self) -> None:
        """Reproduces Round-6 real MetaCar logs vs git HEAD (bdf396f):
        1) 1st-gear clutch re-engagement bite (Stop f=57..58, LaneChange f=76..77, UTurn f=78..79)
        2) Low rev-limit (4.90 m/s) CircularTurn/UTurn 1->2 upshift without 4.78 m/s deadlock
        3) High-speed cornering braking (LeftOvertake f=385 st=0.65) guarded by ABS + CBC.
        """
        from metacar import VehicleControl

        dt = 1.0 / 30.0
        # 1) Clutch re-engagement bite + low rev-limit 4.90 m/s upshift
        for grp, bth, hold_s, rev_v in ((1, 0.0053, 0.10, 4.90), (2, 0.0098, 0.85, 4.96)):
            cfg = CoreConfig()
            lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
            th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
            v = 0.0
            gear_idx = 1
            rev_lim = False
            high_th_f = 0
            shift_cd = -1
            broken_away = False
            spool_f = 0
            fw_a = 0.0
            disengaged = True
            re_spool = 0
            bite = 1.0
            bad_g2 = 0
            max_a = 0.0
            for f in range(420):
                st_cmd = -0.15 if (grp == 1 and f > 90) else 0.0
                out = lon.compute(ego_speed=v, dt=dt, speed_limit_mps=12.0, steering_cmd=st_cmd)
                eff_th = th_pipe[0]
                th_pipe.append(float(out.throttle))
                t = f * dt
                if (not broken_away) and abs(v) < 0.02:
                    if t < hold_s or eff_th < bth:
                        spool_f = 0
                        v_new = (-0.002 if f % 4 == 0 else (0.002 if f % 4 == 2 else 0.0)) if f >= (2 if grp == 1 else 5) else 0.0
                        max_a = max(max_a, abs((v_new - v) / dt))
                        v = v_new
                        continue
                    spool_f += 1
                    if spool_f >= 3:
                        broken_away = True
                        disengaged = False
                if gear_idx == 1 and rev_lim:
                    if eff_th >= 0.985:
                        high_th_f += 1
                        if high_th_f >= 2 and shift_cd < 0:
                            shift_cd = 14
                    else:
                        high_th_f = 0
                if shift_cd > 0:
                    shift_cd -= 1
                    if shift_cd == 0:
                        gear_idx = 2
                        rev_lim = False
                        shift_cd = -1
                if gear_idx == 2 and eff_th >= 0.90:
                    bad_g2 += 1
                if gear_idx == 1:
                    if v >= rev_v:
                        rev_lim = True
                    elif v < 4.74:
                        rev_lim = False
                    if rev_lim:
                        tgt_drv = 0.0
                    else:
                        if eff_th <= 0.0005 and v > 0.3:
                            disengaged = True
                            re_spool = 0
                        g1_low = 1050.0 if grp == 1 else 620.0
                        g1 = g1_low if v < 0.75 else (680.0 if v < 1.35 else (560.0 if v < 2.35 else (440.0 if v < 3.4 else 160.0)))
                        if disengaged and v > 0.3:
                            if eff_th >= 0.0035:
                                re_spool += 1
                                if re_spool < 4:
                                    tgt_drv = 0.0
                                else:
                                    disengaged = False
                                    bite = 1.45
                                    tgt_drv = bite * g1 * max(0.0, eff_th - 0.0010)
                            else:
                                tgt_drv = 0.0
                        else:
                            bite = max(1.0, bite - 0.25)
                            tgt_drv = bite * g1 * max(0.0, eff_th - (0.0010 if v < 1.5 else 0.0))
                else:
                    tgt_drv = 36.0 * eff_th
                fw_a += (dt / (0.072 + dt)) * (tgt_drv - fw_a)
                drag = (0.28 + 0.004 * v * v) if v > 0.05 else 0.0
                scrub = (0.36 * v * v * (abs(st_cmd) ** 5.5)) if v > 0.5 else 0.0
                a = fw_a - drag - scrub
                v = max(0.0, v + a * dt)
                max_a = max(max_a, abs(a))
            self.assertEqual(gear_idx, 2, f"[G{grp} rev={rev_v}] Stuck in 1st gear at v={v:.2f}")
            self.assertEqual(bad_g2, 0, f"[G{grp} rev={rev_v}] Fired kickdown into 2nd gear!")
            self.assertLess(max_a, 4.5, f"[G{grp} rev={rev_v}] Clutch-bite peak |a|={max_a:.2f} >= 4.5 m/s^2")

        # 2) Cornering ABS + CBC (LeftOvertake f=338..387: 10.9 -> 6.5 m/s while steering -> 0.68)
        cfg_c = CoreConfig()
        lon_c = LongitudinalController(cfg_c.vehicle, cfg_c.longitudinal)
        lon_c._high_torque_1st_gear = True
        lon_c._high_gain_brake = True
        lon_c._in_high_gear = True
        lon_c._ever_in_high_gear = True
        br_pipe: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)
        v = 10.9
        max_decel = 0.0
        for f in range(120):
            st_cmd = 0.0 if f < 18 else min(0.68, (f - 18) * 0.028)
            out = lon_c.compute(ego_speed=v, dt=dt, speed_limit_mps=6.5, steering_cmd=st_cmd)
            eff_br = br_pipe[0]
            br_pipe.append(float(out.brake))
            drag = 0.28 + 0.004 * v * v
            scrub = 0.36 * v * v * (abs(st_cmd) ** 5.5)
            a = -(48.0 * eff_br + drag + scrub)
            v = max(0.0, v + a * dt)
            max_decel = max(max_decel, -a)
        self.assertLess(max_decel, 4.5, f"Cornering ABS+CBC peak decel={max_decel:.2f} >= 4.5 m/s^2")
        self.assertLessEqual(v, 6.8, f"Cornering ABS+CBC failed to slow down: v={v:.2f}")

    def test_round8_parallel_parking_approach_lon_handoff_no_spike_e22(self) -> None:
        """Reproduces Round-7 ParallelParkingController f=204->212 (+6.11 m/s^2) handoff spike."""
        lane22 = _make_lane("22", -5.5, 60.0, -60.0, 3.5, LineType.DASH_LINE, LineType.DASH_LINE)
        lane23 = _make_lane("23", -1.9, 60.0, -60.0, 3.8, LineType.MIDDLE_LINE, LineType.DASH_LINE)
        lane24 = _make_lane("24", -9.2, 60.0, -60.0, 3.5, LineType.DASH_LINE, LineType.SIDE_LINE)
        road = RoadInfo.model_construct(id="11", lanes=[lane22, lane23, lane24])
        ys = np.linspace(30.0, -2.79, 34)
        xs = np.linspace(-6.35, -10.08, 34)
        route = [Vector3(float(xx), float(yy), 0.0) for xx, yy in zip(xs, ys)]
        static = SceneStaticData.model_construct(
            roads=[road],
            route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="平行车道泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-9.78, y=-2.84, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        ctrl = ParallelParkingController()
        ctrl.on_start(static)
        # Simulate exact f=203->204 handoff at v=2.10 m/s after approach lon identified MetaCar plant
        ctrl.lon._high_torque_1st_gear = True
        ctrl.lon._high_gain_brake = True
        step, st = self._make_round6_metacar_twin(group=2, spawn_hold_s=0.0, max_steer_deg=38.0)
        st["broken_away"] = True
        dt = 1.0 / 30.0
        x, y, oz, v = -6.87, 25.00, 96.2, 2.10
        max_th_handoff = 0.0
        for f in range(1200):
            vc = ctrl.step(
                _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs, end_point=(-10.08, -2.79, 0.0), used_time=6.8 + f * dt),
                [],
                dt=dt,
            )
            if f < 20:
                max_th_handoff = max(max_th_handoff, float(vc.throttle))
            x, y, oz, v, _ = step(x, y, oz, v, vc, dt=dt, t=6.8 + f * dt)
            if ctrl._parking_active and ctrl.parking.phase == ParkingPhase.DONE:
                break
        self.assertTrue(ctrl.parking.lon._high_torque_1st_gear, "e22 failed to inherit approach_lon identification!")
        self.assertLess(max_th_handoff, 0.015, f"e22 handoff spiked throttle to {max_th_handoff:.4f} (old bug: 0.044)!")
        self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, "e22 did not complete parallel parking")
        self.assertLessEqual(math.hypot(x - (-9.78), y - (-2.84)), 0.18)
        self.assertLess(st["max_a"], 4.5, f"e22 MetaCar peak |a|={st['max_a']:.2f} >= 4.5 m/s^2")

    def test_round8_slope_bay_neutral_hill_hold_and_deadzone_pullup_e24(self) -> None:
        """Reproduces Round-7 SlopeBayParkingController f=1110..1251 (10-frame NEUTRAL rollback + deadzone bounce)."""
        slope_deg = 10.4
        slope_rad = math.radians(slope_deg)
        lane_out = _make_lane("6", x=-10.1, y_start=60.0, y_end=-60.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        lane_in = _make_lane("7", x=-6.3, y_start=60.0, y_end=-60.0, width=3.9, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        road = RoadInfo.model_construct(id="3", begin_pos=Vector2(-8.2, 60.0), end_pos=Vector2(-8.2, -60.0), stop_line=[], lanes=[lane_out, lane_in])
        ys_rt = np.linspace(35.0, -2.88, 42)
        route = [
            Vector3(-6.35 if yy > 2.0 else -10.05, float(yy), float(max(0.0, 14.0 - yy) * math.tan(math.radians(2.3))))
            for yy in ys_rt
        ]
        static = SceneStaticData.model_construct(
            roads=[road],
            route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="斜坡泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs_sb = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, z=4.6, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, z=2.3, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-10.09, y=-2.84, z=3.5, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        dt = 1.0 / 30.0
        for tc_scale in (1.0, 0.72):
            ctrl = SlopeBayParkingController()
            ctrl.on_start(static)
            ctrl.step(
                _make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.6, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0),
                [],
                dt=dt,
            )
            ctrl.parking.phase = ParkingPhase.STRAIGHTEN
            ctrl.parking._pullup_mode = True
            ctrl.parking.lon._high_torque_1st_gear = True
            ctrl.parking.lon._high_gain_brake = True
            ctrl.parking.lon._tc_1st_gain_scale = tc_scale

            x, y, oz, v = -9.94, -2.16, 84.9, 0.010
            act_gear = GearMode.PARKING
            neutral_rem = 0
            th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
            br_pipe: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)
            fw_a = 0.0
            spool = 0
            max_a = 0.0
            for f in range(550):
                msg = _make_msg(x, y, z=3.4, ori_z_deg=oz, ori_y_deg=349.6, speed=v, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=37.0 + f * dt)
                msg.main_vehicle.gear = act_gear
                vc = ctrl.step(msg, [], dt=dt)
                if act_gear == GearMode.PARKING and vc.gear == GearMode.DRIVE:
                    act_gear = GearMode.NEUTRAL
                    neutral_rem = 10
                elif act_gear == GearMode.NEUTRAL:
                    neutral_rem -= 1
                    if neutral_rem <= 0:
                        act_gear = GearMode.DRIVE
                elif vc.gear == GearMode.PARKING:
                    act_gear = GearMode.PARKING

                eff_th = th_pipe[0]
                eff_br = br_pipe[0]
                th_pipe.append(float(vc.throttle))
                br_pipe.append(float(vc.brake))
                a_g = 9.81 * math.sin(slope_rad)
                if act_gear == GearMode.PARKING:
                    a = -v / dt
                    v = 0.0
                    fw_a = 0.0
                elif act_gear == GearMode.NEUTRAL:
                    a_brk = (38.0 * eff_br) if v < -0.01 else ((-38.0 * eff_br) if v > 0.01 else 0.0)
                    if abs(v) <= 0.03 and 38.0 * eff_br >= a_g:
                        v_n = 0.0
                    else:
                        v_n = v + (-a_g + a_brk) * dt
                        if v < 0.0 < v_n and 38.0 * eff_br > a_g:
                            v_n = 0.0
                    a = (v_n - v) / dt
                    v = v_n
                else:
                    if eff_th < 0.010:
                        spool = 0
                        tgt = 0.0
                    elif eff_th < 0.0135:
                        spool = min(spool + 1, 3)
                        tgt = 250.0 * (eff_th - 0.0095)
                    else:
                        spool += 1
                        slip_m = 1.0 + max(0.0, -v) * 1.4
                        tgt = (1200.0 * (eff_th - 0.0102) * slip_m) if spool >= 4 else 250.0 * (eff_th - 0.0095)
                    fw_a += (dt / (0.075 + dt)) * (tgt - fw_a)
                    a_brk = (38.0 * eff_br) if v < -0.01 else ((-38.0 * eff_br) if v > 0.01 else 0.0)
                    v_n = v + (fw_a - a_g + a_brk) * dt
                    a = (v_n - v) / dt
                    v = v_n
                max_a = max(max_a, abs(a))
                yaw = metacar_ori_z_to_yaw(oz)
                rx, ry = x - 1.425 * math.cos(yaw), y - 1.425 * math.sin(yaw)
                yn = yaw + (v / 2.85) * math.tan(-float(vc.steering) * math.radians(38.0)) * dt
                x, y = rx + v * math.cos(yaw) * dt + 1.425 * math.cos(yn), ry + v * math.sin(yaw) * dt + 1.425 * math.sin(yn)
                oz = (-math.degrees(yn)) % 360.0
                if ctrl.parking.phase == ParkingPhase.DONE:
                    break
            self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"[tc={tc_scale}] e24 pull-up did not finish!")
            self.assertLessEqual(math.hypot(x - (-10.09), y - (-2.84)), 0.18, f"[tc={tc_scale}] endD too large")
            self.assertLessEqual(abs(oz - 90.0), 3.0, f"[tc={tc_scale}] heading crooked: oz={oz:.1f}")
            self.assertLess(max_a, 4.5, f"[tc={tc_scale}] e24 NEUTRAL+deadzone peak |a|={max_a:.2f} >= 4.5 m/s^2")

    def test_round8_green_no_entry_post_stop_relaunch_no_limit_cycle_e25(self) -> None:
        """Reproduces Round-7 GreenNoEntryController f=491..2768 post-red-light 0.02<->0.15 m/s re-launch stall."""
        rt = [Vector3(-5.59, float(yy), 0.0) for yy in np.linspace(39.27, -29.73, 70)]
        static = SceneStaticData.model_construct(
            roads=[],
            route=rt,
            sub_scenes=[SubSceneInfo.model_construct(name="绿灯禁行", start_point=rt[0], end_point=rt[-1])],
            vla_extension=None,
        )

        def _make_tl(s_state, s_rem):
            tl1 = TrafficLightInfo.model_construct(
                id="0", road_id="1", position=Vector3(-9.67, -20.22, 0.0),
                left_state=TrafficLightState.RED, left_remaining_time=16.0,
                straight_state=s_state, straight_remaining_time=s_rem,
                right_state=TrafficLightState.RED, right_remaining_time=16.0,
            )
            tl4 = TrafficLightInfo.model_construct(
                id="1", road_id="4", position=Vector3(9.67, 20.22, 0.0),
                left_state=TrafficLightState.RED, left_remaining_time=16.0,
                straight_state=s_state, straight_remaining_time=s_rem,
                right_state=TrafficLightState.RED, right_remaining_time=16.0,
            )
            tl3 = TrafficLightInfo.model_construct(
                id="2", road_id="3", position=Vector3(-20.23, 9.67, 0.0),
                left_state=TrafficLightState.RED, left_remaining_time=16.0,
                straight_state=TrafficLightState.RED, straight_remaining_time=16.0,
                right_state=TrafficLightState.RED, right_remaining_time=16.0,
            )
            tl6 = TrafficLightInfo.model_construct(
                id="3", road_id="6", position=Vector3(20.23, -9.67, 0.0),
                left_state=TrafficLightState.RED, left_remaining_time=16.0,
                straight_state=TrafficLightState.RED, straight_remaining_time=16.0,
                right_state=TrafficLightState.RED, right_remaining_time=16.0,
            )
            return [TrafficLightGroupInfo.model_construct(id="0", traffic_lights=[tl1, tl4, tl3, tl6])]

        gantries = [
            _make_obs(-1, ObstacleType.STATIC, x=-20.23, y=9.67, ori_z_deg=90.0, length=0.4, width=10.6),
            _make_obs(-1, ObstacleType.STATIC, x=9.67, y=20.22, ori_z_deg=180.0, length=10.6, width=0.4),
        ]
        dt = 1.0 / 30.0
        # Test BOTH real Group-2 slow-spool re-launch (GreenNoEntry f=491..560) AND Group-1 high-gain re-launch!
        for tag, grp, hold_s, slow_relaunch in (("G2_real_relaunch", 2, 0.85, True), ("G1_highgain_relaunch", 1, 0.10, False)):
            ctrl = GreenNoEntryController()
            ctrl.on_start(static)
            step, st = self._make_round6_metacar_twin(group=grp, spawn_hold_s=hold_s)
            x, y, oz, v = -5.59, 39.27, 90.0, 0.0
            min_y_red = 999.0
            cross_after_green = -1.0
            exit_box_after_green = -1.0
            had_park = False
            spool_rl = 0
            fw_rl = 0.0
            max_a = 0.0
            for f in range(1200):
                t = f * dt
                if t < 5.9:
                    tlg = _make_tl(TrafficLightState.GREEN, 5.9 - t)
                    obs_l = gantries + [_make_obs(50, ObstacleType.CAR, x=-5.59, y=-15.0, ori_z_deg=90.0, length=4.5, width=1.9)]
                elif t < 15.9:
                    tlg = _make_tl(TrafficLightState.RED, 15.9 - t)
                    obs_l = gantries
                elif t < 25.9:
                    tlg = _make_tl(TrafficLightState.GREEN, 25.9 - t)
                    obs_l = gantries
                else:
                    tlg = _make_tl(TrafficLightState.RED, 35.9 - t)
                    obs_l = gantries
                vc = ctrl.step(
                    _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs_l, end_point=(-5.59, -29.73, 0.0), used_time=t, traffic_light_groups=tlg),
                    [],
                    dt=dt,
                )
                if vc.gear == GearMode.PARKING:
                    had_park = True
                    spool_rl = 0
                    fw_rl = 0.0
                if slow_relaunch and had_park and vc.gear == GearMode.DRIVE and v < 0.70:
                    eff_th = st["th_pipe"][0]
                    eff_br = st["br_pipe"][0]
                    st["th_pipe"].append(float(vc.throttle))
                    st["br_pipe"].append(float(vc.brake))
                    if eff_th <= 0.0005:
                        spool_rl = 0
                        tgt = 0.0
                    elif eff_th <= 0.0042:
                        spool_rl += 1
                        tgt = (220.0 * eff_th) if spool_rl >= 15 else 0.0
                    else:
                        spool_rl += 4
                        tgt = (580.0 * (eff_th - 0.0025)) if spool_rl >= 6 else 0.0
                    fw_rl += (dt / (0.08 + dt)) * (tgt - fw_rl)
                    drag = 0.27 if v > 0.01 else 0.0
                    a_brk = (38.0 * eff_br) if v > 0.02 else 0.0
                    v_n = max(0.0, v + (fw_rl - a_brk - drag) * dt)
                    a = (v_n - v) / dt
                    v = v_n
                    y -= v * dt
                    st["broken_away"] = v >= 0.65
                    st["flywheel_a"] = fw_rl
                else:
                    x, y, oz, v, a = step(x, y, oz, v, vc, dt=dt, t=t)
                max_a = max(max_a, abs(a))
                if t < 15.85:
                    min_y_red = min(min_y_red, y)
                if cross_after_green < 0.0 and y < 20.0:
                    cross_after_green = t - 15.9
                if exit_box_after_green < 0.0 and y < -22.5:
                    exit_box_after_green = t - 15.9
                if y <= -29.0:
                    break
            self.assertGreater(min_y_red, 20.0, f"[{tag}] Entered blocked/red intersection! min_y={min_y_red:.2f}")
            self.assertGreater(cross_after_green, 0.0, f"[{tag}] Stalled forever at green light! y={y:.2f}")
            self.assertLess(cross_after_green, 4.0, f"[{tag}] Re-launch too slow: crossed after {cross_after_green:.2f}s of green")
            self.assertGreater(exit_box_after_green, 0.0, f"[{tag}] Did not exit intersection box y<-22.5")
            self.assertLess(exit_box_after_green, 9.5, f"[{tag}] Caught by RED inside intersection! exit={exit_box_after_green:.2f}s >= 9.5s")
            self.assertLessEqual(y, -28.5, f"[{tag}] Did not reach endpoint! y={y:.2f}")
            self.assertEqual(st["bad_kick_g2"], 0, f"[{tag}] Fired kickdown into 2nd gear!")
            self.assertLess(max_a, 4.5, f"[{tag}] Peak |a|={max_a:.2f} >= 4.5 m/s^2")

    def test_round9_slope_bay_result_oriented_slot_lock_and_no_015_spike_e24(self) -> None:
        """Verifies Round-9 e24 locks PARKING immediately when all 4 corners enter the real 5.5x2.5 slot and never commands th>=0.0145."""
        slope_rad = math.radians(10.4)
        lane_out = _make_lane("6", x=-10.1, y_start=60.0, y_end=-60.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        lane_in = _make_lane("7", x=-6.3, y_start=60.0, y_end=-60.0, width=3.9, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        road = RoadInfo.model_construct(id="3", begin_pos=Vector2(-8.2, 60.0), end_pos=Vector2(-8.2, -60.0), stop_line=[], lanes=[lane_out, lane_in])
        ys_rt = np.linspace(35.0, -2.88, 42)
        route = [Vector3(-6.35 if yy > 2.0 else -10.05, float(yy), float(max(0.0, 14.0 - yy) * math.tan(math.radians(2.3)))) for yy in ys_rt]
        static = SceneStaticData.model_construct(
            roads=[road],
            route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="斜坡泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs_sb = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, z=4.6, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, z=2.3, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-10.09, y=-2.84, z=3.5, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        dt = 1.0 / 30.0
        # 1) Direct already-inside-slot check: if first reverse already finishes inside 5.5x2.5 slot, lock PARKING immediately without pull-up!
        ctrl_imm = SlopeBayParkingController()
        ctrl_imm.on_start(static)
        ctrl_imm.step(_make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.6, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0), [], dt=dt)
        ctrl_imm.parking.phase = ParkingPhase.STRAIGHTEN
        ctrl_imm.parking._pullup_mode = False
        vc_imm = ctrl_imm.step(_make_msg(-10.05, -2.65, z=3.4, ori_z_deg=89.0, ori_y_deg=349.6, speed=0.05, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=30.0), [], dt=dt)
        self.assertEqual(ctrl_imm.parking.phase, ParkingPhase.HOLD)
        self.assertFalse(ctrl_imm.parking._pullup_mode)
        self.assertEqual(vc_imm.gear, GearMode.PARKING)

        # 2) Real-log-calibrated pull-up (where aTh=0.015 slams +6.0 m/s^2): must cap <= 0.0142, lock inside real 5.5x2.5 bay, and keep |a| < 4.5!
        ctrl = SlopeBayParkingController()
        ctrl.on_start(static)
        ctrl.step(_make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.6, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0), [], dt=dt)
        ctrl.parking.phase = ParkingPhase.STRAIGHTEN
        ctrl.parking._pullup_mode = True
        ctrl.parking.lon._high_torque_1st_gear = True
        ctrl.parking.lon._high_gain_brake = True
        x, y, oz, v = -9.94, -2.15, 85.0, -0.05
        th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
        br_pipe: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)
        fw_a, spool, max_a, max_th = 0.0, 0, 0.0, 0.0
        for f in range(520):
            vc = ctrl.step(_make_msg(x, y, z=3.4, ori_z_deg=oz, ori_y_deg=349.6, speed=v, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=37.0 + f * dt), [], dt=dt)
            max_th = max(max_th, float(vc.throttle))
            eff_th, eff_br = th_pipe[0], br_pipe[0]
            th_pipe.append(round(float(vc.throttle), 3))
            br_pipe.append(float(vc.brake))
            a_g = 9.81 * math.sin(slope_rad)
            if vc.gear == GearMode.PARKING:
                a = -v / dt
                v = 0.0
                fw_a = 0.0
            else:
                if eff_th < 0.0095:
                    spool = 0
                    tgt = 0.0
                else:
                    spool += 1
                    slip_m = 1.0 + max(0.0, -v) * 1.4
                    tgt = (1150.0 * (eff_th - 0.0092) * slip_m) if spool >= 3 else 250.0 * (eff_th - 0.0090)
                fw_a += (dt / (0.07 + dt)) * (tgt - fw_a)
                a_brk = (38.0 * eff_br) if v < -0.01 else ((-38.0 * eff_br) if v > 0.01 else 0.0)
                v_n = v + (fw_a - a_g + a_brk) * dt
                a = (v_n - v) / dt
                v = v_n
            max_a = max(max_a, abs(a))
            yaw = metacar_ori_z_to_yaw(oz)
            rx, ry = x - 1.425 * math.cos(yaw), y - 1.425 * math.sin(yaw)
            yn = yaw + (v / 2.85) * math.tan(-float(vc.steering) * math.radians(38.0)) * dt
            x, y = rx + v * math.cos(yaw) * dt + 1.425 * math.cos(yn), ry + v * math.sin(yaw) * dt + 1.425 * math.sin(yn)
            oz = (-math.degrees(yn)) % 360.0
            if ctrl.parking.phase == ParkingPhase.DONE:
                break
        self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE)
        self.assertTrue(ctrl.parking._slope_slot_latched)
        self.assertLess(max_th, 0.0145, f"Commanded th={max_th:.4f} >= 0.0145 (rounds to 0.015 spike!)")
        self.assertLess(max_a, 4.5, f"Real-calibrated e24 peak |a|={max_a:.2f} >= 4.5 m/s^2")
        self.assertTrue(ctrl.parking._is_ego_inside_slot(x, y, metacar_ori_z_to_yaw(oz), margin_l=0.10, margin_w=0.08))

    def test_round10_slope_bay_real_481x218_rollback_gate_and_early_lock_e24(self) -> None:
        """Reproduces 2026-12-16 18:03 SlopeBayParkingController (ego=4.81x2.18, f=1242 miss, f=1296 +5.94)."""
        slope_rad = math.radians(10.4)
        lane_out = _make_lane("6", x=-10.1, y_start=60.0, y_end=-60.0, width=3.8, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE)
        lane_in = _make_lane("7", x=-6.3, y_start=60.0, y_end=-60.0, width=3.9, left_type=LineType.MIDDLE_LINE, right_type=LineType.DASH_LINE)
        road = RoadInfo.model_construct(id="3", begin_pos=Vector2(-8.2, 60.0), end_pos=Vector2(-8.2, -60.0), stop_line=[], lanes=[lane_out, lane_in])
        ys_rt = np.linspace(35.0, -2.88, 42)
        route = [Vector3(-6.35 if yy > 2.0 else -10.05, float(yy), float(max(0.0, 14.0 - yy) * math.tan(math.radians(2.3)))) for yy in ys_rt]
        static = SceneStaticData.model_construct(
            roads=[road],
            route=route,
            sub_scenes=[SubSceneInfo.model_construct(name="斜坡泊车", start_point=route[0], end_point=route[-1])],
            vla_extension=None,
        )
        obs_sb = [
            _make_obs(-428234, ObstacleType.CAR, x=-9.78, y=-8.97, z=4.6, ori_z_deg=90.0, length=4.0, width=1.7),
            _make_obs(-426240, ObstacleType.CAR, x=-9.78, y=3.79, z=2.3, ori_z_deg=90.0, length=4.0, width=1.8),
            _make_obs(-1, ObstacleType.PARKING_SLOT, x=-10.09, y=-2.84, z=3.5, ori_z_deg=90.0, length=5.5, width=2.5),
        ]
        dt = 1.0 / 30.0

        # 1) Exact real 18:03 f=1242 pose with real 4.81x2.18 ego: must latch immediately & lock PARKING gently at |v|<=0.10!
        ctrl_f = SlopeBayParkingController()
        ctrl_f.on_start(static)
        m_init = _make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.6, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0)
        m_init.main_vehicle.length, m_init.main_vehicle.width = 4.81, 2.18
        ctrl_f.step(m_init, [], dt=dt)
        ctrl_f.parking.phase = ParkingPhase.STRAIGHTEN
        ctrl_f.parking._pullup_mode = True
        ctrl_f.parking.lon._high_torque_1st_gear = True
        ctrl_f.parking.lon._high_gain_brake = True
        m1242 = _make_msg(-10.027, -2.560, z=3.4, ori_z_deg=89.12, ori_y_deg=349.6, speed=0.200, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=41.9)
        m1242.main_vehicle.length, m1242.main_vehicle.width = 4.81, 2.18
        vc1242 = ctrl_f.step(m1242, [], dt=dt)
        self.assertTrue(ctrl_f.parking._slope_slot_latched, "e24 failed to latch real 4.81x2.18 ego at f=1242 inside 5.5x2.5 slot!")
        self.assertEqual(float(vc1242.throttle), 0.0, "e24 must stop climbing immediately upon slot latch!")
        m1244 = _make_msg(-10.028, -2.567, z=3.4, ori_z_deg=89.15, ori_y_deg=349.6, speed=0.066, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=42.0)
        m1244.main_vehicle.length, m1244.main_vehicle.width = 4.81, 2.18
        vc1244 = ctrl_f.step(m1244, [], dt=dt)
        self.assertEqual(ctrl_f.parking.phase, ParkingPhase.HOLD)
        self.assertEqual(vc1244.gear, GearMode.PARKING)

        # 2) Closed-loop 18:03-calibrated 10.4 deg pull-up (0.011..0.013 climbs <=3.84; 0.014 + rollback slams +5.94):
        for neutral_f in (0, 10):
            ctrl = SlopeBayParkingController()
            ctrl.on_start(static)
            m0 = _make_msg(-6.35, 10.0, z=0.7, ori_z_deg=90.0, ori_y_deg=349.6, speed=2.0, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=5.0)
            m0.main_vehicle.length, m0.main_vehicle.width = 4.81, 2.18
            ctrl.step(m0, [], dt=dt)
            ctrl.parking.phase = ParkingPhase.STRAIGHTEN
            ctrl.parking._pullup_mode = True
            ctrl.parking.lon._high_torque_1st_gear = True
            ctrl.parking.lon._high_gain_brake = True
            x, y, oz, v = -9.94, -2.16, 84.95, -0.04
            act_gear = GearMode.PARKING if neutral_f > 0 else GearMode.DRIVE
            nrem = 0
            th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
            br_pipe: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)
            fw_a, spool, max_a, max_th = 0.0, 0, 0.0, 0.0
            for f in range(520):
                msg = _make_msg(x, y, z=3.4, ori_z_deg=oz, ori_y_deg=349.6, speed=v, obstacles=obs_sb, end_point=(-10.05, -2.88, 3.5), used_time=36.9 + f * dt)
                msg.main_vehicle.length, msg.main_vehicle.width, msg.main_vehicle.gear = 4.81, 2.18, act_gear
                vc = ctrl.step(msg, [], dt=dt)
                max_th = max(max_th, float(vc.throttle))
                if act_gear == GearMode.PARKING and vc.gear == GearMode.DRIVE:
                    act_gear = GearMode.NEUTRAL if neutral_f > 0 else GearMode.DRIVE
                    nrem = neutral_f
                elif act_gear == GearMode.NEUTRAL:
                    nrem -= 1
                    if nrem <= 0:
                        act_gear = GearMode.DRIVE
                elif vc.gear == GearMode.PARKING:
                    act_gear = GearMode.PARKING
                eff_th, eff_br = th_pipe[0], br_pipe[0]
                th_pipe.append(round(float(vc.throttle), 3))
                br_pipe.append(float(vc.brake))
                a_g = 9.81 * math.sin(slope_rad)
                if act_gear == GearMode.PARKING:
                    a, v, fw_a = -v / dt, 0.0, 0.0
                elif act_gear == GearMode.NEUTRAL:
                    a_brk = (38.0 * eff_br) if v < -0.01 else ((-38.0 * eff_br) if v > 0.01 else 0.0)
                    v_n = 0.0 if (abs(v) <= 0.03 and 38.0 * eff_br >= a_g) else (v + (-a_g + a_brk) * dt)
                    if v < 0.0 < v_n and 38.0 * eff_br > a_g:
                        v_n = 0.0
                    a, v = (v_n - v) / dt, v_n
                else:
                    if eff_th <= 0.0055:
                        spool, tgt = max(0, spool - 3), 0.0
                    elif eff_th < 0.0095:
                        spool, tgt = max(0, spool - 1), (1.9 if spool >= 5 else 0.0)
                    else:
                        spool = min(spool + 1, 10)
                        if spool < 7:
                            tgt = 0.9 * (spool / 7.0)
                        else:
                            slip_m = 1.0 + 0.95 * max(0.0, -v)
                            tgt = (3.85 + 240.0 * max(0.0, eff_th - 0.010) + 1900.0 * max(0.0, eff_th - 0.0132)) * slip_m
                    fw_a += (dt / (0.075 + dt)) * (tgt - fw_a)
                    a_brk = (38.0 * eff_br) if v < -0.01 else ((-38.0 * eff_br) if v > 0.01 else 0.0)
                    v_n = v + (fw_a - a_g + a_brk) * dt
                    a, v = (v_n - v) / dt, v_n
                max_a = max(max_a, abs(a))
                yaw = metacar_ori_z_to_yaw(oz)
                rx, ry = x - 1.425 * math.cos(yaw), y - 1.425 * math.sin(yaw)
                yn = yaw + (v / 2.85) * math.tan(-float(vc.steering) * math.radians(38.0)) * dt
                x, y = rx + v * math.cos(yaw) * dt + 1.425 * math.cos(yn), ry + v * math.sin(yaw) * dt + 1.425 * math.sin(yn)
                oz = (-math.degrees(yn)) % 360.0
                if ctrl.parking.phase == ParkingPhase.DONE:
                    break
            self.assertEqual(ctrl.parking.phase, ParkingPhase.DONE, f"[N={neutral_f}] e24 4.81x2.18 did not finish!")
            self.assertLess(max_th, 0.0135, f"[N={neutral_f}] Commanded th={max_th:.4f} >= 0.0135 (rounds to 0.014 spike!)")
            self.assertLess(max_a, 4.5, f"[N={neutral_f}] e24 18:03-twin peak |a|={max_a:.2f} >= 4.5 m/s^2")
            self.assertTrue(ctrl.parking._is_ego_inside_slot(x, y, metacar_ori_z_to_yaw(oz), ego_length=4.81, ego_width=2.18, margin_l=0.02, margin_w=0.02))

    def test_round10_green_no_entry_no_rolling_park_neutral_interlock_and_breakaway_cut_e25(self) -> None:
        """Reproduces 2026-12-16 18:04 GreenNoEntryController f=373..397 (+5.61 m/s^2) triple fault."""
        rt = [Vector3(-5.59, float(yy), 0.0) for yy in np.linspace(39.27, -29.73, 70)]
        road0 = RoadInfo.model_construct(
            id="0", begin_pos=Vector2(-3.8, 250.0), end_pos=Vector2(-3.8, 20.0),
            stop_line=[Vector2(0.0, 20.0), Vector2(-8.0, 20.0)],
            lanes=[_make_lane("0", -5.6, 250.0, 20.0, 3.8, LineType.DASH_LINE, LineType.SIDE_LINE)],
        )
        road1 = RoadInfo.model_construct(
            id="1", begin_pos=Vector2(-3.8, -20.0), end_pos=Vector2(-3.8, -250.0),
            stop_line=[Vector2(-8.0, -20.0), Vector2(0.0, -20.0)],
            lanes=[_make_lane("2", -5.6, -20.0, -250.0, 3.8, LineType.DASH_LINE, LineType.SIDE_LINE)],
        )
        static = SceneStaticData.model_construct(
            roads=[road0, road1], route=rt,
            sub_scenes=[SubSceneInfo.model_construct(name="绿灯禁行", start_point=rt[0], end_point=rt[-1])],
            vla_extension=None,
        )

        def _make_tl(s_state, s_rem):
            tl1 = TrafficLightInfo.model_construct(id="0", road_id="1", position=Vector3(-9.67, -20.22, 0.0), left_state=TrafficLightState.RED, left_remaining_time=16.0, straight_state=s_state, straight_remaining_time=s_rem, right_state=TrafficLightState.RED, right_remaining_time=16.0)
            tl4 = TrafficLightInfo.model_construct(id="1", road_id="4", position=Vector3(9.67, 20.22, 0.0), left_state=TrafficLightState.RED, left_remaining_time=16.0, straight_state=s_state, straight_remaining_time=s_rem, right_state=TrafficLightState.RED, right_remaining_time=16.0)
            tl3 = TrafficLightInfo.model_construct(id="2", road_id="3", position=Vector3(-20.23, 9.67, 0.0), left_state=TrafficLightState.RED, left_remaining_time=16.0, straight_state=TrafficLightState.RED, straight_remaining_time=16.0, right_state=TrafficLightState.RED, right_remaining_time=16.0)
            tl6 = TrafficLightInfo.model_construct(id="3", road_id="6", position=Vector3(20.23, -9.67, 0.0), left_state=TrafficLightState.RED, left_remaining_time=16.0, straight_state=TrafficLightState.RED, straight_remaining_time=16.0, right_state=TrafficLightState.RED, right_remaining_time=16.0)
            return [TrafficLightGroupInfo.model_construct(id="0", traffic_lights=[tl1, tl4, tl3, tl6])]

        gantries = [
            _make_obs(-1, ObstacleType.STATIC, x=-20.23, y=9.67, ori_z_deg=90.0, length=0.4, width=10.6),
            _make_obs(-1, ObstacleType.STATIC, x=9.67, y=20.22, ori_z_deg=180.0, length=10.6, width=0.4),
        ]
        dt = 1.0 / 30.0

        # 1) Rolling green-light confirm (exact f=376 state: v=0.097, y=23.68): must NOT slam 1-frame PARKING!
        ctrl_roll = GreenNoEntryController()
        ctrl_roll.on_start(static)
        ctrl_roll._waiting_for_clear = True
        ctrl_roll._clear_confirm_timer = 0.09
        ctrl_roll.lon._high_torque_1st_gear = True
        ctrl_roll.lon._high_gain_brake = True
        m_roll = _make_msg(-5.59, 23.68, ori_z_deg=90.0, speed=0.097, obstacles=gantries, end_point=(-5.59, -29.73, 0.0), used_time=12.5, traffic_light_groups=_make_tl(TrafficLightState.GREEN, 9.9))
        m_roll.main_vehicle.gear = GearMode.DRIVE
        vc_roll = ctrl_roll.step(m_roll, [], dt=dt)
        self.assertEqual(vc_roll.gear, GearMode.DRIVE, "e25 slammed 1-frame PARKING while rolling gently on GREEN!")

        # 2) Full-stop PARKING -> 9-frame NEUTRAL -> DRIVE relaunch with NEUTRAL free-rev & breakaway flywheel surge:
        for case in ("full_stop_1804", "g1_fast"):
            ctrl = GreenNoEntryController()
            ctrl.on_start(static)
            t_g1, t_red_end, t_g2_end = 5.9, 15.9, 25.9
            x, y, oz, v = -5.59, 39.27, 90.0, 0.0
            act_gear, nrem = GearMode.DRIVE, 0
            th_pipe: deque[float] = deque([0.0, 0.0], maxlen=2)
            br_pipe: deque[float] = deque([0.0, 0.0, 0.0], maxlen=3)
            gear_idx, rev_lim, high_th_f, shift_cd, broken_away, spool_f = 1, False, 0, -1, False, 0
            fw_a, neutral_rev, surge_energy, max_a, neutral_max_th = 0.0, 0.0, 0.0, 0.0, 0.0
            min_y_red, exit_225_t, park_c = 999.0, -1.0, 0
            for f in range(1100):
                t = f * dt
                if t < t_g1:
                    tlg = _make_tl(TrafficLightState.GREEN, t_g1 - t)
                    obs_l = gantries + [_make_obs(50, ObstacleType.CAR, x=-5.59, y=-15.0, ori_z_deg=90.0, length=4.5, width=1.9)]
                elif t < t_red_end:
                    tlg = _make_tl(TrafficLightState.RED, t_red_end - t)
                    obs_l = gantries
                elif t < t_g2_end:
                    tlg = _make_tl(TrafficLightState.GREEN, t_g2_end - t)
                    obs_l = gantries
                else:
                    tlg = _make_tl(TrafficLightState.RED, t_g2_end + 10.0 - t)
                    obs_l = gantries
                msg = _make_msg(x, y, ori_z_deg=oz, speed=v, obstacles=obs_l, end_point=(-5.59, -29.73, 0.0), used_time=t, traffic_light_groups=tlg)
                msg.main_vehicle.gear = act_gear
                vc = ctrl.step(msg, [], dt=dt)
                if act_gear == GearMode.NEUTRAL:
                    neutral_max_th = max(neutral_max_th, float(vc.throttle))
                if vc.gear == GearMode.PARKING:
                    park_c += 1
                    act_gear, nrem = GearMode.PARKING, 0
                elif act_gear == GearMode.PARKING and vc.gear == GearMode.DRIVE:
                    act_gear, nrem = GearMode.NEUTRAL, 9
                elif act_gear == GearMode.NEUTRAL:
                    nrem -= 1
                    if nrem <= 0:
                        act_gear = GearMode.DRIVE
                eff_th, eff_br = th_pipe[0], br_pipe[0]
                th_pipe.append(round(float(vc.throttle), 3))
                br_pipe.append(round(float(vc.brake), 3))
                if act_gear == GearMode.PARKING:
                    a, v, fw_a, broken_away, spool_f, neutral_rev, surge_energy, gear_idx = -v / dt, 0.0, 0.0, False, 0, 0.0, 0.0, 1
                elif act_gear == GearMode.NEUTRAL:
                    neutral_rev = min(0.85, neutral_rev + 16.0 * eff_th) if eff_th > 0.002 else max(0.0, neutral_rev - 0.08)
                    v_n = max(0.0, v - 0.25 * dt)
                    a, v = (v_n - v) / dt, v_n
                else:
                    bth = (0.0070 if neutral_rev > 0.15 else 0.0098) if case != "g1_fast" else 0.0052
                    if not broken_away and abs(v) < 0.02:
                        if (t < 0.85 and park_c == 0 and case != "g1_fast") or eff_th < bth:
                            spool_f = 0
                            v_n = (-0.002 if f % 4 == 0 else (0.002 if f % 4 == 2 else 0.0)) if f >= 4 else 0.0
                            a, v = (v_n - v) / dt, v_n
                        else:
                            spool_f += 1
                            if spool_f >= 2:
                                broken_away = True
                                surge_energy = (1.1 + 2.4 * neutral_rev) * (eff_th / 0.008)
                            v_n = v + (0.28 if spool_f == 1 else 0.30) * dt
                            a, v = (v_n - v) / dt, v_n
                    else:
                        if gear_idx == 1 and rev_lim:
                            if eff_th >= 0.985:
                                high_th_f += 1
                                if high_th_f >= 2 and shift_cd < 0:
                                    shift_cd = 13
                            else:
                                high_th_f = 0
                        if shift_cd > 0:
                            shift_cd -= 1
                            if shift_cd == 0:
                                gear_idx, rev_lim, shift_cd = 2, False, -1
                        if gear_idx == 1:
                            if v >= 5.02:
                                rev_lim = True
                            elif v < 4.74:
                                rev_lim = False
                            if rev_lim:
                                tgt = 0.0
                            else:
                                if v < 0.35 and eff_th > 0.002 and vc.throttle > 0.001:
                                    surge_energy = min(7.5, surge_energy + 280.0 * eff_th * (1.0 + 1.2 * neutral_rev))
                                boost = 1.0 + neutral_rev
                                neutral_rev = max(0.0, neutral_rev - 0.06)
                                if v < 0.75:
                                    tgt = (460.0 if case != "g1_fast" else 760.0) * boost * max(0.0, eff_th - 0.0005) + surge_energy
                                elif v < 1.35:
                                    tgt = 520.0 * max(0.0, eff_th - 0.0015) + 0.5 * surge_energy
                                elif v < 2.35:
                                    tgt = 420.0 * max(0.0, eff_th - 0.0015)
                                else:
                                    tgt = 155.0 * eff_th
                                surge_energy *= 0.62
                        else:
                            tgt = 16.0 * eff_th if v < 11.0 else 10.0 * eff_th
                        fw_a += (dt / (0.075 + dt)) * (tgt - fw_a)
                        a_brk = (38.0 * eff_br) if v > 0.02 else 0.0
                        drag = (0.26 + 0.004 * v * v) if v > 0.05 else 0.0
                        v_n = max(0.0, v + (fw_a - a_brk - drag) * dt)
                        a, v = (v_n - v) / dt, v_n
                max_a = max(max_a, abs(a))
                y -= v * dt
                if t < t_red_end - 0.05:
                    min_y_red = min(min_y_red, y)
                if exit_225_t < 0.0 and y <= -22.5:
                    exit_225_t = t - t_red_end
                if y <= -29.0:
                    break
            self.assertEqual(neutral_max_th, 0.0, f"[{case}] Revved engine in NEUTRAL (max_th={neutral_max_th:.4f})!")
            self.assertGreater(min_y_red, 20.0, f"[{case}] Crossed stop line during RED! min_y={min_y_red:.2f}")
            self.assertGreater(exit_225_t, 0.0, f"[{case}] Failed to exit intersection box y<-22.5")
            self.assertLess(exit_225_t, 9.5, f"[{case}] Caught by RED! exit={exit_225_t:.2f}s >= 9.5s")
            self.assertLess(max_a, 4.5, f"[{case}] Post-NEUTRAL relaunch peak |a|={max_a:.2f} >= 4.5 m/s^2")


if __name__ == "__main__":
    unittest.main()
