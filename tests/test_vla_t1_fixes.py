"""Comprehensive digital-twin regression tests for VLA Task 1 (Text Navigation & Normative Parking).

Covers every real-machine failure mode observed in `logs/UnifiedVLAController_latest1.{txt,csv}`:
1. Tier-1 exact semantic splitting of real signboard OCR (`最迟在100秒内...`, `S_sem == 1.00`).
2. `图 1`-calibrated building doorway targeting (`±0.355*L`, `clearance=4.2m`, 2-unit `二单元` East-first)
   and smooth cornering across 8 cm grid shifts (`max|k| <= 0.13`, arrival `< 35 s`, `<= 30 km/h`).
3. Multi-candidate straight-line reverse facade probing (`#1 -> #2 -> #3`) with ZERO U-turns and ZERO
   wall collisions, plus accurate standstill-only `HOLD_DONE` timing.
4. Forced turnaround near G栋 south wall (`(734.03, 58.95)` facing East) swinging strictly SOUTH away
   from the building wall with zero collision.
5. Hard building-OBB forward hazard guard & `RECOVER_REVERSE` escape when nose approaches a wall.
6. Clean `SCAN_SIGNBOARD` standstill hold during slow OCR (zero premature creep -> brake-slam spike)
   and fast Vote-1 lock + post-restart fallback recovery.
7. Empty parking slot navigation & `ParkingController` handoff (both spawn-visible `PARKING_SLOT` at
   `(668.50, 24.93)` south of E栋 AND range-limited search when slot is initially out of sensor range).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import numpy as np
from metacar import (
    BuildingInfo,
    CameraFrame,
    CameraInfo,
    GearMode,
    MainVehicleInfo,
    ObstacleInfo,
    ObstacleType,
    PoseGnss,
    RegionInfo,
    RegionType,
    SceneStaticData,
    SceneStatus,
    SensorInfo,
    SimCarMsg,
    SubSceneInfo,
    Vector3,
    VLAExtension,
)
from metacar.models import EulerAngle

from core import OBB2D, obb_distance
from scenes.vla.vla_perception import (
    OCRDetection,
    OCRResult,
    normalized_levenshtein_similarity,
    parse_navigation_instruction,
)
from scenes.vla.vla_planner import (
    building_to_obb,
    compute_building_entrance_candidates,
    plan_vla_grid_path,
)
from scenes.vla.vla_text_navigation import VLANavState, VLATextNavigationController


def _make_jinhui_buildings() -> list[BuildingInfo]:
    """Exact 8-building 锦汇华庭 map geometry from real MetaCar log `UnifiedVLAController_latest1.txt`."""
    def _bld(bid: str, name: str, x: float, y: float, l: float = 49.4, w: float = 18.2) -> BuildingInfo:
        return BuildingInfo(
            id=bid,
            displayName=name,
            posX=x,
            posY=y,
            posZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=0.0,
            length=l,
            width=w,
            height=21.0,
        )

    return [
        _bld("18348", "锦汇华庭D栋", 606.20, 35.66),
        _bld("19354", "锦汇华庭A栋", 554.20, 35.66),
        _bld("17736", "锦汇华庭F栋", 668.81, 71.87),
        _bld("19288", "锦汇华庭C栋", 605.61, 71.87),
        _bld("19350", "锦汇华庭E栋", 668.70, 35.66),
        _bld("19380", "锦汇华庭B栋", 553.41, 72.99, 49.4, 16.0),
        _bld("19352", "锦汇华庭G栋", 720.21, 71.87),
        _bld("19356", "锦汇华庭H栋", 720.70, 35.66),
    ]


def _make_static_data(buildings: list[BuildingInfo]) -> SceneStaticData:
    return SceneStaticData(
        route=[],
        roads=[],
        sub_scenes=[SubSceneInfo(SubSceneName="文本导航与规范停车", StartPoint=None, EndPoint=None)],
        vla_extension=VLAExtension(BuildingInfos=buildings, Regions=[]),
    )


def _make_front_cam(w: int = 640, h: int = 480) -> CameraInfo:
    return CameraInfo(
        Id="0",
        Position=Vector3(1.67, 0.0, 1.91),
        Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=0.0),
        Fov=120.0,
        IntrinsicMatrix=[184.8, 0.0, 320.0, 0.0, 138.6, 240.0, 0.0, 0.0, 1.0],
        ImageW=w,
        ImageH=h,
    )


def _make_msg(
    x: float,
    y: float,
    yaw_rad: float,
    speed: float,
    gear: GearMode,
    obstacles: list[ObstacleInfo],
    used_time: float = 0.0,
    throttle: float = 0.0,
    brake: float = 0.0,
) -> SimCarMsg:
    ori_z_deg = -math.degrees(yaw_rad)
    return SimCarMsg(
        Trajectory=[],
        PoseGnss=PoseGnss(
            posX=x, posY=y, posZ=0.0, velX=speed, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=ori_z_deg
        ),
        DataMainVehicle=MainVehicleInfo(
            mainVehicleId=0,
            speed=speed,
            gear=gear,
            throttle=throttle,
            brake=brake,
            steering=0.0,
            length=4.81,
            width=2.18,
            height=1.55,
            Signal_Light_LeftBlinker=False,
            Signal_Light_RightBlinker=False,
            Signal_Light_DoubleFlash=False,
            Signal_Light_BrakeLight=False,
            Signal_Light_FrontLight=False,
        ),
        Sensor=SensorInfo(egoRGBCams=[_make_front_cam()], v2xCams=[]),
        ObstacleEntryList=obstacles,
        TrafficLightStateLists=[],
        SceneStatus=SceneStatus(SubSceneName="文本导航与规范停车", UsedTime=used_time, TimeLimit=100.0, EndPoint=None),
    )


def _step_kinematic_car(
    x: float, y: float, yaw: float, v: float, vc, dt: float = 1.0 / 15.0
) -> tuple[float, float, float, float, GearMode]:
    wheelbase = 2.85
    max_steer = math.radians(33.0)
    if vc.gear == GearMode.PARKING:
        a = -math.copysign(min(abs(v) / dt, 4.0), v) if abs(v) > 1e-4 else 0.0
    elif vc.brake > 0.01:
        a = -math.copysign(min(abs(v) / dt, 4.2 * vc.brake), v) if abs(v) > 0.01 else 0.0
    elif vc.gear == GearMode.REVERSE:
        a = -3.2 * vc.throttle - 0.12 * v
    else:
        a = 3.6 * vc.throttle - 0.08 * v
    v_new = v + a * dt
    if vc.gear == GearMode.DRIVE and v_new < 0.0:
        v_new = 0.0
    if vc.gear == GearMode.REVERSE and v_new > 0.0:
        v_new = 0.0
    if vc.gear == GearMode.PARKING and abs(v_new) < 0.05:
        v_new = 0.0
    delta = -vc.steering * max_steer
    yaw_new = yaw + (v_new / wheelbase) * math.tan(delta) * dt
    x_new = x + v_new * math.cos(yaw_new) * dt
    y_new = y + v_new * math.sin(yaw_new) * dt
    return x_new, y_new, yaw_new, v_new, vc.gear


def _min_building_clearance(x: float, y: float, yaw: float, buildings: list[BuildingInfo]) -> float:
    ego_obb = OBB2D(x, y, yaw, 4.81, 2.18)
    return min(obb_distance(ego_obb, building_to_obb(b)) for b in buildings)


class _CountingMockOCR:
    def __init__(self, text: str, ready_after_calls: int = 1, score: float = 0.85) -> None:
        self._text = text
        self._ready_after = ready_after_calls
        self._score = score
        self.calls = 0

    def recognize(self, image, **_kwargs) -> OCRResult:
        self.calls += 1
        if self.calls < self._ready_after:
            return OCRResult(text="", lines=[], detections=[])
        det = OCRDetection(box=((0.0, 0.0), (100.0, 0.0), (100.0, 20.0), (0.0, 20.0)), text=self._text, score=self._score)
        return OCRResult(text=self._text, lines=[self._text], detections=[det])


class TestVLATask1Fixes(unittest.TestCase):
    def test_long_aisle_and_underbody_stop(self) -> None:
        # Geometry recorded in the 16:39 run. The low obstacle has no SDK track.
        buildings = [
            BuildingInfo(id=name, displayName=f"锦汇华庭{name}栋", posX=x, posY=y, posZ=0,
                         oriX=0, oriY=0, oriZ=0, length=49.4, width=16 if name == "B" else 18.2, height=21)
            for name, x, y in (("A",526.7,35.66), ("B",524.71,72.99), ("C",576.91,71.87),
                               ("D",578.7,35.66), ("E",722.95,35.66), ("F",724.61,71.87),
                               ("G",776.01,71.87), ("H",774.95,35.66))
        ]
        for simulate_hit in (False, True):
            with self.subTest(impact=simulate_hit):
                ctrl = VLATextNavigationController(instruction_override="在100秒内到达锦汇华庭G栋二单元门口停车，并且全程不得超过30km/h")
                ctrl.on_start(_make_static_data(buildings))
                x, y, yaw, v, gear = 637., -3., math.pi/2, 0., GearMode.DRIVE
                if simulate_hit:
                    # Seed the pre-impact and post-impact samples from frames 418-419.
                    x, y, yaw, v = 760.93, 58.70, -0.007, 7.9
                backed_out = False
                for i in range(1425):
                    if simulate_hit and i == 1:
                        x, y, yaw, v = 760.9, 58.75, 0., 0.
                    if simulate_hit and x < 752:
                        backed_out = True
                    if not simulate_hit or backed_out:
                        self.assertGreater(math.hypot(x - 760.9, y - 58.75), 3.6)
                    self.assertGreater(_min_building_clearance(x, y, yaw, buildings), 0.4)
                    vc, _ = ctrl.step(_make_msg(x,y,yaw,v,gear,[],i/15), [], 1/15)
                    if ctrl.state == VLANavState.HOLD_DONE:
                        break
                    x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc)
                self.assertEqual(ctrl.state, VLANavState.HOLD_DONE)
                self.assertLess(math.hypot(x-793.55, y-58.56), 1.6)
                self.assertEqual(backed_out, simulate_hit)
                ctrl.on_start(_make_static_data(buildings))
                self.assertFalse(ctrl._impact_obstacles)

    def test_marked_training_centre_west_bay(self) -> None:
        building = BuildingInfo(id="16212", displayName="147培训基地", posX=220., posY=-52.75, posZ=0.,
                                oriX=0., oriY=0., oriZ=0., length=33., width=62.5, height=15.2)
        bay = RegionInfo(id="17246", type=RegionType.NORMAL_PARKING, posX=198.7, posY=-58., posZ=0.,
                         oriX=0., oriY=0., oriZ=0., length=5.2, width=2.8)
        ctrl = VLATextNavigationController(instruction_override="限时100秒内抵达147培训基地西入口停车，行驶全程时速小于等于30km/h")
        ctrl.on_start(SceneStaticData(route=[], roads=[], sub_scenes=[],
                      vla_extension=VLAExtension(BuildingInfos=[building], Regions=[bay])))
        x, y, yaw, v, gear = 180., -16.75, 0., 0., GearMode.DRIVE
        for i in range(1300):
            vc, _ = ctrl.step(_make_msg(x,y,yaw,v,gear,[],i/15), [], 1/15)
            if ctrl.state == VLANavState.HOLD_DONE:
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc)
        self.assertEqual(ctrl.state, VLANavState.HOLD_DONE)
        self.assertLess(math.hypot(x-198.7, y+58), 0.8)

    def test_semantic_splitting_real_g_building_instruction_tier1_exact(self) -> None:
        raw = "最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h"
        parsed = parse_navigation_instruction(raw)
        self.assertGreaterEqual(normalized_levenshtein_similarity(parsed.time_phrase, "最迟在100秒内"), 0.90)
        self.assertEqual(parsed.time_phrase, "最迟在100秒内")
        self.assertEqual(parsed.location_phrase, "锦汇华庭G栋二单元门口")
        self.assertEqual(parsed.action_phrase, "抵达并停车，途中最高车速须小于等于30km/h")
        self.assertEqual(parsed.time_limit_s, 100.0)
        self.assertAlmostEqual(parsed.speed_limit_kmh, 30.0)
        self.assertFalse(parsed.requires_empty_slot)

        # Verify controller locks identical Tier-1 VLATextOutput
        blds = _make_jinhui_buildings()
        ctrl = VLATextNavigationController(instruction_override=raw)
        ctrl.on_start(_make_static_data(blds))
        msg = _make_msg(637.0, -3.0, math.pi / 2.0, 0.0, GearMode.PARKING, [])
        _, vla_out = ctrl.step(msg, [], 1.0 / 15.0)
        self.assertIsNotNone(vla_out and vla_out.text_info)
        assert vla_out is not None and vla_out.text_info is not None
        self.assertEqual(vla_out.text_info.time_phrase, "最迟在100秒内")
        self.assertEqual(vla_out.text_info.location_phrase, "锦汇华庭G栋二单元门口")
        self.assertEqual(vla_out.text_info.action_phrase, "抵达并停车，途中最高车速须小于等于30km/h")

    def test_building_doorway_candidates_fig1_geometry_all_rows(self) -> None:
        blds = _make_jinhui_buildings()
        g_bld = blds[6]  # North row: (720.21, 71.87), south wall y=62.77
        b_bld = blds[5]  # North row: (553.41, 72.99), south wall y=64.99
        e_bld = blds[4]  # South row: (668.70, 35.66), north wall y=44.76

        c_g2 = compute_building_entrance_candidates(
            g_bld, 637.0, -3.0, all_buildings=blds, location_phrase="锦汇华庭G栋二单元门口"
        )
        # Fig 1 symmetric Unit 2 on G栋: x ≈ 720.21 + 17.54 = 737.75 (inside [734.0, 742.0]), y ≈ 58.57!
        self.assertTrue(736.0 <= c_g2[0][0] <= 740.0, f"G栋二单元 #1 X off: {c_g2[0]}")
        self.assertTrue(57.5 <= c_g2[0][1] <= 59.5, f"G栋二单元 #1 Y off: {c_g2[0]}")
        # Center (#2) and West (#3) follow on South courtyard facade before North backups
        self.assertAlmostEqual(c_g2[1][0], 720.21, delta=1.0)
        self.assertTrue(700.0 <= c_g2[2][0] <= 705.0)
        self.assertGreater(c_g2[3][1], 83.0)

        c_b1 = compute_building_entrance_candidates(
            b_bld, 637.0, -3.0, all_buildings=blds, location_phrase="锦汇华庭B栋一单元门口"
        )
        self.assertTrue(534.0 <= c_b1[0][0] <= 538.0, f"B栋一单元 #1 X off: {c_b1[0]}")
        self.assertTrue(59.5 <= c_b1[0][1] <= 61.5, f"B栋一单元 #1 Y off: {c_b1[0]}")

        c_e1 = compute_building_entrance_candidates(
            e_bld, 637.0, -3.0, all_buildings=blds, location_phrase="锦汇华庭E栋一单元门口"
        )
        # South row faces NORTH courtyard (y ≈ 44.76 + 4.2 = 48.96)
        self.assertTrue(47.5 <= c_e1[0][1] <= 50.5, f"E栋一单元 must face North courtyard: {c_e1[0]}")

        # Smooth corner curvature across 8cm start Y shifts (fixes y=-2.92 max|k|=0.248 regression!)
        for sy in (-3.00, -2.92, -2.75, -2.50, -2.25):
            path = plan_vla_grid_path((637.0, sy), c_g2[0], buildings=blds, ego_radius=1.54, ego_yaw=math.pi / 2.0)
            max_k = float(max(abs(k) for k in path.curvatures))
            self.assertLessEqual(max_k, 0.14, f"Corner too sharp at y={sy}: max|k|={max_k:.4f}")

    def test_g_building_unit2_fast_arrival_under_35s_and_zero_collision(self) -> None:
        blds = _make_jinhui_buildings()
        instr = "最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h"
        ctrl = VLATextNavigationController(instruction_override=instr)
        ctrl.on_start(_make_static_data(blds))

        # Start at exact OCR-lock pose from real log (`y = -2.92`) at 15 Hz!
        x, y, yaw, v, gear = 637.0, -2.92, math.pi / 2.0, 0.0, GearMode.DRIVE
        dt = 1.0 / 15.0
        max_spd = 0.0
        min_clr = float("inf")
        arrived_t = None
        last_vc = None
        last_vla = None

        for step_i in range(600):
            msg = _make_msg(x, y, yaw, v, gear, [], used_time=step_i * dt)
            vc, vla_out = ctrl.step(msg, [], dt)
            last_vc, last_vla = vc, vla_out
            max_spd = max(max_spd, abs(v))
            min_clr = min(min_clr, _min_building_clearance(x, y, yaw, blds))
            if ctrl.state == VLANavState.HOLD_DONE:
                arrived_t = step_i * dt
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(arrived_t, "Failed to arrive at G栋二单元门口")
        assert arrived_t is not None
        self.assertLess(arrived_t, 35.0, f"Arrival took {arrived_t:.1f}s (target < 35s for time bonus)")
        self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05, f"Overspeed: {max_spd * 3.6:.2f} km/h")
        self.assertGreater(min_clr, 0.5, f"Too close to building wall: min_clr={min_clr:.2f}m")
        # Must land squarely inside Fig-1 8m x 8m G栋二单元 box (center ~(737.98, 58.57))
        self.assertTrue(734.5 <= x <= 741.5, f"Stopped outside G栋二单元 X box: x={x:.2f}")
        self.assertTrue(55.5 <= y <= 61.5, f"Stopped outside G栋二单元 Y box: y={y:.2f}")
        self.assertIsNotNone(last_vla and last_vla.text_info)
        # Next standstill tick must lock GearMode.PARKING with brake=1.0
        msg_hold = _make_msg(x, y, yaw, 0.0, gear, [], used_time=arrived_t + dt)
        vc_hold, vla_hold = ctrl.step(msg_hold, [], dt)
        self.assertEqual(vc_hold.gear, GearMode.PARKING)
        self.assertGreaterEqual(vc_hold.brake, 0.95)
        self.assertIsNotNone(vla_hold and vla_hold.text_info)

    def test_g_building_unit2_multi_probe_straight_reverse_zero_wall_collision(self) -> None:
        blds = _make_jinhui_buildings()
        instr = "最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h"
        ctrl = VLATextNavigationController(instruction_override=instr, doorway_probe_hold_s=2.5)
        ctrl.on_start(_make_static_data(blds))

        x, y, yaw, v, gear = 637.0, -3.0, math.pi / 2.0, 0.0, GearMode.DRIVE
        dt = 1.0 / 15.0
        visited_stops: list[tuple[float, float, float]] = []
        in_hold = False
        used_reverse = False
        min_clr = float("inf")
        max_y_near_g = 0.0

        for step_i in range(1350):  # 90 seconds
            msg = _make_msg(x, y, yaw, v, gear, [], used_time=step_i * dt)
            vc, _ = ctrl.step(msg, [], dt)
            min_clr = min(min_clr, _min_building_clearance(x, y, yaw, blds))
            if x > 695.0:
                max_y_near_g = max(max_y_near_g, y)
            if vc.gear == GearMode.REVERSE:
                used_reverse = True
            if ctrl.state == VLANavState.HOLD_DONE and not in_hold:
                in_hold = True
                visited_stops.append((round(x, 2), round(y, 2), round(step_i * dt, 1)))
                if len(visited_stops) >= 3:
                    break
            elif ctrl.state != VLANavState.HOLD_DONE:
                in_hold = False
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertGreaterEqual(len(visited_stops), 3, f"Did not visit all 3 South doorway probes: {visited_stops}")
        self.assertTrue(used_reverse, "Should use safe straight-line reverse along G栋 facade instead of U-turn")
        self.assertGreater(min_clr, 0.5, f"Building wall collision during probing: min_clr={min_clr:.2f}m")
        self.assertLess(max_y_near_g, 60.5, f"Drifted north toward G栋 south wall (y=62.77): max_y={max_y_near_g:.2f}")
        # Verify Stop #1 (East), Stop #2 (Center), Stop #3 (West) all hit within 100 s
        self.assertGreater(visited_stops[0][0], 735.0)
        self.assertAlmostEqual(visited_stops[1][0], 720.2, delta=2.0)
        self.assertLess(visited_stops[2][0], 705.0)
        self.assertLess(visited_stops[2][2], 80.0, f"3rd doorway probe took too long: {visited_stops}")

    def test_forced_turnaround_near_g_south_wall_swings_south_zero_collision(self) -> None:
        """Reproduce exact pre-crash pose (734.03, 58.95) yaw=0 with rear blocked -> must swing SOUTH, never hit wall."""
        blds = _make_jinhui_buildings()
        ctrl = VLATextNavigationController(
            instruction_override="最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h"
        )
        ctrl.on_start(_make_static_data(blds))

        # Place a parked obstacle directly behind ego at (726.0, 58.95) so straight-reverse is blocked
        # and a forward turnaround from (734.03, 58.95) facing East to (705.88, 58.57) is forced!
        blocker = ObstacleInfo(
            id=501, type=ObstacleType.CAR, posX=726.0, posY=58.95, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=4.5, width=2.0, height=1.5, RedundantValue="",
        )
        x, y, yaw, v, gear = 734.03, 58.95, 0.0, 0.0, GearMode.PARKING
        dt = 1.0 / 15.0
        msg0 = _make_msg(x, y, yaw, v, gear, [blocker], used_time=0.0)
        ctrl._plan_route_to_goal(
            x, y, yaw, (705.88, 58.57), msg0, use_trajectory_shortcut=False, allow_reverse_probe=True, allow_wall_swing=True
        )
        self.assertIsNotNone(ctrl._swing_goal_xy, "Expected away-from-wall swing point south of G栋")
        assert ctrl._swing_goal_xy is not None
        self.assertLess(ctrl._swing_goal_xy[1], 56.0, f"Swing point must move SOUTH away from G栋: {ctrl._swing_goal_xy}")

        min_clr = float("inf")
        min_y_seen = y
        arrived = False
        for step_i in range(600):
            msg = _make_msg(x, y, yaw, v, gear, [blocker], used_time=step_i * dt)
            vc, _ = ctrl.step(msg, [], dt)
            min_clr = min(min_clr, _min_building_clearance(x, y, yaw, blds))
            min_y_seen = min(min_y_seen, y)
            if ctrl.state == VLANavState.HOLD_DONE:
                arrived = True
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertTrue(arrived, f"Failed to complete away-from-wall turnaround (end pos=({x:.2f},{y:.2f}))")
        self.assertGreater(min_clr, 0.35, f"Turnaround collided with G栋 south wall! min_clr={min_clr:.2f}m")
        self.assertLess(min_y_seen, 55.0, "Car should swing cleanly South into courtyard")
        self.assertLess(math.hypot(x - 705.88, y - 58.57), 2.5)

    def test_building_wall_hazard_stops_and_recovers_in_reverse(self) -> None:
        """Start nose-in close to G栋 south wall at exact crash heading (+33 deg) -> must brake, reverse out, and reach goal."""
        blds = _make_jinhui_buildings()
        ctrl = VLATextNavigationController(
            instruction_override="最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h"
        )
        ctrl.on_start(_make_static_data(blds))

        # Place car facing ENE (+33 deg) only ~1.0 m clear of G栋 south wall y=62.77
        x, y, yaw, v, gear = 735.5, 59.6, math.radians(33.0), 0.4, GearMode.DRIVE
        dt = 1.0 / 15.0
        msg0 = _make_msg(x, y, yaw, v, gear, [], used_time=0.0)
        ctrl._plan_route_to_goal(
            x, y, yaw, (720.21, 58.57), msg0, use_trajectory_shortcut=False, allow_reverse_probe=False, allow_wall_swing=False
        )

        entered_recover = False
        min_clr = float("inf")
        arrived = False
        for step_i in range(600):
            msg = _make_msg(x, y, yaw, v, gear, [], used_time=step_i * dt)
            vc, _ = ctrl.step(msg, [], dt)
            min_clr = min(min_clr, _min_building_clearance(x, y, yaw, blds))
            if ctrl.state == VLANavState.RECOVER_REVERSE:
                entered_recover = True
            if ctrl.state == VLANavState.HOLD_DONE:
                arrived = True
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertTrue(entered_recover, "Building hazard guard failed to trigger RECOVER_REVERSE")
        self.assertGreater(min_clr, 0.05, f"Hit G栋 wall before stopping/reversing: min_clr={min_clr:.2f}m")
        self.assertTrue(arrived, f"Failed to reach goal after recovery (pos=({x:.2f},{y:.2f}), state={ctrl.state})")

    def test_scan_signboard_holds_standstill_without_creep_brake_spike(self) -> None:
        blds = _make_jinhui_buildings()
        mock_ocr = _CountingMockOCR(
            "最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h",
            ready_after_calls=20,  # Simulates ~2.6s waiting for OCR
            score=0.76,  # Above new 0.72 fast-lock threshold!
        )
        ctrl = VLATextNavigationController(ocr=mock_ocr, ocr_interval_frames=2, async_ocr=False)
        ctrl.on_start(_make_static_data(blds))

        frame = CameraFrame(id="0", frame=np.full((480, 640, 3), 200, dtype=np.uint8))
        dt = 1.0 / 15.0
        locked_at = None
        for step_i in range(60):
            msg = _make_msg(637.0, -3.0, math.pi / 2.0, 0.0, GearMode.PARKING, [], used_time=step_i * dt)
            vc, _ = ctrl.step(msg, [frame], dt)
            if ctrl.state == VLANavState.SCAN_SIGNBOARD:
                # Must remain cleanly held at standstill during the 2.6s scan (NO premature creep at 1.2s!)
                self.assertEqual(vc.throttle, 0.0, f"Premature throttle during SCAN_SIGNBOARD at t={step_i * dt:.2f}s")
            else:
                locked_at = step_i * dt
                break

        self.assertIsNotNone(locked_at, "Failed to lock instruction with score=0.76 on Vote 1")
        self.assertEqual(ctrl.state, VLANavState.NAVIGATE)

    def test_empty_parking_slot_visible_and_range_limited_search(self) -> None:
        blds = _make_jinhui_buildings()
        # 1) Exact PARKING_SLOT from real `UnifiedVLAController_latest1.txt` line 15 (under E栋 roof overhang!)
        # 2) Clear standalone vertical bay south of E栋 (full OBB clearance guaranteed throughout bay)
        slot_real = ObstacleInfo(
            id=-1,
            type=ObstacleType.PARKING_SLOT,
            posX=668.50,
            posY=24.93,
            posZ=0.0,
            velX=0.0,
            velY=0.0,
            velZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=90.0,
            length=5.5,
            width=2.5,
            height=1.0,
            RedundantValue="",
        )
        slot_open = ObstacleInfo(
            id=-2,
            type=ObstacleType.PARKING_SLOT,
            posX=668.50,
            posY=22.00,
            posZ=0.0,
            velX=0.0,
            velY=0.0,
            velZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=90.0,
            length=5.5,
            width=2.5,
            height=1.0,
            RedundantValue="",
        )
        instr = "100秒内找到空的停车位停车，并且全程不得超过30km/h"

        for mode, slot_obs, sensor_range, strict_in_slot_clr in (
            ("visible_real_slot", slot_real, 1000.0, False),
            ("range_limited_search", slot_real, 26.0, False),
            ("open_bay_full_clearance", slot_open, 1000.0, True),
        ):
            with self.subTest(mode=mode):
                ctrl = VLATextNavigationController(instruction_override=instr)
                ctrl.on_start(_make_static_data(blds))
                x, y, yaw, v, gear = 637.0, -3.0, math.pi / 2.0, 0.0, GearMode.DRIVE
                dt = 1.0 / 15.0
                engaged_parking = False
                completed = False
                max_spd = 0.0
                min_approach_clr = float("inf")
                min_full_clr = float("inf")

                for step_i in range(1200):  # 80s
                    d_slot = math.hypot(slot_obs.pos_x - x, slot_obs.pos_y - y)
                    obs_list = [slot_obs] if d_slot <= sensor_range else []
                    msg = _make_msg(x, y, yaw, v, gear, obs_list, used_time=step_i * dt)
                    vc, vla_out = ctrl.step(msg, [], dt)
                    max_spd = max(max_spd, abs(v))
                    clr = _min_building_clearance(x, y, yaw, blds)
                    min_full_clr = min(min_full_clr, clr)
                    if d_slot > 3.5:
                        min_approach_clr = min(min_approach_clr, clr)
                    if ctrl.state == VLANavState.PARKING:
                        engaged_parking = True
                    if ctrl.state == VLANavState.HOLD_DONE:
                        completed = True
                        self.assertIsNotNone(vla_out and vla_out.text_info)
                        break
                    x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

                self.assertTrue(engaged_parking, f"[{mode}] Never engaged ParkingController (end=({x:.2f},{y:.2f}))")
                self.assertTrue(completed, f"[{mode}] Failed to complete empty-slot parking (end=({x:.2f},{y:.2f}))")
                self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05)
                self.assertGreater(min_approach_clr, 0.5, f"[{mode}] Too close to building on approach: {min_approach_clr:.2f}m")
                if strict_in_slot_clr:
                    self.assertGreater(min_full_clr, 0.5, f"[{mode}] Collided with building in bay: {min_full_clr:.2f}m")
                self.assertLess(
                    math.hypot(x - slot_obs.pos_x, y - slot_obs.pos_y),
                    1.0,
                    f"[{mode}] Parked off slot center: ({x:.2f},{y:.2f})",
                )

    def test_south_row_and_six_stop_full_wrap_zero_collision_plus_restart_reset(self) -> None:
        """Verify South-row North-facing courtyards (E栋/H栋), 6-stop G栋 wrap to North facade, and mid-reverse auto-restart."""
        blds = _make_jinhui_buildings()

        # 1. South row E栋一单元 (3 forward stops along North courtyard facade y ≈ 49.0)
        ctrl_e = VLATextNavigationController(
            instruction_override="在100秒内到达锦汇华庭E栋一单元门口停车，并且全程不得超过30km/h",
            doorway_probe_hold_s=2.0,
        )
        ctrl_e.on_start(_make_static_data(blds))
        x, y, yaw, v, gear = 637.0, -3.0, math.pi / 2.0, 0.0, GearMode.DRIVE
        dt = 1.0 / 15.0
        stops_e: list[tuple[float, float]] = []
        in_hold = False
        min_clr_e = float("inf")
        for i in range(900):
            vc, _ = ctrl_e.step(_make_msg(x, y, yaw, v, gear, [], i * dt), [], dt)
            min_clr_e = min(min_clr_e, _min_building_clearance(x, y, yaw, blds))
            if ctrl_e.state == VLANavState.HOLD_DONE and not in_hold:
                in_hold = True
                stops_e.append((x, y))
                if len(stops_e) >= 3:
                    break
            elif ctrl_e.state != VLANavState.HOLD_DONE:
                in_hold = False
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)
        self.assertEqual(len(stops_e), 3, f"E栋一单元 should hit all 3 North-courtyard stops: {stops_e}")
        self.assertGreater(min_clr_e, 1.5, f"E栋 clearance too tight: {min_clr_e:.2f}m")
        # Monotonic West -> Center -> East along y ≈ 49.0
        self.assertLess(stops_e[0][0], stops_e[1][0] - 12.0)
        self.assertLess(stops_e[1][0], stops_e[2][0] - 12.0)

        # 2. Simulate timeout auto-restart mid-reverse probe -> must cleanly reset all reverse/swing/recovery flags!
        ctrl_g = VLATextNavigationController(
            instruction_override="最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h",
            doorway_probe_hold_s=2.0,
        )
        ctrl_g.on_start(_make_static_data(blds))
        msg_pre = _make_msg(737.75, 58.57, 0.0, 0.0, GearMode.PARKING, [], used_time=95.0)
        ctrl_g.step(msg_pre, [], dt)
        ctrl_g._plan_route_to_goal(
            737.75, 58.57, 0.0, (720.21, 58.57), msg_pre, use_trajectory_shortcut=False, allow_reverse_probe=True
        )
        self.assertTrue(ctrl_g._reverse_to_goal)
        # Trigger timeout auto-restart (used_time drops 95.0 -> 0.05, pose teleports to spawn!)
        msg_rst = _make_msg(637.0, -3.0, math.pi / 2.0, 0.0, GearMode.PARKING, [], used_time=0.05)
        ctrl_g.step(msg_rst, [], dt)
        self.assertFalse(ctrl_g._reverse_to_goal)
        self.assertIsNone(ctrl_g._swing_goal_xy)
        self.assertEqual(ctrl_g._recover_attempts, 0)
        self.assertEqual(ctrl_g.state, VLANavState.NAVIGATE)  # instruction_override re-locks immediately


if __name__ == "__main__":
    unittest.main()
