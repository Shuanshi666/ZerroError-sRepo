"""End-to-end offline digital-twin tests for VLA Tasks 1, 2, 3, camera projection, and UnifiedVLAController."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import cv2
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

from core import metacar_ori_z_to_yaw
from scenes.vla.vla_camera_projection import project_obstacle_crops, resolve_camera_world_pose
from scenes.vla.vla_function_zone import VLAFunctionZoneController
from scenes.vla.vla_parking_violation import VLAParkingViolationController
from scenes.vla.vla_perception import (
    OCRResult,
    SignboardOCR,
    StickerIDTracker,
    extract_sticker_ids,
    fuse_vehicle_type,
    is_function_zone_violation,
    normalized_levenshtein_similarity,
    normalize_sticker_code,
    parse_function_zone_rules,
    parse_navigation_instruction,
)
from scenes.vla.vla_planner import compute_building_entrance_candidates, plan_vla_grid_path
from scenes.vla.vla_runner import UnifiedVLAController, detect_vla_task_type
from scenes.vla.vla_text_navigation import VLANavState, VLATextNavigationController


class _MockOCR:
    def __init__(self, text_fn) -> None:
        self._text_fn = text_fn

    def recognize(self, image, **_kwargs) -> OCRResult:
        txt = self._text_fn(image) if callable(self._text_fn) else str(self._text_fn)
        return OCRResult(text=txt, lines=[txt] if txt else [], detections=[])


def _make_front_cam(w: int = 640, h: int = 480) -> CameraInfo:
    return CameraInfo(
        Id="front_cam",
        Position=Vector3(1.5, 0.0, 1.6),
        Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=0.0),
        Fov=70.0,
        IntrinsicMatrix=[450.0, 0.0, w * 0.5, 0.0, 450.0, h * 0.5, 0.0, 0.0, 1.0],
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
    sub_scene: str = "",
    used_time: float = 0.0,
    cams: list[CameraInfo] | None = None,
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
            throttle=0.0,
            brake=0.0,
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
        Sensor=SensorInfo(egoRGBCams=cams or [_make_front_cam()], v2xCams=[]),
        ObstacleEntryList=obstacles,
        TrafficLightStateLists=[],
        SceneStatus=SceneStatus(SubSceneName=sub_scene, UsedTime=used_time, TimeLimit=1000.0, EndPoint=None),
    )


def _step_kinematic_car(
    x: float, y: float, yaw: float, v: float, vc, dt: float = 0.05
) -> tuple[float, float, float, float, GearMode]:
    wheelbase = 2.85
    max_steer = math.radians(33.0)
    if vc.gear == GearMode.PARKING:
        a = -math.copysign(min(abs(v) / dt, 4.0), v)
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
    delta = -vc.steering * max_steer
    yaw_new = yaw + (v_new / wheelbase) * math.tan(delta) * dt
    x_new = x + v_new * math.cos(yaw_new) * dt
    y_new = y + v_new * math.sin(yaw_new) * dt
    return x_new, y_new, yaw_new, v_new, vc.gear


class TestVLAUpgradedPerceptionAndProjection(unittest.TestCase):
    def test_chinese_numerals_hyphens_and_multirule_parsing(self) -> None:
        parsed = parse_navigation_instruction("请在两分钟内到达锦汇华庭B栋门口，全程不超过25km/h")
        self.assertEqual(parsed.time_limit_s, 120.0)
        self.assertAlmostEqual(parsed.speed_limit_kmh, 25.0)

        self.assertEqual(normalize_sticker_code("c-02", preserve_hyphen=True), "C-02")
        self.assertEqual(normalize_sticker_code("A102", preserve_hyphen=True), "A102")

        rules = parse_function_zone_rules("R01: 本区域仅允许贴蓝色标识的车辆停放。\nR02: 三轮车不得停入本区域。")
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[0].rule_code, "R01")
        self.assertEqual(rules[0].feature_type, "color")
        self.assertEqual(rules[0].target_value, "blue")
        self.assertEqual(rules[1].rule_code, "R02")
        self.assertEqual(rules[1].feature_type, "vehicle_type")
        self.assertEqual(rules[1].target_value, "tricycle")

        # Verify car <-> sedan/suv taxonomy alignment fix
        rule_car = parse_function_zone_rules("小汽车不得停入本区域。")[0]
        self.assertTrue(is_function_zone_violation(rule_car, vehicle_type="sedan"))
        self.assertTrue(is_function_zone_violation(rule_car, vehicle_type="suv"))
        self.assertFalse(is_function_zone_violation(rule_car, vehicle_type="truck"))

        # Verify 3D + visual fusion identifies compact tricycle cleanly
        fused, conf = fuse_vehicle_type("tricycle", 0.8, ObstacleType.MOTORCYCLE, length_m=2.6, width_m=1.2, height_m=1.5)
        self.assertEqual(fused, "tricycle")
        self.assertGreater(conf, 0.5)

        tracker = StickerIDTracker(min_votes=2)
        self.assertIsNone(tracker.update(10, ["C-02"], weight=1.0))
        self.assertEqual(tracker.update(10, ["C-02"], weight=1.0), "C-02")

    def test_3d_to_2d_camera_projection(self) -> None:
        cam = _make_front_cam(640, 480)
        pose = resolve_camera_world_pose(cam, ego_x=0.0, ego_y=0.0, ego_z=0.0, ego_yaw_rad=0.0)
        self.assertAlmostEqual(pose[0], 1.5, places=2)
        self.assertAlmostEqual(pose[3], 0.0, places=2)

        obs_front = ObstacleInfo(
            id=101, type=ObstacleType.CAR, posX=10.0, posY=0.0, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=4.5, width=1.9, height=1.5, RedundantValue=None,
        )
        img = np.full((480, 640, 3), 180, dtype=np.uint8)
        crops = project_obstacle_crops(
            obs_front, 0.0, 0.0, 0.0, 0.0, [cam], [CameraFrame(id="front_cam", frame=img)]
        )
        self.assertEqual(len(crops), 1)
        x1, y1, x2, y2 = crops[0].bbox_xyxy
        self.assertLess(x1, 320)
        self.assertGreater(x2, 320)
        self.assertGreater(crops[0].quality_score, 0.5)


class TestVLATasksEndToEnd(unittest.TestCase):
    def test_task2_parking_violation_patrol_submits_once_with_exact_ids(self) -> None:
        regions = [
            RegionInfo(id="norm_1", type=RegionType.NORMAL_PARKING, posX=16.0, posY=6.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=6.0, width=3.0),
            RegionInfo(id="rest_1", type=RegionType.RESTRICTED_PARKING, posX=18.0, posY=-6.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=6.0, width=3.0),
        ]
        static_data = SceneStaticData(
            route=[], roads=[], sub_scenes=[SubSceneInfo(SubSceneName="停车区违规检测", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )
        self.assertEqual(detect_vla_task_type(static_data), "task2")

        # 1 legal static car, 2 violating static cars (1 restricted, 1 over-line), 1 moving dynamic car (must be ignored!)
        legal_car = ObstacleInfo(id=1, type=ObstacleType.CAR, posX=16.0, posY=6.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="L01")
        viol_rest = ObstacleInfo(id=2, type=ObstacleType.CAR, posX=18.0, posY=-6.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="C-02")
        viol_out = ObstacleInfo(id=3, type=ObstacleType.CAR, posX=28.0, posY=4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="A102")

        # Encode target color tag on crops so mock OCR returns realistic sticker IDs
        def _mock_sticker_ocr(img: np.ndarray) -> str:
            b, g, r = img.mean(axis=(0, 1))
            if r > 200 and g < 80:
                return "C-02"
            if b > 200 and r < 80:
                return "A102"
            return ""

        ctrl = VLAParkingViolationController(ocr=_MockOCR(_mock_sticker_ocr), max_inspect_dwell_s=0.4)
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = 0.0, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.05
        submitted = None
        max_spd = 0.0
        for step_i in range(600):
            # Moving dynamic car drives far ahead across scene — must be filtered out!
            dyn_car = ObstacleInfo(
                id=99, type=ObstacleType.CAR, posX=40.0 + step_i * 0.15, posY=20.0, posZ=0.0,
                velX=3.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
                length=4.5, width=1.9, height=1.5, RedundantValue="DYN99",
            )
            obs_list = [legal_car, viol_rest, viol_out, dyn_car]
            msg = _make_msg(x, y, yaw, v, gear, obs_list, sub_scene="停车区违规检测", used_time=step_i * dt)

            # Render synthetic front camera image showing red/blue sticker colors on projected bboxes
            frame_img = np.full((480, 640, 3), 160, dtype=np.uint8)
            for target_obs, color_bgr in ((viol_rest, (20, 20, 235)), (viol_out, (235, 20, 20))):
                projs = project_obstacle_crops(
                    target_obs, x, y, 0.0, yaw, msg.sensor.ego_rgb_cams, [CameraFrame(id="front_cam", frame=frame_img)]
                )
                if projs:
                    x1, y1, x2, y2 = projs[0].bbox_xyxy
                    cv2.rectangle(frame_img, (x1, y1), (x2, y2), color_bgr, -1)

            vc, vla_out = ctrl.step(msg, [CameraFrame(id="front_cam", frame=frame_img)], dt)
            max_spd = max(max_spd, abs(v))
            if vla_out is not None and vla_out.parking_result is not None:
                submitted = vla_out.parking_result
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(submitted, "Task 2 must emit ParkingResult after completing patrol")
        assert submitted is not None
        self.assertEqual(submitted.violating_sticker_ids, ["A102", "C-02"])
        self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05)

    def test_task3_function_zone_audit_submits_rule_violations(self) -> None:
        regions = [
            RegionInfo(id="fz_1", type=RegionType.FUNCTION_ZONE, posX=18.0, posY=0.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=24.0, width=18.0),
        ]
        static_data = SceneStaticData(
            route=[], roads=[], sub_scenes=[SubSceneInfo(SubSceneName="功能区合规审查", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )
        self.assertEqual(detect_vla_task_type(static_data), "task3")

        # Vehicle 1: compliant blue badge; Vehicle 2: violating red badge ("C-02")
        blue_car = ObstacleInfo(id=11, type=ObstacleType.CAR, posX=14.0, posY=4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="C-01")
        red_car = ObstacleInfo(id=12, type=ObstacleType.CAR, posX=18.0, posY=-4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="C-02")

        def _mock_ocr(img: np.ndarray) -> str:
            b, g, r = img.mean(axis=(0, 1))
            if r > 190 and b < 90:
                return "C-02"
            if b > 190 and r < 90:
                return "C-01"
            return "R01: 本区域仅允许贴蓝色标识的车辆停放。"

        ctrl = VLAFunctionZoneController(
            ocr=_MockOCR(_mock_ocr),
            rule_override="R01: 本区域仅允许贴蓝色标识的车辆停放。",
            max_inspect_dwell_s=0.4,
        )
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = 0.0, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.05
        fz_result = None
        for step_i in range(600):
            obs_list = [blue_car, red_car]
            msg = _make_msg(x, y, yaw, v, gear, obs_list, sub_scene="功能区合规审查", used_time=step_i * dt)
            frame_img = np.full((480, 640, 3), 150, dtype=np.uint8)
            for target_obs, color_bgr in ((blue_car, (235, 40, 20)), (red_car, (20, 30, 235))):
                projs = project_obstacle_crops(
                    target_obs, x, y, 0.0, yaw, msg.sensor.ego_rgb_cams, [CameraFrame(id="front_cam", frame=frame_img)]
                )
                if projs:
                    x1, y1, x2, y2 = projs[0].bbox_xyxy
                    cv2.rectangle(frame_img, (x1, y1), (x2, y2), color_bgr, -1)

            vc, vla_out = ctrl.step(msg, [CameraFrame(id="front_cam", frame=frame_img)], dt)
            if vla_out is not None and vla_out.function_zone_result is not None:
                fz_result = vla_out.function_zone_result
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(fz_result)
        assert fz_result is not None
        self.assertEqual(len(fz_result.violations), 1)
        self.assertEqual(fz_result.violations[0].rule_code, "R01")
        self.assertEqual(fz_result.violations[0].sticker_ids, ["C-02"])

    def test_unified_vla_runner_auto_dispatch(self) -> None:
        blds = [BuildingInfo(id="b1", displayName="锦汇华庭B栋", posX=30.0, posY=0.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=10.0, width=10.0, height=10.0)]
        sd1 = SceneStaticData(route=[], roads=[], sub_scenes=[], vla_extension=VLAExtension(BuildingInfos=blds, Regions=[]))
        u1 = UnifiedVLAController(task_mode="auto", instruction_override="在100秒内到达锦汇华庭B栋门口，全程不得超过30km/h")
        u1.on_start(sd1)
        self.assertIsInstance(u1._delegate, VLATextNavigationController)

    def test_task1_jinhui_b_unit1_doorway_ranking_smooth_path_and_fast_arrival(self) -> None:
        def _bld(bid: str, name: str, x: float, y: float, l: float = 49.4, w: float = 18.2) -> BuildingInfo:
            return BuildingInfo(
                id=bid, displayName=name, posX=x, posY=y, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
                length=l, width=w, height=21.0,
            )

        blds = [
            _bld("18348", "锦汇华庭D栋", 606.20, 35.66),
            _bld("19354", "锦汇华庭A栋", 554.20, 35.66),
            _bld("17736", "锦汇华庭F栋", 668.81, 71.87),
            _bld("19288", "锦汇华庭C栋", 605.61, 71.87),
            _bld("19350", "锦汇华庭E栋", 668.70, 35.66),
            _bld("19380", "锦汇华庭B栋", 553.41, 72.99, 49.4, 16.0),
            _bld("19352", "锦汇华庭G栋", 720.21, 71.87),
            _bld("19356", "锦汇华庭H栋", 720.70, 35.66),
        ]
        b_bld = blds[5]

        # All 3 South courtyard doorway points MUST come consecutively BEFORE North facade,
        # ordered West (一单元) -> Center -> East!
        cands_u1 = compute_building_entrance_candidates(
            b_bld, 637.0, -3.0, all_buildings=blds, location_phrase="锦汇华庭B栋一单元门口"
        )
        self.assertGreaterEqual(len(cands_u1), 6)
        for idx in range(3):
            self.assertLess(cands_u1[idx][1], b_bld.pos_y - 10.0, f"Candidate {idx} must be on South courtyard facade: {cands_u1}")
        self.assertLess(cands_u1[0][0], cands_u1[1][0] - 10.0, f"Unit 1 must be West-most: {cands_u1[:3]}")
        self.assertLess(cands_u1[1][0], cands_u1[2][0] - 10.0, f"Center must precede East: {cands_u1[:3]}")
        for idx in range(3, 6):
            self.assertGreater(cands_u1[idx][1], b_bld.pos_y + 10.0, f"Backup {idx} should be on North facade: {cands_u1}")

        # Smooth corner-filleted path must eliminate tight kink (max|kappa| <= 0.15)
        path = plan_vla_grid_path((637.0, -3.0), cands_u1[0], buildings=blds, ego_radius=1.54, ego_yaw=math.pi / 2.0)
        max_k = float(max(abs(k) for k in path.curvatures))
        self.assertLessEqual(max_k, 0.15, f"Courtyard corner still too sharp: max|kappa|={max_k:.4f}")

        # Full navigation run arrives inside 8m x 8m B栋一单元门口 box under 40s with <= 30 km/h
        sd = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="文本导航与规范停车", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=blds, Regions=[]),
        )
        instr = "在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过30km/h"
        ctrl = VLATextNavigationController(instruction_override=instr)
        ctrl.on_start(sd)

        x, y, yaw, v, gear = 637.0, -3.0, math.pi / 2.0, 0.0, GearMode.DRIVE
        dt = 0.05
        max_spd = 0.0
        arrived_t = None
        last_vla_out = None
        for step_i in range(800):
            msg = _make_msg(x, y, yaw, v, gear, [], sub_scene="文本导航与规范停车", used_time=step_i * dt)
            vc, vla_out = ctrl.step(msg, [], dt)
            if vla_out is not None:
                last_vla_out = vla_out
            max_spd = max(max_spd, abs(v))
            if ctrl.state == VLANavState.HOLD_DONE:
                arrived_t = step_i * dt
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(arrived_t, "Task 1 failed to arrive at B栋一单元门口")
        assert arrived_t is not None
        self.assertLess(arrived_t, 40.0, f"Arrival took {arrived_t:.1f}s (missed <40s time bonus)")
        self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05)
        self.assertLess(math.hypot(x - cands_u1[0][0], y - cands_u1[0][1]), 2.0)
        self.assertIsNotNone(last_vla_out and last_vla_out.text_info)
        ti = last_vla_out.text_info
        self.assertGreaterEqual(normalized_levenshtein_similarity(ti.time_phrase, "在100秒内"), 0.90)
        self.assertGreaterEqual(normalized_levenshtein_similarity(ti.location_phrase, "锦汇华庭B栋一单元门口"), 0.90)
        self.assertGreaterEqual(normalized_levenshtein_similarity(ti.action_phrase, "到达并停车，并且全程不得超过30km/h"), 0.90)

    def test_task1_async_ocr_non_blocking_and_restart_recovery(self) -> None:
        class _SlowSignboardOCR(SignboardOCR):
            def __init__(self, text: str, delay_s: float = 0.06) -> None:
                super().__init__(engine=lambda img: [], min_score=0.4, enhance_contrast=False)
                self._text = text
                self._delay_s = delay_s
                self.should_see = True

            def warm_up(self) -> None:
                pass

            def recognize(self, image, **_kwargs) -> OCRResult:
                time.sleep(self._delay_s)
                if not self.should_see:
                    return OCRResult(text="", lines=[], detections=[])
                return OCRResult(text=self._text, lines=[self._text], detections=[])

        bldg = BuildingInfo(
            id="b1", displayName="锦汇华庭B栋", posX=40.0, posY=20.0, posZ=0.0,
            oriX=0.0, oriY=0.0, oriZ=0.0, length=24.0, width=14.0, height=16.0,
        )
        sd = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="文本导航与规范停车", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[bldg], Regions=[]),
        )
        slow_ocr = _SlowSignboardOCR("在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过30km/h", delay_s=0.06)
        ctrl = VLATextNavigationController(ocr=slow_ocr, async_ocr=True)
        ctrl.on_start(sd)
        try:
            dummy_frame = CameraFrame(id="0", frame=np.full((240, 320, 3), 200, dtype=np.uint8))
            max_step_ms = 0.0
            for i in range(40):
                msg = _make_msg(0.0, 0.0, 0.0, 0.0, GearMode.PARKING, [], sub_scene="文本导航与规范停车", used_time=i * 0.05)
                t0 = time.perf_counter()
                ctrl.step(msg, [dummy_frame], 0.05)
                step_ms = (time.perf_counter() - t0) * 1000.0
                max_step_ms = max(max_step_ms, step_ms)
                if ctrl.state == VLANavState.NAVIGATE:
                    break
                time.sleep(0.015)

            self.assertLess(max_step_ms, 20.0, f"step() blocked on async OCR: {max_step_ms:.1f}ms")
            self.assertEqual(ctrl.state, VLANavState.NAVIGATE, "Async OCR failed to lock instruction")

            # Simulate 100 s timeout auto-restart with high residual speed (v=7.8 m/s) AND missing signboard!
            slow_ocr.should_see = False
            msg_rst = _make_msg(0.0, 0.0, 0.0, 7.8, GearMode.DRIVE, [], sub_scene="文本导航与规范停车", used_time=0.05)
            ctrl._prev_ego_xy = (35.0, 15.0)
            ctrl._prev_used_time = 99.9
            vc_rst, _ = ctrl.step(msg_rst, [dummy_frame], 0.05)
            self.assertEqual(ctrl.state, VLANavState.SCAN_SIGNBOARD)
            self.assertGreater(vc_rst.brake, 0.0, "Must brake immediately on high-speed restart")
            self.assertEqual(vc_rst.throttle, 0.0)

            # After braking to standstill for 2.2s with no signboard visible, must fall back to cached instruction!
            for j in range(55):
                msg_hold = _make_msg(0.0, 0.0, 0.0, 0.0, GearMode.PARKING, [], sub_scene="文本导航与规范停车", used_time=0.10 + j * 0.05)
                ctrl.step(msg_hold, [dummy_frame], 0.05)
                if ctrl.state == VLANavState.NAVIGATE:
                    break
            self.assertEqual(ctrl.state, VLANavState.NAVIGATE, "Post-restart fallback failed to resume navigation")
        finally:
            ctrl._ocr_worker.stop()

    def test_task2_range_limited_obstacles_full_coverage_patrol_no_premature_submit(self) -> None:
        # Real-log scenario: spawn at (-0.15, 0.0) where msg.obstacles is EMPTY (22 m sensor range)!
        regions = [
            RegionInfo(id="norm_1", type=RegionType.NORMAL_PARKING, posX=28.0, posY=6.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=6.0, width=3.0),
            RegionInfo(id="rest_1", type=RegionType.RESTRICTED_PARKING, posX=32.0, posY=-6.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=6.0, width=3.0),
            RegionInfo(id="norm_2", type=RegionType.NORMAL_PARKING, posX=46.0, posY=6.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=6.0, width=3.0),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="停车区违规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )
        # Flat PARKING_SLOT marker on ground between ego and parked car (must NOT occlude camera projection!)
        ground_slot = ObstacleInfo(
            id=-1, type=ObstacleType.PARKING_SLOT, posX=28.0, posY=-2.0, posZ=0.0,
            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=5.5, width=2.5, height=0.1, RedundantValue="",
        )
        legal_car = ObstacleInfo(id=1, type=ObstacleType.CAR, posX=28.0, posY=6.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="")
        viol_rest = ObstacleInfo(id=2, type=ObstacleType.CAR, posX=32.0, posY=-6.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="")
        viol_out = ObstacleInfo(id=3, type=ObstacleType.CAR, posX=46.0, posY=7.2, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.5, RedundantValue="")
        all_static = [ground_slot, legal_car, viol_rest, viol_out]

        def _mock_sticker_ocr(img: np.ndarray) -> str:
            b, g, r = img.mean(axis=(0, 1))
            if r > 190 and b < 90:
                return "C-02"
            if b > 190 and r < 90:
                return "B-07"
            return ""

        ctrl = VLAParkingViolationController(ocr=_MockOCR(_mock_sticker_ocr), max_inspect_dwell_s=0.4)
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = -0.15, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.05
        sensor_range_m = 22.0
        submitted = None
        submit_step = -1
        max_spd = 0.0
        for step_i in range(900):
            # Range-limited perception: ZERO obstacles visible at spawn (-0.15, 0.0)!
            visible_obs = [
                o for o in all_static if math.hypot(float(o.pos_x) - x, float(o.pos_y) - y) <= sensor_range_m
            ]
            if step_i == 0:
                self.assertEqual(len(visible_obs), 0, "Spawn must start with 0 visible obstacles")

            msg = _make_msg(x, y, yaw, v, gear, visible_obs, sub_scene="停车区违规检测任务", used_time=step_i * dt)
            frame_img = np.full((480, 640, 3), 160, dtype=np.uint8)
            for target_obs, color_bgr in ((viol_rest, (20, 20, 235)), (viol_out, (235, 20, 20))):
                if target_obs in visible_obs:
                    projs = project_obstacle_crops(
                        target_obs, x, y, 0.0, yaw, msg.sensor.ego_rgb_cams, [CameraFrame(id="front_cam", frame=frame_img)],
                        other_obstacles=visible_obs,
                    )
                    if projs:
                        x1, y1, x2, y2 = projs[0].bbox_xyxy
                        cv2.rectangle(frame_img, (x1, y1), (x2, y2), color_bgr, -1)

            vc, vla_out = ctrl.step(msg, [CameraFrame(id="front_cam", frame=frame_img)], dt)
            max_spd = max(max_spd, abs(v))
            if vla_out is not None and vla_out.parking_result is not None:
                submitted = vla_out.parking_result
                submit_step = step_i
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(submitted, "Task 2 failed to complete range-limited coverage patrol")
        assert submitted is not None
        self.assertGreater(submit_step, 30, "Task 2 prematurely submitted before patrolling!")
        self.assertEqual(submitted.violating_sticker_ids, ["B-07", "C-02"])
        self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05)

    def test_task3_range_limited_obstacles_real_rules_blue_sedan_and_tricycle(self) -> None:
        # Real-log scenario: spawn at (0, 0) with 0 obstacles visible; FUNCTION_ZONE ahead at x=30..54!
        regions = [
            RegionInfo(id="fz_main", type=RegionType.FUNCTION_ZONE, posX=42.0, posY=0.0, posZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=26.0, width=18.0),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="功能区合规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )
        # 1. Blue sedan ("C-01") -> violates R01 ONLY
        blue_sedan = ObstacleInfo(id=21, type=ObstacleType.CAR, posX=36.0, posY=4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.45, RedundantValue="")
        # 2. Red sedan ("C-02") -> compliant with BOTH R01 and R02
        red_sedan = ObstacleInfo(id=22, type=ObstacleType.CAR, posX=42.0, posY=-4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=4.5, width=1.9, height=1.45, RedundantValue="")
        # 3. Blue tricycle ("C-03") -> violates R02 ONLY (must NOT false-positive R01 "蓝色小轿车"!)
        blue_tricycle = ObstacleInfo(id=23, type=ObstacleType.MOTORCYCLE, posX=49.0, posY=4.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0, length=2.6, width=1.2, height=1.55, RedundantValue="")
        all_static = [blue_sedan, red_sedan, blue_tricycle]

        def _mock_ocr(img: np.ndarray) -> str:
            b, g, r = img.mean(axis=(0, 1))
            if r > 180 and b < 90:
                return "C-02"
            if b > 180 and g > 130:
                return "C-03"
            if b > 180 and r < 90:
                return "C-01"
            return "R01不允许蓝色小轿车\nR02禁止三轮车"

        ctrl = VLAFunctionZoneController(
            ocr=_MockOCR(_mock_ocr),
            max_inspect_dwell_s=0.4,
        )
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = 0.0, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.05
        sensor_range_m = 22.0
        fz_result = None
        submit_step = -1
        for step_i in range(1000):
            visible_obs = [
                o for o in all_static if math.hypot(float(o.pos_x) - x, float(o.pos_y) - y) <= sensor_range_m
            ]
            if step_i == 0:
                self.assertEqual(len(visible_obs), 0)

            msg = _make_msg(x, y, yaw, v, gear, visible_obs, sub_scene="功能区合规检测任务", used_time=step_i * dt)
            frame_img = np.full((480, 640, 3), 150, dtype=np.uint8)
            for target_obs, color_bgr in (
                (blue_sedan, (235, 40, 20)),
                (red_sedan, (20, 30, 235)),
                (blue_tricycle, (235, 160, 20)),
            ):
                if target_obs in visible_obs:
                    projs = project_obstacle_crops(
                        target_obs, x, y, 0.0, yaw, msg.sensor.ego_rgb_cams, [CameraFrame(id="front_cam", frame=frame_img)],
                        other_obstacles=visible_obs,
                    )
                    if projs:
                        x1, y1, x2, y2 = projs[0].bbox_xyxy
                        cv2.rectangle(frame_img, (x1, y1), (x2, y2), color_bgr, -1)

            vc, vla_out = ctrl.step(msg, [CameraFrame(id="front_cam", frame=frame_img)], dt)
            if vla_out is not None and vla_out.function_zone_result is not None:
                fz_result = vla_out.function_zone_result
                submit_step = step_i
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(fz_result, "Task 3 failed to complete range-limited function-zone audit")
        assert fz_result is not None
        self.assertGreater(submit_step, 40, "Task 3 prematurely submitted before patrolling!")
        by_code = {v_entry.rule_code: v_entry.sticker_ids for v_entry in fz_result.violations}
        self.assertEqual(by_code, {"R01": ["C-01"], "R02": ["C-03"]})


if __name__ == "__main__":
    unittest.main()
