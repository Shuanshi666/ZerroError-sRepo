"""End-to-end offline digital-twin tests for VLA Tasks 1, 2, 3, camera projection, and UnifiedVLAController."""

from __future__ import annotations

import math
from pathlib import Path
import sys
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
    StickerIDTracker,
    extract_sticker_ids,
    fuse_vehicle_type,
    is_function_zone_violation,
    normalize_sticker_code,
    parse_function_zone_rules,
    parse_navigation_instruction,
)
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


if __name__ == "__main__":
    unittest.main()
