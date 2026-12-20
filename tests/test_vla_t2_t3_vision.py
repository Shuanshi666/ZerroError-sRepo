"""Comprehensive unit & digital-twin tests for Dual-Mode Pure-Vision VLA Task 2 & Task 3.

Covers:
1. Exact camera back-projection & multi-view 2D ray triangulation on the real 4-camera MetaCar rig.
2. Task 2 pure-vision mode (`msg.obstacles == []`) on the exact real MetaCar map (`NORMAL_PARKING 30x6`
   + `RESTRICTED_PARKING 30x30`), verifying triangulation, zero false positives, and 100% recall.
3. Task 2 visual pavement cues (yellow/red restricted pavement + white slot-line straddling).
4. Task 3 rule signboard OCR typo repair (`'102黄止三抢理' -> R02禁止三轮车`, never `yellow`!) +
   smooth creep-closer scan from the exact `diag3.txt` spawn `(34.60, -4.05)` without brake-slam stall.
5. Task 3 pure-vision mode (`msg.obstacles == []`) auditing color + vehicle-type rules (`R01`, `R02`)
   via `LightweightVisionClassifier` while rejecting entrance rule codes (`R01`/`R02`) as vehicle stickers.
6. Proactive visual front-obstacle avoidance, instant physical impact recovery, and sustained stall
   reverse escape (`REVERSE_ESCAPE`) + virtual-obstacle A* replanning.
7. Real RapidOCR (`SignboardOCR`) end-to-end sticker box extraction + Chinese signboard rejection.
"""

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

from scenes.vla.vla_camera_projection import project_world_point_to_image
from scenes.vla.vla_function_zone import (
    VLAFunctionZoneController,
    VLAFunctionZoneState,
    _parse_rules_hardened,
)
from scenes.vla.vla_parking_violation import (
    VLAParkingPatrolState,
    VLAParkingViolationController,
    _check_pavement_cues,
    _detect_visual_front_obstacle,
    _extract_sticker_detections,
    _find_candidate_vehicle_patches,
    _pixel_to_world_ray,
    _project_pixel_to_world_plane,
    _resolve_all_camera_poses,
    _triangulate_rays_2d,
)
from scenes.vla.vla_perception import OCRDetection, OCRResult, SignboardOCR, parse_function_zone_rules


def _make_metacar_4cams() -> list[CameraInfo]:
    """Exact 4-camera wide-angle surround rig logged in `diag2.txt` & `diag3.txt`."""
    k_mat = [184.8, 0.0, 320.0, 0.0, 138.6, 240.0, 0.0, 0.0, 1.0]
    return [
        CameraInfo(
            Id="0",
            Position=Vector3(1.67, 0.00, 1.91),
            Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=0.0),
            Fov=120.0,
            IntrinsicMatrix=k_mat,
            ImageW=640,
            ImageH=480,
        ),
        CameraInfo(
            Id="1",
            Position=Vector3(0.00, -1.09, 1.91),
            Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=90.0),
            Fov=120.0,
            IntrinsicMatrix=k_mat,
            ImageW=640,
            ImageH=480,
        ),
        CameraInfo(
            Id="2",
            Position=Vector3(0.00, 1.09, 1.91),
            Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=270.0),
            Fov=120.0,
            IntrinsicMatrix=k_mat,
            ImageW=640,
            ImageH=480,
        ),
        CameraInfo(
            Id="3",
            Position=Vector3(-2.17, 0.00, 1.91),
            Angle=EulerAngle(orix=0.0, oriy=0.0, oriz=180.0),
            Fov=120.0,
            IntrinsicMatrix=k_mat,
            ImageW=640,
            ImageH=480,
        ),
    ]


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
        Sensor=SensorInfo(egoRGBCams=cams or _make_metacar_4cams(), v2xCams=[]),
        ObstacleEntryList=obstacles,
        TrafficLightStateLists=[],
        SceneStatus=SceneStatus(SubSceneName=sub_scene, UsedTime=used_time, TimeLimit=1000.0, EndPoint=None),
    )


def _step_kinematic_car(
    x: float, y: float, yaw: float, v: float, vc, dt: float = 0.0667
) -> tuple[float, float, float, float, GearMode]:
    wheelbase = 2.85
    max_steer = math.radians(33.0)
    if vc.gear == GearMode.PARKING:
        a = -math.copysign(min(abs(v) / dt, 4.0), v)
    elif vc.brake > 0.01:
        a = -math.copysign(min(abs(v) / dt, 4.2 * vc.brake), v) if abs(v) > 0.01 else 0.0
    elif vc.gear == GearMode.REVERSE:
        a = -3.0 * vc.throttle - 0.14 * v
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


class _SimulatedBoxOCR:
    """Deterministic vision-sensor OCR mock that reads hidden ground-truth rendered sticker boxes.

    Encodes each simulated sticker box's exact pixel coordinates inside a hidden tag map keyed by
    image-shape + exact pixel color signature or direct frame lookup, returning realistic
    `OCRDetection(box, text, score)` objects in the cropped ROI's pixel frame!
    """

    def __init__(self, frame_gt_boxes: dict[int, list[tuple[tuple[int, int, int, int], str, float]]]) -> None:
        self._frame_gt_boxes = frame_gt_boxes

    def recognize(self, image: np.ndarray, **_kwargs) -> OCRResult:
        # Match rendered vehicle sticker markers encoded as unique subtle marker pixels or registry
        # We embed a 3-pixel tag in the top-left corner of the original frame, OR read via marker registry.
        # Even simpler: search color-coded sticker patches placed on the rendered scene!
        dets: list[OCRDetection] = []
        h, w = image.shape[:2]
        # Decode unique sticker signature squares rendered at exact projected sticker centers!
        for code, sig_bgr, score in self._frame_gt_boxes.get(-1, []):
            b, g, r = sig_bgr
            mask = (
                (np.abs(image[:, :, 0].astype(np.int16) - b) <= 2)
                & (np.abs(image[:, :, 1].astype(np.int16) - g) <= 2)
                & (np.abs(image[:, :, 2].astype(np.int16) - r) <= 2)
            )
            ys, xs = np.nonzero(mask)
            if xs.size >= 16:
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
                if (x2 - x1) >= 4 and (y2 - y1) >= 4:
                    box = ((float(x1), float(y1)), (float(x2), float(y1)), (float(x2), float(y2)), (float(x1), float(y2)))
                    dets.append(OCRDetection(box=box, text=code, score=score))
        lines = [d.text for d in dets]
        return OCRResult(text="\n".join(lines), lines=lines, detections=dets)


def _render_4cam_world_scene(
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    cams: list[CameraInfo],
    hidden_vehicles: list[dict],
    max_visible_dist_m: float = 16.0,
) -> list[CameraFrame]:
    """Render synthetic 640x480 4-camera RGB frames projecting hidden 3D vehicles & their stickers."""
    blank_frames = [CameraFrame(id=c.id, frame=np.full((480, 640, 3), 115, dtype=np.uint8)) for c in cams]
    cam_poses = _resolve_all_camera_poses(cams, blank_frames, ego_x, ego_y, 0.0, ego_yaw)
    out_frames: list[CameraFrame] = []

    for c in cams:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:240, :] = (205, 195, 185)  # sky
        img[240:, :] = (105, 105, 108)  # uniform gray asphalt road
        cam_pose, intr = cam_poses[c.id]

        # Sort far-to-near so nearer cars occlude farther ones properly
        vis_vehs = []
        for veh in hidden_vehicles:
            d = math.hypot(veh["x"] - cam_pose[0], veh["y"] - cam_pose[1])
            if 1.8 <= d <= max_visible_dist_m:
                vis_vehs.append((d, veh))
        vis_vehs.sort(key=lambda kv: kv[0], reverse=True)

        for d, veh in vis_vehs:
            vx, vy = veh["x"], veh["y"]
            hl = 0.5 * veh["length"]
            hw = 0.5 * veh["width"]
            vh = veh["height"]
            us: list[float] = []
            vs: list[float] = []
            for lx in (-hl, hl):
                for ly in (-hw, hw):
                    for lz in (0.0, vh):
                        pr = project_world_point_to_image((vx + lx, vy + ly, lz), cam_pose, intr)
                        if pr is not None:
                            us.append(pr[0])
                            vs.append(pr[1])
            if len(us) < 4:
                continue
            x1 = int(max(0, math.floor(min(us))))
            x2 = int(min(640, math.ceil(max(us))))
            y1 = int(max(0, math.floor(min(vs))))
            y2 = int(min(480, math.ceil(max(vs))))
            if (x2 - x1) < 16 or (y2 - y1) < 12:
                continue

            # Draw vehicle silhouette with realistic body paint, windshield & wheels
            body_bgr = veh["body_bgr"]
            cv2.rectangle(img, (x1, y1), (x2, y2), body_bgr, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (35, 35, 38), 1)
            bw, bh = x2 - x1, y2 - y1
            if veh.get("shape") == "tricycle":
                # Open handlebar gap on left third + compact rear cargo box
                cv2.rectangle(img, (x1, y1), (x1 + int(0.32 * bw), y1 + int(0.45 * bh)), (180, 180, 182), -1)
            else:
                # Windshield/cabin upper band
                cv2.rectangle(
                    img,
                    (x1 + int(0.18 * bw), y1 + int(0.08 * bh)),
                    (x2 - int(0.18 * bw), y1 + int(0.40 * bh)),
                    (65, 58, 52),
                    -1,
                )
            # Wheels
            wr = max(3, int(0.14 * bh))
            cv2.circle(img, (x1 + int(0.22 * bw), y2 - wr), wr, (25, 25, 28), -1)
            cv2.circle(img, (x2 - int(0.22 * bw), y2 - wr), wr, (25, 25, 28), -1)

            # Project exact 3D sticker center (vx, vy, z=0.95m) and draw detectable sticker patch!
            sp = project_world_point_to_image((vx, vy, veh.get("sticker_z", 0.95)), cam_pose, intr)
            if sp is not None and 10 <= sp[0] <= 630 and 10 <= sp[1] <= 470:
                su, sv = int(round(sp[0])), int(round(sp[1]))
                rad_x = max(5, int(round(intr[0] * 0.35 / max(d, 1.5))))
                rad_y = max(4, int(round(intr[1] * 0.25 / max(d, 1.5))))
                cv2.rectangle(
                    img,
                    (max(0, su - rad_x), max(0, sv - rad_y)),
                    (min(639, su + rad_x), min(479, sv + rad_y)),
                    veh["sig_bgr"],
                    -1,
                )

        out_frames.append(CameraFrame(id=c.id, frame=img))
    return out_frames


class TestVLACameraGeometryAndTriangulation(unittest.TestCase):
    def test_camera_inverse_ray_and_multiview_triangulation_accuracy(self) -> None:
        cams = _make_metacar_4cams()
        dummy_frames = [CameraFrame(id=c.id, frame=np.zeros((480, 640, 3), dtype=np.uint8)) for c in cams]

        # Test exact projection <-> back-projection round-trip across ALL 4 surround cameras at rotated ego pose!
        ego_x, ego_y, ego_z, ego_yaw = 14.2, -5.8, 0.0, math.radians(32.0)
        poses = _resolve_all_camera_poses(cams, dummy_frames, ego_x, ego_y, ego_z, ego_yaw)

        for cid, (cam_pose, intr) in poses.items():
            # Place a world target 7 m directly along camera optical axis + 1.5 m left, z=0.9m
            cx_w, cy_w, _, cyaw, _ = cam_pose
            tx = cx_w + 7.0 * math.cos(cyaw) - 1.5 * math.sin(cyaw)
            ty = cy_w + 7.0 * math.sin(cyaw) + 1.5 * math.cos(cyaw)
            tz = 0.90
            proj = project_world_point_to_image((tx, ty, tz), cam_pose, intr)
            self.assertIsNotNone(proj, f"Camera {cid} failed forward projection")
            assert proj is not None
            u, v, _ = proj

            recovered = _project_pixel_to_world_plane(u, v, cam_pose, intr, z_plane=tz)
            self.assertIsNotNone(recovered, f"Camera {cid} failed ray-plane back-projection")
            assert recovered is not None
            self.assertAlmostEqual(recovered[0], tx, places=4)
            self.assertAlmostEqual(recovered[1], ty, places=4)

        # Test multi-view 2D ray triangulation with unknown Z, +-1.5 px jitter, AND one outlier ray!
        target_xy = (24.5, 16.2)
        target_z = 1.25  # unknown to 2D triangulator!
        rng = np.random.default_rng(7)
        rays = []
        for ex in (16.0, 20.0, 24.0, 28.0, 32.0):
            ps = _resolve_all_camera_poses(cams, dummy_frames, ex, 5.0, 0.0, 0.0)
            cpose, intr = ps["2"]  # left camera looking +Y into RESTRICTED_PARKING
            pr = project_world_point_to_image((target_xy[0], target_xy[1], target_z), cpose, intr)
            assert pr is not None
            u_noisy = pr[0] + float(rng.uniform(-1.5, 1.5))
            v_noisy = pr[1] + float(rng.uniform(-1.5, 1.5))
            o, d = _pixel_to_world_ray(u_noisy, v_noisy, cpose, intr)
            rays.append((o, d, 0.9))
        # Inject one bad outlier ray (25 px off!)
        o_bad, d_bad = _pixel_to_world_ray(pr[0] + 25.0, pr[1], cpose, intr)
        rays.append((o_bad, d_bad, 0.6))

        tri = _triangulate_rays_2d(rays, min_parallax_deg=5.0, max_rms_m=1.5)
        self.assertIsNotNone(tri)
        assert tri is not None
        err = math.hypot(tri[0] - target_xy[0], tri[1] - target_xy[1])
        self.assertLess(err, 0.25, f"Triangulation error too large: {err:.3f} m -> {tri}")


class TestVLATask2PureVision(unittest.TestCase):
    def test_last_ocr_batch_before_submit(self) -> None:
        from unittest.mock import Mock
        ctrl = VLAParkingViolationController(async_ocr=False)
        region = RegionInfo(id="r1", type=RegionType.RESTRICTED_PARKING, posX=20., posY=0., posZ=0.,
                            oriX=0., oriY=0., oriZ=0., length=30., width=6.)
        ctrl.on_start(SceneStaticData(route=[], roads=[], sub_scenes=[],
                      vla_extension=VLAExtension(BuildingInfos=[], Regions=[region])))
        worker = Mock(is_busy=True)
        worker.poll.return_value = []
        ctrl._ocr_worker = worker
        ctrl._request_submission()
        msg = _make_msg(0., 0., 0., 0., GearMode.PARKING, [])
        self.assertIsNone(ctrl.step(msg, [], 0.1)[1])
        worker.is_busy = False
        worker.poll.side_effect = [[("vision", [dict(code="A-19", score=0.95, origin=(15., 0., 1.9),
            direction=(1., 0., 0.), single_xy=(20., 0.), ground_corners=[], has_res_pav=True,
            has_white_line=False, snap_t=0.1)])], []]
        _, result = ctrl.step(msg, [], 0.1)
        self.assertEqual(result.parking_result.violating_sticker_ids, ["A-19"])

    def test_stationary_logged_pose_reverses_without_faking_coverage(self) -> None:
        ctrl = VLAParkingViolationController(ocr=_SimulatedBoxOCR({}), async_ocr=False)
        ctrl.on_start(SceneStaticData(route=[], roads=[], sub_scenes=[],
                      vla_extension=VLAExtension(BuildingInfos=[], Regions=[])))
        x, y, yaw = 32.319, 3.844, -math.radians(191.24)
        msg = _make_msg(x, y, yaw, 0., GearMode.PARKING, [], brake=1.)
        ctrl._elapsed = 65.
        ctrl._coverage_wps = [(26.2, 4.95), (15.93, 4.95)]
        ctrl._add_virtual_obstacle(30.69, 1.85, length_m=4.2, width_m=2.2, tag="veh_B-04")
        self.assertTrue(ctrl._select_next_waypoint(x, y, yaw, msg))
        saw_reverse = False
        for _ in range(325):
            vc, out = ctrl.step(msg, [], 1/15)
            self.assertIsNone(out)
            saw_reverse |= vc.gear == GearMode.REVERSE
            if ctrl._active_cov_idx == 1:
                break
        self.assertTrue(saw_reverse)
        self.assertEqual(ctrl._active_cov_idx, 1)
        self.assertFalse(ctrl._visited_coverage)
        self.assertEqual(len(ctrl._virtual_obstacles), 1)
        ctrl._update_coverage_progress(15.93, 4.95, [])
        self.assertTrue(ctrl._select_next_waypoint(x, y, yaw, msg))
        self.assertEqual(ctrl._active_cov_idx, 0)

    def test_every_camera_scanned_even_with_fixed_ranking(self) -> None:
        ctrl = VLAParkingViolationController(ocr=_SimulatedBoxOCR({}), async_ocr=False)
        cams = _make_metacar_4cams()
        frames = [CameraFrame(id=c.id, frame=np.zeros((480, 640, 3), np.uint8)) for c in cams]
        poses = _resolve_all_camera_poses(cams, frames, 0., 0., 0., 0.)
        msg = _make_msg(0., 0., 0., 0., GearMode.DRIVE, [], cams=cams)
        for _ in range(3):
            ctrl._inspect_visible_targets(0., 0., 0., 0., msg, frames, poses)
        self.assertEqual(set(ctrl._camera_last_scan), {"0", "1", "2", "3"})

    def test_scrub_limited_launch_both_logged_maps(self) -> None:
        for span, cy in ((30., 21.90), (40., 26.10)):
            with self.subTest(span=span):
                regions = [RegionInfo(id=str(i), type=kind, posX=26.2, posY=y, posZ=0.,
                                      oriX=0., oriY=0., oriZ=0., length=l, width=w)
                           for i, (kind, y, l, w) in enumerate((
                               (RegionType.NORMAL_PARKING, 0., 30., 6.),
                               (RegionType.RESTRICTED_PARKING, cy, span, span)))]
                ctrl = VLAParkingViolationController(ocr=_SimulatedBoxOCR({}), async_ocr=False)
                ctrl.on_start(SceneStaticData(route=[], roads=[], sub_scenes=[],
                              vla_extension=VLAExtension(BuildingInfos=[], Regions=regions)))
                x, y, yaw, v, gear = -0.15, 0., 0., 0., GearMode.DRIVE
                cams = _make_metacar_4cams()
                for i in range(150):
                    msg = _make_msg(x,y,yaw,v,gear,[],sub_scene="停车区违规检测任务",used_time=i/15,cams=cams)
                    vc, _ = ctrl.step(msg, [], 1/15)
                    if abs(v) < 0.1:
                        self.assertLessEqual(abs(vc.steering), 0.35)
                    x, y, yaw, v, gear = _step_kinematic_car(x,y,yaw,v,vc,1/15)
                    if y > 5:
                        break
                self.assertGreater(y, 5)

    def test_task2_pavement_cues_restricted_and_white_line_straddling(self) -> None:
        # 1. Vehicle over yellow hatched restricted pavement
        img_res = np.full((300, 400, 3), 95, dtype=np.uint8)
        cv2.rectangle(img_res, (120, 80), (280, 190), (140, 140, 145), -1)
        # Yellow hatched stripes directly under vehicle base (y=190..215)
        for sx in range(125, 275, 18):
            cv2.line(img_res, (sx, 190), (sx + 10, 215), (20, 225, 240), 5)
        has_res, has_wl = _check_pavement_cues(img_res, (120, 80, 280, 190))
        self.assertTrue(has_res, "Failed to detect yellow restricted pavement markings")
        self.assertFalse(has_wl)

        # 2. Vehicle straddling bright white parking-slot line directly under center of bumper
        img_wl = np.full((300, 400, 3), 90, dtype=np.uint8)
        cv2.rectangle(img_wl, (120, 80), (280, 190), (140, 140, 145), -1)
        cv2.line(img_wl, (200, 188), (200, 222), (242, 242, 242), 5)
        has_res2, has_wl2 = _check_pavement_cues(img_wl, (120, 80, 280, 190))
        self.assertFalse(has_res2)
        self.assertTrue(has_wl2, "Failed to detect white parking-line straddling under vehicle center")

        # 3. Legally parked vehicle with white bay dividers only on outer left/right edges
        img_ok = np.full((300, 400, 3), 90, dtype=np.uint8)
        cv2.rectangle(img_ok, (120, 80), (280, 190), (140, 140, 145), -1)
        cv2.line(img_ok, (122, 188), (122, 222), (242, 242, 242), 4)
        cv2.line(img_ok, (278, 188), (278, 222), (242, 242, 242), 4)
        has_res3, has_wl3 = _check_pavement_cues(img_ok, (120, 80, 280, 190))
        self.assertFalse(has_res3)
        self.assertFalse(has_wl3, "False-positived legal car with outer bay lines!")

    def test_task2_pure_vision_empty_obstacles_exact_real_metacar_map(self) -> None:
        """Exact `diag2.txt` map (NORMAL 30x6 + RESTRICTED 30x30) with msg.obstacles == [] on EVERY frame!"""
        regions = [
            RegionInfo(
                id="16606", type=RegionType.NORMAL_PARKING, posX=26.20, posY=0.00, posZ=0.0,
                oriX=0.0, oriY=0.0, oriZ=0.0, length=30.0, width=6.0,
            ),
            RegionInfo(
                id="16846", type=RegionType.RESTRICTED_PARKING, posX=26.20, posY=21.90, posZ=0.0,
                oriX=0.0, oriY=0.0, oriZ=0.0, length=30.0, width=30.0,
            ),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="停车区违规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )

        # Hidden static vehicles (NEVER placed in msg.obstacles — pure 4-camera RGB vision only!):
        hidden_vehicles = [
            # Legal car cleanly inside NORMAL_PARKING (X in [11.2, 41.2], Y in [-3, +3])
            {"code": "L-01", "x": 18.0, "y": 0.0, "length": 4.4, "width": 1.9, "height": 1.5,
             "body_bgr": (175, 175, 180), "sig_bgr": (10, 240, 240)},
            # Violator 1: deep inside 30x30 RESTRICTED_PARKING!
            {"code": "V-01", "x": 22.0, "y": 14.5, "length": 4.4, "width": 1.9, "height": 1.5,
             "body_bgr": (190, 80, 40), "sig_bgr": (240, 10, 240)},
            # Violator 2: deep inside 30x30 RESTRICTED_PARKING (north-east interior)!
            {"code": "V-02", "x": 34.0, "y": 29.0, "length": 4.4, "width": 1.9, "height": 1.5,
             "body_bgr": (40, 170, 50), "sig_bgr": (10, 240, 10)},
            # Violator 3: parked outside NORMAL_PARKING bounds (Y = -4.2, protruding south!)
            {"code": "V-03", "x": 32.0, "y": -4.2, "length": 4.4, "width": 1.9, "height": 1.5,
             "body_bgr": (40, 50, 195), "sig_bgr": (240, 240, 10)},
        ]
        sig_registry = {-1: [(v["code"], v["sig_bgr"], 0.90) for v in hidden_vehicles]}
        cams = _make_metacar_4cams()

        ctrl = VLAParkingViolationController(
            ocr=_SimulatedBoxOCR(sig_registry),
            max_inspect_dwell_s=0.3,
            async_ocr=False,
        )
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = -0.15, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.0667  # real 15 Hz MetaCar rate!
        submitted = None
        max_spd = 0.0
        for step_i in range(2600):
            # CRITICAL: msg.obstacles is 100% EMPTY [] on every single frame!
            msg = _make_msg(x, y, yaw, v, gear, [], sub_scene="停车区违规检测任务", used_time=step_i * dt, cams=cams)
            frames = _render_4cam_world_scene(x, y, yaw, cams, hidden_vehicles, max_visible_dist_m=15.0)
            vc, vla_out = ctrl.step(msg, frames, dt)
            max_spd = max(max_spd, abs(v))
            if vla_out is not None and vla_out.parking_result is not None:
                submitted = vla_out.parking_result
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(submitted, "Task 2 pure-vision patrol failed to finish & submit!")
        assert submitted is not None
        self.assertEqual(
            submitted.violating_sticker_ids,
            ["V-01", "V-02", "V-03"],
            f"Expected exact violators ['V-01', 'V-02', 'V-03'], got {submitted.violating_sticker_ids}",
        )
        self.assertLessEqual(max_spd, 30.0 / 3.6 + 0.05)


class TestVLATask3PureVisionAndRuleHardening(unittest.TestCase):
    def test_task3_rule_ocr_typo_repair_and_creep_closer_no_brake_slam(self) -> None:
        # 1. Exact real-log garbled OCR string MUST repair cleanly (both in shared parser AND controller)!
        shared_rules = parse_function_zone_rules("102黄止三抢理")
        self.assertEqual(len(shared_rules), 1)
        self.assertEqual(shared_rules[0].rule_code, "R02")
        self.assertEqual(shared_rules[0].mode, "forbid")
        self.assertEqual(shared_rules[0].feature_type, "vehicle_type")
        self.assertEqual(shared_rules[0].target_value, "tricycle")

        repaired1, rules1, was_rep1 = _parse_rules_hardened("102黄止三抢理")
        self.assertTrue(was_rep1)
        self.assertEqual(repaired1, "R02禁止三轮车")
        self.assertEqual(len(rules1), 1)
        self.assertEqual(rules1[0].rule_code, "R02")
        self.assertEqual(rules1[0].mode, "forbid")
        self.assertEqual(rules1[0].feature_type, "vehicle_type")
        self.assertEqual(rules1[0].target_value, "tricycle")

        # Multi-line garbled real-style signboard
        repaired2, rules2, _ = _parse_rules_hardened("101不充许篮色小桥车\n102黄止三抢理")
        self.assertEqual(len(rules2), 2)
        self.assertEqual((rules2[0].rule_code, rules2[0].feature_type, rules2[0].target_value, rules2[0].secondary_vehicle_type),
                         ("R01", "color", "blue", "car"))
        self.assertEqual((rules2[1].rule_code, rules2[1].feature_type, rules2[1].target_value),
                         ("R02", "vehicle_type", "tricycle"))

        # 2. Simulate exact `diag3.txt` spawn (34.60, -4.05, ori_z=180) with distance-dependent signboard readability!
        regions = [
            RegionInfo(
                id="17532", type=RegionType.FUNCTION_ZONE, posX=0.0, posY=0.0, posZ=0.0,
                oriX=0.0, oriY=0.0, oriZ=0.0, length=50.0, width=50.0,
            ),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="功能区合规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )

        ego_pos_holder = [34.60]

        class _DistanceSignboardOCR:
            def recognize(self, image, **_kwargs) -> OCRResult:
                if ego_pos_holder[0] > 30.8:
                    # Far away (~10m): tiny text -> garbled R02 only (low score)
                    det = OCRDetection(((260, 200), (360, 200), (360, 225), (260, 225)), "102黄止三抢理", 0.55)
                    return OCRResult(text="102黄止三抢理", lines=["102黄止三抢理"], detections=[det])
                # Close up (< 6m after smooth creep!): crystal clear R01 + R02!
                d1 = OCRDetection(((200, 160), (440, 160), (440, 200), (200, 200)), "R01不允许蓝色小轿车", 0.92)
                d2 = OCRDetection(((200, 205), (440, 205), (440, 245), (200, 245)), "R02禁止三轮车", 0.91)
                return OCRResult(
                    text="R01不允许蓝色小轿车\nR02禁止三轮车",
                    lines=["R01不允许蓝色小轿车", "R02禁止三轮车"],
                    detections=[d1, d2],
                )

        cams = _make_metacar_4cams()
        ctrl = VLAFunctionZoneController(ocr=_DistanceSignboardOCR(), async_ocr=False)
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = 34.60, -4.05, math.pi, 0.0, GearMode.DRIVE
        dt = 0.0667
        blank_frames = [CameraFrame(id=c.id, frame=np.full((480, 640, 3), 120, dtype=np.uint8)) for c in cams]
        locked_step = -1
        for step_i in range(180):
            ego_pos_holder[0] = x
            msg = _make_msg(x, y, yaw, v, gear, [], sub_scene="功能区合规检测任务", used_time=step_i * dt, cams=cams)
            vc, _ = ctrl.step(msg, blank_frames, dt)
            if ctrl.state != VLAFunctionZoneState.SCAN_RULE:
                locked_step = step_i
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertGreater(locked_step, 0, "SCAN_RULE never transitioned out after creeping closer!")
        self.assertLess(x, 31.0, f"Ego failed to creep closer to signboard (stuck at x={x:.2f}m)!")
        self.assertEqual(len(ctrl.rules), 2, f"Expected both R01 and R02 after creep, got {ctrl.rules}")
        self.assertEqual([r.rule_code for r in ctrl.rules], ["R01", "R02"])
        self.assertEqual((ctrl.rules[0].feature_type, ctrl.rules[0].target_value), ("color", "blue"))
        self.assertEqual((ctrl.rules[1].feature_type, ctrl.rules[1].target_value), ("vehicle_type", "tricycle"))

    def test_task3_pure_vision_empty_obstacles_color_and_vehicle_type_audit(self) -> None:
        """Pure-vision Task 3 (`msg.obstacles == []`) auditing R01 (blue sedan) + R02 (tricycle)."""
        regions = [
            RegionInfo(
                id="fz_vis", type=RegionType.FUNCTION_ZONE, posX=16.0, posY=0.0, posZ=0.0,
                oriX=0.0, oriY=0.0, oriZ=0.0, length=28.0, width=22.0,
            ),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="功能区合规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )

        # Hidden vehicles inside FUNCTION_ZONE (X in [2, 30], Y in [-11, +11]):
        hidden_vehicles = [
            # Blue sedan ("C-01") -> violates R01 ONLY!
            {"code": "C-01", "x": 10.0, "y": 4.0, "length": 4.5, "width": 1.9, "height": 1.45,
             "body_bgr": (225, 45, 20), "sig_bgr": (220, 48, 22), "shape": "sedan"},
            # Red sedan ("C-02") -> compliant with BOTH R01 and R02!
            {"code": "C-02", "x": 18.0, "y": -4.0, "length": 4.5, "width": 1.9, "height": 1.45,
             "body_bgr": (22, 32, 225), "sig_bgr": (25, 35, 220), "shape": "sedan"},
            # Yellow compact tricycle ("C-03") -> violates R02 ONLY!
            {"code": "C-03", "x": 24.0, "y": 4.0, "length": 2.1, "width": 1.15, "height": 1.60,
             "body_bgr": (25, 210, 230), "sig_bgr": (28, 205, 225), "shape": "tricycle"},
            # False-positive trap: roadside entrance rule board "R01" -> MUST NOT be reported as a car!
            {"code": "R01", "x": 1.0, "y": 3.4, "length": 1.5, "width": 0.4, "height": 2.0,
             "body_bgr": (225, 45, 20), "sig_bgr": (245, 10, 245), "shape": "sedan"},
        ]
        sig_registry = {-1: [(v["code"], v["sig_bgr"], 0.90) for v in hidden_vehicles]}
        cams = _make_metacar_4cams()

        ctrl = VLAFunctionZoneController(
            ocr=_SimulatedBoxOCR(sig_registry),
            rule_override="R01不允许蓝色小轿车\nR02禁止三轮车",
            max_inspect_dwell_s=0.3,
            async_ocr=False,
        )
        ctrl.on_start(static_data)

        x, y, yaw, v, gear = -3.0, 0.0, 0.0, 0.0, GearMode.DRIVE
        dt = 0.0667
        fz_result = None
        for step_i in range(1800):
            # CRITICAL: msg.obstacles is 100% EMPTY [] on every single frame!
            msg = _make_msg(x, y, yaw, v, gear, [], sub_scene="功能区合规检测任务", used_time=step_i * dt, cams=cams)
            frames = _render_4cam_world_scene(x, y, yaw, cams, hidden_vehicles, max_visible_dist_m=15.0)
            vc, vla_out = ctrl.step(msg, frames, dt)
            if vla_out is not None and vla_out.function_zone_result is not None:
                fz_result = vla_out.function_zone_result
                break
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)

        self.assertIsNotNone(fz_result, "Task 3 pure-vision audit failed to finish & submit!")
        assert fz_result is not None
        by_code = {entry.rule_code: entry.sticker_ids for entry in fz_result.violations}
        self.assertEqual(by_code, {"R01": ["C-01"], "R02": ["C-03"]}, f"Got {by_code}")


class TestVisualObstacleAvoidanceAndReverseEscape(unittest.TestCase):
    def test_visual_front_obstacle_detector_precision_and_recall(self) -> None:
        cams = _make_metacar_4cams()
        # 1. Empty uniform road -> MUST return None
        empty_frames = [CameraFrame(id=c.id, frame=np.full((480, 640, 3), 120, dtype=np.uint8)) for c in cams]
        poses = _resolve_all_camera_poses(cams, empty_frames, 0.0, 0.0, 0.0, 0.0)
        d_empty, _ = _detect_visual_front_obstacle(empty_frames, poses, 0.0)
        self.assertIsNone(d_empty, "False positive on empty uniform frame!")

        # 2. Asphalt road with thin flat white parking lines -> MUST return None
        line_img = np.zeros((480, 640, 3), dtype=np.uint8)
        line_img[:240, :] = (200, 195, 190)
        line_img[240:, :] = (100, 100, 102)
        cv2.line(line_img, (280, 470), (305, 270), (235, 235, 235), 2)
        cv2.line(line_img, (360, 470), (335, 270), (235, 235, 235), 2)
        line_frames = [CameraFrame(id="0", frame=line_img)]
        d_lines, _ = _detect_visual_front_obstacle(line_frames, poses, 0.0)
        self.assertIsNone(d_lines, "False positive on flat white parking lines!")

        # 3. Parked car directly 5.5 m ahead (cam at +1.67 -> 3.83 m ahead of cam!) -> MUST detect!
        car_ahead = [
            {"code": "X-01", "x": 5.8, "y": 0.0, "length": 4.4, "width": 1.9, "height": 1.5,
             "body_bgr": (210, 50, 30), "sig_bgr": (240, 240, 240), "shape": "sedan"}
        ]
        car_frames = _render_4cam_world_scene(0.0, 0.0, 0.0, cams, car_ahead)
        d_car, _ = _detect_visual_front_obstacle(car_frames, poses, 0.0)
        self.assertIsNotNone(d_car, "Failed to detect parked car dead-ahead in front camera!")
        assert d_car is not None
        self.assertLessEqual(d_car, 6.0)

    def test_physical_impact_and_stall_trigger_reverse_escape_and_replan(self) -> None:
        regions = [
            RegionInfo(
                id="fz_esc", type=RegionType.FUNCTION_ZONE, posX=0.0, posY=0.0, posZ=0.0,
                oriX=0.0, oriY=0.0, oriZ=0.0, length=50.0, width=50.0,
            ),
        ]
        static_data = SceneStaticData(
            route=[], roads=[],
            sub_scenes=[SubSceneInfo(SubSceneName="功能区合规检测任务", StartPoint=None, EndPoint=None)],
            vla_extension=VLAExtension(BuildingInfos=[], Regions=regions),
        )
        cams = _make_metacar_4cams()
        blank_frames = [CameraFrame(id=c.id, frame=np.full((480, 640, 3), 120, dtype=np.uint8)) for c in cams]

        # (A) Instant impact recovery (reproducing diag3.txt frame 182: v=2.23 -> 0.37 with brake=0!)
        ctrl = VLAFunctionZoneController(rule_override="R02禁止三轮车", async_ocr=False)
        ctrl.on_start(static_data)
        x, y, yaw, v, gear = 24.0, -2.0, math.pi, 0.0, GearMode.DRIVE
        dt = 0.0667
        # Advance out of SCAN_RULE into PATROL_DRIVE
        for i in range(15):
            msg = _make_msg(x, y, yaw, v, gear, [], used_time=i * dt, cams=cams)
            vc, _ = ctrl.step(msg, blank_frames, dt)
            if ctrl.state == VLAFunctionZoneState.PATROL_DRIVE:
                break
        self.assertEqual(ctrl.state, VLAFunctionZoneState.PATROL_DRIVE)

        # Smoothly accelerate to ~2.0 m/s, then inject sudden uncommanded collision stop (v=0.25 m/s)!
        x, y, yaw, v, gear = 24.0, -2.0, math.pi, 0.0, GearMode.DRIVE
        for s_i in range(120):
            msg_drv = _make_msg(x, y, yaw, v, gear, [], used_time=1.0 + s_i * dt, cams=cams)
            vc, _ = ctrl.step(msg_drv, blank_frames, dt)
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)
            if v >= 1.8:
                break
        self.assertGreaterEqual(v, 1.5, "Failed to build patrol speed prior to impact test")
        hit_x, hit_y = x, y
        msg_hit = _make_msg(hit_x, hit_y, yaw, 0.25, GearMode.DRIVE, [], used_time=4.5, cams=cams)
        ctrl.step(msg_hit, blank_frames, dt)
        self.assertEqual(ctrl.state, VLAFunctionZoneState.REVERSE_ESCAPE, "Impact failed to trigger REVERSE_ESCAPE!")
        self.assertGreaterEqual(len(ctrl._virtual_obstacles), 1, "Impact must record a persistent virtual obstacle!")

        # Step kinematics through REVERSE_ESCAPE -> must back up ~3 m and resume PATROL_DRIVE cleanly!
        x, y, v, gear = hit_x, hit_y, 0.0, GearMode.DRIVE
        saw_reverse_gear = False
        resumed_patrol = False
        for k in range(120):
            msg = _make_msg(x, y, yaw, v, gear, [], used_time=4.6 + k * dt, cams=cams)
            vc, _ = ctrl.step(msg, blank_frames, dt)
            if vc.gear == GearMode.REVERSE:
                saw_reverse_gear = True
            x, y, yaw, v, gear = _step_kinematic_car(x, y, yaw, v, vc, dt)
            if ctrl.state == VLAFunctionZoneState.PATROL_DRIVE:
                resumed_patrol = True
                break
        self.assertTrue(saw_reverse_gear, "REVERSE_ESCAPE never commanded GearMode.REVERSE!")
        self.assertTrue(resumed_patrol, "REVERSE_ESCAPE failed to finish backing & resume PATROL_DRIVE!")
        self.assertGreater(math.hypot(x - hit_x, y - hit_y), 2.2, "Did not reverse far enough away from obstacle!")

        # (B) Sustained stall recovery (reproducing diag3.txt frames 200..700: v=0 while pushing throttle!)
        ctrl2 = VLAParkingViolationController(async_ocr=False)
        ctrl2.on_start(
            SceneStaticData(
                route=[], roads=[], sub_scenes=[],
                vla_extension=VLAExtension(
                    BuildingInfos=[],
                    Regions=[
                        RegionInfo(id="r1", type=RegionType.NORMAL_PARKING, posX=20.0, posY=0.0, posZ=0.0,
                                   oriX=0.0, oriY=0.0, oriZ=0.0, length=30.0, width=6.0)
                    ],
                ),
            )
        )
        for i in range(12):
            ctrl2.step(_make_msg(0.0, 0.0, 0.0, 0.0, GearMode.DRIVE, [], used_time=i * dt, cams=cams), blank_frames, dt)
        self.assertEqual(ctrl2.state, VLAParkingPatrolState.PATROL_DRIVE)
        triggered_stall = False
        for k in range(40):
            # Simulate car wedged against invisible obstacle: speed stays 0.0 even with throttle >= 0.04!
            msg_wedged = _make_msg(10.0, -6.0, 0.0, 0.0, GearMode.DRIVE, [], used_time=1.0 + k * dt, cams=cams, throttle=0.05)
            ctrl2.step(msg_wedged, blank_frames, dt)
            if ctrl2.state == VLAParkingPatrolState.REVERSE_ESCAPE:
                triggered_stall = True
                break
        self.assertTrue(triggered_stall, "Sustained stall failed to trigger REVERSE_ESCAPE within 2.5s!")


class TestRealRapidOCRStickerDetection(unittest.TestCase):
    def test_small_white_door_id_on_yellow_grid(self) -> None:
        img = np.full((480, 640, 3), 90, dtype=np.uint8)
        for x in range(-220, 640, 17):
            cv2.line(img, (x, 400), (x+220, 210), (0, 230, 240), 5)
        cv2.rectangle(img, (200, 232), (357, 310), (18, 15, 195), -1)
        cv2.putText(img, "B-04", (253, 282), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (255, 255, 255), 1, cv2.LINE_AA)
        roi = _find_candidate_vehicle_patches(img, max_patches=1)[0]
        self.assertLess(roi[2] - roi[0], 140)
        detections = _extract_sticker_detections(img, SignboardOCR(min_score=0.35), roi=roi,
                                                 min_height=200, pad_px=12)
        self.assertIn("B-04", [d.code for d in detections])

    def test_real_rapidocr_pure_vision_sticker_boxes_and_signboard_rejection(self) -> None:
        ocr = SignboardOCR(min_score=0.35, enhance_contrast=False)
        img = np.full((480, 640, 3), 110, dtype=np.uint8)
        # Render two white sticker badges on vehicles in the horizon band
        cv2.rectangle(img, (90, 240), (220, 310), (250, 250, 250), -1)
        cv2.putText(img, "C-02", (102, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.rectangle(img, (410, 250), (545, 320), (250, 250, 250), -1)
        cv2.putText(img, "A102", (422, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (10, 10, 10), 3, cv2.LINE_AA)

        dets = _extract_sticker_detections(
            img,
            ocr=ocr,
            min_score=0.35,
            roi=(0.01, 0.30, 0.99, 0.88),
            preserve_hyphen=True,
            min_height=420,
            pad_px=12,
        )
        by_code = {d.code: d for d in dets}
        self.assertIn("C-02", by_code, f"Real RapidOCR missed 'C-02': {dets}")
        self.assertIn("A102", by_code, f"Real RapidOCR missed 'A102': {dets}")
        # Verify original-image pixel coordinates mapped back accurately!
        c02_cx = 0.5 * (by_code["C-02"].bbox_xyxy[0] + by_code["C-02"].bbox_xyxy[2])
        c02_cy = 0.5 * (by_code["C-02"].bbox_xyxy[1] + by_code["C-02"].bbox_xyxy[3])
        self.assertTrue(90 <= c02_cx <= 220 and 235 <= c02_cy <= 315, f"C-02 box mis-mapped: {by_code['C-02']}")
        a102_cx = 0.5 * (by_code["A102"].bbox_xyxy[0] + by_code["A102"].bbox_xyxy[2])
        a102_cy = 0.5 * (by_code["A102"].bbox_xyxy[1] + by_code["A102"].bbox_xyxy[3])
        self.assertTrue(410 <= a102_cx <= 545 and 245 <= a102_cy <= 325, f"A102 box mis-mapped: {by_code['A102']}")


if __name__ == "__main__":
    unittest.main()
