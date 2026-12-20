"""VLA Task 3: Function Zone Compliance Audit (功能区合规审查).

Dual-Mode Architecture (works seamlessly BOTH when `msg.obstacles` is populated AND in
real MetaCar pure-vision mode where `msg.obstacles == []` for all static task vehicles):

1. Hardened Entrance Rule Signboard Scan (`SCAN_RULE`):
   - Multi-color (yellow/blue/white) distant-signboard detector + 2x-4x upscaling + sharpening.
   - Smooth creep-closer approach (up to 8.5 m at 1.65 m/s, zero brake-slam deadlock!) when
     spawn-distance text is tiny, low-confidence, or missing `R01` while `R02` is seen.
   - OCR typo repair (`102黄止三抢理 -> R02禁止三轮车`, `101不充许篮色小桥车 -> R01不允许蓝色小轿车`)
     and strict single-character color guard (never misparses `黄止` as `yellow`!).
2. Pure-Vision Surround-Camera Audit (`msg.obstacles == []` — real MetaCar VLA T3):
   - Sweeps `FUNCTION_ZONE` along smooth boustrophedon (serpentine) aisles so every parked car
     comes within <= 6 m of the 4 surround cameras.
   - Scans region-facing cameras asynchronously in `AsyncOCRWorker` with pose-synchronized
     snapshots, ignoring signboard/rule text, to detect vehicle sticker IDs + pixel bboxes.
   - Localizes every vehicle in world `(X, Y)` via exact calibrated camera back-projection +
     multi-view 2D least-squares ray triangulation and verifies membership in `FUNCTION_ZONE`.
   - Extracts foreground-refined vehicle silhouette crops + badge/body subcrops to run
     `color_badge_model.xml` + HSV color classifier AND `vehicle_type_model.xml` + visual size fusion.
3. Defense-in-Depth Collision Avoidance & Smooth Dynamics:
   - Proactive front-camera 3D-corridor visual obstacle detector + persistent virtual obstacle map.
   - Instant impact (`a_inst < -8 m/s^2`) & sustained stall detection -> smooth `REVERSE_ESCAPE`
     and A* replanning around newly discovered virtual obstacles.
   - Pre-turn corner lookahead speed capping to eliminate high-steer tire-scrub `|a| > 5 m/s^2` spikes.
4. CRITICAL RULE: Emits `FunctionZoneResult` ONLY ONCE after completing audit, emitting an entry
   for every parsed `rule_code` (including empty lists when 0 violations exist).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import logging
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import cv2
import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    FunctionZoneResult,
    FunctionZoneViolation,
    ObstacleInfo,
    ObstacleType,
    RegionInfo,
    RegionType,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralController,
    OBB2D,
    ReferencePath,
    SingleVehicleRunner,
    angle_diff,
    clamp,
    find_lead_vehicle,
    find_vulnerable_road_users,
    metacar_ori_z_to_yaw,
    obb_distance,
    obb_intersects,
    project_obstacles,
    wrap_angle,
)
from robust_longitudinal import RobustLongitudinalController  # noqa: E402
from scenes.vla import vla_camera_projection as _cam_proj  # noqa: E402
from scenes.vla import vla_perception as _vla_perc  # noqa: E402
from scenes.vla.vla_camera_projection import (  # noqa: E402
    CropCollector,
    extract_badge_subcrops,
    project_obstacle_crops,
    resolve_camera_world_pose,
)
from scenes.vla.vla_perception import (  # noqa: E402
    AsyncOCRWorker,
    FunctionZoneRule,
    LightweightVisionClassifier,
    OCRStabilizer,
    SignboardOCR,
    StickerIDTracker,
    detect_signboard_crops,
    extract_sticker_ids,
    fuse_vehicle_type,
    is_function_zone_violation,
    normalize_sticker_code,
    parse_function_zone_rules,
)
from scenes.vla.vla_planner import (  # noqa: E402
    InspectionWaypoint,
    NON_BLOCKING_OBS_TYPES,
    StaticVehicleTracker,
    building_to_obb,
    compute_inspection_vantage,
    generate_region_coverage_waypoints,
    obstacle_to_obb,
    plan_vla_grid_path,
    point_in_obb_margin,
    region_to_obb,
    solve_patrol_tsp,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule Signboard OCR Hardening & Distant-Board Detection Helpers
# ---------------------------------------------------------------------------

_RULE_OCR_TYPO_REPAIRS: tuple[tuple[str, str], ...] = (
    ("黄止", "禁止"),
    ("梦止", "禁止"),
    ("林止", "禁止"),
    ("楚止", "禁止"),
    ("慧止", "禁止"),
    ("焚止", "禁止"),
    ("禁正", "禁止"),
    ("禁上", "禁止"),
    ("三抢理", "三轮车"),
    ("三抢车", "三轮车"),
    ("三伦车", "三轮车"),
    ("三抡车", "三轮车"),
    ("三轮军", "三轮车"),
    ("三轮理", "三轮车"),
    ("三抢", "三轮车"),
    ("小桥车", "小轿车"),
    ("小较车", "小轿车"),
    ("小轿军", "小轿车"),
    ("小桥军", "小轿车"),
    ("不充许", "不允许"),
    ("不兄许", "不允许"),
    ("不允许多", "不允许"),
    ("仪允许", "仅允许"),
    ("汉允许", "仅允许"),
    ("仅充许", "仅允许"),
    ("篮色", "蓝色"),
    ("兰色", "蓝色"),
    ("虹色", "红色"),
    ("录色", "绿色"),
    ("禄色", "绿色"),
    ("簧色", "黄色"),
    ("停军", "停车"),
    ("停方", "停放"),
)

_GARBLED_RULE_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])[1IlPBKA](0[1-9]|[1-9]\d?)(?=\s*[:：.\-]?[\u4e00-\u9fff])"
)

_VALID_RULE_KEYWORDS = (
    "禁止",
    "不允许",
    "不得",
    "严禁",
    "不可",
    "不能",
    "禁停",
    "仅允许",
    "只允许",
    "仅限",
    "只限",
    "只能",
    "仅能",
)

_SIGNBOARD_CN_KEYWORDS = (
    "禁止",
    "允许",
    "不得",
    "规则",
    "三轮",
    "小轿车",
    "小汽车",
    "标识",
    "区域",
    "停放",
    "任务",
    "违规",
    "检测",
    "到达",
    "抵达",
    "秒内",
    "分钟",
    "km/h",
    "限速",
    "时速",
    "停车位",
)

_LOCAL_STICKER_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"sticker[_-]?\d{1,4}"
    r"|[A-Za-z]{1,3}[-_ ]?\d{1,4}"
    r"|\d{1,4}[-_ ]?[A-Za-z]{1,3}"
    r")(?!\s*(?:km|m/s|mph|min|sec|秒|分|栋|座|单元|号楼))(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _normalize_rule_ocr_text(raw_text: str) -> tuple[str, bool]:
    """Repair common distant-signboard PP-OCRv4 typos (e.g. '102黄止三抢理' -> 'R02禁止三轮车').

    Returns ``(normalized_text, was_repaired)``.
    """
    if hasattr(_vla_perc, "normalize_rule_ocr_text"):
        repaired = _vla_perc.normalize_rule_ocr_text(raw_text)
        return repaired, (repaired != raw_text.strip())

    text = raw_text.strip()
    if not text:
        return text, False
    orig = text
    text = _GARBLED_RULE_PREFIX_RE.sub(r"R\1", text)
    for bad, good in _RULE_OCR_TYPO_REPAIRS:
        if bad in text:
            text = text.replace(bad, good)
    return text, (text != orig)


def _parse_rules_hardened(raw_text: str) -> tuple[str, list[FunctionZoneRule], bool]:
    """Normalize garbled rule signboard OCR text and parse FunctionZoneRules safely."""
    repaired, was_repaired = _normalize_rule_ocr_text(raw_text)
    if not repaired:
        return "", [], False

    # Guard against stray single-char false color hits when text has NO valid rule keyword AND no 2-char color
    parsed = parse_function_zone_rules(repaired)
    filtered: list[FunctionZoneRule] = []
    for r in parsed:
        if r.feature_type == "color":
            rt = r.raw_text
            has_explicit_color = any(
                tok in rt
                for tok in (
                    "蓝色", "红色", "绿色", "黄色", "白色", "黑色", "橙色", "紫色",
                    "蓝标", "红标", "绿标", "黄标", "白标", "黑标",
                    "蓝牌", "红牌", "绿牌", "黄牌", "贴蓝", "贴红", "贴绿", "贴黄",
                    "蓝车", "红车", "绿车", "黄车", "白车", "黑车",
                )
            )
            has_rule_kw = any(kw in rt for kw in _VALID_RULE_KEYWORDS)
            if not has_explicit_color and not has_rule_kw:
                # Reject spurious single-character color match on pure gibberish!
                continue
        filtered.append(r)
    return repaired, filtered, was_repaired


def _detect_distant_rule_boards(image_bgr: np.ndarray, max_crops: int = 3) -> list[np.ndarray]:
    """Detect both close and distant (small-area) yellow, blue, or white rectangular rule boards."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    if h < 48 or w < 48:
        return []

    crops = list(detect_signboard_crops(image_bgr, max_crops=max_crops))
    if len(crops) >= max_crops:
        return crops[:max_crops]

    # Focus on upper-middle forward region where entrance rule signboards stand
    y_max_search = int(0.82 * h)
    work = image_bgr[:y_max_search, :]
    wh, ww = work.shape[:2]
    work_area = float(wh * ww)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

    masks = [
        (2.5, cv2.inRange(hsv, np.array([14, 55, 85]), np.array([40, 255, 255]))),  # yellow board
        (2.0, cv2.inRange(hsv, np.array([94, 65, 55]), np.array([134, 255, 255]))),  # blue board
        (1.2, cv2.inRange(hsv, np.array([0, 0, 195]), np.array([179, 42, 255]))),  # bright white board
    ]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    scored: list[tuple[float, np.ndarray]] = []
    for weight, mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.0022 * work_area or area > 0.65 * work_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 32 or bh < 16:
                continue
            ar = float(bw) / float(max(1, bh))
            if not (0.55 <= ar <= 6.5):
                continue
            pad_x = max(8, int(round(0.10 * bw)))
            pad_y = max(6, int(round(0.10 * bh)))
            x1 = max(0, bx - pad_x)
            y1 = max(0, by - pad_y)
            x2 = min(w, bx + bw + pad_x)
            y2 = min(h, by + bh + pad_y)
            scored.append((area * weight, image_bgr[y1:y2, x1:x2].copy()))

    scored.sort(key=lambda item: item[0], reverse=True)
    for _, cimg in scored:
        crops.append(cimg)
        if len(crops) >= max_crops:
            break
    return crops[:max_crops]


# ---------------------------------------------------------------------------
# Camera Back-Projection, Triangulation, Sticker Detection & Visual Avoidance
# (Delegates to shared modules when available, with exact local fallbacks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LocalStickerDetection:
    code: str
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    raw_text: str


def _pixel_to_world_ray(
    u: float,
    v: float,
    cam_pose: tuple[float, float, float, float, float],
    intrinsics: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if hasattr(_cam_proj, "pixel_to_world_ray"):
        return _cam_proj.pixel_to_world_ray(u, v, cam_pose, intrinsics)
    cx_w, cy_w, cz_w, cam_yaw, cam_pitch = cam_pose
    fx, fy, cx, cy = intrinsics
    fwd_p = 1.0
    left_p = (cx - float(u)) / max(float(fx), 1e-3)
    up_p = (cy - float(v)) / max(float(fy), 1e-3)
    if abs(cam_pitch) > 1e-4:
        cp = math.cos(cam_pitch)
        sp = math.sin(cam_pitch)
        fwd = fwd_p * cp - up_p * sp
        up = fwd_p * sp + up_p * cp
    else:
        fwd, up = fwd_p, up_p
    cyaw = math.cos(cam_yaw)
    syaw = math.sin(cam_yaw)
    dx = fwd * cyaw - left_p * syaw
    dy = fwd * syaw + left_p * cyaw
    dz = up
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-9:
        return (cx_w, cy_w, cz_w), (cyaw, syaw, 0.0)
    return (cx_w, cy_w, cz_w), (dx / norm, dy / norm, dz / norm)


def _project_pixel_to_world_plane(
    u: float,
    v: float,
    cam_pose: tuple[float, float, float, float, float],
    intrinsics: tuple[float, float, float, float],
    z_plane: float = 0.0,
    max_range_m: float = 38.0,
) -> tuple[float, float, float] | None:
    if hasattr(_cam_proj, "project_pixel_to_world_plane"):
        return _cam_proj.project_pixel_to_world_plane(
            u, v, cam_pose, intrinsics, z_plane=z_plane, max_range_m=max_range_m
        )
    origin, direction = _pixel_to_world_ray(u, v, cam_pose, intrinsics)
    ox, oy, oz = origin
    dx, dy, dz = direction
    if abs(dz) < 1e-4:
        return None
    t = (float(z_plane) - oz) / dz
    if t < 0.6 or t > max_range_m:
        return None
    wx = ox + t * dx
    wy = oy + t * dy
    if math.hypot(wx - ox, wy - oy) > max_range_m:
        return None
    return (wx, wy, float(z_plane))


def _triangulate_rays_2d(
    rays: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], float]],
    min_parallax_deg: float = 5.0,
    max_rms_m: float = 1.8,
) -> tuple[float, float, float] | None:
    def _solve_raw(
        subset: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], float]],
    ) -> tuple[float, float, float] | None:
        if hasattr(_cam_proj, "triangulate_rays_2d"):
            return _cam_proj.triangulate_rays_2d(
                subset, min_parallax_deg=min_parallax_deg, max_rms_m=max_rms_m * 1.5
            )
        parsed: list[tuple[float, float, float, float, float]] = []
        for origin, direction, weight in subset:
            hn = math.hypot(direction[0], direction[1])
            if hn < 1e-3 or weight <= 0.0:
                continue
            parsed.append((origin[0], origin[1], direction[0] / hn, direction[1] / hn, float(weight)))
        if len(parsed) < 2:
            return None
        max_cos = 1.0
        for i in range(len(parsed)):
            ux_i, uy_i = parsed[i][2], parsed[i][3]
            for j in range(i + 1, len(parsed)):
                dot = abs(ux_i * parsed[j][2] + uy_i * parsed[j][3])
                if dot < max_cos:
                    max_cos = dot
        if max_cos > math.cos(math.radians(min_parallax_deg)):
            return None
        a00 = a01 = a11 = b0 = b1 = w_sum = 0.0
        for ox, oy, ux, uy, w in parsed:
            nx, ny = -uy, ux
            rhs = nx * ox + ny * oy
            a00 += w * nx * nx
            a01 += w * nx * ny
            a11 += w * ny * ny
            b0 += w * rhs * nx
            b1 += w * rhs * ny
            w_sum += w
        det = a00 * a11 - a01 * a01
        if det < 1e-6 * max(w_sum * w_sum, 1.0):
            return None
        wx = (a11 * b0 - a01 * b1) / det
        wy = (-a01 * b0 + a00 * b1) / det
        in_front_w = 0.0
        err_sq_sum = 0.0
        for ox, oy, ux, uy, w in parsed:
            fwd = (wx - ox) * ux + (wy - oy) * uy
            if 0.4 <= fwd <= 38.0:
                in_front_w += w
            perp = -(wx - ox) * uy + (wy - oy) * ux
            err_sq_sum += w * perp * perp
        if in_front_w < 0.70 * w_sum:
            return None
        rms = math.sqrt(err_sq_sum / max(w_sum, 1e-9))
        return (wx, wy, rms)

    sol = _solve_raw(rays)
    if sol is None:
        return None
    wx, wy, rms = sol
    if len(rays) >= 4:
        resids: list[float] = []
        for origin, direction, _ in rays:
            hn = math.hypot(direction[0], direction[1])
            if hn < 1e-4:
                resids.append(99.0)
            else:
                ux, uy = direction[0] / hn, direction[1] / hn
                resids.append(abs(-(wx - origin[0]) * uy + (wy - origin[1]) * ux))
        worst_idx = max(range(len(resids)), key=lambda i: resids[i])
        if resids[worst_idx] > max(0.32, 1.85 * rms):
            sol2 = _solve_raw([r for i, r in enumerate(rays) if i != worst_idx])
            if sol2 is not None and sol2[2] < 0.72 * rms:
                wx, wy, rms = sol2
    if rms > max_rms_m:
        return None
    return (wx, wy, rms)


def _resolve_all_camera_poses(
    cam_infos: Sequence[Any],
    frames: Sequence[Any],
    ego_x: float,
    ego_y: float,
    ego_z: float,
    ego_yaw_rad: float,
) -> dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]]:
    if hasattr(_cam_proj, "resolve_all_camera_poses"):
        return _cam_proj.resolve_all_camera_poses(cam_infos, frames, ego_x, ego_y, ego_z, ego_yaw_rad)
    cam_info_map: dict[str, Any] = {str(getattr(c, "id", "")): c for c in cam_infos}
    ori_is_world = _cam_proj._infer_cameras_use_world_ori(cam_infos, ego_yaw_rad)
    out: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]] = {}
    for f in frames:
        img = getattr(f, "frame", None)
        if img is None or getattr(img, "size", 0) == 0:
            continue
        cid = str(getattr(f, "id", ""))
        h, w = img.shape[:2]
        ci = cam_info_map.get(cid)
        if ci is None:
            class _DefaultCam:
                id = cid
                position = None
                orientation = None
                fov = 65.0
                intrinsic_matrix: list[float] = []
                image_width = w
                image_height = h
            ci = _DefaultCam()
        pose = resolve_camera_world_pose(ci, ego_x, ego_y, ego_z, ego_yaw_rad, ori_is_world=ori_is_world)
        intr = _cam_proj._camera_intrinsics(ci, w, h)
        out[cid] = (pose, intr)
    return out


def _extract_sticker_detections(
    image_bgr: np.ndarray,
    ocr: Any,
    min_score: float = 0.35,
    roi: tuple[float, float, float, float] | None = None,
    preserve_hyphen: bool = True,
    min_height: int = 0,
    pad_px: int = 10,
    max_side: int = 960,
    ignore_signboard_lines: bool = True,
) -> list[Any]:
    if isinstance(ocr, SignboardOCR) and hasattr(_vla_perc, "extract_sticker_detections"):
        return _vla_perc.extract_sticker_detections(
            image_bgr,
            ocr=ocr,
            min_score=min_score,
            roi=roi,
            preserve_hyphen=preserve_hyphen,
            min_height=min_height,
            pad_px=pad_px,
            max_side=max_side,
            ignore_signboard_lines=ignore_signboard_lines,
        )
    if image_bgr is None or image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        if max(abs(rx1), abs(ry1), abs(rx2), abs(ry2)) <= 1.0:
            ix1 = max(0, min(w - 1, int(round(rx1 * w))))
            iy1 = max(0, min(h - 1, int(round(ry1 * h))))
            ix2 = max(ix1 + 1, min(w, int(round(rx2 * w))))
            iy2 = max(iy1 + 1, min(h, int(round(ry2 * h))))
        else:
            ix1 = max(0, min(w - 1, int(round(rx1))))
            iy1 = max(0, min(h - 1, int(round(ry1))))
            ix2 = max(ix1 + 1, min(w, int(round(rx2))))
            iy2 = max(iy1 + 1, min(h, int(round(ry2))))
        sub = image_bgr[iy1:iy2, ix1:ix2]
    else:
        ix1, iy1, ix2, iy2 = 0, 0, w, h
        sub = image_bgr

    sh, sw = sub.shape[:2]
    if sh < 8 or sw < 8:
        return []

    is_real_ocr = isinstance(ocr, SignboardOCR)
    scale_x = 1.0
    scale_y = 1.0
    eff_pad = 0
    if is_real_ocr:
        cur_w, cur_h = sw, sh
        if max_side > 0 and max(cur_h, cur_w) > max_side:
            s = float(max_side) / float(max(cur_h, cur_w))
            nw = max(1, int(round(cur_w * s)))
            nh = max(1, int(round(cur_h * s)))
            scale_x *= nw / float(cur_w)
            scale_y *= nh / float(cur_h)
            cur_w, cur_h = nw, nh
        if min_height > 0 and cur_h < min_height:
            s = float(min_height) / float(max(1, cur_h))
            nw = max(1, int(round(cur_w * s)))
            if nw > 1280:
                s = 1280.0 / float(max(1, cur_w))
                nw = 1280
                nh = max(1, int(round(cur_h * s)))
            else:
                nh = min_height
            scale_x *= nw / float(cur_w)
            scale_y *= nh / float(cur_h)
        eff_pad = max(0, int(pad_px))

    found: list[_LocalStickerDetection] = []
    seen_keys: set[tuple[str, int, int]] = set()
    passes = (False, True) if is_real_ocr else (False,)
    for enhance in passes:
        try:
            res = ocr.recognize(
                sub,
                input_format="bgr",
                roi=None,
                enhance_contrast=enhance,
                min_score=min_score,
                min_height=min_height,
                pad_px=pad_px,
                line_separator=" ",
                max_side=max_side,
            )
        except TypeError:
            res = ocr.recognize(sub, input_format="bgr")
        except Exception:
            continue

        if res.detections:
            for det in res.detections:
                raw_txt = str(det.text or "").strip()
                if not raw_txt:
                    continue
                if ignore_signboard_lines and any(kw in raw_txt for kw in _SIGNBOARD_CN_KEYWORDS):
                    continue
                if ignore_signboard_lines and sum(1 for ch in raw_txt if "\u4e00" <= ch <= "\u9fff") >= 2:
                    continue
                bx1 = int(clamp(math.floor(ix1 + (det.x_min - eff_pad) / max(scale_x, 1e-4)), 0, w - 1))
                by1 = int(clamp(math.floor(iy1 + (det.y_min - eff_pad) / max(scale_y, 1e-4)), 0, h - 1))
                bx2 = int(clamp(math.ceil(ix1 + (det.x_max - eff_pad) / max(scale_x, 1e-4)), bx1 + 1, w))
                by2 = int(clamp(math.ceil(iy1 + (det.y_max - eff_pad) / max(scale_y, 1e-4)), by1 + 1, h))
                for m in _LOCAL_STICKER_RE.finditer(raw_txt):
                    code = normalize_sticker_code(m.group(1), preserve_hyphen=preserve_hyphen)
                    if not code:
                        continue
                    dedup_key = (code, (bx1 + bx2) // 32, (by1 + by2) // 32)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    found.append(
                        _LocalStickerDetection(
                            code=code,
                            bbox_xyxy=(bx1, by1, bx2, by2),
                            score=float(det.score),
                            raw_text=raw_txt,
                        )
                    )
        elif res.text:
            raw_txt = str(res.text).strip()
            if ignore_signboard_lines and (
                any(kw in raw_txt for kw in _SIGNBOARD_CN_KEYWORDS)
                or sum(1 for ch in raw_txt if "\u4e00" <= ch <= "\u9fff") >= 2
            ):
                continue
            for m in _LOCAL_STICKER_RE.finditer(raw_txt):
                code = normalize_sticker_code(m.group(1), preserve_hyphen=preserve_hyphen)
                if code:
                    found.append(
                        _LocalStickerDetection(
                            code=code,
                            bbox_xyxy=(ix1, iy1, ix2, iy2),
                            score=0.75,
                            raw_text=raw_txt,
                        )
                    )
        if found:
            break
    return found


def _refine_vehicle_bbox_around_sticker(
    image_bgr: np.ndarray,
    sticker_bbox: tuple[int, int, int, int],
    dist_m: float,
    fx: float,
    fy: float,
) -> tuple[int, int, int, int]:
    """Segment the actual vehicle silhouette around a detected sticker (preserves natural aspect ratio!)."""
    h, w = image_bgr.shape[:2]
    sx1, sy1, sx2, sy2 = sticker_bbox
    scx = 0.5 * (sx1 + sx2)
    scy = 0.5 * (sy1 + sy2)
    sw = max(8.0, float(sx2 - sx1))
    sh = max(8.0, float(sy2 - sy1))

    d_eff = clamp(dist_m, 2.0, 24.0)
    est_w = clamp(fx * 3.4 / d_eff, max(32.0, sw * 2.2), float(w) * 0.78)
    est_h = clamp(fy * 1.65 / d_eff, max(24.0, sh * 2.0), float(h) * 0.68)

    wx1 = int(max(0, math.floor(scx - 0.80 * est_w)))
    wx2 = int(min(w, math.ceil(scx + 0.80 * est_w)))
    wy1 = int(max(0, math.floor(scy - 0.60 * est_h)))
    wy2 = int(min(h, math.ceil(scy + 0.95 * est_h)))
    if (wx2 - wx1) < 20 or (wy2 - wy1) < 16:
        return (
            int(max(0, sx1 - 12)),
            int(max(0, sy1 - 10)),
            int(min(w, sx2 + 12)),
            int(min(h, sy2 + 18)),
        )

    patch = image_bgr[wy1:wy2, wx1:wx2]
    ph, pw = patch.shape[:2]
    # Dual background reference (top=sky/backdrop, bottom=asphalt road) so sky never merges into vehicle blob!
    top_strip = patch[: min(3, ph), :, :].reshape(-1, 3).astype(np.float32)
    bot_strip = patch[max(0, ph - 3) :, :, :].reshape(-1, 3).astype(np.float32)
    if top_strip.shape[0] >= 6 and bot_strip.shape[0] >= 6:
        bg_top = np.median(top_strip, axis=0)
        bg_bot = np.median(bot_strip, axis=0)
        pf = patch.astype(np.float32)
        d_top = np.linalg.norm(pf - bg_top[None, None, :], axis=2)
        d_bot = np.linalg.norm(pf - bg_bot[None, None, :], axis=2)
        fg = (np.minimum(d_top, d_bot) > 28.0).astype(np.uint8) * 255
        lx1, ly1 = max(0, sx1 - wx1), max(0, sy1 - wy1)
        lx2, ly2 = min(pw, sx2 - wx1), min(ph, sy2 - wy1)
        fg[ly1:ly2, lx1:lx2] = 255
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        seed_lbl = int(labels[min(ph - 1, max(0, (ly1 + ly2) // 2)), min(pw - 1, max(0, (lx1 + lx2) // 2))])
        if seed_lbl > 0 and n_lbl > 1:
            bx = int(stats[seed_lbl, cv2.CC_STAT_LEFT])
            by = int(stats[seed_lbl, cv2.CC_STAT_TOP])
            bw = int(stats[seed_lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[seed_lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[seed_lbl, cv2.CC_STAT_AREA])
            if bw >= max(16, int(sw * 1.2)) and bh >= max(12, int(sh * 1.2)) and area >= int(0.18 * bw * bh):
                pad_x = max(3, int(round(0.09 * bw)))
                pad_y = max(3, int(round(0.09 * bh)))
                return (
                    max(0, wx1 + bx - pad_x),
                    max(0, wy1 + by - pad_y),
                    min(w, wx1 + bx + bw + pad_x),
                    min(h, wy1 + by + bh + pad_y),
                )

    fx1 = int(max(0, math.floor(scx - 0.52 * est_w)))
    fx2 = int(min(w, math.ceil(scx + 0.52 * est_w)))
    fy1 = int(max(0, math.floor(scy - 0.42 * est_h)))
    fy2 = int(min(h, math.ceil(scy + 0.72 * est_h)))
    return (fx1, fy1, max(fx1 + 16, fx2), max(fy1 + 14, fy2))


def _find_candidate_vehicle_patches(image_bgr: np.ndarray, max_patches: int = 3) -> list[tuple[int, int, int, int]]:
    h, w = image_bgr.shape[:2]
    if h < 120 or w < 160:
        return []
    y_top = int(0.34 * h)
    y_bot = int(0.84 * h)
    band = image_bgr[y_top:y_bot, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    vivid = cv2.inRange(hsv, np.array([0, 75, 65]), np.array([179, 255, 255]))
    bright_white = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([179, 48, 255]))
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 65, 165)
    k_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 7))
    edge_blobs = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_edge, iterations=2)
    mask = cv2.bitwise_or(cv2.bitwise_or(vivid, bright_white), edge_blobs)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: list[tuple[float, tuple[int, int, int, int]]] = []
    band_area = float(band.shape[0] * band.shape[1])
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.002 * band_area or area > 0.35 * band_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 22 or bh < 14:
            continue
        ar = float(bw) / float(max(1, bh))
        if not (0.45 <= ar <= 5.5):
            continue
        pad_x = max(12, int(0.22 * bw))
        pad_y = max(10, int(0.22 * bh))
        x1 = max(0, bx - pad_x)
        y1 = max(0, y_top + by - pad_y)
        x2 = min(w, bx + bw + pad_x)
        y2 = min(h, y_top + by + bh + pad_y)
        cands.append((area, (x1, y1, x2, y2)))
    cands.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in cands[:max_patches]]


def _detect_visual_front_obstacle(
    frames: Sequence[CameraFrame],
    cam_poses: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]],
    steering_cmd: float = 0.0,
) -> tuple[float | None, int]:
    """Detect an unmapped 3D obstacle directly in ego's forward corridor (`cam 0`)."""
    front_img: np.ndarray | None = None
    front_id: str = ""
    for f in frames:
        img = getattr(f, "frame", None)
        if img is None or getattr(img, "size", 0) == 0:
            continue
        cid = str(getattr(f, "id", "") or "")
        low = cid.lower()
        if cid == "0" or "front" in low or "main" in low or "center" in low:
            front_img = img
            front_id = cid
            break
    if front_img is None or front_id not in cam_poses:
        return None, 1

    cam_pose, intr = cam_poses[front_id]
    _, _, cz, _, _ = cam_pose
    fx, fy, cx, cy = intr
    h, w = front_img.shape[:2]
    if h < 120 or w < 160 or cz < 0.5:
        return None, 1

    scale = 0.5 if w >= 480 else 1.0
    if scale < 1.0:
        small = cv2.resize(front_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = front_img
    sh, sw = small.shape[:2]
    sfx, sfy, scx, scy = fx * scale, fy * scale, cx * scale, cy * scale

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 4.5:
        return None, 1

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    v_ref_top = int(clamp(scy - sfy * (-cz / 2.6), 0, sh - 6))
    v_ref_bot = int(clamp(scy - sfy * (-cz / 1.5), v_ref_top + 4, sh))
    u_ref_l = int(clamp(scx - sfx * (0.9 / 2.1), 0, sw - 8))
    u_ref_r = int(clamp(scx + sfx * (0.9 / 2.1), u_ref_l + 6, sw))
    road_patch = lab[v_ref_top:v_ref_bot:2, u_ref_l:u_ref_r:2, :].reshape(-1, 3)
    if road_patch.shape[0] < 8:
        return None, 1
    road_med = np.median(road_patch, axis=0)

    def _box_occupancy(u1: int, u2: int, v1: int, v2: int) -> tuple[float, float, float, float]:
        if u2 - u1 < 6 or v2 - v1 < 4:
            return 0.0, 0.0, 0.0, 0.0
        sub_lab = lab[v1:v2, u1:u2, :]
        d_l = np.abs(sub_lab[:, :, 0] - road_med[0])
        d_a = np.abs(sub_lab[:, :, 1] - road_med[1])
        d_b = np.abs(sub_lab[:, :, 2] - road_med[2])
        dev = (d_l + 1.8 * d_a + 1.8 * d_b) > 38.0
        dev_ratio = float(np.mean(dev))
        v_e = float(np.mean(gx[v1:v2, u1:u2]))
        h_e = float(np.mean(gy[v1:v2, u1:u2]))
        sat = float(np.mean((hsv[v1:v2, u1:u2, 1] > 75) & (hsv[v1:v2, u1:u2, 2] > 45)))
        return dev_ratio, v_e, h_e, sat

    closest_dist: float | None = None
    clear_side = 1
    for d_cam in (2.8, 4.0, 5.5, 7.5):
        lat_shift = -0.30 * clamp(steering_cmd, -1.0, 1.0) * ((d_cam / 5.0) ** 1.3)
        u1 = int(clamp(scx - sfx * ((lat_shift + 1.05) / d_cam), 0, sw - 6))
        u2 = int(clamp(scx - sfx * ((lat_shift - 1.05) / d_cam), u1 + 6, sw))
        v_top = int(clamp(scy - sfy * ((1.35 - cz) / d_cam), 0, sh - 8))
        v_mid = int(clamp(scy - sfy * ((0.62 - cz) / d_cam), v_top + 3, sh - 4))
        v_bot = int(clamp(scy - sfy * ((0.12 - cz) / d_cam), v_mid + 3, sh))

        dev_up, ve_up, he_up, sat_up = _box_occupancy(u1, u2, v_top, v_mid)
        dev_lo, ve_lo, he_lo, sat_lo = _box_occupancy(u1, u2, v_mid, v_bot)
        dev_all = 0.5 * (dev_up + dev_lo)
        ve_all = 0.5 * (ve_up + ve_lo)
        he_all = 0.5 * (he_up + he_lo)
        sat_all = 0.5 * (sat_up + sat_lo)

        solid_vertical = (dev_up >= 0.28 and dev_lo >= 0.26) or (dev_all >= 0.44 and dev_up >= 0.20)
        structured = (ve_all >= 12.0 and he_all >= 12.0) or (ve_all >= 18.0) or (sat_all >= 0.26)
        if solid_vertical and structured:
            closest_dist = max(0.8, d_cam - 0.75)
            ul1 = int(clamp(scx - sfx * ((lat_shift + 2.7) / d_cam), 0, sw - 6))
            ul2 = int(clamp(scx - sfx * ((lat_shift + 1.1) / d_cam), ul1 + 4, sw))
            ur1 = int(clamp(scx - sfx * ((lat_shift - 1.1) / d_cam), 0, sw - 6))
            ur2 = int(clamp(scx - sfx * ((lat_shift - 2.7) / d_cam), ur1 + 4, sw))
            dev_l, _, _, _ = _box_occupancy(ul1, ul2, v_top, v_bot)
            dev_r, _, _, _ = _box_occupancy(ur1, ur2, v_top, v_bot)
            clear_side = 1 if dev_l <= dev_r else -1
            break

    return closest_dist, clear_side


# ---------------------------------------------------------------------------
# Pure-Vision Track State & T3 Controller
# ---------------------------------------------------------------------------


@dataclass
class _VisualFZTrack:
    sticker_id: str
    rays: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = field(default_factory=list)
    single_xy_samples: list[tuple[float, float, float]] = field(default_factory=list)
    triangulated_xy: tuple[float, float] | None = None
    triangulated_rms: float = 99.0
    best_xy: tuple[float, float] | None = None
    obs_count: int = 0
    max_score: float = 0.0
    min_dist_m: float = 999.0
    last_seen_t: float = 0.0
    color_votes: Counter[str] = field(default_factory=Counter)
    vtype_votes: Counter[str] = field(default_factory=Counter)
    span_samples: list[tuple[float, float, float]] = field(default_factory=list)  # (span_m, height_m, dist_m)

    def add_observation(
        self,
        origin_xyz: tuple[float, float, float],
        dir_xyz: tuple[float, float, float],
        score: float,
        single_xy: tuple[float, float] | None,
        color_pred: tuple[str, float] | None,
        vtype_pred: tuple[str, float] | None,
        now_t: float,
        est_span_m: float | None = None,
        est_height_m: float | None = None,
    ) -> None:
        self.obs_count += 1
        self.max_score = max(self.max_score, float(score))
        self.last_seen_t = now_t

        should_add_ray = len(self.rays) < 4
        if not should_add_ray:
            last_o, last_d, _ = self.rays[-1]
            moved = math.hypot(origin_xyz[0] - last_o[0], origin_xyz[1] - last_o[1])
            dot = clamp(
                dir_xyz[0] * last_d[0] + dir_xyz[1] * last_d[1] + dir_xyz[2] * last_d[2],
                -1.0,
                1.0,
            )
            if moved >= 0.25 or dot < math.cos(math.radians(4.5)):
                should_add_ray = True
        if should_add_ray:
            self.rays.append((origin_xyz, dir_xyz, max(0.3, float(score))))
            if len(self.rays) > 24:
                self.rays.pop(0)

        dist_est = 10.0
        if single_xy is not None:
            dist_est = math.hypot(single_xy[0] - origin_xyz[0], single_xy[1] - origin_xyz[1])
            w_s = max(0.2, float(score) / max(1.0, dist_est * 0.25))
            self.single_xy_samples.append((single_xy[0], single_xy[1], w_s))
            if len(self.single_xy_samples) > 20:
                self.single_xy_samples.pop(0)
            self.min_dist_m = min(self.min_dist_m, dist_est)

        tri = _triangulate_rays_2d(self.rays, min_parallax_deg=5.0, max_rms_m=1.8)
        if tri is not None:
            self.triangulated_xy = (tri[0], tri[1])
            self.triangulated_rms = tri[2]
            self.best_xy = self.triangulated_xy
            dist_est = math.hypot(tri[0] - origin_xyz[0], tri[1] - origin_xyz[1])
            self.min_dist_m = min(self.min_dist_m, dist_est)
        elif self.single_xy_samples:
            xs = sorted(p[0] for p in self.single_xy_samples)
            ys = sorted(p[1] for p in self.single_xy_samples)
            mid = len(xs) // 2
            self.best_xy = (xs[mid], ys[mid])

        if (
            est_span_m is not None
            and est_height_m is not None
            and 2.0 <= dist_est <= 13.0
            and 0.8 <= est_span_m <= 12.0
            and 0.7 <= est_height_m <= 4.2
        ):
            self.span_samples.append((float(est_span_m), float(est_height_m), float(dist_est)))
            if len(self.span_samples) > 24:
                self.span_samples.pop(0)

        dist_w = clamp(1.3 - 0.05 * dist_est, 0.35, 1.15)
        if color_pred is not None:
            c_lbl, c_conf = color_pred
            w_int = max(1, int(round(12.0 * max(0.3, float(c_conf)) * dist_w)))
            self.color_votes[c_lbl] += w_int
        if vtype_pred is not None:
            v_lbl, v_conf = vtype_pred
            w_int = max(1, int(round(12.0 * max(0.3, float(v_conf)) * dist_w)))
            self.vtype_votes[v_lbl] += w_int

    def resolve_vehicle_type(self) -> str:
        """Fuse multi-frame visual classifier votes with multi-view physical footprint span."""
        vis_lbl = self.vtype_votes.most_common(1)[0][0] if self.vtype_votes else "unknown"
        total_v = sum(self.vtype_votes.values())
        vis_conf = (self.vtype_votes[vis_lbl] / float(total_v)) if total_v > 0 else 0.0

        # Check multi-view angular diversity so end-on views never bias length estimates
        max_ang_deg = 0.0
        for i in range(len(self.rays)):
            d1 = self.rays[i][1]
            n1 = math.hypot(d1[0], d1[1])
            if n1 < 1e-4:
                continue
            for j in range(i + 1, len(self.rays)):
                d2 = self.rays[j][1]
                n2 = math.hypot(d2[0], d2[1])
                if n2 < 1e-4:
                    continue
                dot = clamp((d1[0] * d2[0] + d1[1] * d2[1]) / (n1 * n2), -1.0, 1.0)
                ang = math.degrees(math.acos(dot))
                if ang > max_ang_deg:
                    max_ang_deg = ang

        if len(self.span_samples) >= 2 and max_ang_deg >= 18.0:
            spans = sorted(s[0] for s in self.span_samples)
            heights = sorted(s[1] for s in self.span_samples)
            p85_span = spans[min(len(spans) - 1, int(round(0.85 * (len(spans) - 1))))]
            p15_span = spans[max(0, int(round(0.15 * (len(spans) - 1))))]
            med_h = heights[len(heights) // 2]
            # Multi-view physical footprint: p85 approximates true length, p15 approximates width
            # A neighbouring vehicle can merge into the crop. Reject the
            # broad cluster only with repeated narrow end and side views.
            if len(spans) >= 8 and p15_span <= 1.8 and spans[len(spans) // 2] <= 2.4:
                p85_span = spans[len(spans) // 2]
            if p85_span <= 3.15:
                fused, _ = fuse_vehicle_type(
                    vis_lbl if vis_lbl != "unknown" else None,
                    vis_conf,
                    None,
                    length_m=p85_span,
                    width_m=min(p15_span, 1.45),
                    height_m=med_h,
                )
                return fused
            if 3.4 <= p85_span <= 5.6 and med_h <= 2.05:
                # Definitely passenger car/SUV scale (rejects false tricycle/bus/truck predictions!)
                fused, _ = fuse_vehicle_type(
                    vis_lbl if vis_lbl in ("sedan", "suv") else "sedan",
                    max(0.55, vis_conf),
                    None,
                    length_m=p85_span,
                    width_m=max(1.75, min(p15_span, 2.1)),
                    height_m=med_h,
                )
                return fused
            if p85_span >= 6.0:
                fused, _ = fuse_vehicle_type(
                    vis_lbl if vis_lbl != "unknown" else None,
                    vis_conf,
                    None,
                    length_m=p85_span,
                    width_m=max(2.15, p15_span),
                    height_m=med_h,
                )
                return fused
        return vis_lbl

    def is_confirmed(self) -> bool:
        return self.obs_count >= 2 or (self.obs_count == 1 and self.max_score >= 0.78)

    def is_audited(self, needs_color: bool, needs_vtype: bool) -> bool:
        if not self.is_confirmed():
            return False
        if needs_color and sum(self.color_votes.values()) < 16:
            return False
        if needs_vtype and sum(self.vtype_votes.values()) < 16:
            return False
        return True


class VLAFunctionZoneState(Enum):
    SCAN_RULE = "SCAN_RULE"
    PATROL_DRIVE = "PATROL_DRIVE"
    INSPECT_HOLD = "INSPECT_HOLD"
    REVERSE_ESCAPE = "REVERSE_ESCAPE"
    SUBMIT_DONE = "SUBMIT_DONE"


def _build_fz_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 30.0 / 3.6
    cfg.vehicle.default_cruise_margin_mps = 0.70
    cfg.lateral.k_lookahead = 0.60
    cfg.lateral.min_lookahead = 3.0
    cfg.lateral.max_lookahead = 14.0
    cfg.lateral.pure_pursuit_weight = 0.65
    cfg.longitudinal.comfort_decel = 1.65
    cfg.longitudinal.max_lat_accel = 1.65
    cfg.longitudinal.precision_stop_enter_dist = 8.5
    cfg.longitudinal.precision_stop_tol = 0.30
    return cfg


class VLAFunctionZoneController(BaseSceneController):
    """Dual-mode rule-reading, patrol, visual classification & reporting controller for VLA Task 3."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        vision_clf: LightweightVisionClassifier | None = None,
        rule_override: str | None = None,
        ocr_interval_frames: int = 2,
        max_inspect_dwell_s: float = 2.8,
        safety_submit_time_s: float = 920.0,
        collect_crops_dir: str | Path | None = None,
        coverage_spacing_m: float = 14.0,
        coverage_radius_m: float = 8.5,
        async_ocr: bool = True,
        enable_pure_vision: bool = True,
        enable_visual_avoidance: bool = True,
    ) -> None:
        super().__init__(config or _build_fz_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.38, enhance_contrast=True)
        self.vision_clf = vision_clf or LightweightVisionClassifier()
        self.rule_stabilizer = OCRStabilizer(window_size=6, min_votes=2, fuzzy_threshold=0.84)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=3)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)
        use_sync_ocr = (not async_ocr) or (not isinstance(self.ocr, SignboardOCR))
        self._ocr_worker = AsyncOCRWorker(sync_mode=use_sync_ocr, name="VLA-T3-OCR")

        self._rule_override = rule_override
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s
        self.coverage_spacing_m = max(8.0, float(coverage_spacing_m))
        self.coverage_radius_m = max(4.5, float(coverage_radius_m))
        self.enable_pure_vision = bool(enable_pure_vision)
        self.enable_visual_avoidance = bool(enable_visual_avoidance)

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules: list[FunctionZoneRule] = []
        self._rules_locked: bool = False
        self._best_rule_quality: float = -1.0
        self._rules_by_code: dict[str, tuple[float, FunctionZoneRule]] = {}
        self._scan_start_xy: tuple[float, float] | None = None
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._scan_elapsed: float = 0.0
        self._scan_attempts: int = 0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._replan_attempts: int = 0
        self._logged_sensors: bool = False

        # Dual-mode perception state
        self._has_lidar_obstacles: bool = False
        self._zone_target_ids: list[int] = []
        self._zone_obs_map: dict[int, ObstacleInfo] = {}
        self._logged_target_ids: set[int] = set()
        self._extra_info_stickers: dict[int, str] = {}
        self._color_votes: dict[int, Counter[str]] = {}
        self._vtype_votes: dict[int, Counter[str]] = {}
        self._visual_tracks: dict[str, _VisualFZTrack] = {}
        self._vision_scan_cycle: int = 0
        self._virtual_obstacles: list[ObstacleInfo] = []
        self._next_virtual_id: int = -1000

        self._coverage_wps: list[tuple[float, float]] = []
        self._visited_coverage: set[int] = set()
        self._active_mode: str = ""  # "vantage" | "vision_vantage" | "coverage"
        self._active_wp: InspectionWaypoint | None = None
        self._active_vision_sid: str | None = None
        self._active_cov_idx: int | None = None
        self._active_goal_xy: tuple[float, float] | None = None
        self._nav_path: ReferencePath | None = None
        self._visited_targets: set[int] = set()
        self._visited_vision_sids: set[str] = set()
        self._submitted_output: VLAExtensionOutput | None = None

        # Visual obstacle avoidance, impact/stall detection & reverse escape state
        self._prev_speed: float | None = None
        self._prev_cmd_throttle: float = 0.0
        self._prev_cmd_brake: float = 0.0
        self._prev_cmd_steer: float = 0.0
        self._stall_timer: float = 0.0
        self._stall_anchor_xy: tuple[float, float] | None = None
        self._visual_obs_streak: int = 0
        self._visual_obs_dist: float | None = None
        self._visual_obs_clear_side: int = 1
        self._escape_phase: str = ""
        self._escape_timer: float = 0.0
        self._escape_start_xy: tuple[float, float] | None = None
        self._escape_steer: float = 0.0
        self._escape_target_dist: float = 3.2
        self._wp_escape_counts: dict[str, int] = {}

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.rule_stabilizer.reset()
        self.static_tracker.reset()
        self.sticker_tracker.reset()
        self._ocr_worker.reset()

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules = []
        self._rules_locked = False
        self._best_rule_quality = -1.0
        self._rules_by_code = {}
        self._scan_start_xy = None
        self._frame_count = 0
        self._elapsed = 0.0
        self._scan_elapsed = 0.0
        self._scan_attempts = 0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._replan_attempts = 0
        self._logged_sensors = False
        self._has_lidar_obstacles = False
        self._zone_target_ids = []
        self._zone_obs_map = {}
        self._logged_target_ids = set()
        self._extra_info_stickers = {}
        self._color_votes = {}
        self._vtype_votes = {}
        self._visual_tracks = {}
        self._vision_scan_cycle = 0
        self._virtual_obstacles = []
        self._next_virtual_id = -1000
        self._coverage_wps = []
        self._visited_coverage = set()
        self._active_mode = ""
        self._active_wp = None
        self._active_vision_sid = None
        self._active_cov_idx = None
        self._active_goal_xy = None
        self._nav_path = None
        self._visited_targets = set()
        self._visited_vision_sids = set()
        self._submitted_output = None

        self._prev_speed = None
        self._prev_cmd_throttle = 0.0
        self._prev_cmd_brake = 0.0
        self._prev_cmd_steer = 0.0
        self._stall_timer = 0.0
        self._stall_anchor_xy = None
        self._visual_obs_streak = 0
        self._visual_obs_dist = None
        self._visual_obs_clear_side = 1
        self._escape_phase = ""
        self._escape_timer = 0.0
        self._escape_start_xy = None
        self._escape_steer = 0.0
        self._escape_target_dist = 3.2
        self._wp_escape_counts = {}

        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()
        self._ocr_worker.start()

        if self._rule_override:
            _, parsed, _ = _parse_rules_hardened(self._rule_override)
            self.rules = parsed or parse_function_zone_rules(self._rule_override)
            self._rules_locked = True
            logger.info("VLA-T3 Rule override locked: %s", self.rules)

    def on_finish(self, telemetry) -> None:
        self._ocr_worker.stop()
        super().on_finish(telemetry)

    def _log_frame1_diagnostics(
        self,
        ego_x: float,
        ego_y: float,
        ego_len: float,
        ego_w: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
    ) -> None:
        ego_cams = list(msg.sensor.ego_rgb_cams or []) if msg.sensor else []
        logger.info(
            "VLA-T3 Spawn=(%.2f,%.2f) Ego=(%.2fx%.2f) Cams=%s Frames=%d Obs=%d",
            ego_x,
            ego_y,
            ego_len,
            ego_w,
            [c.id for c in ego_cams],
            len(frames),
            len(msg.obstacles or []),
        )
        for ci in ego_cams[:6]:
            cpos = getattr(ci, "position", None)
            cori = getattr(ci, "orientation", None)
            logger.info(
                "  Cam id=%s pos=(%.2f,%.2f,%.2f) ori=(%.1f,%.1f,%.1f) fov=%.1f size=%dx%d K=%s",
                ci.id,
                float(getattr(cpos, "x", 0.0)) if cpos else 0.0,
                float(getattr(cpos, "y", 0.0)) if cpos else 0.0,
                float(getattr(cpos, "z", 0.0)) if cpos else 0.0,
                float(getattr(cori, "ori_x", 0.0)) if cori else 0.0,
                float(getattr(cori, "ori_y", 0.0)) if cori else 0.0,
                float(getattr(cori, "ori_z", 0.0)) if cori else 0.0,
                float(getattr(ci, "fov", 0.0)),
                int(getattr(ci, "image_width", 0)),
                int(getattr(ci, "image_height", 0)),
                [round(float(x), 1) for x in (getattr(ci, "intrinsic_matrix", None) or [])[:6]],
            )
        vla_ext = self.static_data.vla_extension if self.static_data else None
        if vla_ext is not None:
            logger.info("VLA-T3 Map: %d buildings, %d regions", len(vla_ext.buildings), len(vla_ext.regions))
            for b in vla_ext.buildings[:24]:
                logger.info(
                    "  Building id=%s name='%s' pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1fx%.1f)",
                    b.id,
                    b.name,
                    float(b.pos_x),
                    float(b.pos_y),
                    float(b.ori_z),
                    float(b.length),
                    float(b.width),
                    float(b.height),
                )
            for r in vla_ext.regions[:48]:
                logger.info(
                    "  Region id=%s type=%s pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1f)",
                    r.id,
                    r.type.name if hasattr(r.type, "name") else str(r.type),
                    float(r.pos_x),
                    float(r.pos_y),
                    float(r.ori_z),
                    float(r.length),
                    float(r.width),
                )

    def _add_virtual_obstacle(
        self,
        wx: float,
        wy: float,
        length_m: float = 4.0,
        width_m: float = 2.4,
        ori_z_deg: float = 0.0,
        tag: str = "visual",
    ) -> ObstacleInfo:
        for idx, existing in enumerate(self._virtual_obstacles):
            if math.hypot(float(existing.pos_x) - wx, float(existing.pos_y) - wy) <= 2.3:
                nx = 0.65 * float(existing.pos_x) + 0.35 * wx
                ny = 0.65 * float(existing.pos_y) + 0.35 * wy
                updated = ObstacleInfo(
                    id=existing.id,
                    type=ObstacleType.CAR,
                    posX=nx,
                    posY=ny,
                    posZ=0.0,
                    velX=0.0,
                    velY=0.0,
                    velZ=0.0,
                    oriX=0.0,
                    oriY=0.0,
                    oriZ=existing.ori_z,
                    length=max(float(existing.length), length_m),
                    width=max(float(existing.width), width_m),
                    height=1.55,
                    RedundantValue=existing.extra_info,
                )
                self._virtual_obstacles[idx] = updated
                return updated

        vid = self._next_virtual_id
        self._next_virtual_id -= 1
        obs = ObstacleInfo(
            id=vid,
            type=ObstacleType.CAR,
            posX=float(wx),
            posY=float(wy),
            posZ=0.0,
            velX=0.0,
            velY=0.0,
            velZ=0.0,
            oriX=0.0,
            oriY=0.0,
            oriZ=float(ori_z_deg),
            length=float(length_m),
            width=float(width_m),
            height=1.55,
            RedundantValue=tag,
        )
        self._virtual_obstacles.append(obs)
        logger.info("VLA-T3 Added virtual obstacle #%d (%s) at (%.2f, %.2f)", vid, tag, wx, wy)
        return obs

    def _combined_obstacles(self, msg: SimCarMsg) -> list[ObstacleInfo]:
        real_obs = list(msg.obstacles or [])
        if not self._virtual_obstacles:
            return real_obs
        if not real_obs:
            return list(self._virtual_obstacles)
        merged = list(real_obs)
        for v_obs in self._virtual_obstacles:
            if all(
                math.hypot(float(o.pos_x) - float(v_obs.pos_x), float(o.pos_y) - float(v_obs.pos_y)) > 2.5
                for o in real_obs
                if o.type not in NON_BLOCKING_OBS_TYPES
            ):
                merged.append(v_obs)
        return merged

    @staticmethod
    def _ordered_camera_frames(frames: list[CameraFrame]) -> list[tuple[str, np.ndarray]]:
        if not frames:
            return []
        front: list[tuple[str, np.ndarray]] = []
        other: list[tuple[str, np.ndarray]] = []
        for f in frames:
            img = getattr(f, "frame", None)
            if img is None or img.size == 0:
                continue
            fid = str(getattr(f, "id", "") or "")
            low = fid.lower()
            if "front" in low or "main" in low or "center" in low or fid == "0":
                front.append((fid, img))
            else:
                other.append((fid, img))
        return front + other

    # -----------------------------------------------------------------------
    # Hardened Rule Signboard OCR (Upscaling + Sharpening + Typo Repair)
    # -----------------------------------------------------------------------

    def _ocr_rule_board_job(
        self,
        ordered: list[tuple[str, np.ndarray]],
        attempt_idx: int,
    ) -> dict[str, Any] | None:
        """Execute upscaled multi-candidate rule-board OCR in AsyncOCRWorker thread."""
        cams_to_scan = ordered[:1] if attempt_idx < 2 else ordered[:2]
        best_res: dict[str, Any] | None = None
        best_rank = -1.0
        is_real_ocr = isinstance(self.ocr, SignboardOCR)

        for cam_idx, (cam_id, img) in enumerate(cams_to_scan):
            crops = _detect_distant_rule_boards(img, max_crops=2) if cam_idx == 0 else []
            cands: list[tuple[np.ndarray, tuple[float, float, float, float] | None, int, int]] = []
            for c in crops:
                cands.append((c, None, 220, 20))
            if cam_idx == 0 and is_real_ocr:
                # Central entrance 2x zoom crop (critical for 120-deg FOV wide-angle 640x480 camera!)
                cands.append((img, (0.14, 0.12, 0.86, 0.74), 460, 12))
            cands.append((img, (0.04, 0.04, 0.96, 0.82), 0, 0))

            for cand_img, roi, min_h, pad in cands:
                # Optionally sharpen tiny cropped boards on retry attempts
                work_img = cand_img
                if roi is None and is_real_ocr and min(cand_img.shape[:2]) < 120:
                    blur = cv2.GaussianBlur(cand_img, (0, 0), 1.2)
                    work_img = cv2.addWeighted(cand_img, 1.5, blur, -0.5, 0)
                try:
                    res = self.ocr.recognize(
                        work_img,
                        input_format="bgr",
                        roi=roi,
                        min_height=min_h,
                        pad_px=pad,
                        line_separator="\n",
                    )
                except TypeError:
                    try:
                        res = self.ocr.recognize(work_img, input_format="bgr", roi=roi, line_separator="\n")
                    except TypeError:
                        res = self.ocr.recognize(work_img, input_format="bgr", roi=roi)
                except Exception as exc:  # pragma: no cover
                    logger.warning("VLA-T3 Rule OCR error on cam=%s: %s", cam_id, exc)
                    continue

                if not res.text:
                    continue
                repaired_text, parsed, was_repaired = _parse_rules_hardened(res.text)
                if not parsed:
                    continue
                if res.detections:
                    mean_score = sum(d.score for d in res.detections) / len(res.detections)
                else:
                    mean_score = 0.85

                has_valid_kw = any(kw in repaired_text for kw in _VALID_RULE_KEYWORDS)
                has_r01 = any(r.rule_code == "R01" for r in parsed)
                rank = (
                    float(len(parsed)) * 0.45
                    + (0.25 if has_r01 else 0.0)
                    + (0.20 if has_valid_kw else -0.25)
                    + mean_score
                    - (0.16 if was_repaired else 0.0)
                )
                if rank > best_rank:
                    best_rank = rank
                    best_res = {
                        "raw_text": res.text,
                        "repaired_text": repaired_text,
                        "parsed": parsed,
                        "mean_score": float(mean_score),
                        "was_repaired": was_repaired,
                        "has_valid_kw": has_valid_kw,
                        "rank": rank,
                        "cam_id": cam_id,
                    }
                    if self.collector.enabled:
                        self.collector.save_crop("rule_boards", f"t3_{cam_id}", cand_img)
                # Fast exit if we got a crystal-clear clean multi-rule read
                if best_res is not None and mean_score >= 0.84 and has_valid_kw and not was_repaired and len(parsed) >= 2:
                    return best_res
        return best_res

    def _consume_rule_ocr_results(self) -> None:
        results = self._ocr_worker.poll()
        for item in results:
            if not isinstance(item, tuple) or len(item) != 3 or item[0] != "rule":
                continue
            payload = item[1]
            if not isinstance(payload, dict):
                continue
            repaired_text: str = payload["repaired_text"]
            parsed_rules: list[FunctionZoneRule] = payload["parsed"]
            mean_score: float = payload["mean_score"]
            was_repaired: bool = payload["was_repaired"]
            has_valid_kw: bool = payload["has_valid_kw"]
            rank: float = payload["rank"]

            if not parsed_rules:
                continue

            # Record best per-code rule seen so far (handles partial multi-line reads across creep frames!)
            for r in parsed_rules:
                prev = self._rules_by_code.get(r.rule_code)
                r_qual = mean_score - (0.12 if was_repaired else 0.0) + (0.15 if has_valid_kw else -0.2)
                if prev is None or r_qual > prev[0]:
                    self._rules_by_code[r.rule_code] = (r_qual, r)

            if rank > self._best_rule_quality or len(parsed_rules) > len(self.rules):
                self._best_rule_quality = rank
                self.rules = parsed_rules
                logger.info(
                    "VLA-T3 Rule candidate updated (score=%.2f, repaired=%s, raw='%s'): %s",
                    mean_score,
                    was_repaired,
                    payload["raw_text"].replace("\n", " | "),
                    self.rules,
                )

            codes = {r.rule_code for r in parsed_rules}
            missing_r01_while_later_seen = ("R01" not in codes) and any(
                c in codes for c in ("R02", "R03", "R04")
            )
            clean_read = has_valid_kw and (mean_score >= 0.72) and (not missing_r01_while_later_seen)

            if clean_read:
                stable = self.rule_stabilizer.update(repaired_text)
                if stable is not None:
                    _, stable_rules, _ = _parse_rules_hardened(stable)
                    if stable_rules:
                        self.rules = stable_rules
                    self._rules_locked = True
                    logger.info("VLA-T3 Rules locked (consensus): %s", self.rules)
                    return

                has_explicit_code = any(r.rule_code in repaired_text.upper() for r in parsed_rules)
                if mean_score >= 0.85 and has_explicit_code and not was_repaired:
                    self._rules_locked = True
                    logger.info("VLA-T3 Rules locked (high-conf=%.2f): %s", mean_score, self.rules)
                    return

    def _scan_rule_board(self, frames: list[CameraFrame]) -> None:
        self._consume_rule_ocr_results()
        if self._rules_locked or not frames or self._ocr_worker.is_busy:
            return
        ordered = self._ordered_camera_frames(frames)
        if not ordered:
            return
        attempt = self._scan_attempts
        self._scan_attempts += 1
        snap = [(cid, img.copy()) for cid, img in ordered]

        def _job(o=snap, a=attempt):
            res = self._ocr_rule_board_job(o, a)
            return ("rule", res, None) if res is not None else None

        self._ocr_worker.submit(_job)
        if self._ocr_worker.sync_mode:
            self._consume_rule_ocr_results()

    def _finalize_locked_rules_on_timeout(self) -> None:
        """Merge accumulated distinct clean rule codes (e.g. R01 + R02) when locking via timeout."""
        if len(self._rules_by_code) > len(self.rules):
            merged = [
                rule
                for _, (q, rule) in sorted(self._rules_by_code.items(), key=lambda kv: kv[0])
                if q >= 0.35
            ]
            if merged:
                self.rules = merged
        self._rules_locked = True
        logger.info("VLA-T3 Rules locked (timeout fallback): %s", self.rules)

    # -----------------------------------------------------------------------
    # Smooth Serpentine (Boustrophedon) Function-Zone Coverage Planner
    # -----------------------------------------------------------------------

    def _init_coverage_plan(self, ego_x: float, ego_y: float) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        buildings = list(vla_ext.buildings) if vla_ext else []
        fz_regions = [r for r in regions if r.type == RegionType.FUNCTION_ZONE]

        if not fz_regions:
            self._coverage_wps = generate_region_coverage_waypoints(
                regions=regions,
                target_types=(RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING, RegionType.FUNCTION_ZONE),
                buildings=buildings,
                start_xy=(ego_x, ego_y),
                spacing_m=self.coverage_spacing_m,
                standoff_m=4.2,
                avoid_restricted=True,
            )
            self._visited_coverage = set()
            logger.info("VLA-T3 Coverage plan (fallback): %d waypoints", len(self._coverage_wps))
            return

        bld_obbs = [building_to_obb(b) for b in buildings]
        res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

        def _is_safe(px: float, py: float) -> bool:
            if any(point_in_obb_margin(px, py, b, margin=2.1) for b in bld_obbs):
                return False
            if any(point_in_obb_margin(px, py, r, margin=1.6) for r in res_obbs):
                return False
            return True

        def _axis_samples(span: float, step: float) -> list[float]:
            if span <= step:
                return [0.0]
            n = max(2, int(math.ceil(span / step)))
            margin = min(0.45 * step, 0.22 * span, 6.0)
            usable = max(0.0, span - 2.0 * margin)
            if usable < 1.0:
                return [0.0]
            return [-0.5 * usable + usable * (i / max(1, n - 1)) for i in range(n)]

        # Build clean serpentine (boustrophedon) lawnmower paths for each FUNCTION_ZONE!
        ordered_wps: list[tuple[float, float]] = []
        # Order regions nearest to ego first
        rem_fz = sorted(fz_regions, key=lambda r: math.hypot(float(r.pos_x) - ego_x, float(r.pos_y) - ego_y))
        cur_x, cur_y = ego_x, ego_y

        for reg in rem_fz:
            obb = region_to_obb(reg)
            c, s = math.cos(obb.yaw), math.sin(obb.yaw)
            lane_step = min(12.5, self.coverage_spacing_m)
            xs_l = _axis_samples(obb.length, lane_step)
            ys_l = _axis_samples(obb.width, lane_step)

            # Orient sweep lanes starting from the corner closest to ego!
            ex_l = (cur_x - obb.cx) * c + (cur_y - obb.cy) * s
            ey_l = -(cur_x - obb.cx) * s + (cur_y - obb.cy) * c
            if ex_l > 0.0:
                xs_l = list(reversed(xs_l))
            if ey_l > 0.0:
                ys_l = list(reversed(ys_l))

            # Sweep along whichever axis aligns better with entry direction from ego -> smooth entry!
            sweep_along_x = abs(ex_l) >= abs(ey_l)
            zone_pts: list[tuple[float, float]] = []
            if sweep_along_x:
                for row_i, ly in enumerate(ys_l):
                    row_xs = xs_l if (row_i % 2 == 0) else list(reversed(xs_l))
                    for lx in row_xs:
                        wx = obb.cx + lx * c - ly * s
                        wy = obb.cy + lx * s + ly * c
                        if _is_safe(wx, wy):
                            zone_pts.append((wx, wy))
            else:
                for col_i, lx in enumerate(xs_l):
                    col_ys = ys_l if (col_i % 2 == 0) else list(reversed(ys_l))
                    for ly in col_ys:
                        wx = obb.cx + lx * c - ly * s
                        wy = obb.cy + lx * s + ly * c
                        if _is_safe(wx, wy):
                            zone_pts.append((wx, wy))

            ordered_wps.extend(zone_pts)
            if zone_pts:
                cur_x, cur_y = zone_pts[-1]

        self._coverage_wps = ordered_wps
        self._visited_coverage = set()
        logger.info(
            "VLA-T3 Coverage plan (serpentine): %d waypoints covering %d function zones -> %s",
            len(self._coverage_wps),
            len(fz_regions),
            [(round(p[0], 1), round(p[1], 1)) for p in self._coverage_wps[:12]],
        )

    def _update_coverage_progress(self, ego_x: float, ego_y: float, obstacles: Sequence[ObstacleInfo]) -> None:
        if not self._coverage_wps or self.state == VLAFunctionZoneState.SCAN_RULE:
            return
        static_obbs = [
            obstacle_to_obb(o, min_size=0.8)
            for o in obstacles
            if o.type not in NON_BLOCKING_OBS_TYPES
        ]
        eff_cov_radius = self.coverage_radius_m if self._has_lidar_obstacles else min(self.coverage_radius_m, 6.2)
        for idx, (wx, wy) in enumerate(self._coverage_wps):
            if idx in self._visited_coverage:
                continue
            d = math.hypot(wx - ego_x, wy - ego_y)
            if d <= eff_cov_radius:
                self._visited_coverage.add(idx)
            elif d <= 14.0 and any(point_in_obb_margin(wx, wy, obb, margin=1.6) for obb in static_obbs):
                self._visited_coverage.add(idx)

    def _refresh_zone_targets(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.FUNCTION_ZONE]

        selected: list[int] = []
        for obs in static_vehicles:
            oid = int(obs.id)
            if self.static_tracker.is_dynamic(oid):
                continue
            obs_obb = obstacle_to_obb(obs, min_size=0.8)
            in_zone = (not fz_obbs) or any(obb_intersects(obs_obb, fz) for fz in fz_obbs)
            if in_zone:
                selected.append(oid)
                self._zone_obs_map[oid] = obs
                if oid not in self._logged_target_ids:
                    self._logged_target_ids.add(oid)
                    logger.info(
                        "VLA-T3 Discovered zone veh#%d type=%s pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1fx%.1f) info='%s'",
                        oid,
                        obs.type.name if hasattr(obs.type, "name") else str(obs.type),
                        float(obs.pos_x),
                        float(obs.pos_y),
                        float(obs.ori_z),
                        float(obs.length),
                        float(obs.width),
                        float(obs.height),
                        obs.extra_info or "",
                    )
                if obs.extra_info:
                    norm = normalize_sticker_code(str(obs.extra_info), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[oid] = norm
        self._zone_target_ids = sorted(set(selected))

    def _needs_color_and_vtype(self) -> tuple[bool, bool]:
        needs_color = any(r.feature_type == "color" for r in self.rules)
        needs_vtype = any(
            (r.feature_type == "vehicle_type") or (r.secondary_vehicle_type is not None)
            for r in self.rules
        )
        return needs_color, needs_vtype

    def _target_color_hint(self) -> str | None:
        color_targets = [r.target_value for r in self.rules if r.feature_type == "color"]
        if len(color_targets) == 1:
            return color_targets[0]
        for c_t in color_targets:
            if c_t in ("black", "orange", "purple"):
                return c_t
        return None

    def _is_vehicle_audited(self, vid: int) -> bool:
        has_sticker = self.sticker_tracker.is_confirmed(vid)
        needs_color, needs_vtype = self._needs_color_and_vtype()
        has_color = (not needs_color) or (sum(self._color_votes.get(vid, Counter()).values()) >= 20)
        has_vtype = (not needs_vtype) or (sum(self._vtype_votes.get(vid, Counter()).values()) >= 20)
        return has_sticker and has_color and has_vtype

    # -----------------------------------------------------------------------
    # Dual-Mode Vehicle Inspection (Lidar Crops + Pure-Vision Surround Audit)
    # -----------------------------------------------------------------------

    def _ocr_sticker_batch_job(
        self,
        tasks: list[tuple[int, str, float, float, np.ndarray]],
    ) -> tuple[str, list[tuple[int, str, float, float, list[str]]], None]:
        out: list[tuple[int, str, float, float, list[str]]] = []
        for vid, cam_id, dist_m, quality, crop_bgr in tasks:
            found_ids: list[str] = []
            for sub in extract_badge_subcrops(crop_bgr)[:3]:
                found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                if found_ids:
                    break
            if found_ids:
                out.append((vid, cam_id, dist_m, quality, found_ids))
        return ("stickers", out, None)

    def _ocr_pure_vision_audit_job(
        self,
        snapshots: list[
            tuple[str, np.ndarray, tuple[float, float, float, float, float], tuple[float, float, float, float], float]
        ],
        needs_color: bool,
        needs_vtype: bool,
        target_color_hint: str | None,
        rule_codes: set[str],
        deep_patch_scan: bool,
    ) -> tuple[str, list[dict[str, Any]], None]:
        """Scan surround cameras directly for vehicle stickers + classify color & vehicle type!"""
        findings: list[dict[str, Any]] = []
        for cam_id, img, cam_pose, intr, snap_t in snapshots:
            h, w = img.shape[:2]
            fx, fy, _, _ = intr
            dets = _extract_sticker_detections(
                img,
                ocr=self.ocr,
                min_score=0.35,
                roi=(0.01, 0.30, 0.99, 0.88),
                preserve_hyphen=True,
                min_height=420,
                pad_px=12,
                max_side=960,
                ignore_signboard_lines=True,
            )
            if (not dets or deep_patch_scan) and isinstance(self.ocr, SignboardOCR):
                seen_codes = {d.code for d in dets}
                patch_rois: list[tuple[float, float, float, float]] = list(_find_candidate_vehicle_patches(img, max_patches=3))
                if not dets and deep_patch_scan:
                    patch_rois.extend([(0.0, 0.34, 0.56, 0.84), (0.44, 0.34, 1.0, 0.84)])
                for pbox in patch_rois:
                    sub_dets = _extract_sticker_detections(
                        img,
                        ocr=self.ocr,
                        min_score=0.35,
                        roi=pbox,
                        preserve_hyphen=True,
                        min_height=200,
                        pad_px=12,
                        max_side=800,
                        ignore_signboard_lines=True,
                    )
                    for sd in sub_dets:
                        if sd.code not in seen_codes:
                            seen_codes.add(sd.code)
                            dets.append(sd)

            for det in dets:
                # NEVER mistake entrance rule codes ("R01", "R02") for parked vehicle stickers!
                if det.code.upper() in rule_codes or re.fullmatch(r"R0?\d", det.code.upper()):
                    continue

                sx1, sy1, sx2, sy2 = det.bbox_xyxy
                uc = 0.5 * (sx1 + sx2)
                vc = 0.5 * (sy1 + sy2)
                origin, direction = _pixel_to_world_ray(uc, vc, cam_pose, intr)

                p_sticker = _project_pixel_to_world_plane(uc, vc, cam_pose, intr, z_plane=0.95, max_range_m=30.0)
                d_est = (
                    math.hypot(p_sticker[0] - origin[0], p_sticker[1] - origin[1])
                    if p_sticker is not None
                    else 8.5
                )
                veh_bbox = _refine_vehicle_bbox_around_sticker(img, det.bbox_xyxy, d_est, fx, fy)
                vx1, vy1, vx2, vy2 = veh_bbox
                veh_crop = img[vy1:vy2, vx1:vx2]
                if veh_crop.size == 0 or veh_crop.shape[0] < 12 or veh_crop.shape[1] < 12:
                    continue

                p_ground_c = _project_pixel_to_world_plane(
                    0.5 * (vx1 + vx2), float(vy2), cam_pose, intr, z_plane=0.0, max_range_m=30.0
                )
                if p_sticker is not None and p_ground_c is not None:
                    single_xy: tuple[float, float] | None = (
                        0.55 * p_sticker[0] + 0.45 * p_ground_c[0],
                        0.55 * p_sticker[1] + 0.45 * p_ground_c[1],
                    )
                elif p_sticker is not None:
                    single_xy = (p_sticker[0], p_sticker[1])
                elif p_ground_c is not None:
                    single_xy = (p_ground_c[0], p_ground_c[1])
                else:
                    single_xy = None

                # Build color subcrops covering BOTH badge/sticker neighborhood AND vehicle body panels
                color_pred: tuple[str, float] | None = None
                if needs_color:
                    sw = max(8, sx2 - sx1)
                    sh = max(8, sy2 - sy1)
                    nx1 = max(0, sx1 - int(0.8 * sw))
                    ny1 = max(0, sy1 - int(0.8 * sh))
                    nx2 = min(w, sx2 + int(0.8 * sw))
                    ny2 = min(h, sy2 + int(0.8 * sh))
                    sticker_nbr = img[ny1:ny2, nx1:nx2]
                    subcrops = extract_badge_subcrops(veh_crop)
                    if sticker_nbr.size > 0 and sticker_nbr.shape[0] >= 12 and sticker_nbr.shape[1] >= 12:
                        subcrops.insert(1, sticker_nbr)
                    color_pred = self.vision_clf.predict_color_badge_for_rule(
                        subcrops, target_color=target_color_hint
                    )

                vtype_pred: tuple[str, float] | None = None
                est_span_m: float | None = None
                est_h_m: float | None = None
                if needs_vtype:
                    # Un-stretch anisotropic camera crops (MetaCar K has fx=184.8, fy=138.6 -> fx/fy=1.333!)
                    # so vehicle_type_model.xml sees exact square-pixel physical aspect ratio!
                    aspect_corr = float(fx) / max(float(fy), 1.0)
                    if abs(aspect_corr - 1.0) > 0.05:
                        corr_h = max(12, int(round(veh_crop.shape[0] * aspect_corr)))
                        vtype_crop = cv2.resize(veh_crop, (veh_crop.shape[1], corr_h), interpolation=cv2.INTER_LINEAR)
                    else:
                        vtype_crop = veh_crop
                    v_lbl, v_conf = self.vision_clf.predict_vehicle_type(vtype_crop)
                    vtype_pred = (v_lbl, v_conf)

                    eff_d = (
                        math.hypot(single_xy[0] - origin[0], single_xy[1] - origin[1])
                        if single_xy is not None
                        else d_est
                    )
                    # Pinhole scaling uses optical depth, not radial range.
                    # Off-axis views also stretch the apparent horizontal span.
                    cos_view = 1.0 / math.hypot(1.0, (uc - intr[2]) / fx)
                    eff_d *= cos_view
                    est_span_m = (eff_d * cos_view * float(vx2 - vx1) / max(fx, 1.0)) / 1.18
                    est_h_m = (eff_d * float(vy2 - vy1) / max(fy, 1.0)) / 1.18

                if self.collector.enabled:
                    self.collector.save_crop("t3_vision", det.code, veh_crop, tag=cam_id)

                findings.append(
                    {
                        "code": det.code,
                        "score": float(det.score),
                        "cam_id": cam_id,
                        "origin": origin,
                        "direction": direction,
                        "single_xy": single_xy,
                        "color_pred": color_pred,
                        "vtype_pred": vtype_pred,
                        "est_span_m": est_span_m,
                        "est_h_m": est_h_m,
                        "snap_t": snap_t,
                    }
                )
        return ("vision_audit", findings, None)

    def _consume_sticker_ocr_results(self) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.FUNCTION_ZONE]

        results = self._ocr_worker.poll()
        for item in results:
            if not isinstance(item, tuple) or len(item) != 3:
                continue
            kind = item[0]
            if kind == "stickers":
                for vid, cam_id, dist_m, quality, found_ids in item[1]:
                    confirmed = self.sticker_tracker.update(vid, found_ids, weight=max(0.5, quality))
                    if confirmed:
                        logger.info(
                            "VLA-T3 Sticker confirmed: veh_id=%d -> sticker='%s' (cam=%s dist=%.1fm)",
                            vid,
                            confirmed,
                            cam_id,
                            dist_m,
                        )
            elif kind == "vision_audit":
                for f in item[1]:
                    code = str(f["code"])
                    single_xy = f["single_xy"]
                    # Reject detections far outside FUNCTION_ZONE (e.g. entrance boards or outside cars)
                    if single_xy is not None and fz_obbs:
                        if not any(point_in_obb_margin(single_xy[0], single_xy[1], fz, margin=4.5) for fz in fz_obbs):
                            continue
                    track = self._visual_tracks.get(code)
                    was_confirmed = track.is_confirmed() if track is not None else False
                    if track is None:
                        track = _VisualFZTrack(sticker_id=code)
                        self._visual_tracks[code] = track
                    track.add_observation(
                        origin_xyz=f["origin"],
                        dir_xyz=f["direction"],
                        score=f["score"],
                        single_xy=single_xy,
                        color_pred=f["color_pred"],
                        vtype_pred=f["vtype_pred"],
                        now_t=float(f["snap_t"]),
                        est_span_m=f.get("est_span_m"),
                        est_height_m=f.get("est_h_m"),
                    )
                    if track.best_xy is not None:
                        self._add_virtual_obstacle(
                            track.best_xy[0],
                            track.best_xy[1],
                            length_m=4.2,
                            width_m=2.2,
                            tag=f"veh_{code}",
                        )
                    if not was_confirmed and track.is_confirmed():
                        c_top = track.color_votes.most_common(1)[0][0] if track.color_votes else "unknown"
                        v_top = track.vtype_votes.most_common(1)[0][0] if track.vtype_votes else "unknown"
                        logger.info(
                            "VLA-T3 Pure-Vision Track confirmed: sticker='%s' xy=%s tri=%s color=%s vtype=%s",
                            code,
                            (round(track.best_xy[0], 2), round(track.best_xy[1], 2)) if track.best_xy else None,
                            track.triangulated_xy is not None,
                            c_top,
                            v_top,
                        )

    def _rank_fz_facing_cameras(
        self,
        cam_poses: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]],
        frames: list[CameraFrame],
    ) -> list[tuple[str, np.ndarray, tuple[float, float, float, float, float], tuple[float, float, float, float]]]:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_regs = [r for r in regions if r.type == RegionType.FUNCTION_ZONE] or regions
        sample_pts: list[tuple[float, float]] = []
        for r in fz_regs:
            obb = region_to_obb(r)
            sample_pts.append((obb.cx, obb.cy))
            c, s = math.cos(obb.yaw), math.sin(obb.yaw)
            hl, hw = 0.45 * obb.length, 0.45 * obb.width
            for lx in (-hl, 0.0, hl):
                for ly in (-hw, 0.0, hw):
                    sample_pts.append((obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c))

        scored: list[tuple[float, str, np.ndarray, tuple[float, float, float, float, float], tuple[float, float, float, float]]] = []
        for f in frames:
            img = getattr(f, "frame", None)
            if img is None or getattr(img, "size", 0) == 0:
                continue
            cid = str(getattr(f, "id", ""))
            if cid not in cam_poses:
                continue
            cpose, intr = cam_poses[cid]
            score = 0.0
            for px, py in sample_pts:
                d = math.hypot(px - cpose[0], py - cpose[1])
                if 1.2 <= d <= 28.0:
                    bearing = abs(wrap_angle(math.atan2(py - cpose[1], px - cpose[0]) - cpose[3]))
                    if bearing <= math.radians(65.0):
                        score += math.cos(bearing) / max(3.0, d)
            if cid == "0" or "front" in cid.lower():
                score += 0.08
            scored.append((score, cid, img, cpose, intr))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(cid, img, cpose, intr) for _, cid, img, cpose, intr in scored]

    def _inspect_visible_targets(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        cam_poses: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]],
    ) -> None:
        self._consume_sticker_ocr_results()
        if not frames:
            return
        needs_color, needs_vtype = self._needs_color_and_vtype()
        target_color_hint = self._target_color_hint()

        # Mode A: Lidar-discovered zone vehicles
        if self._zone_target_ids:
            cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
            ordered_vids = list(self._zone_target_ids)
            if self._active_wp is not None and self._active_wp.target_id in ordered_vids:
                ordered_vids.remove(self._active_wp.target_id)
                ordered_vids.insert(0, self._active_wp.target_id)

            ocr_tasks: list[tuple[int, str, float, float, np.ndarray]] = []
            can_submit_ocr = not self._ocr_worker.is_busy

            for vid in ordered_vids:
                if self._is_vehicle_audited(vid):
                    continue
                obs = self._zone_obs_map.get(vid)
                if obs is None:
                    continue
                crops = project_obstacle_crops(
                    obs,
                    ego_x,
                    ego_y,
                    ego_z,
                    ego_yaw,
                    cam_infos=cam_infos,
                    frames=frames,
                    other_obstacles=msg.obstacles,
                    min_dist_m=1.4,
                    max_dist_m=22.0,
                )
                if not crops:
                    continue
                best = crops[0]
                subcrops = extract_badge_subcrops(best.crop_bgr)
                if self.collector.enabled:
                    self.collector.save_crop("t3_vehicles", vid, best.crop_bgr, tag=best.camera_id)

                if can_submit_ocr and not self.sticker_tracker.is_confirmed(vid) and len(ocr_tasks) < 3:
                    max_views = (
                        2
                        if (
                            self.state == VLAFunctionZoneState.INSPECT_HOLD
                            and self._active_wp
                            and vid == self._active_wp.target_id
                        )
                        else 1
                    )
                    for view in crops[:max_views]:
                        ocr_tasks.append((vid, view.camera_id, view.distance_m, view.quality_score, view.crop_bgr))
                        if len(ocr_tasks) >= 3:
                            break

                if needs_color:
                    c_pred, c_conf = self.vision_clf.predict_color_badge_for_rule(
                        subcrops, target_color=target_color_hint
                    )
                    w_int = max(1, int(round(10 * max(0.3, c_conf) * max(0.4, best.quality_score))))
                    self._color_votes.setdefault(vid, Counter())[c_pred] += w_int

                if needs_vtype:
                    v_pred, v_conf = self.vision_clf.predict_vehicle_type(best.crop_bgr)
                    fused_type, fused_conf = fuse_vehicle_type(
                        visual_pred=v_pred,
                        visual_conf=v_conf,
                        obstacle_type=obs.type,
                        length_m=float(obs.length),
                        width_m=float(obs.width),
                        height_m=float(obs.height),
                    )
                    w_int = max(1, int(round(10 * max(0.4, fused_conf) * max(0.4, best.quality_score))))
                    self._vtype_votes.setdefault(vid, Counter())[fused_type] += w_int

            if ocr_tasks and can_submit_ocr:
                self._ocr_worker.submit(lambda t=ocr_tasks: self._ocr_sticker_batch_job(t))
                if self._ocr_worker.sync_mode:
                    self._consume_sticker_ocr_results()
            return

        # Mode B: Pure-vision surround-camera scanning when msg.obstacles == []!
        if self.enable_pure_vision and not self._has_lidar_obstacles and not self._ocr_worker.is_busy:
            ranked = self._rank_fz_facing_cameras(cam_poses, frames)
            if not ranked:
                return
            cycle = self._vision_scan_cycle
            self._vision_scan_cycle += 1
            if len(ranked) <= 2:
                chosen = ranked
            elif cycle % 3 == 2:
                chosen = [ranked[0], ranked[2]]
            else:
                chosen = ranked[:2]
            snapshots = [
                (cid, img.copy(), cpose, intr, self._elapsed)
                for cid, img, cpose, intr in chosen
            ]
            rule_codes = {r.rule_code.upper() for r in self.rules}
            deep = self.state == VLAFunctionZoneState.INSPECT_HOLD or (cycle % 2 == 1)
            self._ocr_worker.submit(
                lambda s=snapshots, nc=needs_color, nv=needs_vtype, tch=target_color_hint, rc=rule_codes, d=deep: (
                    self._ocr_pure_vision_audit_job(s, nc, nv, tch, rc, d)
                )
            )
            if self._ocr_worker.sync_mode:
                self._consume_sticker_ocr_results()

    def _plan_path_to(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        msg: SimCarMsg,
    ) -> ReferencePath:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle and msg.main_vehicle.width > 0.5 else 2.18
        return plan_vla_grid_path(
            (ego_x, ego_y),
            goal_xy,
            buildings=buildings,
            regions=regions,
            obstacles=self._combined_obstacles(msg),
            ego_radius=0.5 * ego_w + 0.45,
            ego_yaw=ego_yaw,
        )

    def _peek_next_coverage_xy(self) -> tuple[float, float] | None:
        for idx, pt in enumerate(self._coverage_wps):
            if idx not in self._visited_coverage and idx != self._active_cov_idx:
                return pt
        return None

    def _select_next_waypoint(self, ego_x: float, ego_y: float, ego_yaw: float, msg: SimCarMsg) -> bool:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        all_obs = self._combined_obstacles(msg)
        prev_steer_keep = getattr(self.lat_ctrl, "_prev_steer", 0.0)

        # Priority 1: Lidar-discovered un-audited static vehicles inside FUNCTION_ZONE (TSP-ordered)
        pending_wps: list[InspectionWaypoint] = []
        for vid in self._zone_target_ids:
            if self._is_vehicle_audited(vid) or vid in self._visited_targets:
                continue
            obs = self._zone_obs_map.get(vid)
            if obs is None:
                continue
            pending_wps.append(
                compute_inspection_vantage(
                    obs,
                    buildings=buildings,
                    regions=regions,
                    obstacles=all_obs,
                    ego_xy=(ego_x, ego_y),
                )
            )
        if pending_wps:
            ordered = solve_patrol_tsp((ego_x, ego_y), pending_wps)
            wp = ordered[0]
            self._active_mode = "vantage"
            self._active_wp = wp
            self._active_vision_sid = None
            self._active_cov_idx = None
            self._active_goal_xy = wp.vantage_xy
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, wp.vantage_xy, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.lat_ctrl._prev_steer = prev_steer_keep
            self.state = VLAFunctionZoneState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T3 Patrol [VANTAGE] -> veh_id=%d vantage=(%.2f, %.2f) (%d targets pending, %d/%d cov done)",
                wp.target_id,
                wp.vantage_xy[0],
                wp.vantage_xy[1],
                len(ordered),
                len(self._visited_coverage),
                len(self._coverage_wps),
            )
            return True

        # Priority 2: Pure-vision un-audited tracks inside FUNCTION_ZONE needing closer confirmation
        if self.enable_pure_vision and not self._has_lidar_obstacles:
            needs_color, needs_vtype = self._needs_color_and_vtype()
            pending_vis: list[tuple[float, str, _VisualFZTrack]] = []
            for sid, tr in self._visual_tracks.items():
                if sid in self._visited_vision_sids or tr.best_xy is None:
                    continue
                if not tr.is_audited(needs_color, needs_vtype):
                    d = math.hypot(tr.best_xy[0] - ego_x, tr.best_xy[1] - ego_y)
                    if d <= 22.0:
                        pending_vis.append((d, sid, tr))
            if pending_vis:
                pending_vis.sort(key=lambda item: item[0])
                _, sid, tr = pending_vis[0]
                assert tr.best_xy is not None
                synth_obs = ObstacleInfo(
                    id=-9999,
                    type=ObstacleType.CAR,
                    posX=tr.best_xy[0],
                    posY=tr.best_xy[1],
                    posZ=0.0,
                    velX=0.0,
                    velY=0.0,
                    velZ=0.0,
                    oriX=0.0,
                    oriY=0.0,
                    oriZ=0.0,
                    length=4.2,
                    width=2.0,
                    height=1.5,
                    RedundantValue=sid,
                )
                wp = compute_inspection_vantage(
                    synth_obs,
                    buildings=buildings,
                    regions=regions,
                    obstacles=all_obs,
                    preferred_dist_m=5.4,
                    ego_xy=(ego_x, ego_y),
                )
                self._active_mode = "vision_vantage"
                self._active_wp = wp
                self._active_vision_sid = sid
                self._active_cov_idx = None
                self._active_goal_xy = wp.vantage_xy
                self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, wp.vantage_xy, msg)
                self.lat_ctrl.reset(keep_calibration=True)
                self.lat_ctrl._prev_steer = prev_steer_keep
                self.state = VLAFunctionZoneState.PATROL_DRIVE
                self._dwell_elapsed = 0.0
                self._blocked_timer = 0.0
                self._replan_attempts = 0
                logger.info(
                    "VLA-T3 Patrol [VISION_VANTAGE] -> sticker='%s' target=(%.2f,%.2f) vantage=(%.2f,%.2f)",
                    sid,
                    tr.best_xy[0],
                    tr.best_xy[1],
                    wp.vantage_xy[0],
                    wp.vantage_xy[1],
                )
                return True

        # Priority 3: Continue sequential serpentine FUNCTION_ZONE coverage sweep!
        remaining_cov = [
            (idx, pt) for idx, pt in enumerate(self._coverage_wps) if idx not in self._visited_coverage
        ]
        if remaining_cov:
            best_idx, best_pt = remaining_cov[0]
            self._active_mode = "coverage"
            self._active_wp = None
            self._active_vision_sid = None
            self._active_cov_idx = best_idx
            self._active_goal_xy = best_pt
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, best_pt, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.lat_ctrl._prev_steer = prev_steer_keep
            self.state = VLAFunctionZoneState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T3 Patrol [COVERAGE %d/%d] -> (%.2f, %.2f)",
                len(self._visited_coverage) + 1,
                len(self._coverage_wps),
                best_pt[0],
                best_pt[1],
            )
            return True

        self._active_mode = ""
        self._active_wp = None
        self._active_vision_sid = None
        self._active_cov_idx = None
        self._active_goal_xy = None
        return False

    def _active_wp_key(self) -> str:
        if self._active_mode == "vantage" and self._active_wp is not None:
            return f"v_{self._active_wp.target_id}"
        if self._active_mode == "vision_vantage" and self._active_vision_sid is not None:
            return f"vis_{self._active_vision_sid}"
        if self._active_mode == "coverage" and self._active_cov_idx is not None:
            return f"cov_{self._active_cov_idx}"
        return "none"

    def _enter_reverse_escape(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_len: float,
        reason: str,
        obs_dist_m: float,
        clear_side: int = 1,
    ) -> None:
        place_dist = clamp(obs_dist_m, 0.5 * ego_len + 1.0, 6.5)
        ox = ego_x + place_dist * math.cos(ego_yaw)
        oy = ego_y + place_dist * math.sin(ego_yaw)
        self._add_virtual_obstacle(ox, oy, length_m=3.8, width_m=2.4, tag=f"esc_{reason}")

        key = self._active_wp_key()
        self._wp_escape_counts[key] = self._wp_escape_counts.get(key, 0) + 1
        self.state = VLAFunctionZoneState.REVERSE_ESCAPE
        self._escape_phase = "settle_pre"
        self._escape_timer = 0.0
        self._escape_start_xy = (ego_x, ego_y)
        self._escape_target_dist = 3.2
        self._escape_steer = -0.25 * float(1 if clear_side >= 0 else -1)
        self._stall_timer = 0.0
        self._stall_anchor_xy = None
        self._visual_obs_streak = 0
        logger.warning(
            "VLA-T3 Entering REVERSE_ESCAPE (reason=%s, virt_obs=(%.2f,%.2f), count=%d)",
            reason,
            ox,
            oy,
            self._wp_escape_counts[key],
        )

    def _finalize_submission(self) -> VLAExtensionOutput:
        self._consume_sticker_ocr_results()
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.FUNCTION_ZONE]

        rules_to_eval = self.rules if self.rules else [FunctionZoneRule("allow_only", "unknown", "unknown", "", "R01")]
        violation_entries: list[FunctionZoneViolation] = []

        # 1. Lidar-tracked static vehicles inside FUNCTION_ZONE
        audit_profiles: list[tuple[str, str, str, str | None]] = []  # (key, color, vtype, sid)
        lidar_positions: list[tuple[float, float]] = []
        for vid in self._zone_target_ids:
            if self.static_tracker.is_dynamic(vid):
                continue
            obs = self._zone_obs_map.get(vid)
            if obs is not None:
                lidar_positions.append((float(obs.pos_x), float(obs.pos_y)))
            c_bucket = self._color_votes.get(vid)
            veh_color = c_bucket.most_common(1)[0][0] if c_bucket else "unknown"

            v_bucket = self._vtype_votes.get(vid)
            if v_bucket:
                veh_type = v_bucket.most_common(1)[0][0]
            elif obs is not None:
                veh_type, _ = fuse_vehicle_type(
                    None, 0.0, obs.type, float(obs.length), float(obs.width), float(obs.height)
                )
            else:
                veh_type = "unknown"

            sid = (
                self.sticker_tracker.get_best(vid, require_consensus=True)
                or self.sticker_tracker.get_best(vid, require_consensus=False)
                or self._extra_info_stickers.get(vid)
            )
            audit_profiles.append((f"lidar#{vid}", veh_color, veh_type, sid))
            logger.info("VLA-T3 Audit lidar#%d -> sticker=%s color=%s vtype=%s", vid, sid, veh_color, veh_type)

        # 2. Pure-vision audited vehicle tracks inside FUNCTION_ZONE
        if self.enable_pure_vision:
            for sid, tr in sorted(self._visual_tracks.items()):
                if not tr.is_confirmed():
                    continue
                pos = tr.triangulated_xy or tr.best_xy
                if pos is not None and fz_obbs:
                    if not any(point_in_obb_margin(pos[0], pos[1], fz, margin=2.0) for fz in fz_obbs):
                        continue
                if self._has_lidar_obstacles and pos is not None:
                    if any(math.hypot(pos[0] - lx, pos[1] - ly) <= 3.5 for lx, ly in lidar_positions):
                        continue
                veh_color = tr.color_votes.most_common(1)[0][0] if tr.color_votes else "unknown"
                veh_type = tr.resolve_vehicle_type()
                audit_profiles.append((f"vision:{sid}", veh_color, veh_type, sid))
                logger.info(
                    "VLA-T3 Audit vision:%s xy=%s tri=%s -> color=%s vtype=%s",
                    sid,
                    (round(pos[0], 2), round(pos[1], 2)) if pos else None,
                    tr.triangulated_xy is not None,
                    veh_color,
                    veh_type,
                )

        for rule in rules_to_eval:
            bad_stickers: list[str] = []
            seen: set[str] = set()
            for _, veh_color, veh_type, sid in audit_profiles:
                if is_function_zone_violation(rule, vehicle_color=veh_color, vehicle_type=veh_type):
                    if sid and sid not in seen:
                        seen.add(sid)
                        bad_stickers.append(sid)

            bad_stickers.sort()
            violation_entries.append(FunctionZoneViolation(rule_code=rule.rule_code, sticker_ids=bad_stickers))

        out = VLAExtensionOutput(function_zone_result=FunctionZoneResult(violations=violation_entries))
        logger.info(
            "VLA-T3 FINAL SUBMIT: %s (targets=%d, cov=%d/%d, t=%.1fs)",
            violation_entries,
            len(audit_profiles),
            len(self._visited_coverage),
            len(self._coverage_wps),
            self._elapsed,
        )
        return out

    def _record_cmd(self, vc: VehicleControl, speed: float) -> None:
        self._prev_speed = speed
        self._prev_cmd_throttle = float(vc.throttle)
        self._prev_cmd_brake = float(vc.brake)
        self._prev_cmd_steer = float(vc.steering)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        self._frame_count += 1
        dt_eff = max(dt, 1e-3)
        self._elapsed += dt_eff

        pose = msg.pose_gnss
        ego_x, ego_y, ego_z = float(pose.pos_x), float(pose.pos_y), float(pose.pos_z)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else 2.18

        if not self._logged_sensors:
            self._logged_sensors = True
            self._log_frame1_diagnostics(ego_x, ego_y, ego_len, ego_w, msg, frames)

        static_vehicles = self.static_tracker.update(msg.obstacles)
        if static_vehicles or any(o.type not in NON_BLOCKING_OBS_TYPES for o in (msg.obstacles or [])):
            self._has_lidar_obstacles = True
        self._refresh_zone_targets(static_vehicles)

        all_obs = self._combined_obstacles(msg)
        self._update_coverage_progress(ego_x, ego_y, all_obs)

        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        cam_poses = _resolve_all_camera_poses(cam_infos, frames, ego_x, ego_y, ego_z, ego_yaw) if frames else {}

        if self.state != VLAFunctionZoneState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAFunctionZoneState.SUBMIT_DONE

        # Phase 1: Read entrance rule signboard with smooth creep-closer if distant/garbled!
        if self.state == VLAFunctionZoneState.SCAN_RULE:
            if self._scan_start_xy is None:
                self._scan_start_xy = (ego_x, ego_y)
            self._scan_elapsed += dt_eff
            self._consume_rule_ocr_results()
            if not self._rules_locked and (
                self._frame_count % self._ocr_interval == 1 or self._ocr_interval == 1
            ):
                self._scan_rule_board(frames)

            crept_dist = math.hypot(ego_x - self._scan_start_xy[0], ego_y - self._scan_start_xy[1])
            ready = (
                (self._rule_override is not None and self._scan_elapsed >= 0.35)
                or (self._rules_locked and self._scan_elapsed >= 0.35)
                or (bool(self.rules) and self._scan_elapsed >= 6.0)
                or (bool(self.rules) and crept_dist >= 8.0 and self._scan_elapsed >= 3.2)
                or (self._scan_elapsed >= 8.0)
            )

            if ready:
                if not self._rules_locked:
                    self._finalize_locked_rules_on_timeout()
                self._ocr_worker.reset()
                self._init_coverage_plan(ego_x, ego_y)
                self._update_coverage_progress(ego_x, ego_y, all_obs)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, self._submitted_output
            else:
                ego_pred_scan = OBB2D(
                    cx=ego_x + 1.6 * math.cos(ego_yaw),
                    cy=ego_y + 1.6 * math.sin(ego_yaw),
                    yaw=ego_yaw,
                    length=ego_len,
                    width=ego_w,
                )
                blocked_front = any(
                    obs.type not in NON_BLOCKING_OBS_TYPES
                    and math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) <= 10.0
                    and obb_distance(ego_pred_scan, obstacle_to_obb(obs, min_size=0.6)) < 1.2
                    for obs in all_obs
                )
                if not blocked_front and self.enable_visual_avoidance and not self._has_lidar_obstacles and frames:
                    v_dist, _ = _detect_visual_front_obstacle(frames, cam_poses, 0.0)
                    if v_dist is not None and v_dist <= 4.2:
                        blocked_front = True

                # Compute safe maximum creep distance (never creep more than 8.5 m or deep into FZ)
                max_creep_m = 8.5
                vla_ext = self.static_data.vla_extension if self.static_data else None
                if vla_ext and vla_ext.regions:
                    fz_obbs = [region_to_obb(r) for r in vla_ext.regions if r.type == RegionType.FUNCTION_ZONE]
                    if fz_obbs and any(point_in_obb_margin(ego_x, ego_y, fz, margin=-1.5) for fz in fz_obbs):
                        max_creep_m = min(max_creep_m, crept_dist)

                rem_creep = max(0.0, max_creep_m - crept_dist)
                # Hold still for first 0.85s for spawn OCR; then creep SMOOTHLY forward (NO abs(speed)>0.20 cut!)
                if self._scan_elapsed < 0.85 or blocked_front or rem_creep <= 0.30:
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                else:
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        speed_limit_mps=1.65,
                        stop_distance=rem_creep if rem_creep <= 4.0 else None,
                        hold_duration_sec=0.0,
                        steering_cmd=0.0,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(
                        throttle=lon_out.throttle,
                        brake=lon_out.brake,
                        steering=0.0,
                        gear=lon_out.gear,
                    )
                self._record_cmd(vc, speed)
                return vc, None

        # Opportunistically inspect visible zone targets (lidar crops OR pure-vision surround cameras!)
        if self.state in (VLAFunctionZoneState.PATROL_DRIVE, VLAFunctionZoneState.INSPECT_HOLD):
            self._consume_sticker_ocr_results()
            if self._frame_count % self._ocr_interval == 0 or self.state == VLAFunctionZoneState.INSPECT_HOLD:
                self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames, cam_poses)

        # Phase R: Smooth Reverse Escape after visual close-block, physical impact, or sustained stall
        if self.state == VLAFunctionZoneState.REVERSE_ESCAPE:
            self._escape_timer += dt_eff
            if self._escape_phase == "settle_pre":
                lon_out = self.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                if (abs(speed) <= 0.12 and self._escape_timer >= 0.25) or self._escape_timer >= 1.2:
                    self._escape_phase = "backing"
                    self._escape_timer = 0.0
                    self._escape_start_xy = (ego_x, ego_y)
                vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                self._record_cmd(vc, speed)
                return vc, None

            if self._escape_phase == "backing":
                sx0, sy0 = self._escape_start_xy or (ego_x, ego_y)
                backed = math.hypot(ego_x - sx0, ego_y - sy0)
                rem_back = max(0.0, self._escape_target_dist - backed)
                ego_rear_obb = OBB2D(
                    cx=ego_x - (0.5 * ego_len + 1.15) * math.cos(ego_yaw),
                    cy=ego_y - (0.5 * ego_len + 1.15) * math.sin(ego_yaw),
                    yaw=ego_yaw,
                    length=1.6,
                    width=ego_w,
                )
                rear_blocked = any(
                    o.type not in NON_BLOCKING_OBS_TYPES
                    and math.hypot(float(o.pos_x) - ego_x, float(o.pos_y) - ego_y) <= 8.0
                    and obb_distance(ego_rear_obb, obstacle_to_obb(o, min_size=0.6)) < 0.35
                    for o in all_obs
                )
                if rem_back <= 0.25 or rear_blocked or self._escape_timer >= 5.5:
                    self._escape_phase = "settle_post"
                    self._escape_timer = 0.0
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                else:
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        speed_limit_mps=1.25,
                        stop_distance=rem_back,
                        hold_duration_sec=0.0,
                        reverse=True,
                        steering_cmd=self._escape_steer,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(
                        throttle=lon_out.throttle,
                        brake=lon_out.brake,
                        steering=self._escape_steer,
                        gear=lon_out.gear,
                    )
                self._record_cmd(vc, speed)
                return vc, None

            # settle_post -> replan cleanly around virtual obstacle or skip blocked waypoint
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            if (abs(speed) <= 0.14 and self._escape_timer >= 0.25) or self._escape_timer >= 1.0:
                wp_key = self._active_wp_key()
                goal_blocked = self._active_goal_xy is not None and any(
                    math.hypot(float(vo.pos_x) - self._active_goal_xy[0], float(vo.pos_y) - self._active_goal_xy[1])
                    <= 2.6
                    for vo in self._virtual_obstacles
                )
                if goal_blocked or self._wp_escape_counts.get(wp_key, 0) >= 2:
                    if self._active_mode == "vantage" and self._active_wp is not None:
                        self._visited_targets.add(self._active_wp.target_id)
                    elif self._active_mode == "vision_vantage" and self._active_vision_sid is not None:
                        self._visited_vision_sids.add(self._active_vision_sid)
                    elif self._active_mode == "coverage" and self._active_cov_idx is not None:
                        self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
                elif self._active_goal_xy is not None:
                    self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, self._active_goal_xy, msg)
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = VLAFunctionZoneState.PATROL_DRIVE
                    self._blocked_timer = 0.0
                else:
                    self.state = VLAFunctionZoneState.PATROL_DRIVE
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            self._record_cmd(vc, speed)
            return vc, self._submitted_output

        # Phase 2: Drive along optimal coverage + inspection route
        if self.state == VLAFunctionZoneState.PATROL_DRIVE and self._active_goal_xy is not None and self._nav_path is not None:
            # 1. Instant physical impact detection (uncommanded deceleration < -8.0 m/s^2)
            if self._prev_speed is not None and self._prev_speed > 0.55 and self._prev_cmd_brake < 0.05:
                a_inst = (speed - self._prev_speed) / dt_eff
                if a_inst < -8.0 and abs(speed) < 0.55 * self._prev_speed:
                    self._enter_reverse_escape(
                        ego_x, ego_y, ego_yaw, ego_len, "impact", 0.5 * ego_len + 1.2, self._visual_obs_clear_side
                    )
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, None

            # 2. Check if active vantage target is already audited
            if self._active_mode == "vantage" and self._active_wp is not None and (
                self._is_vehicle_audited(self._active_wp.target_id)
                or self.static_tracker.is_dynamic(self._active_wp.target_id)
            ):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, self._submitted_output

            if self._active_mode == "vision_vantage" and self._active_vision_sid is not None:
                needs_color, needs_vtype = self._needs_color_and_vtype()
                tr = self._visual_tracks.get(self._active_vision_sid)
                if tr is None or tr.is_audited(needs_color, needs_vtype):
                    self._visited_vision_sids.add(self._active_vision_sid)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
                        lon_out = self.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            force_hold=True,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                        self._record_cmd(vc, speed)
                        return vc, self._submitted_output

            # 3. Check if active coverage waypoint is reached -> chain smoothly!
            if self._active_mode == "coverage" and self._active_cov_idx is not None:
                gx_c, gy_c = self._active_goal_xy
                if self._active_cov_idx in self._visited_coverage or math.hypot(gx_c - ego_x, gy_c - ego_y) <= 4.2:
                    self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
                        lon_out = self.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            force_hold=True,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                        self._record_cmd(vc, speed)
                        return vc, self._submitted_output

            assert self._active_goal_xy is not None and self._nav_path is not None
            gx, gy = self._active_goal_xy
            dist_goal = math.hypot(gx - ego_x, gy - ego_y)
            if self._active_mode in ("vantage", "vision_vantage") and dist_goal <= 1.8 and abs(speed) <= 0.35:
                self.state = VLAFunctionZoneState.INSPECT_HOLD
                self._dwell_elapsed = 0.0
                lon_out = self.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                self._record_cmd(vc, speed)
                return vc, None

            lat_out = self.lat_ctrl.compute(
                ego_x=ego_x,
                ego_y=ego_y,
                ego_yaw_rad=ego_yaw,
                speed=speed,
                path=self._nav_path,
                dt=dt_eff,
                lane_match=None,
            )
            ego_s = lat_out.path_s
            rem_path = max(0.0, self._nav_path.total_length - ego_s)

            steer_cmd = self.lon_ctrl.launch_steering(float(lat_out.steering), speed)
            if speed > 4.0:
                steer_cmd = clamp(steer_cmd, -0.68, 0.68)

            remaining_cov_after = sum(
                1 for idx in range(len(self._coverage_wps)) if idx not in self._visited_coverage and idx != self._active_cov_idx
            )
            is_intermediate_coverage = (self._active_mode == "coverage") and (remaining_cov_after > 0)
            stop_dist: float | None = None if is_intermediate_coverage else min(dist_goal, rem_path)

            projected = project_obstacles(all_obs, self._nav_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)
            if vrus:
                vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.8)
                stop_dist = min(stop_dist, vru_stop) if stop_dist is not None else vru_stop

            # Proactive Pure-Vision Forward Corridor Obstacle Avoidance (when msg.obstacles == []!)
            visual_speed_cap: float | None = None
            if self.enable_visual_avoidance and not self._has_lidar_obstacles and frames:
                v_dist, clear_side = _detect_visual_front_obstacle(frames, cam_poses, steer_cmd)
                self._visual_obs_dist = v_dist
                self._visual_obs_clear_side = clear_side
                if v_dist is not None:
                    self._visual_obs_streak += 1
                    visual_speed_cap = clamp(0.55 * v_dist, 1.4, 3.0)
                    if self._visual_obs_streak >= 3 and v_dist <= 5.5:
                        vis_stop = max(0.0, v_dist - 1.8)
                        stop_dist = min(stop_dist, vis_stop) if stop_dist is not None else vis_stop
                        if v_dist <= 3.0 and abs(speed) <= 1.2:
                            self._enter_reverse_escape(
                                ego_x, ego_y, ego_yaw, ego_len, "visual_front", v_dist + 0.5 * ego_len, clear_side
                            )
                            lon_out = self.lon_ctrl.compute(
                                ego_speed=speed,
                                dt=dt_eff,
                                force_hold=True,
                                actual_gear=actual_gear,
                                actual_throttle=actual_throttle,
                                actual_brake=actual_brake,
                            )
                            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                            self._record_cmd(vc, speed)
                            return vc, None
                        elif self._visual_obs_streak == 3:
                            ox = ego_x + (v_dist + 0.5 * ego_len + 1.0) * math.cos(ego_yaw)
                            oy = ego_y + (v_dist + 0.5 * ego_len + 1.0) * math.sin(ego_yaw)
                            self._add_virtual_obstacle(ox, oy, length_m=3.8, width_m=2.4, tag="visual_front")
                            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, self._active_goal_xy, msg)
                else:
                    self._visual_obs_streak = 0

            ego_pred_obb = OBB2D(
                cx=ego_x + 0.85 * math.cos(ego_yaw),
                cy=ego_y + 0.85 * math.sin(ego_yaw),
                yaw=ego_yaw,
                length=ego_len,
                width=ego_w,
            )
            hard_block = False
            for obs in all_obs:
                if obs.type in NON_BLOCKING_OBS_TYPES:
                    continue
                if math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) > 10.0:
                    continue
                if obb_distance(ego_pred_obb, obstacle_to_obb(obs, min_size=0.6)) < 0.45:
                    hard_block = True
                    stop_dist = 0.0
                    break

            # Sustained stall detector (never push into an unreported obstacle for 34s!)
            eff_th = actual_throttle if actual_throttle is not None else self._prev_cmd_throttle
            want_move = (stop_dist is None or stop_dist > 1.2) and (lead is None or lead.gap > 5.0)
            if want_move and max(self._prev_cmd_throttle, eff_th) >= 0.022 and abs(speed) < 0.08:
                if self._stall_anchor_xy is None:
                    self._stall_anchor_xy = (ego_x, ego_y)
                disp = math.hypot(ego_x - self._stall_anchor_xy[0], ego_y - self._stall_anchor_xy[1])
                if disp < 0.18:
                    self._stall_timer += dt_eff
                else:
                    self._stall_anchor_xy = (ego_x, ego_y)
                    self._stall_timer = 0.0
                if self._stall_timer >= 0.90:
                    self._enter_reverse_escape(
                        ego_x, ego_y, ego_yaw, ego_len, "stall", 0.5 * ego_len + 1.3, self._visual_obs_clear_side
                    )
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, None
            else:
                self._stall_timer = 0.0
                self._stall_anchor_xy = None

            dynamic_yield = lead is not None and lead.lead_speed >= 0.35 and not hard_block
            stationary_block = (
                hard_block or (lead is not None and lead.gap < 5.5 and lead.lead_speed < 0.35)
            ) and abs(speed) < 0.30
            if stationary_block and not dynamic_yield:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 1.4 and self._replan_attempts < 2:
                    self._blocked_timer = 0.0
                    self._replan_attempts += 1
                    logger.info("VLA-T3 Blocked by stationary obstacle -> replanning (attempt %d)", self._replan_attempts)
                    self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, self._active_goal_xy, msg)
                    self.lat_ctrl.reset(keep_calibration=True)
                elif self._blocked_timer >= 2.2:
                    self._blocked_timer = 0.0
                    if self._active_mode == "vantage" and self._active_wp is not None:
                        self._visited_targets.add(self._active_wp.target_id)
                    elif self._active_mode == "vision_vantage" and self._active_vision_sid is not None:
                        self._visited_vision_sids.add(self._active_vision_sid)
                    elif self._active_mode == "coverage" and self._active_cov_idx is not None:
                        self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
            else:
                self._blocked_timer = 0.0

            # Smooth vision-safe patrol speed with pre-turn lookahead slowing!
            base_speed_lim = 26.0 / 3.6 if self._has_lidar_obstacles else 4.0
            if is_intermediate_coverage and dist_goal < 11.5:
                nxt_pt = self._peek_next_coverage_xy()
                if nxt_pt is not None:
                    ang_in = math.atan2(gy - ego_y, gx - ego_x)
                    ang_out = math.atan2(nxt_pt[1] - gy, nxt_pt[0] - gx)
                    turn_ang = abs(angle_diff(ang_out, ang_in))
                    if turn_ang > math.radians(25.0):
                        turn_cap = clamp(4.5 - 2.3 * (turn_ang / math.pi), 2.2, 3.8)
                        base_speed_lim = min(base_speed_lim, turn_cap)
            if abs(steer_cmd) > 0.35:
                steer_cap = max(2.2, 4.4 - 3.2 * (abs(steer_cmd) - 0.35))
                base_speed_lim = min(base_speed_lim, steer_cap)
            if visual_speed_cap is not None:
                base_speed_lim = min(base_speed_lim, visual_speed_cap)

            max_curv = self._nav_path.max_abs_curvature_ahead(ego_s, min(ego_s + 16.0, self._nav_path.total_length))
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=base_speed_lim,
                max_abs_curvature=max_curv,
                lead_distance=lead.gap if lead is not None else None,
                lead_speed=lead.lead_speed if lead is not None else None,
                stop_distance=stop_dist,
                hold_duration_sec=0.0,
                steering_cmd=steer_cmd,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            vc = VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=steer_cmd,
                gear=lon_out.gear,
            )
            self._record_cmd(vc, speed)
            return vc, None

        # Phase 3: Hold steadily at vantage point to finish OCR + visual classification
        if self.state == VLAFunctionZoneState.INSPECT_HOLD and self._active_wp is not None:
            self._dwell_elapsed += dt_eff
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )

            done_hold = False
            if self._active_mode == "vision_vantage" and self._active_vision_sid is not None:
                needs_color, needs_vtype = self._needs_color_and_vtype()
                tr = self._visual_tracks.get(self._active_vision_sid)
                done_hold = (
                    (tr is not None and tr.is_audited(needs_color, needs_vtype))
                    or self._dwell_elapsed >= self.max_inspect_dwell_s
                )
                if done_hold:
                    self._visited_vision_sids.add(self._active_vision_sid)
            else:
                done_hold = (
                    self._is_vehicle_audited(self._active_wp.target_id)
                    or self._dwell_elapsed >= self.max_inspect_dwell_s
                )
                if done_hold:
                    self._visited_targets.add(self._active_wp.target_id)

            if done_hold:
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, self._submitted_output
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            self._record_cmd(vc, speed)
            return vc, None

        # Phase 4: Final stop & emit FunctionZoneResult
        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt_eff,
            force_hold=True,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )
        vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
        self._record_cmd(vc, speed)
        return vc, self._submitted_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLA Task 3: Function Zone Compliance Audit.")
    parser.add_argument("--rule", type=str, default=None, help="Optional entrance rule text override.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(
        VLAFunctionZoneController(
            rule_override=args.rule,
            collect_crops_dir=args.collect_crops,
        )
    ).run()


if __name__ == "__main__":
    main()
