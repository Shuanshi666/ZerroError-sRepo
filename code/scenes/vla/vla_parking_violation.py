"""VLA Task 2: Parking Area Violation Detection (停车区违规检测).

Dual-Mode Architecture (works seamlessly BOTH when `msg.obstacles` is populated AND in
real MetaCar pure-vision mode where `msg.obstacles == []` for all static task vehicles):

1. Lidar/Obstacle Mode (`msg.obstacles` populated):
   - Tracks all non-ego vehicles via `StaticVehicleTracker` to strictly exclude dynamic traffic.
   - Runs exact 2D OBB geometry checks against `NORMAL_PARKING` & `RESTRICTED_PARKING` regions.
   - Visits TSP-ordered vantage poses and runs projected-crop RapidOCR + `StickerIDTracker`.
2. Pure-Vision Mode (`msg.obstacles == []` — real MetaCar VLA T2):
   - Generates full multi-side + safe vision-guarded interior sweep waypoints covering ALL sides
     and interior aisles of both `NORMAL_PARKING` and large `RESTRICTED_PARKING` lots.
   - Scans region-facing surround RGB cameras (`cam 0/1/2/3`) asynchronously in `AsyncOCRWorker`
     with pose-synchronized camera snapshots to extract sticker IDs + exact pixel bboxes.
   - Localizes every detected vehicle in world `(X, Y)` via exact calibrated camera back-projection
     + multi-view 2D/3D least-squares ray triangulation (sub-meter accuracy, immune to unknown Z).
   - Evaluates violations against `RESTRICTED_PARKING` and `NORMAL_PARKING` OBBs, ground-projected
     bumper overhang, and conservative visual pavement cues (restricted markings / white line crossing).
3. Defense-in-Depth Collision Avoidance & Smooth Dynamics:
   - Proactive front-camera 3D-corridor visual obstacle detector + persistent virtual obstacle map.
   - Instant impact (`a_inst < -8 m/s^2`) & sustained stall detection -> smooth `REVERSE_ESCAPE`
     and A* replanning around newly discovered virtual obstacles.
   - Pre-turn corner lookahead speed capping to eliminate high-steer tire-scrub `|a| > 5 m/s^2` spikes.
4. CRITICAL RULE: Emits `ParkingResult` ONLY ONCE after completing patrol & confirmation.
"""

from __future__ import annotations

import argparse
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
    GearMode,
    ObstacleInfo,
    ObstacleType,
    ParkingResult,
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
    project_obstacles,
    world_to_ego,
    wrap_angle,
)
from robust_longitudinal import RobustLongitudinalController  # noqa: E402
from scenes.vla import vla_camera_projection as _cam_proj  # noqa: E402
from scenes.vla import vla_perception as _vla_perc  # noqa: E402
from scenes.vla.vla_camera_projection import (  # noqa: E402
    CropCollector,
    extract_badge_subcrops,
    project_obstacle_crops,
    project_world_point_to_image,
    resolve_camera_world_pose,
)
from scenes.vla.vla_perception import (  # noqa: E402
    AsyncOCRWorker,
    SignboardOCR,
    StickerIDTracker,
    check_parking_violations,
    extract_sticker_ids,
    normalize_sticker_code,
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
# Camera Back-Projection, Triangulation & Sticker-Box Adapters
# (Delegates to shared modules when available, with exact local fallbacks)
# ---------------------------------------------------------------------------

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
    # Leave-one-out robust outlier rejection when >= 4 rays and one ray is a clear outlier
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
    """Detect sticker IDs AND return original-image pixel bounding boxes."""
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


# ---------------------------------------------------------------------------
# Fast Pure-Vision Helpers (Vehicle Crop, Pavement Cues, Front Obstacle)
# ---------------------------------------------------------------------------


def _refine_vehicle_bbox_around_sticker(
    image_bgr: np.ndarray,
    sticker_bbox: tuple[int, int, int, int],
    dist_m: float,
    fx: float,
    fy: float,
) -> tuple[int, int, int, int]:
    """Expand & refine a vehicle silhouette bounding box around a detected sticker bbox."""
    h, w = image_bgr.shape[:2]
    sx1, sy1, sx2, sy2 = sticker_bbox
    scx = 0.5 * (sx1 + sx2)
    scy = 0.5 * (sy1 + sy2)
    sw = max(8.0, float(sx2 - sx1))
    sh = max(8.0, float(sy2 - sy1))

    d_eff = clamp(dist_m, 2.0, 24.0)
    est_w = clamp(fx * 3.0 / d_eff, max(32.0, sw * 2.2), float(w) * 0.72)
    est_h = clamp(fy * 1.55 / d_eff, max(24.0, sh * 2.0), float(h) * 0.65)

    # Search window around sticker (sticker typically sits in upper-middle of vehicle body)
    wx1 = int(max(0, math.floor(scx - 0.75 * est_w)))
    wx2 = int(min(w, math.ceil(scx + 0.75 * est_w)))
    wy1 = int(max(0, math.floor(scy - 0.55 * est_h)))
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
        # Always include sticker bbox itself in foreground seed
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
                pad_x = max(3, int(round(0.08 * bw)))
                pad_y = max(3, int(round(0.08 * bh)))
                return (
                    max(0, wx1 + bx - pad_x),
                    max(0, wy1 + by - pad_y),
                    min(w, wx1 + bx + bw + pad_x),
                    min(h, wy1 + by + bh + pad_y),
                )

    # Geometric perspective fallback around sticker
    fx1 = int(max(0, math.floor(scx - 0.52 * est_w)))
    fx2 = int(min(w, math.ceil(scx + 0.52 * est_w)))
    fy1 = int(max(0, math.floor(scy - 0.42 * est_h)))
    fy2 = int(min(h, math.ceil(scy + 0.72 * est_h)))
    return (fx1, fy1, max(fx1 + 16, fx2), max(fy1 + 14, fy2))


def _check_pavement_cues(
    image_bgr: np.ndarray,
    veh_bbox: tuple[int, int, int, int],
) -> tuple[bool, bool]:
    """Inspect pavement immediately below a vehicle crop for restricted markings and white slot-line straddling.

    Returns ``(has_restricted_pavement, has_center_white_line)`` using conservative high-precision thresholds.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = veh_bbox
    vw = x2 - x1
    vh = y2 - y1
    if vw < 28 or vh < 18 or y2 >= h - 4:
        return False, False

    strip_h = min(24, max(10, int(round(0.28 * vh))))
    sy1 = min(h - 2, max(0, y2 - 2))
    sy2 = min(h, sy1 + strip_h)
    sx1 = max(0, x1)
    sx2 = min(w, x2)
    if (sy2 - sy1) < 6 or (sx2 - sx1) < 20:
        return False, False

    strip = image_bgr[sy1:sy2, sx1:sx2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    # 1. Yellow/red high-saturation restricted hatched pavement markings
    yellow = cv2.inRange(hsv, np.array([15, 95, 90]), np.array([36, 255, 255]))
    red1 = cv2.inRange(hsv, np.array([0, 95, 80]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 95, 80]), np.array([179, 255, 255]))
    restricted_mask = cv2.bitwise_or(yellow, cv2.bitwise_or(red1, red2))
    restricted_ratio = float(np.count_nonzero(restricted_mask)) / float(max(1, strip.shape[0] * strip.shape[1]))
    has_restricted = restricted_ratio >= 0.14

    # 2. Bright white painted bay divider line running straight under central 35% of vehicle base
    # Contrast against darker gray pavement (S < 45, V > 195, and local pavement median V < 155)
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    med_v = float(np.median(v_chan))
    has_white_line = False
    if med_v < 155.0:
        white = ((s_chan < 48) & (v_chan > max(190.0, med_v + 55.0))).astype(np.uint8)
        sw = white.shape[1]
        c1 = int(round(0.32 * sw))
        c2 = int(round(0.68 * sw))
        center_white = white[:, c1:c2]
        if center_white.size > 0:
            # Must span most vertical rows of the pavement strip as a thin painted line (width 2..14 px)
            row_has_white = np.any(center_white > 0, axis=1)
            row_coverage = float(np.mean(row_has_white))
            white_frac = float(np.mean(center_white > 0))
            if row_coverage >= 0.72 and 0.04 <= white_frac <= 0.32:
                has_white_line = True

    return has_restricted, has_white_line


def _find_candidate_vehicle_patches(image_bgr: np.ndarray, max_patches: int = 3) -> list[tuple[int, int, int, int]]:
    """Fast (<1.5 ms) detector for prominent bright, vivid, or high-edge vehicle blobs in horizon band."""
    h, w = image_bgr.shape[:2]
    if h < 120 or w < 160:
        return []
    y_top = int(0.34 * h)
    y_bot = int(0.84 * h)
    band = image_bgr[y_top:y_bot, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    # Detect vivid vehicles/badges, bright white sticker cards, OR high-structure neutral/dark vehicles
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
    # Small white lettering on a colored door can merge with the entire
    # yellow grid in the combined mask. Group the glyphs independently.
    letters = cv2.morphologyEx(bright_white, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    for cnt in cv2.findContours(letters, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (5 <= bh <= 35 and 14 <= bw <= 130 and 1.6 <= bw / bh <= 6.5):
            continue
        density = cv2.countNonZero(bright_white[y:y+bh, x:x+bw]) / (bw * bh)
        if not 0.08 <= density <= 0.68:
            continue
        px, py = max(10, bw // 3), max(9, bh)
        crop = (max(0, x-px), max(0, y_top+y-py), min(w, x+bw+px), min(h, y_top+y+bh+py))
        cands.append((band_area + bw * bh, crop))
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
    """Detect an unmapped 3D obstacle directly in ego's forward driving corridor (`cam 0`).

    Returns ``(est_bumper_dist_m | None, clear_side_sign)`` where ``clear_side_sign`` is
    ``+1`` (left clearer) or ``-1`` (right clearer). Zero false positives on uniform test images
    or flat asphalt with thin painted markings.
    """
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

    # Work at half-resolution (<= 320x240) for < 1.2 ms runtime
    scale = 0.5 if w >= 480 else 1.0
    if scale < 1.0:
        small = cv2.resize(front_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = front_img
    sh, sw = small.shape[:2]
    sfx, sfy, scx, scy = fx * scale, fy * scale, cx * scale, cy * scale

    # Fast variance short-circuit (instant exit on uniform synthetic frames!)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 4.5:
        return None, 1

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # Near-ground empty road reference patch (1.5..2.5 m ahead of camera, z=0)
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
    # Probe slices from nearest (2.8 m from cam = ~2.1 m from bumper) to 8.0 m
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

        # Require BOTH upper & lower body deviation (rejects flat ground lines!) + 3D structure or vivid body
        solid_vertical = (dev_up >= 0.28 and dev_lo >= 0.26) or (dev_all >= 0.44 and dev_up >= 0.20)
        structured = (ve_all >= 12.0 and he_all >= 12.0) or (ve_all >= 18.0) or (sat_all >= 0.26)
        if solid_vertical and structured:
            closest_dist = max(0.8, d_cam - 0.75)  # convert camera distance -> front bumper clearance
            # Evaluate left vs right adjacent strips for escape preference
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
# Pure-Vision Track State & T2 Controller
# ---------------------------------------------------------------------------


@dataclass
class _VisualParkingTrack:
    sticker_id: str
    rays: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = field(default_factory=list)
    single_xy_samples: list[tuple[float, float, float]] = field(default_factory=list)
    ground_corner_samples: list[tuple[float, float, float]] = field(default_factory=list)  # (gx, gy, dist_m)
    triangulated_xy: tuple[float, float] | None = None
    triangulated_rms: float = 99.0
    best_xy: tuple[float, float] | None = None
    obs_count: int = 0
    total_score: float = 0.0
    max_score: float = 0.0
    min_dist_m: float = 999.0
    last_seen_t: float = 0.0
    restricted_pavement_votes: int = 0
    white_line_cross_votes: int = 0
    total_pavement_checks: int = 0
    inspected_close: bool = False

    def add_observation(
        self,
        origin_xyz: tuple[float, float, float],
        dir_xyz: tuple[float, float, float],
        score: float,
        single_xy: tuple[float, float] | None,
        ground_corners_xy: Sequence[tuple[float, float]],
        has_restricted_pavement: bool,
        has_white_line: bool,
        now_t: float,
    ) -> None:
        self.obs_count += 1
        self.total_score += float(score)
        self.max_score = max(self.max_score, float(score))
        self.last_seen_t = now_t

        # Only append geometrically diverse rays (prevents standstill duplicates from swamping parallax)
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

        if single_xy is not None:
            d_single = math.hypot(single_xy[0] - origin_xyz[0], single_xy[1] - origin_xyz[1])
            w_s = max(0.2, float(score) / max(1.0, d_single * 0.25))
            self.single_xy_samples.append((single_xy[0], single_xy[1], w_s))
            if len(self.single_xy_samples) > 20:
                self.single_xy_samples.pop(0)
            self.min_dist_m = min(self.min_dist_m, d_single)

        tri = _triangulate_rays_2d(self.rays, min_parallax_deg=5.0, max_rms_m=1.8)
        if tri is not None:
            self.triangulated_xy = (tri[0], tri[1])
            self.triangulated_rms = tri[2]
            self.best_xy = self.triangulated_xy
            d_tri = math.hypot(tri[0] - origin_xyz[0], tri[1] - origin_xyz[1])
            self.min_dist_m = min(self.min_dist_m, d_tri)
        elif self.single_xy_samples:
            xs = sorted(p[0] for p in self.single_xy_samples)
            ys = sorted(p[1] for p in self.single_xy_samples)
            mid = len(xs) // 2
            self.best_xy = (xs[mid], ys[mid])

        eff_dist = (
            math.hypot(self.best_xy[0] - origin_xyz[0], self.best_xy[1] - origin_xyz[1])
            if self.best_xy is not None
            else 15.0
        )
        if eff_dist <= 11.0:
            for gx, gy in ground_corners_xy:
                self.ground_corner_samples.append((gx, gy, eff_dist))
            if len(self.ground_corner_samples) > 24:
                self.ground_corner_samples = self.ground_corner_samples[-24:]
            self.total_pavement_checks += 1
            if has_restricted_pavement:
                self.restricted_pavement_votes += 1
            if has_white_line:
                self.white_line_cross_votes += 1

    def is_confirmed(self) -> bool:
        return self.obs_count >= 2 or (self.obs_count == 1 and self.max_score >= 0.78)


class VLAParkingPatrolState(Enum):
    INIT_OBSERVE = "INIT_OBSERVE"
    PATROL_DRIVE = "PATROL_DRIVE"
    INSPECT_HOLD = "INSPECT_HOLD"
    REVERSE_ESCAPE = "REVERSE_ESCAPE"
    WAIT_FOR_OCR = "WAIT_FOR_OCR"
    SUBMIT_DONE = "SUBMIT_DONE"


def _build_vla_patrol_config() -> CoreConfig:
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


class VLAParkingViolationController(BaseSceneController):
    """Dual-mode patrol & visual sticker-ID violation reporting controller for VLA Task 2."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        normal_tolerance_m: float = 0.08,
        restricted_margin_m: float = -0.02,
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
        super().__init__(config or _build_vla_patrol_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.35, enhance_contrast=False)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=3)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)
        use_sync_ocr = (not async_ocr) or (not isinstance(self.ocr, SignboardOCR))
        self._ocr_worker = AsyncOCRWorker(sync_mode=use_sync_ocr, name="VLA-T2-OCR")

        self.normal_tolerance_m = normal_tolerance_m
        self.restricted_margin_m = restricted_margin_m
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s
        self.coverage_spacing_m = max(8.0, float(coverage_spacing_m))
        self.coverage_radius_m = max(4.5, float(coverage_radius_m))
        self.enable_pure_vision = bool(enable_pure_vision)
        self.enable_visual_avoidance = bool(enable_visual_avoidance)

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._init_elapsed: float = 0.0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._replan_attempts: int = 0
        self._logged_sensors: bool = False

        # Dual-mode perception state
        self._has_lidar_obstacles: bool = False
        self._violating_ids: list[int] = []
        self._violating_obs_map: dict[int, ObstacleInfo] = {}
        self._logged_static_ids: set[int] = set()
        self._logged_viol_ids: set[int] = set()
        self._extra_info_stickers: dict[int, str] = {}
        self._visual_tracks: dict[str, _VisualParkingTrack] = {}
        self._vision_scan_cycle: int = 0
        self._camera_last_scan: dict[str, int] = {}
        self._virtual_obstacles: list[ObstacleInfo] = []
        self._next_virtual_id: int = -1000

        # Coverage & routing state: each coverage entry is (wx, wy, allow_res_region_id_or_none)
        self._coverage_wps: list[tuple[float, float]] = []
        self._coverage_allow_res: list[str | None] = []
        self._visited_coverage: set[int] = set()
        self._active_mode: str = ""  # "vantage" | "vision_vantage" | "coverage"
        self._active_wp: InspectionWaypoint | None = None
        self._active_vision_sid: str | None = None
        self._active_cov_idx: int | None = None
        self._active_allow_res: str | None = None
        self._active_goal_xy: tuple[float, float] | None = None
        self._nav_path: ReferencePath | None = None
        self._submitted_output: VLAExtensionOutput | None = None
        self._ocr_deadline = 0.0
        self._visited_targets: set[int] = set()
        self._visited_vision_sids: set[str] = set()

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
        self._escape_phase: str = ""  # "settle_pre" | "backing" | "settle_post"
        self._escape_timer: float = 0.0
        self._escape_start_xy: tuple[float, float] | None = None
        self._escape_steer: float = 0.0
        self._escape_target_dist: float = 3.2
        self._wp_escape_counts: dict[str, int] = {}

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.static_tracker.reset()
        self.sticker_tracker.reset()
        self._ocr_worker.reset()

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count = 0
        self._elapsed = 0.0
        self._init_elapsed = 0.0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._replan_attempts = 0
        self._logged_sensors = False
        self._has_lidar_obstacles = False
        self._violating_ids = []
        self._violating_obs_map = {}
        self._logged_static_ids = set()
        self._logged_viol_ids = set()
        self._extra_info_stickers = {}
        self._visual_tracks = {}
        self._vision_scan_cycle = 0
        self._camera_last_scan.clear()
        self._virtual_obstacles = []
        self._next_virtual_id = -1000
        self._coverage_wps = []
        self._coverage_allow_res = []
        self._visited_coverage = set()
        self._active_mode = ""
        self._active_wp = None
        self._active_vision_sid = None
        self._active_cov_idx = None
        self._active_allow_res = None
        self._active_goal_xy = None
        self._nav_path = None
        self._submitted_output = None
        self._visited_targets = set()
        self._visited_vision_sids = set()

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

        vla_ext = static_data.vla_extension if static_data else None
        if vla_ext is not None:
            logger.info(
                "VLA-T2 Static: %d buildings, %d regions",
                len(vla_ext.buildings),
                len(vla_ext.regions),
            )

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
            "VLA-T2 Spawn=(%.2f,%.2f) Ego=(%.2fx%.2f) Cams=%s Frames=%d Obs=%d",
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
            logger.info("VLA-T2 Map: %d buildings, %d regions", len(vla_ext.buildings), len(vla_ext.regions))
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
        """Register or update a persistent virtual static obstacle for collision-free A* planning."""
        for idx, existing in enumerate(self._virtual_obstacles):
            # A revised depth estimate for the same sticker must move its
            # existing footprint. Neighboring numbered cars stay distinct.
            identified = tag.startswith("veh_") and str(existing.extra_info).startswith("veh_")
            same = tag == existing.extra_info if identified else math.hypot(existing.pos_x-wx, existing.pos_y-wy) <= 2.3
            if same:
                # Blend toward newer estimate for smoother map stability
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
        logger.info("VLA-T2 Added virtual obstacle #%d (%s) at (%.2f, %.2f)", vid, tag, wx, wy)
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

    def _init_coverage_plan(self, ego_x: float, ego_y: float) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        buildings = list(vla_ext.buildings) if vla_ext else []

        target_regions = [
            r for r in regions if r.type in (RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING)
        ]
        has_large_region = any(max(float(r.length), float(r.width)) >= 14.0 for r in target_regions)

        if not has_large_region:
            # Small individual parking bays (e.g. unit tests): keep fast standard coverage!
            self._coverage_wps = generate_region_coverage_waypoints(
                regions=regions,
                target_types=(RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING),
                buildings=buildings,
                start_xy=(ego_x, ego_y),
                spacing_m=self.coverage_spacing_m,
                standoff_m=4.2,
                avoid_restricted=True,
            )
            self._coverage_allow_res = [None] * len(self._coverage_wps)
            self._visited_coverage = set()
            logger.info(
                "VLA-T2 Coverage plan (standard): %d waypoints -> %s",
                len(self._coverage_wps),
                [(round(p[0], 1), round(p[1], 1)) for p in self._coverage_wps[:12]],
            )
            return

        # Enhanced multi-side + interior visual patrol for large parking / restricted lots!
        bld_obbs = [building_to_obb(b) for b in buildings]
        res_obbs = [(str(r.id), region_to_obb(r)) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
        norm_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.NORMAL_PARKING]

        def _point_clear(px: float, py: float, allow_res_id: str | None = None) -> bool:
            if any(point_in_obb_margin(px, py, b, margin=2.0) for b in bld_obbs):
                return False
            if any(point_in_obb_margin(px, py, n, margin=0.8) for n in norm_obbs):
                return False
            for rid, robb in res_obbs:
                if rid == allow_res_id:
                    continue
                if point_in_obb_margin(px, py, robb, margin=1.4):
                    return False
            return True

        def _sample_span(span: float, step: float) -> list[float]:
            if span <= step:
                return [0.0]
            n = max(2, int(math.ceil(span / step)))
            margin = min(0.45 * step, 0.20 * span)
            usable = max(0.0, span - 2.0 * margin)
            if usable < 1.0:
                return [0.0]
            return [-0.5 * usable + usable * (i / max(1, n - 1)) for i in range(n)]

        raw_entries: list[tuple[tuple[float, float], str | None]] = []

        for reg in target_regions:
            obb = region_to_obb(reg)
            rid = str(reg.id)
            c, s = math.cos(obb.yaw), math.sin(obb.yaw)

            def _rw(lx: float, ly: float) -> tuple[float, float]:
                return obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c

            l_span, w_span = obb.length, obb.width
            min_span = min(l_span, w_span)
            max_span = max(l_span, w_span)

            if reg.type == RegionType.NORMAL_PARKING:
                step = min(10.5, self.coverage_spacing_m)
                standoff = 3.5
                if l_span >= w_span:
                    # Sample BOTH long sides (so front/rear/side stickers are all seen at ~3.5-6 m!)
                    for sign in (-1.0, 1.0):
                        side_y = sign * (0.5 * w_span + standoff)
                        for u in _sample_span(l_span, step):
                            wx, wy = _rw(u, side_y)
                            if _point_clear(wx, wy):
                                raw_entries.append(((wx, wy), None))
                            else:
                                # Check midpoint aisle if tight between NORMAL and RESTRICTED (e.g. Y=+4.95)
                                mid_y = sign * (0.5 * w_span + 1.95)
                                wx2, wy2 = _rw(u, mid_y)
                                if not any(point_in_obb_margin(wx2, wy2, b, 1.8) for b in bld_obbs) and not any(
                                    point_in_obb_margin(wx2, wy2, robb, 0.5) for _, robb in res_obbs
                                ):
                                    raw_entries.append(((wx2, wy2), None))
                else:
                    for sign in (-1.0, 1.0):
                        side_x = sign * (0.5 * l_span + standoff)
                        for u in _sample_span(w_span, step):
                            wx, wy = _rw(side_x, u)
                            if _point_clear(wx, wy):
                                raw_entries.append(((wx, wy), None))
            elif reg.type == RegionType.RESTRICTED_PARKING:
                step = min(12.0, self.coverage_spacing_m)
                standoff = 3.6
                # Always cover ALL 4 perimeter sides of a large restricted lot (West, East, North, South)
                for sign in (-1.0, 1.0):
                    for u in _sample_span(l_span, step):
                        wx, wy = _rw(u, sign * (0.5 * w_span + standoff))
                        if _point_clear(wx, wy):
                            raw_entries.append(((wx, wy), None))
                    if min_span >= 12.0:
                        for v in _sample_span(w_span, step):
                            wx, wy = _rw(sign * (0.5 * l_span + standoff), v)
                            if _point_clear(wx, wy):
                                raw_entries.append(((wx, wy), None))
                # For very large restricted lots (e.g. 30x30), center is >15m from perimeter -> add
                # vision-guarded interior sweep lanes so every parked car is within <= 7m of surround cams!
                if min_span >= 18.0 and max_span >= 18.0:
                    xs_in = _sample_span(max(4.0, l_span - 8.0), 12.5)
                    ys_in = _sample_span(max(4.0, w_span - 8.0), 12.5)
                    for row_idx, ly in enumerate(ys_in):
                        xs_row = xs_in if (row_idx % 2 == 0) else list(reversed(xs_in))
                        for lx in xs_row:
                            wx, wy = _rw(lx, ly)
                            if _point_clear(wx, wy, allow_res_id=rid):
                                raw_entries.append(((wx, wy), rid))

        # Deduplicate nearby coverage waypoints (keep exterior before interior)
        dedup: list[tuple[tuple[float, float], str | None]] = []
        for pt, allow_res in raw_entries:
            if all(math.hypot(pt[0] - e[0][0], pt[1] - e[0][1]) >= 6.5 for e in dedup):
                dedup.append((pt, allow_res))

        # Order exterior perimeter waypoints first (TSP), then interior lanes cleanly!
        exterior = [e for e in dedup if e[1] is None]
        interior = [e for e in dedup if e[1] is not None]

        def _nn_2opt(start: tuple[float, float], items: list[tuple[tuple[float, float], str | None]]) -> list[tuple[tuple[float, float], str | None]]:
            if len(items) <= 1:
                return list(items)
            rem = list(items)
            ordered: list[tuple[tuple[float, float], str | None]] = []
            cur = start
            while rem:
                bi = min(range(len(rem)), key=lambda i: math.hypot(rem[i][0][0] - cur[0], rem[i][0][1] - cur[1]))
                nxt = rem.pop(bi)
                ordered.append(nxt)
                cur = nxt[0]
            # 2-opt polish
            def _rlen(seq: list[tuple[tuple[float, float], str | None]]) -> float:
                tot = math.hypot(seq[0][0][0] - start[0], seq[0][0][1] - start[1])
                for a, b in zip(seq[:-1], seq[1:]):
                    tot += math.hypot(b[0][0] - a[0][0], b[0][1] - a[0][1])
                return tot
            improved = True
            n = len(ordered)
            while improved and n >= 3:
                improved = False
                best_l = _rlen(ordered)
                for i in range(n - 1):
                    for j in range(i + 1, n):
                        cand = ordered[:i] + list(reversed(ordered[i : j + 1])) + ordered[j + 1 :]
                        cl = _rlen(cand)
                        if cl + 1e-3 < best_l:
                            ordered = cand
                            best_l = cl
                            improved = True
            return ordered

        ordered_ext = _nn_2opt((ego_x, ego_y), exterior)
        tail_start = ordered_ext[-1][0] if ordered_ext else (ego_x, ego_y)
        ordered_int = _nn_2opt(tail_start, interior)
        ordered_all = ordered_ext + ordered_int

        self._coverage_wps = [pt for pt, _ in ordered_all]
        self._coverage_allow_res = [ar for _, ar in ordered_all]
        self._visited_coverage = set()
        logger.info(
            "VLA-T2 Coverage plan (enhanced): %d waypoints (%d ext, %d int) -> %s",
            len(self._coverage_wps),
            len(ordered_ext),
            len(ordered_int),
            [(round(p[0], 1), round(p[1], 1)) for p in self._coverage_wps[:14]],
        )

    def _update_coverage_progress(self, ego_x: float, ego_y: float, obstacles: Sequence[ObstacleInfo]) -> None:
        if not self._coverage_wps or self._elapsed < 0.35:
            return
        static_obbs = [
            obstacle_to_obb(o, min_size=0.8)
            for o in obstacles
            if o.type not in NON_BLOCKING_OBS_TYPES
        ]
        # In pure-vision mode, require tighter approach (5.5 m) so cameras get close OCR shots
        eff_cov_radius = self.coverage_radius_m if self._has_lidar_obstacles else min(self.coverage_radius_m, 5.8)
        for idx, (wx, wy) in enumerate(self._coverage_wps):
            if idx in self._visited_coverage:
                continue
            d = math.hypot(wx - ego_x, wy - ego_y)
            if d <= eff_cov_radius:
                self._visited_coverage.add(idx)
            elif (not self._has_lidar_obstacles and d <= 10.0 and any(
                tr.triangulated_xy is not None and tr.is_confirmed()
                and tr.min_dist_m <= 8.0 and 0.0 <= self._elapsed - tr.last_seen_t <= 1.5
                and math.dist(tr.triangulated_xy, (wx, wy)) <= 3.0
                for tr in self._visual_tracks.values()
            )):
                # The waypoint itself is occupied. A fresh close-up and
                # two-view localization suffice without driving into the car.
                self._visited_coverage.add(idx)
            elif self._has_lidar_obstacles and d <= 14.0 and any(point_in_obb_margin(wx, wy, obb, margin=1.6) for obb in static_obbs):
                self._visited_coverage.add(idx)

    def _refresh_violations(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        for obs in static_vehicles:
            oid = int(obs.id)
            if oid not in self._logged_static_ids:
                self._logged_static_ids.add(oid)
                logger.info(
                    "VLA-T2 Discovered static veh#%d type=%s pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1fx%.1f) info='%s'",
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
        if not regions or not static_vehicles:
            return

        violations = check_parking_violations(
            static_vehicles,
            regions,
            normal_tolerance=self.normal_tolerance_m,
            restricted_margin=self.restricted_margin_m,
        )
        obs_by_id = {int(o.id): o for o in static_vehicles}
        new_ids: list[int] = []
        for viol in violations:
            vid = int(viol.vehicle_id)
            if vid in obs_by_id and not self.static_tracker.is_dynamic(vid):
                new_ids.append(vid)
                self._violating_obs_map[vid] = obs_by_id[vid]
                if vid not in self._logged_viol_ids:
                    self._logged_viol_ids.add(vid)
                    vo = obs_by_id[vid]
                    logger.info(
                        "VLA-T2 Flagged VIOLATION veh#%d reason=%s region=%s pos=(%.2f,%.2f)",
                        vid,
                        viol.reason,
                        viol.region_id,
                        float(vo.pos_x),
                        float(vo.pos_y),
                    )
                if viol.sticker_id:
                    norm = normalize_sticker_code(str(viol.sticker_id), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[vid] = norm
        self._violating_ids = sorted(set(new_ids))

    # -----------------------------------------------------------------------
    # Dual-Mode Async OCR Jobs (Lidar Projected Crops + Pure-Vision Surround)
    # -----------------------------------------------------------------------

    def _ocr_sticker_batch_job(
        self,
        tasks: list[tuple[int, str, float, float, np.ndarray]],
    ) -> tuple[str, list[tuple[int, str, float, float, list[str]]]]:
        """Run sticker OCR on lidar-projected vehicle crops (AsyncOCRWorker thread)."""
        out: list[tuple[int, str, float, float, list[str]]] = []
        for vid, cam_id, dist_m, quality, crop_bgr in tasks:
            found_ids: list[str] = []
            for sub in extract_badge_subcrops(crop_bgr)[:3]:
                found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                if found_ids:
                    break
            if found_ids:
                out.append((vid, cam_id, dist_m, quality, found_ids))
        return ("lidar", out)

    def _ocr_pure_vision_job(
        self,
        snapshots: list[
            tuple[str, np.ndarray, tuple[float, float, float, float, float], tuple[float, float, float, float], float]
        ],
        deep_patch_scan: bool,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Scan surround RGB camera snapshots directly for vehicle stickers & pavement cues."""
        findings: list[dict[str, Any]] = []
        for cam_id, img, cam_pose, intr, snap_t in snapshots:
            fx, fy, _, _ = intr
            # Pass 1: Upscaled vehicle horizon band (covers all cars 1.8..28 m!)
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
            # Pass 2: Focused zoomed OpenCV vehicle/badge patches + 2.5x tiled halves for wide-angle 120-deg FOV
            if isinstance(self.ocr, SignboardOCR):
                seen_codes = {d.code for d in dets}
                patch_rois: list[tuple[float, float, float, float]] = list(
                    _find_candidate_vehicle_patches(img, max_patches=3 if deep_patch_scan else 1)
                )
                if not dets and not patch_rois and deep_patch_scan:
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
                    if not sub_dets and self.collector.enabled and max(pbox) > 1:
                        x1, y1, x2, y2 = map(int, pbox)
                        self.collector.save_crop("t2_unread", cam_id, img[y1:y2, x1:x2])

            for det in dets:
                sx1, sy1, sx2, sy2 = det.bbox_xyxy
                uc = 0.5 * (sx1 + sx2)
                vc = 0.5 * (sy1 + sy2)
                origin, direction = _pixel_to_world_ray(uc, vc, cam_pose, intr)

                # Single-view depth estimate: try sticker plane z=0.95m, refine with ground edge z=0.0m
                p_sticker = _project_pixel_to_world_plane(uc, vc, cam_pose, intr, z_plane=0.95, max_range_m=30.0)
                d_est = (
                    math.hypot(p_sticker[0] - origin[0], p_sticker[1] - origin[1])
                    if p_sticker is not None
                    else 8.5
                )
                veh_bbox = _refine_vehicle_bbox_around_sticker(img, det.bbox_xyxy, d_est, fx, fy)
                vx1, vy1, vx2, vy2 = veh_bbox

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

                # Project vehicle base left/right ground contact points for overhang checks
                g_corners: list[tuple[float, float]] = []
                for gu in (float(vx1) + 0.12 * (vx2 - vx1), float(vx2) - 0.12 * (vx2 - vx1)):
                    pg = _project_pixel_to_world_plane(gu, float(vy2), cam_pose, intr, z_plane=0.0, max_range_m=24.0)
                    if pg is not None:
                        g_corners.append((pg[0], pg[1]))

                has_res_pav, has_white_line = _check_pavement_cues(img, veh_bbox)
                if self.collector.enabled:
                    crop = img[vy1:vy2, vx1:vx2]
                    if crop.size > 0:
                        self.collector.save_crop("t2_vision", det.code, crop, tag=cam_id)

                findings.append(
                    {
                        "code": det.code,
                        "score": float(det.score),
                        "cam_id": cam_id,
                        "origin": origin,
                        "direction": direction,
                        "single_xy": single_xy,
                        "ground_corners": g_corners,
                        "has_res_pav": has_res_pav,
                        "has_white_line": has_white_line,
                        "snap_t": snap_t,
                    }
                )
        return ("vision", findings)

    def _consume_ocr_results(self) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        region_obbs = [
            region_to_obb(r)
            for r in regions
            if r.type in (RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING)
        ]

        batches = self._ocr_worker.poll()
        for item in batches:
            if not isinstance(item, tuple) or len(item) != 2:
                continue
            kind, payload = item
            if kind == "lidar":
                for vid, cam_id, dist_m, quality, found_ids in payload:
                    confirmed = self.sticker_tracker.update(vid, found_ids, weight=max(0.5, quality))
                    if confirmed:
                        logger.info(
                            "VLA-T2 Sticker confirmed: veh_id=%d -> sticker='%s' (cam=%s dist=%.1fm)",
                            vid,
                            confirmed,
                            cam_id,
                            dist_m,
                        )
            elif kind == "vision":
                for f in payload:
                    code = str(f["code"])
                    single_xy = f["single_xy"]
                    # Filter out detections far away from ALL parking regions (e.g. distant spawn signboards)
                    if single_xy is not None and region_obbs:
                        near_any = any(
                            point_in_obb_margin(single_xy[0], single_xy[1], robb, margin=5.5)
                            for robb in region_obbs
                        )
                        if not near_any:
                            continue
                    track = self._visual_tracks.get(code)
                    was_confirmed = track.is_confirmed() if track is not None else False
                    if track is None:
                        track = _VisualParkingTrack(sticker_id=code)
                        self._visual_tracks[code] = track
                    track.add_observation(
                        origin_xyz=f["origin"],
                        dir_xyz=f["direction"],
                        score=f["score"],
                        single_xy=single_xy,
                        ground_corners_xy=f["ground_corners"],
                        has_restricted_pavement=bool(f["has_res_pav"]),
                        has_white_line=bool(f["has_white_line"]),
                        now_t=float(f["snap_t"]),
                    )
                    if track.best_xy is not None and track.is_confirmed():
                        # Register visually localized parked car as a virtual obstacle to prevent collisions!
                        self._add_virtual_obstacle(
                            track.best_xy[0],
                            track.best_xy[1],
                            length_m=4.2,
                            width_m=2.2,
                            tag=f"veh_{code}",
                        )
                    if not was_confirmed and track.is_confirmed():
                        viol, reason = self._evaluate_visual_track_violation(track, regions)
                        logger.info(
                            "VLA-T2 Pure-Vision Track confirmed: sticker='%s' xy=%s tri=%s obs=%d viol=%s(%s)",
                            code,
                            (round(track.best_xy[0], 2), round(track.best_xy[1], 2)) if track.best_xy else None,
                            track.triangulated_xy is not None,
                            track.obs_count,
                            viol,
                            reason,
                        )

    def _rank_region_facing_cameras(
        self,
        cam_poses: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]],
        frames: list[CameraFrame],
    ) -> list[tuple[str, np.ndarray, tuple[float, float, float, float, float], tuple[float, float, float, float]]]:
        """Rank active cameras by how directly they face NORMAL/RESTRICTED parking regions."""
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        sample_pts: list[tuple[float, float]] = []
        for r in regions:
            if r.type not in (RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING):
                continue
            obb = region_to_obb(r)
            sample_pts.append((obb.cx, obb.cy))
            c, s = math.cos(obb.yaw), math.sin(obb.yaw)
            hl, hw = 0.45 * obb.length, 0.45 * obb.width
            for lx in (-hl, hl):
                for ly in (-hw, hw):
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
                score += 0.05  # mild front-camera tie-breaker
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
        self._consume_ocr_results()
        if not frames or self._ocr_worker.is_busy:
            return

        # Mode A: Lidar-driven projected crop OCR when violating lidar obstacles exist
        if self._violating_ids:
            cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
            tasks: list[tuple[int, str, float, float, np.ndarray]] = []
            ordered_vids = list(self._violating_ids)
            if self._active_wp is not None and self._active_wp.target_id in ordered_vids:
                ordered_vids.remove(self._active_wp.target_id)
                ordered_vids.insert(0, self._active_wp.target_id)

            for vid in ordered_vids:
                if len(tasks) >= 3:
                    break
                if self.sticker_tracker.is_confirmed(vid):
                    continue
                target_obs = self._violating_obs_map.get(vid)
                if target_obs is None:
                    continue
                crops = project_obstacle_crops(
                    target_obs,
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
                max_views = (
                    2
                    if (
                        self.state == VLAParkingPatrolState.INSPECT_HOLD
                        and self._active_wp
                        and vid == self._active_wp.target_id
                    )
                    else 1
                )
                for view in crops[:max_views]:
                    if self.collector.enabled:
                        self.collector.save_crop("t2_violators", vid, view.crop_bgr, tag=view.camera_id)
                    tasks.append((vid, view.camera_id, view.distance_m, view.quality_score, view.crop_bgr))
                    if len(tasks) >= 3:
                        break
            if tasks:
                self._ocr_worker.submit(lambda t=tasks: self._ocr_sticker_batch_job(t))
                if self._ocr_worker.sync_mode:
                    self._consume_ocr_results()
                return

        # Mode B: Pure-vision surround-camera scanning when no lidar obstacles are present
        if self.enable_pure_vision and not self._has_lidar_obstacles:
            ranked = self._rank_region_facing_cameras(cam_poses, frames)
            if not ranked:
                return
            # One view looks at the lot, one covers the least recently seen
            # camera. Use camera identity as rankings change during turns.
            cycle = self._vision_scan_cycle
            self._vision_scan_cycle += 1
            if len(ranked) <= 2:
                chosen = ranked
            else:
                other = min(ranked[1:], key=lambda r: self._camera_last_scan.get(r[0], -1))
                chosen = [ranked[0], other]
            for cid, *_ in chosen:
                self._camera_last_scan[cid] = cycle
            snapshots = [
                (cid, img.copy(), cpose, intr, self._elapsed)
                for cid, img, cpose, intr in chosen
            ]
            deep = self.state == VLAParkingPatrolState.INSPECT_HOLD or (cycle % 2 == 1)
            self._ocr_worker.submit(lambda s=snapshots, d=deep: self._ocr_pure_vision_job(s, d))
            if self._ocr_worker.sync_mode:
                self._consume_ocr_results()

    def _evaluate_visual_track_violation(
        self,
        track: _VisualParkingTrack,
        regions: Sequence[RegionInfo],
    ) -> tuple[bool, str]:
        """Classify a pure-vision vehicle track as legal or violating using OBB geometry + visual cues."""
        if not regions:
            return False, "no_regions"
        normal_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.NORMAL_PARKING]
        restricted_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

        pos = track.triangulated_xy or track.best_xy
        if pos is None:
            return False, "unlocalized"
        wx, wy = pos

        # 1. Occupying RESTRICTED_PARKING (exact OBB check on triangulated/projected vehicle position)
        res_margin = 0.30 if track.triangulated_xy is not None else 0.15
        for robb in restricted_obbs:
            if point_in_obb_margin(wx, wy, robb, margin=res_margin):
                return True, "restricted_parking"

        # Ground-projected bumper corners extending into RESTRICTED_PARKING (close-range multi-view)
        if restricted_obbs and track.ground_corner_samples:
            in_res_hits = sum(
                1
                for gx, gy, d in track.ground_corner_samples
                if d <= 9.5 and any(point_in_obb_margin(gx, gy, robb, margin=0.0) for robb in restricted_obbs)
            )
            if in_res_hits >= 2:
                return True, "restricted_parking_footprint"

        # Restricted yellow/red hatched pavement confirmation when near a restricted zone edge
        if (
            restricted_obbs
            and track.restricted_pavement_votes >= 2
            and any(point_in_obb_margin(wx, wy, robb, margin=1.5) for robb in restricted_obbs)
        ):
            return True, "restricted_parking_visual"

        # 2. Out of NORMAL_PARKING bounds (overhanging or parked outside normal parking bays)
        if normal_obbs:
            tol = 0.40 if track.triangulated_xy is not None else 0.65
            inside_any_normal = any(point_in_obb_margin(wx, wy, nobb, margin=tol) for nobb in normal_obbs)
            if not inside_any_normal:
                return True, "out_of_parking_bounds"

            # Check close-range ground-projected bumper corners overhanging NORMAL_PARKING boundary
            if track.ground_corner_samples:
                close_corners = [(gx, gy) for gx, gy, d in track.ground_corner_samples if d <= 8.5]
                if len(close_corners) >= 4:
                    out_hits = sum(
                        1
                        for gx, gy in close_corners
                        if not any(point_in_obb_margin(gx, gy, nobb, margin=0.65) for nobb in normal_obbs)
                    )
                    if out_hits >= max(3, int(0.45 * len(close_corners))):
                        return True, "out_of_parking_overhang"

            # 3. High-precision interior bay white-line straddling ("压线")
            if (
                track.total_pavement_checks >= 3
                and track.white_line_cross_votes >= 3
                and (track.white_line_cross_votes / float(track.total_pavement_checks)) >= 0.55
            ):
                return True, "white_line_crossing"

        return False, "legal"

    def _plan_path_to(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        msg: SimCarMsg,
        allow_restricted_id: str | None = None,
    ) -> ReferencePath:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        if allow_restricted_id is not None:
            regions = [r for r in regions if str(r.id) != allow_restricted_id]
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
        if not self._coverage_wps:
            return None
        for idx, pt in enumerate(self._coverage_wps):
            if idx not in self._visited_coverage and idx != self._active_cov_idx:
                return pt
        return None

    def _select_next_waypoint(self, ego_x: float, ego_y: float, ego_yaw: float, msg: SimCarMsg) -> bool:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        all_obs = self._combined_obstacles(msg)

        # Preserve steering continuity across waypoint transitions (prevents step-steer scrub spikes!)
        prev_steer_keep = getattr(self.lat_ctrl, "_prev_steer", 0.0)

        # Priority 1: Lidar-discovered unconfirmed violating vehicles (TSP-ordered)
        unconfirmed_wps: list[InspectionWaypoint] = []
        for vid in self._violating_ids:
            if self.sticker_tracker.is_confirmed(vid) or vid in self._visited_targets:
                continue
            obs = self._violating_obs_map.get(vid)
            if obs is None:
                continue
            unconfirmed_wps.append(
                compute_inspection_vantage(
                    obs,
                    buildings=buildings,
                    regions=regions,
                    obstacles=all_obs,
                    ego_xy=(ego_x, ego_y),
                )
            )
        if unconfirmed_wps:
            ordered = solve_patrol_tsp((ego_x, ego_y), unconfirmed_wps)
            wp = ordered[0]
            self._active_mode = "vantage"
            self._active_wp = wp
            self._active_vision_sid = None
            self._active_cov_idx = None
            self._active_allow_res = None
            self._active_goal_xy = wp.vantage_xy
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, wp.vantage_xy, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.lat_ctrl._prev_steer = prev_steer_keep
            self.state = VLAParkingPatrolState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T2 Patrol [VANTAGE] -> veh_id=%d vantage=(%.2f, %.2f) (%d violators pending, %d/%d cov done)",
                wp.target_id,
                wp.vantage_xy[0],
                wp.vantage_xy[1],
                len(ordered),
                len(self._visited_coverage),
                len(self._coverage_wps),
            )
            return True

        # Priority 2: Pure-vision unconfirmed / poorly localized tracks needing a closer confirmation pass
        if self.enable_pure_vision and not self._has_lidar_obstacles:
            pending_vision: list[tuple[float, str, _VisualParkingTrack]] = []
            for sid, tr in self._visual_tracks.items():
                if sid in self._visited_vision_sids or tr.best_xy is None:
                    continue
                needs_closeup = (not tr.is_confirmed()) or (tr.triangulated_xy is None and tr.min_dist_m > 8.0)
                if needs_closeup:
                    d = math.hypot(tr.best_xy[0] - ego_x, tr.best_xy[1] - ego_y)
                    if d <= 24.0:
                        pending_vision.append((d, sid, tr))
            if pending_vision:
                pending_vision.sort(key=lambda item: item[0])
                _, sid, tr = pending_vision[0]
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
                # Allow entering a large restricted lot if track sits inside it
                allow_res: str | None = None
                for r in regions:
                    if r.type == RegionType.RESTRICTED_PARKING and min(float(r.length), float(r.width)) >= 18.0:
                        if point_in_obb_margin(tr.best_xy[0], tr.best_xy[1], region_to_obb(r), margin=1.0):
                            allow_res = str(r.id)
                            break
                eff_regions = [r for r in regions if str(r.id) != allow_res] if allow_res else regions
                wp = compute_inspection_vantage(
                    synth_obs,
                    buildings=buildings,
                    regions=eff_regions,
                    obstacles=all_obs,
                    preferred_dist_m=5.6,
                    ego_xy=(ego_x, ego_y),
                )
                self._active_mode = "vision_vantage"
                self._active_wp = wp
                self._active_vision_sid = sid
                self._active_cov_idx = None
                self._active_allow_res = allow_res
                self._active_goal_xy = wp.vantage_xy
                self._nav_path = self._plan_path_to(
                    ego_x, ego_y, ego_yaw, wp.vantage_xy, msg, allow_restricted_id=allow_res
                )
                self.lat_ctrl.reset(keep_calibration=True)
                self.lat_ctrl._prev_steer = prev_steer_keep
                self.state = VLAParkingPatrolState.PATROL_DRIVE
                self._dwell_elapsed = 0.0
                self._blocked_timer = 0.0
                self._replan_attempts = 0
                logger.info(
                    "VLA-T2 Patrol [VISION_VANTAGE] -> sticker='%s' target=(%.2f,%.2f) vantage=(%.2f,%.2f)",
                    sid,
                    tr.best_xy[0],
                    tr.best_xy[1],
                    wp.vantage_xy[0],
                    wp.vantage_xy[1],
                )
                return True

        # Priority 3: Continue sequential TSP-ordered full-region coverage sweep!
        remaining_cov = [
            (idx, pt) for idx, pt in enumerate(self._coverage_wps) if idx not in self._visited_coverage
        ]
        if remaining_cov:
            # Follow pre-computed smooth TSP order (prevents hairpin greedy zigzags!)
            best_idx, best_pt = min(
                remaining_cov, key=lambda item: self._wp_escape_counts.get(f"cov_{item[0]}", 0) // 2
            )
            allow_res = self._coverage_allow_res[best_idx] if best_idx < len(self._coverage_allow_res) else None
            # If lidar obstacles ARE populated, skip interior restricted-lot waypoints (we already know all obs!)
            if self._has_lidar_obstacles and allow_res is not None:
                self._visited_coverage.add(best_idx)
                return self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg)

            self._active_mode = "coverage"
            self._active_wp = None
            self._active_vision_sid = None
            self._active_cov_idx = best_idx
            self._active_allow_res = allow_res
            self._active_goal_xy = best_pt
            self._nav_path = self._plan_path_to(
                ego_x, ego_y, ego_yaw, best_pt, msg, allow_restricted_id=allow_res
            )
            self.lat_ctrl.reset(keep_calibration=True)
            self.lat_ctrl._prev_steer = prev_steer_keep
            self.state = VLAParkingPatrolState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T2 Patrol [COVERAGE %d/%d] -> (%.2f, %.2f)%s",
                len(self._visited_coverage) + 1,
                len(self._coverage_wps),
                best_pt[0],
                best_pt[1],
                " [interior]" if allow_res else "",
            )
            return True

        self._active_mode = ""
        self._active_wp = None
        self._active_vision_sid = None
        self._active_cov_idx = None
        self._active_allow_res = None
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
        obs_dist_m: float | None,
        clear_side: int = 1,
    ) -> None:
        if obs_dist_m is not None:
            place_dist = clamp(obs_dist_m, 0.5 * ego_len + 1.0, 6.5)
            ox = ego_x + place_dist * math.cos(ego_yaw)
            oy = ego_y + place_dist * math.sin(ego_yaw)
            self._add_virtual_obstacle(ox, oy, length_m=3.8, width_m=2.4, tag=f"esc_{reason}")

        key = self._active_wp_key()
        self._wp_escape_counts[key] = self._wp_escape_counts.get(key, 0) + 1
        self.state = VLAParkingPatrolState.REVERSE_ESCAPE
        self._escape_phase = "settle_pre"
        self._escape_timer = 0.0
        self._escape_start_xy = (ego_x, ego_y)
        self._escape_target_dist = 3.2
        self._escape_steer = -0.25 * float(1 if clear_side >= 0 else -1)
        self._stall_timer = 0.0
        self._stall_anchor_xy = None
        self._visual_obs_streak = 0
        logger.warning(
            "VLA-T2 Entering REVERSE_ESCAPE (reason=%s, ego=(%.2f,%.2f), count=%d)",
            reason,
            ego_x,
            ego_y,
            self._wp_escape_counts[key],
        )

    def _request_submission(self) -> None:
        if self._ocr_worker.is_busy and self._elapsed < self.safety_submit_time_s:
            self._ocr_deadline = min(self.safety_submit_time_s, self._elapsed + 3.0)
            self.state = VLAParkingPatrolState.WAIT_FOR_OCR
            return
        self._submitted_output = self._finalize_submission()
        self.state = VLAParkingPatrolState.SUBMIT_DONE

    def _finalize_submission(self) -> VLAExtensionOutput:
        self._consume_ocr_results()
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []

        sticker_ids: list[str] = []
        seen: set[str] = set()

        # 1. Lidar-tracked violating static vehicles
        lidar_positions: list[tuple[float, float]] = []
        for vid in self._violating_ids:
            if self.static_tracker.is_dynamic(vid):
                continue
            obs = self._violating_obs_map.get(vid)
            if obs is not None:
                lidar_positions.append((float(obs.pos_x), float(obs.pos_y)))
            sid = (
                self.sticker_tracker.get_best(vid, require_consensus=True)
                or self.sticker_tracker.get_best(vid, require_consensus=False)
                or self._extra_info_stickers.get(vid)
            )
            if sid and sid not in seen:
                seen.add(sid)
                sticker_ids.append(sid)

        # 2. Pure-vision localized violating tracks (primary in real MetaCar when msg.obstacles == []!)
        if self.enable_pure_vision:
            for sid, tr in sorted(self._visual_tracks.items()):
                if not tr.is_confirmed():
                    continue
                if self._has_lidar_obstacles and tr.best_xy is not None:
                    # Avoid double-counting a car already handled by exact lidar OBBs
                    if any(math.hypot(tr.best_xy[0] - lx, tr.best_xy[1] - ly) <= 3.5 for lx, ly in lidar_positions):
                        continue
                viol, reason = self._evaluate_visual_track_violation(tr, regions)
                logger.info(
                    "VLA-T2 Vision Audit sticker='%s' xy=%s tri=%s obs=%d max_sc=%.2f -> viol=%s (%s)",
                    sid,
                    (round(tr.best_xy[0], 2), round(tr.best_xy[1], 2)) if tr.best_xy else None,
                    tr.triangulated_xy is not None,
                    tr.obs_count,
                    tr.max_score,
                    viol,
                    reason,
                )
                if viol and sid not in seen:
                    seen.add(sid)
                    sticker_ids.append(sid)

        sticker_ids.sort()
        out = VLAExtensionOutput(parking_result=ParkingResult(violating_sticker_ids=sticker_ids))
        logger.info(
            "VLA-T2 FINAL SUBMIT: %d lidar_viol + %d vision_tracks -> sticker_ids=%s (cov=%d/%d, t=%.1fs)",
            len(self._violating_ids),
            len(self._visual_tracks),
            sticker_ids,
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
        self._refresh_violations(static_vehicles)

        all_obs = self._combined_obstacles(msg)
        self._update_coverage_progress(ego_x, ego_y, all_obs)
        self._consume_ocr_results()

        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        cam_poses = _resolve_all_camera_poses(cam_infos, frames, ego_x, ego_y, ego_z, ego_yaw) if frames else {}

        # Opportunistically inspect visible targets (lidar crops OR pure-vision surround cameras!)
        if self.state == VLAParkingPatrolState.WAIT_FOR_OCR:
            if not self._ocr_worker.is_busy or self._elapsed >= self._ocr_deadline:
                self._submitted_output = self._finalize_submission()
                self.state = VLAParkingPatrolState.SUBMIT_DONE
        elif self.state != VLAParkingPatrolState.SUBMIT_DONE and (
            self._frame_count % self._ocr_interval == 0 or self.state == VLAParkingPatrolState.INSPECT_HOLD
        ):
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames, cam_poses)

        # Safety timeout fallback before 1000s total limit
        if self.state != VLAParkingPatrolState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAParkingPatrolState.SUBMIT_DONE

        # Phase 1: Brief standstill observation (0.35s) + initialize mandatory region coverage plan
        if self.state == VLAParkingPatrolState.INIT_OBSERVE:
            self._init_elapsed += dt_eff
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            if self._init_elapsed >= 0.35:
                self._init_coverage_plan(ego_x, ego_y)
                self._update_coverage_progress(ego_x, ego_y, all_obs)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._request_submission()
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            self._record_cmd(vc, speed)
            return vc, self._submitted_output

        # Phase R: Smooth Reverse Escape after visual close-block, physical impact, or sustained stall
        if self.state == VLAParkingPatrolState.REVERSE_ESCAPE:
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
                # Check clearance strictly BEHIND ego's rear bumper so front obstacles never trip rear_blocked!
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

            # Defer blocked coverage points without claiming the car visited them.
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
                    elif self._active_mode == "coverage" and goal_blocked:
                        self._wp_escape_counts[wp_key] = max(2, self._wp_escape_counts.get(wp_key, 0))
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._request_submission()
                elif self._active_goal_xy is not None:
                    self._nav_path = self._plan_path_to(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        self._active_goal_xy,
                        msg,
                        allow_restricted_id=self._active_allow_res,
                    )
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = VLAParkingPatrolState.PATROL_DRIVE
                    self._blocked_timer = 0.0
                else:
                    self.state = VLAParkingPatrolState.PATROL_DRIVE
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            self._record_cmd(vc, speed)
            return vc, self._submitted_output

        # Phase 2: Drive to next violating vehicle vantage OR region coverage waypoint
        if self.state == VLAParkingPatrolState.PATROL_DRIVE and self._active_goal_xy is not None and self._nav_path is not None:
            # 1. Instant impact detection (uncommanded deceleration spike < -8.0 m/s^2!)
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

            # 2. Check if active vantage target was ALREADY confirmed opportunistically while driving!
            if self._active_mode == "vantage" and self._active_wp is not None and (
                self.sticker_tracker.is_confirmed(self._active_wp.target_id)
                or self.static_tracker.is_dynamic(self._active_wp.target_id)
            ):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._request_submission()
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
                tr = self._visual_tracks.get(self._active_vision_sid)
                if tr is None or (tr.is_confirmed() and (tr.triangulated_xy is not None or tr.min_dist_m <= 7.5)):
                    self._visited_vision_sids.add(self._active_vision_sid)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._request_submission()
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
                if self._active_cov_idx in self._visited_coverage or math.hypot(gx_c - ego_x, gy_c - ego_y) <= 4.0:
                    self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._request_submission()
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
                self.state = VLAParkingPatrolState.INSPECT_HOLD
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

            # Smooth steer clamp at higher speed to prevent sudden tire-scrub spikes
            steer_cmd = self.lon_ctrl.launch_steering(float(lat_out.steering), speed)
            if speed > 4.2:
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

            # Proactive Pure-Vision Forward Corridor Obstacle Avoidance (when msg.obstacles is empty!)
            visual_speed_cap: float | None = None
            if self.enable_visual_avoidance and not self._has_lidar_obstacles and frames:
                v_dist, clear_side = _detect_visual_front_obstacle(frames, cam_poses, steer_cmd)
                self._visual_obs_dist = v_dist
                self._visual_obs_clear_side = clear_side
                if v_dist is not None:
                    self._visual_obs_streak += 1
                    visual_speed_cap = clamp(0.55 * v_dist, 1.4, 3.2)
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
                            self._nav_path = self._plan_path_to(
                                ego_x,
                                ego_y,
                                ego_yaw,
                                self._active_goal_xy,
                                msg,
                                allow_restricted_id=self._active_allow_res,
                            )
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

            # Sustained stall detector (catches pushing into ANY unreported obstacle within ~1.0 s!)
            eff_th = actual_throttle if actual_throttle is not None else self._prev_cmd_throttle
            want_move = (stop_dist is None or stop_dist > 1.2) and (lead is None or lead.gap > 5.0)
            if (want_move and actual_gear == GearMode.DRIVE and self._prev_cmd_brake <= 0.01
                    and max(self._prev_cmd_throttle, eff_th) >= 0.008 and abs(speed) < 0.08):
                if self._stall_anchor_xy is None:
                    self._stall_anchor_xy = (ego_x, ego_y)
                disp = math.hypot(ego_x - self._stall_anchor_xy[0], ego_y - self._stall_anchor_xy[1])
                if disp < 0.18:
                    self._stall_timer += dt_eff
                else:
                    self._stall_anchor_xy = (ego_x, ego_y)
                    self._stall_timer = 0.0
                if self._stall_timer >= 0.90:
                    # Low launch torque alone is insufficient evidence for
                    # adding a permanent obstacle at an unknown position.
                    hit_dist = 0.5 * ego_len + 1.3 if eff_th >= 0.022 else None
                    self._enter_reverse_escape(
                        ego_x, ego_y, ego_yaw, ego_len, "stall", hit_dist, self._visual_obs_clear_side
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

            # Distinguish dynamic moving traffic (yield patiently) vs stationary blocker (replan A* / escape!)
            dynamic_yield = bool(vrus) or (lead is not None and abs(lead.lead_speed) >= 0.35)
            stationary_block = (
                hard_block or (lead is not None and lead.gap < 5.5 and lead.lead_speed < 0.35)
            ) and abs(speed) < 0.30
            if stationary_block and not dynamic_yield:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 1.4 and self._replan_attempts < 1:
                    self._blocked_timer = 0.0
                    self._replan_attempts += 1
                    logger.info("VLA-T2 Blocked by stationary obstacle -> replanning (attempt %d)", self._replan_attempts)
                    self._nav_path = self._plan_path_to(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        self._active_goal_xy,
                        msg,
                        allow_restricted_id=self._active_allow_res,
                    )
                    self.lat_ctrl.reset(keep_calibration=True)
                elif self._blocked_timer >= 1.6:
                    self._blocked_timer = 0.0
                    self._enter_reverse_escape(
                        ego_x, ego_y, ego_yaw, ego_len, "stationary", None, self._visual_obs_clear_side
                    )
                    stop_dist = 0.0
            else:
                self._blocked_timer = 0.0

            # Smooth speed profile: pre-slow BEFORE sharp upcoming coverage waypoint turns!
            base_speed_lim = (
                26.0 / 3.6
                if self._has_lidar_obstacles
                else (3.8 if self._active_allow_res is not None else 5.2)
            )
            if is_intermediate_coverage and dist_goal < 11.5:
                nxt_pt = self._peek_next_coverage_xy()
                if nxt_pt is not None:
                    ang_in = math.atan2(gy - ego_y, gx - ego_x)
                    ang_out = math.atan2(nxt_pt[1] - gy, nxt_pt[0] - gx)
                    turn_ang = abs(angle_diff(ang_out, ang_in))
                    if turn_ang > math.radians(25.0):
                        turn_cap = clamp(4.6 - 2.3 * (turn_ang / math.pi), 2.3, 4.2)
                        base_speed_lim = min(base_speed_lim, turn_cap)
            if abs(steer_cmd) > 0.35:
                steer_cap = max(2.2, 4.6 - 3.2 * (abs(steer_cmd) - 0.35))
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

        # Phase 3: Brief steady hold at vantage point for crisp sticker OCR
        if self.state == VLAParkingPatrolState.INSPECT_HOLD and self._active_wp is not None:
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
                tr = self._visual_tracks.get(self._active_vision_sid)
                done_hold = (
                    (tr is not None and tr.is_confirmed())
                    or self._dwell_elapsed >= self.max_inspect_dwell_s
                )
                if done_hold:
                    self._visited_vision_sids.add(self._active_vision_sid)
            else:
                done_hold = (
                    self.sticker_tracker.is_confirmed(self._active_wp.target_id)
                    or self._dwell_elapsed >= self.max_inspect_dwell_s
                )
                if done_hold:
                    self._visited_targets.add(self._active_wp.target_id)

            if done_hold:
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._request_submission()
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                    self._record_cmd(vc, speed)
                    return vc, self._submitted_output
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            self._record_cmd(vc, speed)
            return vc, None

        # Phase 4: Final stop & emit ParkingResult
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
    parser = argparse.ArgumentParser(description="Run VLA Task 2: Parking Area Violation Detection.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(VLAParkingViolationController(collect_crops_dir=args.collect_crops)).run()


if __name__ == "__main__":
    main()
