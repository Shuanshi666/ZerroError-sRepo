"""Multi-camera 3D-to-2D projection, visibility scoring, and real-crop collection for VLA tasks.

Projects MetaCar 3D obstacles (static task vehicles, parking regions, signboards) into all
available ego RGB cameras (`SimCarMsg.sensor.ego_rgb_cams` + `CameraFrame`) to produce
accurate per-vehicle image crops for:
- Vehicle sticker ID OCR (`C-02`, `A102`, etc.)
- Color badge classification
- Vehicle appearance classification
- Optional real-simulator crop capture (`--collect-crops`) for domain-adaptive fine-tuning
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from core.geometry import OBB2D, angle_diff, clamp, metacar_ori_z_to_yaw, obb_distance, wrap_angle

_NON_OCCLUDING_TYPE_NAMES = frozenset(
    {
        "PARKING_SLOT",
        "ROAD_MARK",
        "TRAFFIC_SIGN",
        "TRAFFIC_LIGHT",
        "SPEED_LIMIT_SIGN",
    }
)


@dataclass(frozen=True)
class ProjectedCrop:
    """A 2D image crop of a 3D target projected into a specific ego camera."""

    camera_id: str
    target_id: int | str
    bbox_xyxy: tuple[int, int, int, int]  # (x1, y1, x2, y2) pixel coordinates
    distance_m: float
    bearing_rad: float
    visible_ratio: float
    crop_bgr: np.ndarray
    quality_score: float


def _infer_cam_yaw_from_id(cam_id: str) -> float | None:
    low = (cam_id or "").lower()
    if "front_left" in low or "fl" == low or "left_front" in low:
        return math.radians(45.0)
    if "front_right" in low or "fr" == low or "right_front" in low:
        return math.radians(-45.0)
    if "rear_left" in low or "back_left" in low or "rl" == low:
        return math.radians(135.0)
    if "rear_right" in low or "back_right" in low or "rr" == low:
        return math.radians(-135.0)
    if "rear" in low or "back" in low:
        return math.pi
    if "left" in low:
        return math.pi * 0.5
    if "right" in low:
        return -math.pi * 0.5
    if "front" in low or "main" in low or "center" in low:
        return 0.0
    return None


def _camera_intrinsics(cam_info: Any, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Extract (fx, fy, cx, cy) from CameraInfo.intrinsic_matrix or fallback to FOV."""
    w = int(getattr(cam_info, "image_width", 0) or img_w or 1280)
    h = int(getattr(cam_info, "image_height", 0) or img_h or 720)
    mat = getattr(cam_info, "intrinsic_matrix", None)
    if mat and len(mat) >= 9:
        fx = float(mat[0])
        fy = float(mat[4])
        # Support both standard row-major [fx, 0, cx, 0, fy, cy, 0, 0, 1] and column-major transpose
        cx = float(mat[2]) if abs(float(mat[2])) > 1.0 else float(mat[6])
        cy = float(mat[5]) if abs(float(mat[5])) > 1.0 else float(mat[7])
        if fx > 10.0 and fy > 10.0 and 0.0 < cx < w * 1.5 and 0.0 < cy < h * 1.5:
            scale_x = float(img_w) / float(w)
            scale_y = float(img_h) / float(h)
            return fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y

    fov_deg = float(getattr(cam_info, "fov", 0.0) or 60.0)
    fov_deg = clamp(fov_deg, 20.0, 140.0)
    # Unity/MetaCar Camera.fieldOfView is vertical FOV (typically 45-75 deg); >80 deg is usually horizontal.
    ref_dim = float(img_h) if fov_deg <= 80.0 else float(img_w)
    f_px = (0.5 * ref_dim) / max(1e-4, math.tan(0.5 * math.radians(fov_deg)))
    return f_px, f_px, 0.5 * float(img_w), 0.5 * float(img_h)


def _infer_cameras_use_world_ori(cam_infos: Sequence[Any], ego_yaw_rad: float) -> bool | None:
    """Detect whether CameraInfo.orientation reports world Euler angles even when ego is near (0, 0)."""
    if abs(wrap_angle(ego_yaw_rad)) < math.radians(22.0):
        return None
    for c in cam_infos:
        cid = str(getattr(c, "id", "") or "").lower()
        if cid in ("0", "front", "front_cam", "main", "center"):
            ori = getattr(c, "orientation", None)
            if ori is None:
                return None
            oz = float(getattr(ori, "ori_z", 0.0))
            if abs(oz) <= 1e-2:
                return False
            cam_world_if_abs = metacar_ori_z_to_yaw(oz)
            if abs(angle_diff(cam_world_if_abs, ego_yaw_rad)) < math.radians(15.0):
                return True
            return False
    return None


def resolve_camera_world_pose(
    cam_info: Any,
    ego_x: float,
    ego_y: float,
    ego_z: float,
    ego_yaw_rad: float,
    ori_is_world: bool | None = None,
) -> tuple[float, float, float, float, float]:
    """Resolve camera world position (cx, cy, cz), world yaw_ccw (rad), and pitch (rad).

    Automatically handles both ego-local CameraInfo coordinates and world-space coordinates.
    """
    pos = getattr(cam_info, "position", None)
    px = float(getattr(pos, "x", 0.0)) if pos is not None else 0.0
    py = float(getattr(pos, "y", 0.0)) if pos is not None else 0.0
    pz = float(getattr(pos, "z", 1.5)) if pos is not None else 1.5

    ori = getattr(cam_info, "orientation", None)
    oz = float(getattr(ori, "ori_z", 0.0)) if ori is not None else 0.0
    oy = float(getattr(ori, "ori_y", 0.0)) if ori is not None else 0.0

    # Distinguish ego-local offset (typically within 6 m of origin) from world coordinates.
    ego_dist_origin = math.hypot(ego_x, ego_y)
    cam_dist_origin = math.hypot(px, py)
    cam_dist_ego = math.hypot(px - ego_x, py - ego_y)

    is_world = ego_dist_origin > 8.0 and cam_dist_ego < 8.0 and cam_dist_origin > 6.0
    if is_world:
        wx, wy, wz = px, py, pz
        cam_yaw = metacar_ori_z_to_yaw(oz)
    else:
        c = math.cos(ego_yaw_rad)
        s = math.sin(ego_yaw_rad)
        wx = ego_x + px * c - py * s
        wy = ego_y + px * s + py * c
        wz = ego_z + (pz if pz > 0.1 else 1.5)
        if ori_is_world is True:
            cam_yaw = metacar_ori_z_to_yaw(oz)
        elif abs(oz) > 1e-3:
            cam_yaw = wrap_angle(ego_yaw_rad + metacar_ori_z_to_yaw(oz))
        else:
            inferred = _infer_cam_yaw_from_id(str(getattr(cam_info, "id", "")))
            cam_yaw = wrap_angle(ego_yaw_rad + (inferred if inferred is not None else 0.0))

    pitch_rad = -wrap_angle(math.radians(oy))
    if abs(pitch_rad) > math.radians(45.0):
        pitch_rad = 0.0
    return wx, wy, wz, cam_yaw, pitch_rad


def project_world_point_to_image(
    world_xyz: tuple[float, float, float],
    cam_pose: tuple[float, float, float, float, float],
    intrinsics: tuple[float, float, float, float],
) -> tuple[float, float, float] | None:
    """Project a world 3D point (x, y, z) to pixel (u, v, depth_forward).

    World convention: +x forward along cam_yaw, +y left, +z up.
    Image convention: +u right, +v down.
    """
    wx, wy, wz = world_xyz
    cx_w, cy_w, cz_w, cam_yaw, cam_pitch = cam_pose
    fx, fy, cx, cy = intrinsics

    dx = wx - cx_w
    dy = wy - cy_w
    dz = wz - cz_w

    # Rotate world delta into camera local frame (+forward, +left, +up)
    cyaw = math.cos(-cam_yaw)
    syaw = math.sin(-cam_yaw)
    fwd = dx * cyaw - dy * syaw
    left = dx * syaw + dy * cyaw
    up = dz

    if abs(cam_pitch) > 1e-4:
        cp = math.cos(cam_pitch)
        sp = math.sin(cam_pitch)
        fwd_p = fwd * cp + up * sp
        up_p = -fwd * sp + up * cp
        fwd, up = fwd_p, up_p

    if fwd <= 0.35:
        return None

    u = cx - fx * (left / fwd)
    v = cy - fy * (up / fwd)
    return u, v, fwd


def pixel_to_world_ray(
    u: float,
    v: float,
    cam_pose: tuple[float, float, float, float, float],
    intrinsics: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Invert `project_world_point_to_image` to obtain `(origin_xyz, unit_dir_xyz)` in world coords."""
    cx_w, cy_w, cz_w, cam_yaw, cam_pitch = cam_pose
    fx, fy, cx, cy = intrinsics

    fwd_p = 1.0
    left = (cx - float(u)) / max(abs(float(fx)), 1e-6)
    up_p = (cy - float(v)) / max(abs(float(fy)), 1e-6)

    if abs(cam_pitch) > 1e-4:
        cp = math.cos(cam_pitch)
        sp = math.sin(cam_pitch)
        fwd = fwd_p * cp - up_p * sp
        up = fwd_p * sp + up_p * cp
    else:
        fwd = fwd_p
        up = up_p

    cyaw = math.cos(cam_yaw)
    syaw = math.sin(cam_yaw)
    dx = fwd * cyaw - left * syaw
    dy = fwd * syaw + left * cyaw
    dz = up
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-9:
        return (cx_w, cy_w, cz_w), (cyaw, syaw, 0.0)
    inv_n = 1.0 / norm
    return (cx_w, cy_w, cz_w), (dx * inv_n, dy * inv_n, dz * inv_n)


def project_pixel_to_world_plane(
    u: float,
    v: float,
    cam_pose: tuple[float, float, float, float, float],
    intrinsics: tuple[float, float, float, float],
    z_plane: float = 0.0,
    max_range_m: float = 40.0,
) -> tuple[float, float, float] | None:
    """Intersect a camera pixel ray with horizontal plane `z = z_plane`."""
    origin, dir_u = pixel_to_world_ray(u, v, cam_pose, intrinsics)
    dz = dir_u[2]
    if abs(dz) < 1e-5:
        return None
    t = (float(z_plane) - origin[2]) / dz
    if t < 0.5 or t > float(max_range_m):
        return None
    wx = origin[0] + t * dir_u[0]
    wy = origin[1] + t * dir_u[1]
    return wx, wy, float(z_plane)


def triangulate_rays_2d(
    rays: Sequence[tuple[Sequence[float], Sequence[float], float]],
    min_parallax_deg: float = 5.0,
    max_rms_m: float = 1.8,
) -> tuple[float, float, float] | None:
    """Weighted least-squares 2D horizontal ray triangulation `(wx, wy, rms_err_m)`.

    Each element is `(origin_xy_or_xyz, dir_xy_or_xyz, weight)`. Immune to unknown target Z height.
    """
    valid: list[tuple[float, float, float, float, float]] = []
    for origin, direction, weight in rays:
        w = float(weight)
        if w <= 0.0 or len(origin) < 2 or len(direction) < 2:
            continue
        dx, dy = float(direction[0]), float(direction[1])
        hnorm = math.hypot(dx, dy)
        if hnorm < 1e-4:
            continue
        valid.append((float(origin[0]), float(origin[1]), dx / hnorm, dy / hnorm, w))

    if len(valid) < 2:
        return None

    # Require sufficient angular parallax across observations
    min_cos = math.cos(math.radians(max(0.5, float(min_parallax_deg))))
    has_parallax = False
    for i in range(len(valid)):
        _, _, dx1, dy1, _ = valid[i]
        for j in range(i + 1, len(valid)):
            _, _, dx2, dy2, _ = valid[j]
            if dx1 * dx2 + dy1 * dy2 <= min_cos:
                has_parallax = True
                break
        if has_parallax:
            break
    if not has_parallax:
        return None

    m00 = m01 = m11 = b0 = b1 = 0.0
    w_sum = 0.0
    for ox, oy, dx, dy, w in valid:
        # Projection matrix P_perp = I - d d^T = [[1 - dx^2, -dx*dy], [-dx*dy, 1 - dy^2]]
        p00 = 1.0 - dx * dx
        p01 = -dx * dy
        p11 = 1.0 - dy * dy
        m00 += w * p00
        m01 += w * p01
        m11 += w * p11
        b0 += w * (p00 * ox + p01 * oy)
        b1 += w * (p01 * ox + p11 * oy)
        w_sum += w

    det = m00 * m11 - m01 * m01
    if abs(det) < 1e-6 or w_sum <= 1e-9:
        return None

    px = (m11 * b0 - m01 * b1) / det
    py = (-m01 * b0 + m00 * b1) / det

    fwd_ok = 0
    err_sq_sum = 0.0
    for ox, oy, dx, dy, w in valid:
        rx, ry = px - ox, py - oy
        along = rx * dx + ry * dy
        if along > 0.3:
            fwd_ok += 1
        perp = rx * dy - ry * dx
        err_sq_sum += w * (perp * perp)

    if fwd_ok * 2 < len(valid):
        return None
    rms = math.sqrt(err_sq_sum / w_sum)
    if rms > float(max_rms_m):
        return None
    return px, py, rms


def triangulate_rays_3d(
    rays: Sequence[tuple[Sequence[float], Sequence[float], float]],
    min_parallax_deg: float = 5.0,
    max_rms_m: float = 2.0,
) -> tuple[float, float, float, float] | None:
    """Weighted least-squares 3D ray intersection `(wx, wy, wz, rms_err_m)`."""
    valid: list[tuple[np.ndarray, np.ndarray, float]] = []
    for origin, direction, weight in rays:
        w = float(weight)
        if w <= 0.0 or len(origin) < 3 or len(direction) < 3:
            continue
        o = np.array([float(origin[0]), float(origin[1]), float(origin[2])], dtype=np.float64)
        d = np.array([float(direction[0]), float(direction[1]), float(direction[2])], dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-6:
            continue
        valid.append((o, d / norm, w))

    if len(valid) < 2:
        return None

    min_cos = math.cos(math.radians(max(0.5, float(min_parallax_deg))))
    has_parallax = False
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if float(np.dot(valid[i][1], valid[j][1])) <= min_cos:
                has_parallax = True
                break
        if has_parallax:
            break
    if not has_parallax:
        return None

    eye3 = np.eye(3, dtype=np.float64)
    mat = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    w_sum = 0.0
    for o, d, w in valid:
        proj = eye3 - np.outer(d, d)
        mat += w * proj
        rhs += w * (proj @ o)
        w_sum += w

    if abs(float(np.linalg.det(mat))) < 1e-6 or w_sum <= 1e-9:
        return None
    pt = np.linalg.solve(mat, rhs)

    fwd_ok = 0
    err_sq_sum = 0.0
    for o, d, w in valid:
        diff = pt - o
        along = float(np.dot(diff, d))
        if along > 0.3:
            fwd_ok += 1
        perp = diff - along * d
        err_sq_sum += w * float(np.dot(perp, perp))

    if fwd_ok * 2 < len(valid):
        return None
    rms = math.sqrt(err_sq_sum / w_sum)
    if rms > float(max_rms_m):
        return None
    return float(pt[0]), float(pt[1]), float(pt[2]), rms


def resolve_all_camera_poses(
    cam_infos: Sequence[Any],
    frames: Sequence[Any],
    ego_x: float,
    ego_y: float,
    ego_z: float,
    ego_yaw_rad: float,
) -> dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]]:
    """Resolve `(cam_pose, intrinsics)` for every active camera frame."""
    cam_info_map: dict[str, Any] = {str(getattr(c, "id", "")): c for c in cam_infos}
    ori_is_world = _infer_cameras_use_world_ori(cam_infos, ego_yaw_rad)
    resolved: dict[str, tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]]] = {}
    for f in frames:
        img = getattr(f, "frame", None)
        if img is None or getattr(img, "size", 0) == 0:
            continue
        cid = str(getattr(f, "id", ""))
        h, w = img.shape[:2]
        cam_info = cam_info_map.get(cid)
        if cam_info is None:
            class _DefaultCam:
                id = cid
                position = None
                orientation = None
                fov = 65.0
                intrinsic_matrix: list[float] = []
                image_width = w
                image_height = h

            cam_info = _DefaultCam()
        cam_pose = resolve_camera_world_pose(
            cam_info, ego_x, ego_y, ego_z, ego_yaw_rad, ori_is_world=ori_is_world
        )
        intrinsics = _camera_intrinsics(cam_info, w, h)
        resolved[cid] = (cam_pose, intrinsics)
    return resolved


def _obstacle_3d_corners(obs: Any) -> list[tuple[float, float, float]]:
    ox = float(getattr(obs, "pos_x", 0.0))
    oy = float(getattr(obs, "pos_y", 0.0))
    oz = float(getattr(obs, "pos_z", 0.0))
    length = max(float(getattr(obs, "length", 4.2)), 0.8)
    width = max(float(getattr(obs, "width", 1.8)), 0.6)
    height = max(float(getattr(obs, "height", 1.5)), 0.6)
    yaw = metacar_ori_z_to_yaw(float(getattr(obs, "ori_z", 0.0)))

    hl = 0.5 * length
    hw = 0.5 * width
    c = math.cos(yaw)
    s = math.sin(yaw)

    # MetaCar pos_z is typically ground level; pad slightly so roof/hood stickers are never clipped.
    z_bot = max(0.0, oz - 0.12) if oz >= 0.0 else (oz - 0.12)
    z_top = oz + height + 0.15
    corners: list[tuple[float, float, float]] = []
    for lx in (-hl, hl):
        for ly in (-hw, hw):
            wx = ox + lx * c - ly * s
            wy = oy + lx * s + ly * c
            corners.append((wx, wy, z_bot))
            corners.append((wx, wy, z_top))
    return corners


def _is_occluded_2d(
    cam_xy: tuple[float, float],
    target_xy: tuple[float, float],
    target_id: int | str,
    other_obstacles: Sequence[Any],
) -> bool:
    """Lightweight 2D ray-OBB occlusion check between camera and target center."""
    dx = target_xy[0] - cam_xy[0]
    dy = target_xy[1] - cam_xy[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return False
    ray_yaw = math.atan2(dy, dx)
    # Thin ray OBB spanning 15%..85% of the line of sight
    seg_len = max(0.2, dist * 0.70)
    mid_x = cam_xy[0] + 0.5 * dx
    mid_y = cam_xy[1] + 0.5 * dy
    ray_obb = OBB2D(cx=mid_x, cy=mid_y, yaw=ray_yaw, length=seg_len, width=0.35)

    for obs in other_obstacles:
        oid = getattr(obs, "id", None)
        if oid == target_id:
            continue
        # Never treat flat ground markings / parking slots / overhead signs as visual occluders!
        otype = getattr(obs, "type", None)
        tname = getattr(otype, "name", str(otype or "")).upper()
        if tname in _NON_OCCLUDING_TYPE_NAMES:
            continue
        obs_h = float(getattr(obs, "height", 1.5))
        if obs_h < 0.35:
            continue
        obs_dist = math.hypot(float(obs.pos_x) - cam_xy[0], float(obs.pos_y) - cam_xy[1])
        if obs_dist >= dist - 0.5 or obs_dist < 0.5:
            continue
        obs_obb = OBB2D(
            cx=float(obs.pos_x),
            cy=float(obs.pos_y),
            yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
            length=max(float(obs.length), 0.6),
            width=max(float(obs.width), 0.6),
        )
        if obb_distance(ray_obb, obs_obb) <= 0.05:
            return True
    return False


def project_obstacle_crops(
    target_obs: Any,
    ego_x: float,
    ego_y: float,
    ego_z: float,
    ego_yaw_rad: float,
    cam_infos: Sequence[Any],
    frames: Sequence[Any],
    other_obstacles: Sequence[Any] = (),
    min_dist_m: float = 1.5,
    max_dist_m: float = 28.0,
    expand_ratio: float = 0.16,
    min_box_px: int = 28,
) -> list[ProjectedCrop]:
    """Project a single 3D obstacle into all available ego RGB cameras and rank crops by quality."""
    frame_by_id: dict[str, np.ndarray] = {}
    for f in frames:
        img = getattr(f, "frame", None)
        if img is not None and getattr(img, "size", 0) > 0:
            frame_by_id[str(getattr(f, "id", ""))] = img

    if not frame_by_id:
        return []

    cam_info_map: dict[str, Any] = {str(getattr(c, "id", "")): c for c in cam_infos}
    ori_is_world = _infer_cameras_use_world_ori(cam_infos, ego_yaw_rad)
    corners_3d = _obstacle_3d_corners(target_obs)
    tx = float(getattr(target_obs, "pos_x", 0.0))
    ty = float(getattr(target_obs, "pos_y", 0.0))
    tid = getattr(target_obs, "id", "unknown")

    results: list[ProjectedCrop] = []
    for cam_id, img in frame_by_id.items():
        h, w = img.shape[:2]
        cam_info = cam_info_map.get(cam_id)
        if cam_info is None:
            # Synthesize default front/named camera pose if sensor list is missing
            class _DefaultCam:
                id = cam_id
                position = None
                orientation = None
                fov = 65.0
                intrinsic_matrix: list[float] = []
                image_width = w
                image_height = h

            cam_info = _DefaultCam()

        cam_pose = resolve_camera_world_pose(
            cam_info, ego_x, ego_y, ego_z, ego_yaw_rad, ori_is_world=ori_is_world
        )
        dist = math.hypot(tx - cam_pose[0], ty - cam_pose[1])
        if not (min_dist_m <= dist <= max_dist_m):
            continue

        bearing = wrap_angle(math.atan2(ty - cam_pose[1], tx - cam_pose[0]) - cam_pose[3])
        if abs(bearing) > math.radians(72.0):
            continue

        if other_obstacles and _is_occluded_2d((cam_pose[0], cam_pose[1]), (tx, ty), tid, other_obstacles):
            continue

        intrinsics = _camera_intrinsics(cam_info, w, h)
        us: list[float] = []
        vs: list[float] = []
        for corner in corners_3d:
            proj = project_world_point_to_image(corner, cam_pose, intrinsics)
            if proj is not None:
                us.append(proj[0])
                vs.append(proj[1])

        if len(us) < 2:
            continue

        raw_x1, raw_x2 = min(us), max(us)
        raw_y1, raw_y2 = min(vs), max(vs)
        raw_w = max(1.0, raw_x2 - raw_x1)
        raw_h = max(1.0, raw_y2 - raw_y1)

        pad_x = raw_w * expand_ratio
        pad_y = raw_h * expand_ratio
        x1 = int(max(0, math.floor(raw_x1 - pad_x)))
        y1 = int(max(0, math.floor(raw_y1 - pad_y)))
        x2 = int(min(w, math.ceil(raw_x2 + pad_x)))
        y2 = int(min(h, math.ceil(raw_y2 + pad_y)))

        bw = x2 - x1
        bh = y2 - y1
        if bw < min_box_px or bh < min_box_px:
            continue

        # Compute fraction of raw projected bbox that fell inside image frame
        inter_x = max(0.0, min(raw_x2, float(w)) - max(raw_x1, 0.0))
        inter_y = max(0.0, min(raw_y2, float(h)) - max(raw_y1, 0.0))
        visible_ratio = clamp((inter_x * inter_y) / (raw_w * raw_h), 0.0, 1.0)
        if visible_ratio < 0.30:
            continue

        crop = img[y1:y2, x1:x2].copy()
        # Quality score favors ideal viewing distance (~5-10 m), centered bearing, and full visibility
        dist_score = math.exp(-0.5 * ((dist - 7.5) / 5.5) ** 2)
        angle_score = math.cos(bearing)
        area_score = clamp(math.sqrt(float(bw * bh)) / 220.0, 0.1, 1.0)
        quality = float(visible_ratio * (0.45 * dist_score + 0.30 * angle_score + 0.25 * area_score))

        results.append(
            ProjectedCrop(
                camera_id=cam_id,
                target_id=tid,
                bbox_xyxy=(x1, y1, x2, y2),
                distance_m=dist,
                bearing_rad=bearing,
                visible_ratio=visible_ratio,
                crop_bgr=crop,
                quality_score=quality,
            )
        )

    results.sort(key=lambda item: item.quality_score, reverse=True)
    return results


def extract_badge_subcrops(vehicle_crop_bgr: np.ndarray) -> list[np.ndarray]:
    """Generate candidate sub-crops (hood/center, upper/roof, side/body, full) for badge/sticker analysis."""
    h, w = vehicle_crop_bgr.shape[:2]
    if h < 16 or w < 16:
        return [vehicle_crop_bgr]
    crops = [
        vehicle_crop_bgr,
        vehicle_crop_bgr[int(h * 0.15) : int(h * 0.78), int(w * 0.12) : int(w * 0.88)],
        vehicle_crop_bgr[int(h * 0.25) : int(h * 0.85), int(w * 0.20) : int(w * 0.80)],
        vehicle_crop_bgr[int(h * 0.05) : int(h * 0.55), int(w * 0.15) : int(w * 0.85)],
    ]
    return [c for c in crops if c.shape[0] >= 12 and c.shape[1] >= 12]


class CropCollector:
    """Optional real-simulator image crop dumper for fast domain-adaptive fine-tuning."""

    def __init__(self, out_dir: str | Path | None = None, max_per_target: int = 4) -> None:
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.max_per_target = max(1, int(max_per_target))
        self._counts: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return self.out_dir is not None

    def save_crop(self, category: str, target_id: int | str, image_bgr: np.ndarray, tag: str = "") -> Path | None:
        if self.out_dir is None or image_bgr is None or image_bgr.size == 0:
            return None
        key = f"{category}:{target_id}"
        cnt = self._counts.get(key, 0)
        if cnt >= self.max_per_target:
            return None
        self._counts[key] = cnt + 1
        dst_dir = self.out_dir / category
        dst_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{tag}" if tag else ""
        fname = f"{target_id}_{cnt:02d}{suffix}.png"
        out_path = dst_dir / fname
        ok, buf = cv2.imencode(".png", image_bgr)
        if ok:
            out_path.write_bytes(buf.tobytes())
            return out_path
        return None
