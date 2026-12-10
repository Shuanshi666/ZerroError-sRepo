"""2D/3D geometry, Frenet projection, curvature, and oriented bounding box utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Point2D:
    """Lightweight 2D point."""

    x: float
    y: float


@dataclass(frozen=True)
class ProjectionResult:
    """Result of projecting a 2D point onto a polyline."""

    s: float  # longitudinal arc-length along polyline (meters)
    d: float  # signed lateral offset (positive = left of path heading, meters)
    index: int  # segment start index
    heading: float  # tangent heading at projected point (radians)
    proj_x: float  # projected x in world frame
    proj_y: float  # projected y in world frame
    distance: float  # Euclidean distance |d| (or distance to endpoint if clamped)


@dataclass(frozen=True)
class OBB2D:
    """2D oriented bounding box."""

    cx: float
    cy: float
    yaw: float  # radians, CCW from +x
    length: float  # along local +x
    width: float  # along local +y


def deg_to_rad(deg: float) -> float:
    """Convert degrees to radians."""
    return math.radians(deg)


def metacar_ori_z_to_yaw(ori_z_deg: float) -> float:
    """Convert MetaCar clockwise Euler ori_z (degrees) to xOy CCW yaw (radians).

    Empirically verified across 13 real MetaCar simulation runs:
    - Heading along -y (standard math -90 deg) is reported as ori_z = +90 deg.
    - Steering left (steering < 0, CCW) decreases ori_z (e.g. 90 -> 85 deg).
    - Steering right (steering > 0, CW) increases ori_z (e.g. 90 -> 180 -> 270 deg).
    Therefore yaw_ccw_rad = wrap_angle(-math.radians(ori_z_deg)).
    """
    return wrap_angle(-math.radians(float(ori_z_deg)))


def rad_to_deg(rad: float) -> float:
    """Convert radians to degrees."""
    return math.degrees(rad)


def wrap_angle(rad: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def wrap_angle_deg(deg: float) -> float:
    """Wrap angle in degrees to [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


def angle_diff(target_rad: float, current_rad: float) -> float:
    """Shortest signed angular difference target - current in [-pi, pi)."""
    return wrap_angle(target_rad - current_rad)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value to [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def world_to_ego(
    wx: float,
    wy: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
) -> tuple[float, float]:
    """Transform a world-frame 2D point into ego frame (+x forward, +y left)."""
    dx = wx - ego_x
    dy = wy - ego_y
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    ex = dx * cos_y + dy * sin_y
    ey = -dx * sin_y + dy * cos_y
    return ex, ey


def ego_to_world(
    ex: float,
    ey: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
) -> tuple[float, float]:
    """Transform an ego-frame 2D point (+x forward, +y left) into world frame."""
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    wx = ego_x + ex * cos_y - ey * sin_y
    wy = ego_y + ex * sin_y + ey * cos_y
    return wx, wy


def compute_cumulative_s(points: np.ndarray) -> np.ndarray:
    """Compute cumulative arc length array of shape (N,) for polyline points (N, >=2)."""
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    diffs = np.diff(points[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.empty(n, dtype=np.float64)
    s[0] = 0.0
    np.cumsum(seg_lens, out=s[1:])
    return s


def compute_headings(points: np.ndarray) -> np.ndarray:
    """Compute tangent heading (radians) at each point of polyline (N, >=2)."""
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    xy = points[:, :2]
    headings = np.zeros(n, dtype=np.float64)
    if n == 2:
        h = math.atan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0])
        headings[:] = h
        return headings

    # Central difference for interior, forward/backward for endpoints
    d_fwd = xy[1] - xy[0]
    headings[0] = math.atan2(d_fwd[1], d_fwd[0])
    d_mid = xy[2:] - xy[:-2]
    headings[1:-1] = np.arctan2(d_mid[:, 1], d_mid[:, 0])
    d_bwd = xy[-1] - xy[-2]
    headings[-1] = math.atan2(d_bwd[1], d_bwd[0])
    return headings


def estimate_curvature(points: np.ndarray) -> np.ndarray:
    """Estimate signed discrete curvature kappa (1/m) at each point of polyline (N, >=2).

    Positive curvature corresponds to a left turn (CCW), negative to a right turn (CW).
    Uses Menger curvature (circumcircle through 3 consecutive points) for accuracy.
    """
    n = len(points)
    curv = np.zeros(n, dtype=np.float64)
    if n < 3:
        return curv

    xy = points[:, :2]
    p0 = xy[:-2]
    p1 = xy[1:-1]
    p2 = xy[2:]

    v1 = p1 - p0
    v2 = p2 - p1
    v3 = p2 - p0

    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    l3 = np.hypot(v3[:, 0], v3[:, 1])

    # 2 * signed area = cross(v1, v2)
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    denom = l1 * l2 * l3
    valid = denom > 1e-6
    mid_curv = np.zeros(n - 2, dtype=np.float64)
    mid_curv[valid] = 2.0 * cross[valid] / denom[valid]

    curv[1:-1] = mid_curv
    curv[0] = mid_curv[0]
    curv[-1] = mid_curv[-1]
    return curv


def project_point_to_polyline(
    px: float,
    py: float,
    points: np.ndarray,
    cum_s: np.ndarray | None = None,
    hint_index: int | None = None,
    search_window: int = 40,
) -> ProjectionResult:
    """Project (px, py) onto a 2D polyline (N, >=2) and return (s, d, index, heading, ...).

    Signed lateral offset `d` is positive when the point is to the LEFT of the path direction.
    """
    n = len(points)
    if n == 0:
        raise ValueError("Cannot project onto an empty polyline.")
    xy = points[:, :2]
    if n == 1:
        dx = px - float(xy[0, 0])
        dy = py - float(xy[0, 1])
        return ProjectionResult(
            s=0.0,
            d=dy,
            index=0,
            heading=0.0,
            proj_x=float(xy[0, 0]),
            proj_y=float(xy[0, 1]),
            distance=math.hypot(dx, dy),
        )

    if cum_s is None:
        cum_s = compute_cumulative_s(xy)

    start_idx = 0
    end_idx = n - 1  # number of segments = n - 1
    if hint_index is not None and 0 <= hint_index < n - 1:
        start_idx = max(0, hint_index - search_window)
        end_idx = min(n - 1, hint_index + search_window + 1)

    p0 = xy[start_idx:end_idx]
    p1 = xy[start_idx + 1 : end_idx + 1]
    seg = p1 - p0
    seg_len_sq = seg[:, 0] ** 2 + seg[:, 1] ** 2

    dx = px - p0[:, 0]
    dy = py - p0[:, 1]

    # Parameter t along each segment clamped to [0, 1]
    t = np.zeros_like(seg_len_sq)
    nonzero = seg_len_sq > 1e-12
    t[nonzero] = (dx[nonzero] * seg[nonzero, 0] + dy[nonzero] * seg[nonzero, 1]) / seg_len_sq[nonzero]
    t = np.clip(t, 0.0, 1.0)

    proj_x_arr = p0[:, 0] + t * seg[:, 0]
    proj_y_arr = p0[:, 1] + t * seg[:, 1]
    dist_sq = (px - proj_x_arr) ** 2 + (py - proj_y_arr) ** 2

    best_local = int(np.argmin(dist_sq))
    best_idx = start_idx + best_local
    best_t = float(t[best_local])
    best_proj_x = float(proj_x_arr[best_local])
    best_proj_y = float(proj_y_arr[best_local])
    best_dist = math.sqrt(float(dist_sq[best_local]))

    seg_dx = float(seg[best_local, 0])
    seg_dy = float(seg[best_local, 1])
    seg_len = math.hypot(seg_dx, seg_dy)
    heading = math.atan2(seg_dy, seg_dx) if seg_len > 1e-9 else 0.0

    # Signed lateral offset: cross(tangent_unit, p - proj)
    if seg_len > 1e-9:
        tx = seg_dx / seg_len
        ty = seg_dy / seg_len
        d = tx * (py - best_proj_y) - ty * (px - best_proj_x)
    else:
        d = best_dist

    s_val = float(cum_s[best_idx]) + best_t * seg_len

    return ProjectionResult(
        s=s_val,
        d=float(d),
        index=best_idx,
        heading=heading,
        proj_x=best_proj_x,
        proj_y=best_proj_y,
        distance=best_dist,
    )


def obb_corners(obb: OBB2D) -> np.ndarray:
    """Return the 4 corners of an OBB2D as an (4, 2) array in CCW order."""
    hl = 0.5 * obb.length
    hw = 0.5 * obb.width
    c = math.cos(obb.yaw)
    s = math.sin(obb.yaw)
    local = np.array(
        [[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]],
        dtype=np.float64,
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([obb.cx, obb.cy], dtype=np.float64)


def _point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = clamp(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def obb_intersects(a: OBB2D, b: OBB2D, margin: float = 0.0) -> bool:
    """Separating Axis Theorem (SAT) collision test between two 2D OBBs with optional margin."""
    a_exp = OBB2D(a.cx, a.cy, a.yaw, a.length + 2.0 * margin, a.width + 2.0 * margin)
    corners_a = obb_corners(a_exp)
    corners_b = obb_corners(b)

    axes = [
        (math.cos(a.yaw), math.sin(a.yaw)),
        (-math.sin(a.yaw), math.cos(a.yaw)),
        (math.cos(b.yaw), math.sin(b.yaw)),
        (-math.sin(b.yaw), math.cos(b.yaw)),
    ]

    for ax, ay in axes:
        proj_a = corners_a[:, 0] * ax + corners_a[:, 1] * ay
        proj_b = corners_b[:, 0] * ax + corners_b[:, 1] * ay
        if float(np.max(proj_a)) < float(np.min(proj_b)) or float(np.max(proj_b)) < float(np.min(proj_a)):
            return False
    return True


def obb_distance(a: OBB2D, b: OBB2D) -> float:
    """Compute exact minimum Euclidean distance between two 2D OBBs (0.0 if overlapping)."""
    if obb_intersects(a, b, margin=0.0):
        return 0.0

    ca = obb_corners(a)
    cb = obb_corners(b)
    min_dist = float("inf")

    for i in range(4):
        px, py = float(ca[i, 0]), float(ca[i, 1])
        for j in range(4):
            jn = (j + 1) % 4
            d = _point_to_segment_distance(
                px, py, float(cb[j, 0]), float(cb[j, 1]), float(cb[jn, 0]), float(cb[jn, 1])
            )
            if d < min_dist:
                min_dist = d

    for i in range(4):
        px, py = float(cb[i, 0]), float(cb[i, 1])
        for j in range(4):
            jn = (j + 1) % 4
            d = _point_to_segment_distance(
                px, py, float(ca[j, 0]), float(ca[j, 1]), float(ca[jn, 0]), float(ca[jn, 1])
            )
            if d < min_dist:
                min_dist = d

    return min_dist


def points_to_array(pts: Sequence[object]) -> np.ndarray:
    """Convert a sequence of Vector2/Vector3/tuple/list points to an (N, 3) float64 array."""
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.zeros((len(pts), 3), dtype=np.float64)
    for i, p in enumerate(pts):
        if hasattr(p, "x") and hasattr(p, "y"):
            arr[i, 0] = float(p.x)
            arr[i, 1] = float(p.y)
            arr[i, 2] = float(getattr(p, "z", 0.0))
        else:
            arr[i, 0] = float(p[0])
            arr[i, 1] = float(p[1])
            arr[i, 2] = float(p[2]) if len(p) >= 3 else 0.0
    return arr
