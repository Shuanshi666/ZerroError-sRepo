"""Reference path extraction, resampling, smoothing, lane matching, and offset planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from metacar import LaneInfo, LineType, RoadInfo, SceneStaticData, SimCarMsg

from .geometry import (
    ProjectionResult,
    compute_cumulative_s,
    compute_headings,
    estimate_curvature,
    points_to_array,
    project_point_to_polyline,
)

NON_CROSSABLE_LINES = frozenset(
    {
        LineType.MIDDLE_LINE,
        LineType.SIDE_LINE,
        LineType.SOLID_LINE,
    }
)


@dataclass
class ReferencePath:
    """Precomputed reference trajectory with arc-length, heading, curvature, and slope."""

    points: np.ndarray  # shape (N, 3): x, y, z
    s: np.ndarray  # shape (N,): cumulative 2D arc length
    headings: np.ndarray  # shape (N,): tangent yaw (rad)
    curvatures: np.ndarray  # shape (N,): signed curvature (1/m)
    slopes: np.ndarray  # shape (N,): longitudinal grade angle atan(dz/ds) (rad)

    @property
    def total_length(self) -> float:
        return float(self.s[-1]) if len(self.s) > 0 else 0.0

    def __len__(self) -> int:
        return len(self.points)

    def project(
        self,
        x: float,
        y: float,
        hint_index: int | None = None,
        search_window: int = 50,
    ) -> ProjectionResult:
        return project_point_to_polyline(
            x, y, self.points, cum_s=self.s, hint_index=hint_index, search_window=search_window
        )

    def sample_at_s(self, target_s: float) -> tuple[float, float, float, float, float, float]:
        """Interpolate (x, y, z, heading, curvature, slope) at arc length target_s."""
        if len(self.points) == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        if len(self.points) == 1 or target_s <= self.s[0]:
            return (
                float(self.points[0, 0]),
                float(self.points[0, 1]),
                float(self.points[0, 2]),
                float(self.headings[0]),
                float(self.curvatures[0]),
                float(self.slopes[0]),
            )
        if target_s >= self.s[-1]:
            return (
                float(self.points[-1, 0]),
                float(self.points[-1, 1]),
                float(self.points[-1, 2]),
                float(self.headings[-1]),
                float(self.curvatures[-1]),
                float(self.slopes[-1]),
            )

        idx = int(np.searchsorted(self.s, target_s, side="right")) - 1
        idx = max(0, min(idx, len(self.points) - 2))
        ds = float(self.s[idx + 1] - self.s[idx])
        alpha = (target_s - float(self.s[idx])) / ds if ds > 1e-9 else 0.0

        x = float(self.points[idx, 0] + alpha * (self.points[idx + 1, 0] - self.points[idx, 0]))
        y = float(self.points[idx, 1] + alpha * (self.points[idx + 1, 1] - self.points[idx, 1]))
        z = float(self.points[idx, 2] + alpha * (self.points[idx + 1, 2] - self.points[idx, 2]))

        # Shortest-arc heading interpolation
        h0 = float(self.headings[idx])
        h1 = float(self.headings[idx + 1])
        dh = (h1 - h0 + math.pi) % (2.0 * math.pi) - math.pi
        heading = h0 + alpha * dh
        curv = float(self.curvatures[idx] + alpha * (self.curvatures[idx + 1] - self.curvatures[idx]))
        slope = float(self.slopes[idx] + alpha * (self.slopes[idx + 1] - self.slopes[idx]))
        return x, y, z, heading, curv, slope

    def max_abs_curvature_ahead(self, s_start: float, s_end: float) -> float:
        """Return maximum |curvature| in [s_start, s_end]."""
        if len(self.s) == 0:
            return 0.0
        i0 = int(np.searchsorted(self.s, s_start, side="left"))
        i1 = int(np.searchsorted(self.s, s_end, side="right"))
        i0 = max(0, min(i0, len(self.s) - 1))
        i1 = max(i0 + 1, min(i1, len(self.s)))
        return float(np.max(np.abs(self.curvatures[i0:i1])))


@dataclass
class LaneMatch:
    """Matched road and lane for a query position."""

    road: RoadInfo
    lane: LaneInfo
    projection: ProjectionResult
    left_crossable: bool
    right_crossable: bool
    dist_to_left_border: float
    dist_to_right_border: float


def compute_slopes(points: np.ndarray, cum_s: np.ndarray) -> np.ndarray:
    """Compute longitudinal road grade atan2(dz, ds) in radians at each point."""
    n = len(points)
    slopes = np.zeros(n, dtype=np.float64)
    if n < 2:
        return slopes
    dz = np.gradient(points[:, 2])
    ds = np.gradient(cum_s)
    valid = ds > 1e-4
    slopes[valid] = np.arctan2(dz[valid], ds[valid])
    return slopes


def deduplicate_points(points: np.ndarray, min_dist: float = 1e-3) -> np.ndarray:
    """Remove consecutive duplicate or near-duplicate points."""
    if len(points) <= 1:
        return points.copy()
    keep = [0]
    last = points[0, :2]
    for i in range(1, len(points)):
        if math.hypot(float(points[i, 0] - last[0]), float(points[i, 1] - last[1])) >= min_dist:
            keep.append(i)
            last = points[i, :2]
    return points[keep]


def resample_polyline(points: np.ndarray, spacing: float = 0.5) -> np.ndarray:
    """Uniformly resample an (N, 3) polyline by 2D arc length."""
    pts = deduplicate_points(points, min_dist=1e-3)
    if len(pts) <= 1:
        return pts
    cum_s = compute_cumulative_s(pts)
    total = float(cum_s[-1])
    if total <= spacing:
        return pts
    n_samples = max(2, int(math.ceil(total / spacing)) + 1)
    s_new = np.linspace(0.0, total, n_samples)
    out = np.empty((n_samples, 3), dtype=np.float64)
    out[:, 0] = np.interp(s_new, cum_s, pts[:, 0])
    out[:, 1] = np.interp(s_new, cum_s, pts[:, 1])
    out[:, 2] = np.interp(s_new, cum_s, pts[:, 2])
    return out


def smooth_polyline(points: np.ndarray, window: int = 5, passes: int = 2) -> np.ndarray:
    """Smooth interior points using a symmetric moving average while preserving endpoints."""
    if len(points) < max(3, window) or window < 3:
        return points.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    out = points.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    for _ in range(passes):
        nxt = out.copy()
        for col in range(3):
            conv = np.convolve(out[:, col], kernel, mode="valid")
            nxt[half:-half, col] = conv
        out = nxt
    return out


def estimate_chord_curvature(
    points: np.ndarray,
    cum_s: np.ndarray,
    half_span_m: float = 1.8,
) -> np.ndarray:
    """Compute signed Menger curvature over a wheelbase-scale physical chord [s - h, s, s + h].

    Exact (1/R) on any true circular arc while immune to single-vertex discretization kinks
    produced when resampling polygonal map routes (e.g. MetaCar StaticRoute) to 0.35-0.5 m.
    """
    n = len(points)
    if n < 3 or len(cum_s) != n:
        return estimate_curvature(points)
    total_s = float(cum_s[-1])
    if total_s < 0.5:
        return estimate_curvature(points)
    avg_ds = total_s / max(n - 1, 1)
    k = max(1, int(round(half_span_m / max(avg_ds, 1e-3))))
    if 2 * k >= n:
        return estimate_curvature(points)

    xy = points[:, :2]
    p0 = xy[: -2 * k]
    p1 = xy[k:-k]
    p2 = xy[2 * k :]

    v1 = p1 - p0
    v2 = p2 - p1
    v3 = p2 - p0
    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    l3 = np.hypot(v3[:, 0], v3[:, 1])
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    denom = l1 * l2 * l3
    valid = denom > 1e-6

    mid = np.zeros(len(p1), dtype=np.float64)
    mid[valid] = 2.0 * cross[valid] / denom[valid]

    curv = np.zeros(n, dtype=np.float64)
    curv[k:-k] = mid
    curv[:k] = mid[0]
    curv[-k:] = mid[-1]
    return curv


def build_reference_path(
    raw_points: Sequence[object] | np.ndarray,
    spacing: float = 0.5,
    smooth_window: int = 5,
    smooth_passes: int = 1,
) -> ReferencePath:
    """Create a resampled, smoothed ReferencePath from raw points."""
    arr = raw_points if isinstance(raw_points, np.ndarray) else points_to_array(raw_points)
    if arr.ndim == 2 and arr.shape[1] == 2:
        arr = np.column_stack([arr, np.zeros(len(arr), dtype=np.float64)])
    resampled = resample_polyline(arr, spacing=spacing)
    if smooth_passes > 0 and len(resampled) >= smooth_window:
        smoothed = smooth_polyline(resampled, window=smooth_window, passes=smooth_passes)
    else:
        smoothed = resampled
    cum_s = compute_cumulative_s(smoothed)
    headings = compute_headings(smoothed)
    # Use wheelbase-scale chord curvature for smoothed driving routes (eliminates polygonal
    # kink spikes while preserving exact 1/R); keep raw 3-pt curvature for smooth_passes=0 (parking).
    curvatures = (
        estimate_chord_curvature(smoothed, cum_s, half_span_m=1.8)
        if smooth_passes > 0
        else estimate_curvature(smoothed)
    )
    slopes = compute_slopes(smoothed, cum_s)
    return ReferencePath(
        points=smoothed,
        s=cum_s,
        headings=headings,
        curvatures=curvatures,
        slopes=slopes,
    )


def extract_reference_path(
    msg: SimCarMsg | None = None,
    static_data: SceneStaticData | None = None,
    spacing: float = 0.5,
    smooth_window: int = 5,
    smooth_passes: int = 1,
) -> ReferencePath:
    """Extract reference path with fallback order: msg.trajectory -> static_data.route -> lane centerline."""
    if msg is not None and msg.trajectory and len(msg.trajectory) >= 2:
        return build_reference_path(
            msg.trajectory, spacing=spacing, smooth_window=smooth_window, smooth_passes=smooth_passes
        )
    if static_data is not None and static_data.route and len(static_data.route) >= 2:
        return build_reference_path(
            static_data.route, spacing=spacing, smooth_window=smooth_window, smooth_passes=smooth_passes
        )
    if static_data is not None and static_data.roads:
        for road in static_data.roads:
            for lane in road.lanes:
                if len(lane.path_points) >= 2:
                    return build_reference_path(
                        lane.path_points, spacing=spacing, smooth_window=smooth_window, smooth_passes=smooth_passes
                    )
    return ReferencePath(
        points=np.zeros((0, 3), dtype=np.float64),
        s=np.zeros(0, dtype=np.float64),
        headings=np.zeros(0, dtype=np.float64),
        curvatures=np.zeros(0, dtype=np.float64),
        slopes=np.zeros(0, dtype=np.float64),
    )


def is_border_crossable(line_type: LineType) -> bool:
    """Return True if the vehicle is legally permitted to cross this lane border."""
    return line_type not in NON_CROSSABLE_LINES


def match_ego_to_lane(
    x: float,
    y: float,
    roads: Sequence[RoadInfo],
    ego_yaw_rad: float | None = None,
) -> LaneMatch | None:
    """Find the best matching (RoadInfo, LaneInfo) for the given world position."""
    best_match: LaneMatch | None = None
    best_score = float("inf")

    for road in roads:
        for lane in road.lanes:
            if len(lane.path_points) < 2:
                continue
            pts = points_to_array(lane.path_points)
            proj = project_point_to_polyline(x, y, pts)

            # Penalize opposite-direction lanes when yaw is provided
            score = proj.distance
            if ego_yaw_rad is not None:
                dh = abs((proj.heading - ego_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
                if dh > math.pi * 0.6:
                    score += 10.0 + dh * 2.0

            if score < best_score:
                best_score = score
                half_w = 0.5 * max(lane.width, 2.5)
                dist_left = half_w - proj.d
                dist_right = half_w + proj.d

                if lane.left_border and len(lane.left_border.path_points) >= 2:
                    lb_proj = project_point_to_polyline(x, y, points_to_array(lane.left_border.path_points))
                    dist_left = lb_proj.distance
                if lane.right_border and len(lane.right_border.path_points) >= 2:
                    rb_proj = project_point_to_polyline(x, y, points_to_array(lane.right_border.path_points))
                    dist_right = rb_proj.distance

                best_match = LaneMatch(
                    road=road,
                    lane=lane,
                    projection=proj,
                    left_crossable=is_border_crossable(lane.left_border.type),
                    right_crossable=is_border_crossable(lane.right_border.type),
                    dist_to_left_border=dist_left,
                    dist_to_right_border=dist_right,
                )

    return best_match


def _quintic_blend(u: float) -> float:
    """C2-continuous quintic polynomial s(u) = 10u^3 - 15u^4 + 6u^5 on [0, 1]."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def generate_lateral_offset_path(
    base_path: ReferencePath,
    s_start: float,
    s_transition: float,
    target_d: float,
    start_d: float = 0.0,
    s_hold: float = 12.0,
    s_return: float | None = None,
    return_d: float = 0.0,
    lane_match: LaneMatch | None = None,
    vehicle_width: float = 1.9,
    border_margin: float = 0.25,
) -> ReferencePath:
    """Generate a smooth quintic lateral-offset trajectory for lane change or obstacle bypass.

    If `lane_match` is provided, clamps the lateral offset so the vehicle does not cross
    non-crossable borders (SOLID_LINE, SIDE_LINE, MIDDLE_LINE).
    """
    if len(base_path) < 2:
        return base_path

    # Clamp target_d against non-crossable lane borders if provided
    clamped_d = target_d
    if lane_match is not None:
        half_v = 0.5 * vehicle_width + border_margin
        half_lane = 0.5 * max(lane_match.lane.width, 3.0)
        if not lane_match.left_crossable and clamped_d > 0.0:
            max_left = max(0.0, half_lane - half_v)
            clamped_d = min(clamped_d, max_left)
        if not lane_match.right_crossable and clamped_d < 0.0:
            max_right = max(0.0, half_lane - half_v)
            clamped_d = max(clamped_d, -max_right)

    s_trans = max(s_transition, 2.0)
    s_arr = base_path.s
    new_pts = base_path.points.copy()

    for i in range(len(base_path)):
        si = float(s_arr[i])
        if si <= s_start:
            d = start_d
        elif si < s_start + s_trans:
            u = (si - s_start) / s_trans
            d = start_d + (clamped_d - start_d) * _quintic_blend(u)
        elif s_return is None or si <= s_start + s_trans + s_hold:
            d = clamped_d
        elif si < s_start + s_trans + s_hold + max(s_return, 2.0):
            u = (si - (s_start + s_trans + s_hold)) / max(s_return, 2.0)
            d = clamped_d + (return_d - clamped_d) * _quintic_blend(u)
        else:
            d = return_d

        h = float(base_path.headings[i])
        # Normal to the left is (-sin(h), cos(h))
        new_pts[i, 0] += -math.sin(h) * d
        new_pts[i, 1] += math.cos(h) * d

    cum_s = compute_cumulative_s(new_pts)
    headings = compute_headings(new_pts)
    curvatures = estimate_curvature(new_pts)
    slopes = compute_slopes(new_pts, cum_s)
    return ReferencePath(
        points=new_pts,
        s=cum_s,
        headings=headings,
        curvatures=curvatures,
        slopes=slopes,
    )
