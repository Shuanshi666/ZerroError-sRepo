"""Continuous Scenarios 1~5 Unified Dispatcher (连续场景 1~5 统一调度器).

Design guarantees:
1. Zero modifications to `code/core/`, `code/scenes/elements/e01~e27`, or `code/robust_longitudinal.py`
   (all 27 full-score standalone controllers remain 100% bit-identical to baseline).
2. O(1) Spatial Road Filtering Proxy (`_SpatialRoadIndex` + `_SpatialStaticDataProxy`), mathematically
   exact chunk-AABB accelerated `ReferencePath` projection (`_FastReferencePath`), sub-scene route
   slicing, and spatial obstacle/traffic-light filtering: cuts Continuous Scene 4/5 per-frame latency
   from ~60 ms/frame down to < 2 ms/frame (eliminating 30-frame / 1.6 s control queue lag).
3. Runtime telemetry injection (`_TelemetryAwareRobustLon`) forwarding `actual_gear`, `actual_throttle`,
   `actual_brake`, steering fallback, and strict global speed-limit enforcement (`<= 58.5 km/h = 16.25 m/s`
   default, or lower observed `SPEED_LIMIT_SIGN`) into ALL wrapped element controllers.
4. Full TC/ABS/STM state + gear + lateral calibration continuity across flying sub-scene transitions,
   robust false-restart immunity on high-speed frame drops, clean dynamic-state reset (preserving
   plant ID) on true teleports/restarts, and sustained actuator-lag detection/damping.
"""

from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence, Type

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
    ObstacleType,
    RoadInfo,
    SceneStaticData,
    SimCarMsg,
    TrafficLightState,
    Vector2,
    VehicleControl,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralConfig,
    LateralController,
    LongitudinalConfig,
    LongitudinalController,
    LongitudinalState,
    OBB2D,
    ProjectionResult,
    ReferencePath,
    SingleVehicleRunner,
    TelemetryStats,
    VehicleConfig,
    check_adjacent_lane_gap,
    clamp,
    compute_cumulative_s,
    deg_to_rad,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    generate_lateral_offset_path,
    match_ego_to_lane,
    metacar_ori_z_to_yaw,
    obb_distance,
    parse_speed_limit_signs,
    points_to_array,
    project_obstacles,
    wrap_angle,
)
from core.longitudinal_controller import ShiftStage  # noqa: E402
from robust_longitudinal import RobustLongitudinalController  # noqa: E402

# Read-only imports of the 27 full-score single-element controllers
from scenes.elements.e01_straight import StraightController  # noqa: E402
from scenes.elements.e02_stop import StopController  # noqa: E402
from scenes.elements.e03_follow import FollowController  # noqa: E402
from scenes.elements.e04_emergency_stop import EmergencyStopController  # noqa: E402
from scenes.elements.e05_right_angle_turn import RightAngleTurnController  # noqa: E402
from scenes.elements.e06_u_turn import UTurnController  # noqa: E402
from scenes.elements.e07_continuous_turn import ContinuousTurnController  # noqa: E402
from scenes.elements.e08_circular_turn import CircularTurnController  # noqa: E402
from scenes.elements.e09_speed_limit import SpeedLimitController  # noqa: E402
from scenes.elements.e10_ramp import RampController  # noqa: E402
from scenes.elements.e11_lane_change import LaneChangeController, LaneChangeState  # noqa: E402
from scenes.elements.e12_auxiliary_road import AuxiliaryRoadController  # noqa: E402
from scenes.elements.e13_roundabout import RoundaboutController  # noqa: E402
from scenes.elements.e14_left_overtake import LeftOvertakeController  # noqa: E402
from scenes.elements.e15_complex_overtake import ComplexOvertakeController, ComplexOvertakeState  # noqa: E402
from scenes.elements.e16_slope_parking import SlopeParkingController  # noqa: E402
from scenes.elements.e17_t_junction import TJunctionController  # noqa: E402
from scenes.elements.e18_crossroad import CrossroadController  # noqa: E402
from scenes.elements.e19_unprotected_left import UnprotectedLeftController  # noqa: E402
from scenes.elements.e20_pedestrian_right import PedestrianRightController  # noqa: E402
from scenes.elements.e21_vertical_parking import VerticalParkingController  # noqa: E402
from scenes.elements.e22_parallel_parking import ParallelParkingController  # noqa: E402
from scenes.elements.e23_irregular_parking import IrregularParkingController  # noqa: E402
from scenes.elements.e24_slope_bay_parking import SlopeBayParkingController  # noqa: E402
from scenes.elements.e25_green_no_entry import GreenNoEntryController  # noqa: E402
from scenes.elements.e26_merge_in import MergeInController  # noqa: E402
from scenes.elements.e27_cut_out import CutOutController  # noqa: E402

logger = logging.getLogger(__name__)

# Hard Continuous Scenarios 1~5 default speed ceiling (58.5 km/h < 60.0 km/h penalty threshold)
_CONTINUOUS_DEFAULT_SPEED_CAP_MPS: float = 58.5 / 3.6  # 16.25 m/s

_NON_BLOCKING_LC_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)

_ALWAYS_IGNORED_OBS_TYPES = frozenset(
    {
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_LIGHT,
    }
)


def _rdp_simplify_points(pts: Sequence[Any], eps: float = 0.002) -> list[Any]:
    """Iterative Ramer-Douglas-Peucker simplification preserving exact endpoints & Vector2 objects.

    Collapses 500-pt straight MetaCar lanes to 2 exact endpoints (250x faster `points_to_array` in
    `match_ego_to_lane`) while keeping curved roads within `eps` meters (2 mm).
    """
    n = len(pts)
    if n <= 2:
        return list(pts)

    xs = [float(p.x) for p in pts]
    ys = [float(p.y) for p in pts]
    eps2 = eps * eps
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1

    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        x0, y0 = xs[i0], ys[i0]
        dx = xs[i1] - x0
        dy = ys[i1] - y0
        l2 = dx * dx + dy * dy
        max_d2 = -1.0
        best_idx = -1
        if l2 <= 1e-12:
            for i in range(i0 + 1, i1):
                ddx = xs[i] - x0
                ddy = ys[i] - y0
                d2 = ddx * ddx + ddy * ddy
                if d2 > max_d2:
                    max_d2 = d2
                    best_idx = i
        else:
            inv_l2 = 1.0 / l2
            for i in range(i0 + 1, i1):
                px = xs[i] - x0
                py = ys[i] - y0
                t = (px * dx + py * dy) * inv_l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rx = px - t * dx
                ry = py - t * dy
                d2 = rx * rx + ry * ry
                if d2 > max_d2:
                    max_d2 = d2
                    best_idx = i
        if max_d2 > eps2 and best_idx != -1:
            keep[best_idx] = 1
            stack.append((i0, best_idx))
            stack.append((best_idx, i1))

    return [pts[i] for i in range(n) if keep[i]]


class _CompactBorderProxy:
    """Lightweight BorderInfo proxy with RDP-compressed `path_points`."""

    __slots__ = ("_base", "type", "path_points")

    def __init__(self, base: Any, eps: float = 0.002) -> None:
        self._base = base
        self.type = base.type
        pts = base.path_points or ()
        self.path_points = _rdp_simplify_points(pts, eps=eps) if len(pts) > 3 else list(pts)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _CompactLaneProxy:
    """Lightweight LaneInfo proxy with RDP-compressed centerline & border polylines."""

    __slots__ = (
        "_base",
        "id",
        "width",
        "left_lane_id",
        "right_lane_id",
        "path_points",
        "left_border",
        "right_border",
    )

    def __init__(self, base: Any, eps: float = 0.002) -> None:
        self._base = base
        self.id = base.id
        self.width = base.width
        self.left_lane_id = getattr(base, "left_lane_id", "")
        self.right_lane_id = getattr(base, "right_lane_id", "")
        pts = base.path_points or ()
        self.path_points = _rdp_simplify_points(pts, eps=eps) if len(pts) > 3 else list(pts)
        self.left_border = _CompactBorderProxy(base.left_border, eps=eps) if base.left_border is not None else None
        self.right_border = _CompactBorderProxy(base.right_border, eps=eps) if base.right_border is not None else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _CompactRoadProxy:
    """Lightweight RoadInfo proxy exposing RDP-compressed lanes for 20x faster `match_ego_to_lane`."""

    __slots__ = ("_base", "id", "begin_pos", "end_pos", "stop_line", "lanes")

    def __init__(self, base: RoadInfo, eps: float = 0.002) -> None:
        self._base = base
        self.id = base.id
        self.begin_pos = base.begin_pos
        self.end_pos = base.end_pos
        self.stop_line = base.stop_line
        self.lanes = [_CompactLaneProxy(ln, eps=eps) for ln in (base.lanes or ())]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _norm_road_id(road_id: str | None) -> str:
    """Normalize MetaCar road IDs identically to core.perception._normalize_road_id."""
    if not road_id:
        return ""
    s = str(road_id).strip().lower()
    return s[5:] if s.startswith("road_") else s


class _FastReferencePath(ReferencePath):
    """ReferencePath with mathematically exact chunk-AABB & precomputed-segment projection."""

    _CHUNK_SIZE: int = 24

    def __init__(
        self,
        points: np.ndarray,
        s: np.ndarray,
        headings: np.ndarray,
        curvatures: np.ndarray,
        slopes: np.ndarray,
    ) -> None:
        super().__init__(points=points, s=s, headings=headings, curvatures=curvatures, slopes=slopes)
        n = len(points)
        if n >= 2:
            xy = np.ascontiguousarray(points[:, :2], dtype=np.float64)
            x0 = np.ascontiguousarray(xy[:-1, 0])
            y0 = np.ascontiguousarray(xy[:-1, 1])
            sx = np.ascontiguousarray(xy[1:, 0] - x0)
            sy = np.ascontiguousarray(xy[1:, 1] - y0)
            s2 = sx * sx + sy * sy
            seg_len = np.sqrt(s2)
            inv_s2 = np.where(s2 > 1e-12, 1.0 / np.where(s2 > 1e-12, s2, 1.0), 0.0)
            self._x0 = x0
            self._y0 = y0
            self._sx = sx
            self._sy = sy
            self._inv_s2 = inv_s2
            self._seg_len = seg_len
            self._seg_heading = np.where(seg_len > 1e-9, np.arctan2(sy, sx), 0.0)
            self._cum_s = np.ascontiguousarray(s, dtype=np.float64)
        else:
            self._x0 = np.empty(0, dtype=np.float64)
            self._y0 = np.empty(0, dtype=np.float64)
            self._sx = np.empty(0, dtype=np.float64)
            self._sy = np.empty(0, dtype=np.float64)
            self._inv_s2 = np.empty(0, dtype=np.float64)
            self._seg_len = np.empty(0, dtype=np.float64)
            self._seg_heading = np.empty(0, dtype=np.float64)
            self._cum_s = np.ascontiguousarray(s, dtype=np.float64)

        if n > 120:
            n_seg = n - 1
            cs = self._CHUNK_SIZE
            n_chunks = (n_seg + cs - 1) // cs
            c_xmin = np.empty(n_chunks, dtype=np.float64)
            c_xmax = np.empty(n_chunks, dtype=np.float64)
            c_ymin = np.empty(n_chunks, dtype=np.float64)
            c_ymax = np.empty(n_chunks, dtype=np.float64)
            for c in range(n_chunks):
                i0 = c * cs
                i1 = min(n_seg, i0 + cs) + 1
                seg_xy = xy[i0:i1]
                c_xmin[c] = float(np.min(seg_xy[:, 0]))
                c_xmax[c] = float(np.max(seg_xy[:, 0]))
                c_ymin[c] = float(np.min(seg_xy[:, 1]))
                c_ymax[c] = float(np.max(seg_xy[:, 1]))
            self._c_xmin = c_xmin
            self._c_xmax = c_xmax
            self._c_ymin = c_ymin
            self._c_ymax = c_ymax
            self._n_chunks = n_chunks
        else:
            self._n_chunks = 0

    @classmethod
    def from_reference_path(cls, path: ReferencePath) -> ReferencePath:
        if isinstance(path, cls) or len(path) < 2:
            return path
        return cls(
            points=path.points,
            s=path.s,
            headings=path.headings,
            curvatures=path.curvatures,
            slopes=path.slopes,
        )

    def _project_slice(self, x: float, y: float, i0: int, i1: int) -> tuple[int, float, float, float, float]:
        """Exact segment projection on [i0, i1) returning (best_idx, best_t, proj_x, proj_y, dist_sq)."""
        x0 = self._x0[i0:i1]
        y0 = self._y0[i0:i1]
        sx = self._sx[i0:i1]
        sy = self._sy[i0:i1]
        dx = x - x0
        dy = y - y0
        t = (dx * sx + dy * sy) * self._inv_s2[i0:i1]
        np.clip(t, 0.0, 1.0, out=t)
        px = x0 + t * sx
        py = y0 + t * sy
        d2 = (x - px) ** 2 + (y - py) ** 2
        bl = int(np.argmin(d2))
        return i0 + bl, float(t[bl]), float(px[bl]), float(py[bl]), float(d2[bl])

    def _build_proj_result(
        self, x: float, y: float, best_idx: int, best_t: float, best_px: float, best_py: float, best_d2: float
    ) -> ProjectionResult:
        best_dist = math.sqrt(best_d2)
        seg_len = float(self._seg_len[best_idx])
        if seg_len > 1e-9:
            inv_l = 1.0 / seg_len
            tx = float(self._sx[best_idx]) * inv_l
            ty = float(self._sy[best_idx]) * inv_l
            d = tx * (y - best_py) - ty * (x - best_px)
        else:
            d = best_dist
        return ProjectionResult(
            s=float(self._cum_s[best_idx]) + best_t * seg_len,
            d=float(d),
            index=best_idx,
            heading=float(self._seg_heading[best_idx]),
            proj_x=best_px,
            proj_y=best_py,
            distance=best_dist,
        )

    def project(
        self,
        x: float,
        y: float,
        hint_index: int | None = None,
        search_window: int = 50,
    ):
        n_seg = len(self._x0)
        if n_seg == 0:
            return super().project(x, y, hint_index=hint_index, search_window=search_window)

        if hint_index is not None and 0 <= hint_index < n_seg:
            i0 = max(0, hint_index - search_window)
            i1 = min(n_seg, hint_index + search_window + 1)
            b_idx, b_t, b_px, b_py, b_d2 = self._project_slice(x, y, i0, i1)
            return self._build_proj_result(x, y, b_idx, b_t, b_px, b_py, b_d2)

        if self._n_chunks == 0:
            b_idx, b_t, b_px, b_py, b_d2 = self._project_slice(x, y, 0, n_seg)
            return self._build_proj_result(x, y, b_idx, b_t, b_px, b_py, b_d2)

        dx = np.maximum(0.0, np.maximum(self._c_xmin - x, x - self._c_xmax))
        dy = np.maximum(0.0, np.maximum(self._c_ymin - y, y - self._c_ymax))
        box_d2 = dx * dx + dy * dy

        cs = self._CHUNK_SIZE
        best_c = int(np.argmin(box_d2))
        i0 = best_c * cs
        b_idx, b_t, b_px, b_py, best_d2 = self._project_slice(x, y, i0, min(n_seg, i0 + cs))

        cand_chunks = np.flatnonzero(box_d2 <= best_d2 + 1e-9)
        if len(cand_chunks) > 1:
            for c_idx in cand_chunks:
                c = int(c_idx)
                if c == best_c:
                    continue
                if float(box_d2[c]) > best_d2 + 1e-9:
                    continue
                ci0 = c * cs
                idx, t_val, px, py, d2 = self._project_slice(x, y, ci0, min(n_seg, ci0 + cs))
                if d2 < best_d2 - 1e-12 or (abs(d2 - best_d2) <= 1e-12 and idx < b_idx):
                    b_idx, b_t, b_px, b_py, best_d2 = idx, t_val, px, py, d2
        return self._build_proj_result(x, y, b_idx, b_t, b_px, b_py, best_d2)


def _wrap_controller_paths(ctrl: BaseSceneController | None) -> None:
    """Upgrade ReferencePath attributes on a controller to _FastReferencePath."""
    if ctrl is None:
        return
    for attr in ("ref_path", "base_path", "route_path", "active_path", "initial_lane_path", "target_lane_path"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, ReferencePath) and not isinstance(val, _FastReferencePath) and len(val) >= 2:
            setattr(ctrl, attr, _FastReferencePath.from_reference_path(val))


class _SpatialRoadIndex:
    """2D uniform grid spatial index over `SceneStaticData.roads` for O(1) nearby-road filtering."""

    def __init__(self, roads: Sequence[RoadInfo], cell_size: float = 40.0) -> None:
        self._roads: list[RoadInfo] = list(roads)
        self._compact_roads: list[Any] = [_CompactRoadProxy(r, eps=0.004) for r in self._roads]
        self._cell_size: float = max(10.0, float(cell_size))
        self._aabbs: list[tuple[float, float, float, float]] = []
        self._grid: dict[tuple[int, int], list[int]] = {}
        self._id_to_indices: dict[str, list[int]] = {}

        inv_cs = 1.0 / self._cell_size
        for idx, road in enumerate(self._roads):
            min_x = float("inf")
            min_y = float("inf")
            max_x = float("-inf")
            max_y = float("-inf")

            if road.begin_pos is not None:
                bx, by = float(road.begin_pos.x), float(road.begin_pos.y)
                min_x = min(min_x, bx)
                max_x = max(max_x, bx)
                min_y = min(min_y, by)
                max_y = max(max_y, by)
            if road.end_pos is not None:
                ex, ey = float(road.end_pos.x), float(road.end_pos.y)
                min_x = min(min_x, ex)
                max_x = max(max_x, ex)
                min_y = min(min_y, ey)
                max_y = max(max_y, ey)
            if road.stop_line:
                for pt in road.stop_line:
                    px, py = float(pt.x), float(pt.y)
                    if px < min_x:
                        min_x = px
                    if px > max_x:
                        max_x = px
                    if py < min_y:
                        min_y = py
                    if py > max_y:
                        max_y = py

            pad = 4.5
            for lane in (road.lanes or ()):
                lw = float(getattr(lane, "width", 3.5) or 3.5)
                if lw + 1.5 > pad:
                    pad = lw + 1.5
                for pt in (lane.path_points or ()):
                    px, py = float(pt.x), float(pt.y)
                    if px < min_x:
                        min_x = px
                    if px > max_x:
                        max_x = px
                    if py < min_y:
                        min_y = py
                    if py > max_y:
                        max_y = py

            if not math.isfinite(min_x):
                min_x = min_y = max_x = max_y = 0.0
            else:
                min_x -= pad
                min_y -= pad
                max_x += pad
                max_y += pad

            self._aabbs.append((min_x, min_y, max_x, max_y))
            cx0 = math.floor(min_x * inv_cs)
            cx1 = math.floor(max_x * inv_cs)
            cy0 = math.floor(min_y * inv_cs)
            cy1 = math.floor(max_y * inv_cs)
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    bucket = self._grid.get((cx, cy))
                    if bucket is None:
                        self._grid[(cx, cy)] = [idx]
                    else:
                        bucket.append(idx)

            nid = _norm_road_id(road.id)
            if nid:
                self._id_to_indices.setdefault(nid, []).append(idx)

    @property
    def total_roads(self) -> int:
        return len(self._roads)

    def _query_circle(self, qx: float, qy: float, radius: float) -> tuple[set[int], float]:
        inv_cs = 1.0 / self._cell_size
        cx0 = math.floor((qx - radius) * inv_cs)
        cx1 = math.floor((qx + radius) * inv_cs)
        cy0 = math.floor((qy - radius) * inv_cs)
        cy1 = math.floor((qy + radius) * inv_cs)
        r2 = radius * radius
        found: set[int] = set()
        min_d2 = float("inf")
        aabbs = self._aabbs
        grid = self._grid
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                bucket = grid.get((cx, cy))
                if not bucket:
                    continue
                for idx in bucket:
                    if idx in found:
                        continue
                    x0, y0, x1, y1 = aabbs[idx]
                    dx = (x0 - qx) if qx < x0 else ((qx - x1) if qx > x1 else 0.0)
                    dy = (y0 - qy) if qy < y0 else ((qy - y1) if qy > y1 else 0.0)
                    d2 = dx * dx + dy * dy
                    if d2 <= r2:
                        found.add(idx)
                        if d2 < min_d2:
                            min_d2 = d2
        return found, (math.sqrt(min_d2) if math.isfinite(min_d2) else float("inf"))

    def query(
        self,
        ego_x: float,
        ego_y: float,
        radius: float = 28.0,
        hysteresis: float = 6.0,
        extra_points: tuple[tuple[float, float], ...] = (),
        required_road_ids: tuple[str, ...] = (),
        use_compact: bool = True,
    ) -> list[Any]:
        src = self._compact_roads if use_compact else self._roads
        n = len(src)
        if n <= 12:
            return list(src)

        cand, min_d = self._query_circle(ego_x, ego_y, radius)

        # Guarantee exact match_ego_to_lane even when ego is far from roads
        # (opposite-direction yaw penalty in match_ego_to_lane is <= 10.0 + 2*pi = 16.28 m).
        if not cand or (min_d + 16.5 > radius - hysteresis):
            exp_r = max(radius + 18.0, (min_d + 17.5 + hysteresis) if math.isfinite(min_d) else 240.0)
            cand_exp, _ = self._query_circle(ego_x, ego_y, exp_r)
            cand.update(cand_exp)
            if not cand:
                scored = []
                for idx, (x0, y0, x1, y1) in enumerate(self._aabbs):
                    dx = (x0 - ego_x) if ego_x < x0 else ((ego_x - x1) if ego_x > x1 else 0.0)
                    dy = (y0 - ego_y) if ego_y < y0 else ((ego_y - y1) if ego_y > y1 else 0.0)
                    scored.append((dx * dx + dy * dy, idx))
                scored.sort(key=lambda t: t[0])
                for _, idx in scored[:8]:
                    cand.add(idx)

        for px, py in extra_points:
            ep_cand, _ = self._query_circle(px, py, 24.0)
            cand.update(ep_cand)

        for rid in required_road_ids:
            nid = _norm_road_id(rid)
            if nid:
                for idx in self._id_to_indices.get(nid, ()):
                    cand.add(idx)

        return [src[i] for i in sorted(cand)]


class _SpatialStaticDataProxy:
    """Lightweight SceneStaticData proxy whose `.roads` list updates in-place to nearby roads."""

    def __init__(
        self,
        base: SceneStaticData,
        road_index: _SpatialRoadIndex,
        query_radius: float = 28.0,
        refresh_dist: float = 6.0,
    ) -> None:
        self._base = base
        self._road_index = road_index
        self._query_radius = float(query_radius)
        self._refresh_dist = float(refresh_dist)
        self.roads: list[Any] = list(road_index._compact_roads) if road_index.total_roads <= 12 else []
        self.route = base.route
        self.sub_scenes = base.sub_scenes
        self.vla_extension = base.vla_extension

        self._last_ego_xy: tuple[float, float] | None = None
        self._last_extra_pts: tuple[tuple[float, float], ...] = ()
        self._last_tl_ids: tuple[str, ...] = ()
        self._last_use_compact: bool = True

    def set_route(self, route: list) -> None:
        self.route = route

    def update_roads(
        self,
        ego_x: float,
        ego_y: float,
        extra_points: tuple[tuple[float, float], ...] = (),
        required_road_ids: tuple[str, ...] = (),
        force: bool = False,
        use_compact: bool = True,
    ) -> int:
        """Update `.roads` in-place when ego moves beyond hysteresis or query inputs change."""
        if self._road_index.total_roads <= 12:
            src = self._road_index._compact_roads if use_compact else self._road_index._roads
            if force or use_compact != self._last_use_compact or len(self.roads) != len(src):
                self.roads[:] = src
                self._last_use_compact = use_compact
            return len(self.roads)

        need_refresh = force or (self._last_ego_xy is None) or (use_compact != self._last_use_compact)
        if not need_refresh and self._last_ego_xy is not None:
            if math.hypot(ego_x - self._last_ego_xy[0], ego_y - self._last_ego_xy[1]) >= self._refresh_dist:
                need_refresh = True
        if not need_refresh and required_road_ids != self._last_tl_ids:
            need_refresh = True
        if not need_refresh:
            if len(extra_points) != len(self._last_extra_pts):
                need_refresh = True
            else:
                for (ax, ay), (bx, by) in zip(extra_points, self._last_extra_pts):
                    if math.hypot(ax - bx, ay - by) >= 8.0:
                        need_refresh = True
                        break

        if need_refresh:
            nearby = self._road_index.query(
                ego_x=ego_x,
                ego_y=ego_y,
                radius=self._query_radius,
                hysteresis=self._refresh_dist,
                extra_points=extra_points,
                required_road_ids=required_road_ids,
                use_compact=use_compact,
            )
            self.roads[:] = nearby
            self._last_ego_xy = (ego_x, ego_y)
            self._last_extra_pts = extra_points
            self._last_tl_ids = required_road_ids
            self._last_use_compact = use_compact
        return len(self.roads)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _FilteredMsgProxy:
    """Zero-copy SimCarMsg proxy exposing spatially filtered nearby obstacles & traffic light groups."""

    __slots__ = ("_base", "obstacles", "traffic_light_groups")

    def __init__(self, base: SimCarMsg, obstacles: list, traffic_light_groups: list) -> None:
        self._base = base
        self.obstacles = obstacles
        self.traffic_light_groups = traffic_light_groups

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _TelemetryAwareRobustLon(RobustLongitudinalController):
    """RobustLongitudinalController with runtime telemetry injection & continuous-scene fixes.

    Allows unmodified read-only element controllers (`e01..e27`) to receive `actual_gear`,
    `actual_throttle`, `actual_brake`, steering fallback, strict global speed-limit enforcement,
    PARKING->1st-gear slope relaunch safety, 4.78 m/s rev-limiter upshift, <3.0 m/s 2nd-gear
    re-latch preservation, and 2nd-gear cornering cruise compensation with ZERO edits to
    `code/core/`, `code/scenes/elements/`, or `code/robust_longitudinal.py`.
    """

    def __init__(
        self,
        veh_cfg: VehicleConfig | None = None,
        lon_cfg: LongitudinalConfig | None = None,
        low_rate_mode: bool = False,
        disable_kickdown_probe: bool = False,
    ) -> None:
        super().__init__(
            veh_cfg=veh_cfg,
            lon_cfg=lon_cfg,
            low_rate_mode=low_rate_mode,
            disable_kickdown_probe=disable_kickdown_probe,
        )
        self._rt_actual_gear: GearMode | None = None
        self._rt_actual_throttle: float | None = None
        self._rt_actual_brake: float | None = None
        self._rt_speed_limit_cap: float | None = None
        self._junction_pitch = 0.0
        self._hill_exit = False
        self._hill_exit_distance = 0.0
        self._lat_ref: LateralController | None = None

        # Continuous-scene longitudinal reliability state
        self._confirmed_2nd_gear_low_v: bool = False
        self._low_v_2nd_confirm_time: float = 0.0
        self._rl_stm_stage: int = 0  # 0=IDLE, 1=KICK, 2=CUT, 3=VERIFY
        self._rl_stm_frames: int = 0
        self._rl_plateau_time: float = 0.0
        self._rl_cooldown: float = 0.0
        self._post_parking_guard_time: float = 0.0
        self._saw_cmd_parking: bool = False

    def reset(self) -> None:
        super().reset()
        self._hill_exit = False
        self._hill_exit_distance = 0.0
        self._confirmed_2nd_gear_low_v = False
        self._low_v_2nd_confirm_time = 0.0
        self._rl_stm_stage = 0
        self._rl_stm_frames = 0
        self._rl_plateau_time = 0.0
        self._rl_cooldown = 0.0
        self._post_parking_guard_time = 0.0
        self._saw_cmd_parking = False

    def copy_full_state_from(self, other: LongitudinalController) -> None:
        super().copy_full_state_from(other)
        for attr in ("_confirmed_2nd_gear_low_v", "_low_v_2nd_confirm_time", "_post_parking_guard_time", "_saw_cmd_parking"):
            if hasattr(other, attr):
                setattr(self, attr, getattr(other, attr))
        self._rl_stm_stage = 0
        self._rl_stm_frames = 0
        self._rl_plateau_time = 0.0
        self._rl_cooldown = 0.0

    def reset_for_parked_relaunch(self) -> None:
        """Reset transmission gear memory after PARKING lockup (MetaCar physically resets to 1st gear)."""
        self._ever_in_high_gear = False
        self._in_high_gear = False
        self._confirmed_2nd_gear_low_v = False
        self._high_gear_reconfirm_time = 0.0
        self._latched_low_v_high_gear = False
        self._low_v_2nd_confirm_time = 0.0
        self._rl_stm_stage = 0
        self._rl_stm_frames = 0
        self._rl_plateau_time = 0.0
        self._post_parking_guard_time = 0.65
        self._accel_throttle_cmd = 0.0
        self._prev_throttle = 0.0
        self._reset_shift_stm()

    def attach_lateral_ref(self, lat_ctrl: LateralController | None) -> None:
        self._lat_ref = lat_ctrl

    def set_runtime_telemetry(
        self,
        actual_gear: GearMode | None,
        actual_throttle: float | None,
        actual_brake: float | None,
        speed_limit_cap: float | None = None,
    ) -> None:
        self._rt_actual_gear = actual_gear
        self._rt_actual_throttle = actual_throttle
        self._rt_actual_brake = actual_brake
        self._rt_speed_limit_cap = speed_limit_cap

    def _sync_throttle(self, out: Any, th: float) -> None:
        th_c = clamp(th, 0.0, 1.0)
        out.throttle = th_c
        self._prev_throttle = th_c
        if self._recent_throttles:
            self._recent_throttles[-1] = th_c

    def compute(
        self,
        ego_speed: float,
        dt: float,
        speed_limit_mps: float | None = None,
        max_abs_curvature: float = 0.0,
        lead_distance: float | None = None,
        lead_speed: float | None = None,
        stop_distance: float | None = None,
        slope_rad: float = 0.0,
        force_hold: bool = False,
        hold_duration_sec: float | None = None,
        reverse: bool = False,
        steering_cmd: float = 0.0,
        actual_gear: GearMode | None = None,
        actual_throttle: float | None = None,
        actual_brake: float | None = None,
    ):
        dt_eff = max(dt, 1e-3)
        eff_gear = actual_gear if actual_gear is not None else self._rt_actual_gear
        eff_th = actual_throttle if actual_throttle is not None else self._rt_actual_throttle
        eff_br = actual_brake if actual_brake is not None else self._rt_actual_brake

        eff_lim = speed_limit_mps
        if self._rt_speed_limit_cap is not None:
            eff_lim = min(eff_lim, self._rt_speed_limit_cap) if eff_lim is not None else self._rt_speed_limit_cap

        # The T-junction route may start with a flat or smoothed height profile
        # while the vehicle is still on the approach ramp.
        if self._junction_pitch > math.radians(8) and slope_rad >= -0.02:
            slope_rad = max(slope_rad, self._junction_pitch)
        if self._hill_exit:
            self._hill_exit_distance += max(ego_speed, 0.0) * dt_eff
            # A surge at steady climbing throttle is also evidence of the
            # crest. Release the inferred grade before the gearbox shifts.
            crest = ego_speed > 4.25 and self._inst_accel > 1.9 and slope_rad < math.radians(11.5)
            if (reverse or crest or ego_speed >= 4.65 or self._hill_exit_distance >= 16.0
                    or slope_rad < -0.05 or self._in_high_gear):
                self._hill_exit = False
            elif self._high_torque_1st_gear and (ego_speed < 4.25 or slope_rad < 0.04):
                # The incoming route can be flat even with the car still on
                # the hill. Never let a noisy pitch drop the climbing torque.
                slope_rad = max(slope_rad, math.radians(15))
        eff_steer = steering_cmd
        if eff_steer == 0.0 and not reverse and self._lat_ref is not None:
            eff_steer = float(getattr(self._lat_ref, "_prev_steering", 0.0))

        # 1. BUG 1 FIX: MetaCar physically resets gearbox to 1st gear upon entering PARKING.
        #    Clear `_ever_in_high_gear` so `core` enables `ht_1st_slope` + `gear_shift_hill_hold`
        #    instead of blasting 2nd-gear slope feedforward (0.243..0.350 -> +17.25 m/s^2 slam!).
        if self._high_torque_1st_gear and (
            eff_gear == GearMode.PARKING
            or (self._saw_cmd_parking and eff_gear is None and abs(ego_speed) < 0.15)
        ):
            self.reset_for_parked_relaunch()
        elif eff_gear == GearMode.DRIVE or (eff_gear is None and not self._saw_cmd_parking):
            self._post_parking_guard_time = max(0.0, self._post_parking_guard_time - dt_eff)

        prev_th_before = self._prev_throttle
        want_drive = (
            not reverse
            and not force_hold
            and (stop_distance is None or stop_distance > 0.45)
            and (eff_lim is None or eff_lim > 0.35)
        )

        # 2. DISCOVERY B FIX: Detect & preserve confirmed 2nd gear below 3.0 m/s
        #    (base `super().compute()` line 467 unconditionally clears `_in_high_gear` for v < 3.0!).
        if reverse or force_hold or eff_gear == GearMode.PARKING or not self._ever_in_high_gear:
            self._confirmed_2nd_gear_low_v = False
            self._low_v_2nd_confirm_time = 0.0
        elif self._high_torque_1st_gear and ego_speed < 4.5 and (
            (prev_th_before <= 0.026 and self._inst_accel > 2.6) or self._inst_accel > 3.6
        ):
            # High-torque 1st-gear bite observed -> un-latch immediately for guaranteed TC safety
            self._confirmed_2nd_gear_low_v = False
            self._in_high_gear = False
            self._low_v_2nd_confirm_time = 0.0

        if (
            self._high_torque_1st_gear
            and self._ever_in_high_gear
            and not self._in_high_gear
            and not self._confirmed_2nd_gear_low_v
            and self._post_parking_guard_time <= 0.0
            and eff_gear in (None, GearMode.DRIVE)
            and self._prev_brake <= 0.0
            and want_drive
            and slope_rad < 0.04
            and 0.0 <= ego_speed < 4.75
            and prev_th_before >= 0.012
            and abs(self._estimated_accel) < 0.45
            and abs(self._inst_accel) < 0.65
            and (eff_th is None or eff_th >= 0.010)
        ):
            self._low_v_2nd_confirm_time += dt_eff
            if self._low_v_2nd_confirm_time >= 0.25:
                self._confirmed_2nd_gear_low_v = True
                self._low_v_2nd_confirm_time = 0.0
        else:
            self._low_v_2nd_confirm_time = max(0.0, self._low_v_2nd_confirm_time - 2.0 * dt_eff)

        # A rolling crest can look like a rev limiter for two frames while
        # already in second. Use the longer, two-stage gear verification
        # after crossing the upshift speed on this handoff only.
        if self._hill_exit_distance > 0.0 and ego_speed >= 4.90 and slope_rad < 0.04:
            self._ever_in_high_gear = True
            self._hill_exit_distance = 0.0
            self._rl_cooldown = 1.0

        out = super().compute(
            ego_speed=ego_speed,
            dt=dt,
            speed_limit_mps=eff_lim,
            max_abs_curvature=max_abs_curvature,
            lead_distance=lead_distance,
            lead_speed=lead_speed,
            stop_distance=stop_distance,
            slope_rad=slope_rad,
            force_hold=force_hold,
            hold_duration_sec=hold_duration_sec,
            reverse=reverse,
            steering_cmd=eff_steer,
            actual_gear=eff_gear,
            actual_throttle=eff_th,
            actual_brake=eff_br,
        )

        self._saw_cmd_parking = out.gear == GearMode.PARKING
        if out.gear == GearMode.PARKING:
            if self._high_torque_1st_gear:
                self.reset_for_parked_relaunch()
            return out

        # 3. BUG 1b FIX: Steep uphill (> 11.5 deg, e.g. 15 deg SlopeParking -> TJunction) 1st-gear pull-up
        #    Base `core` clamps `cap_1st_slope <= 0.0126` (calibrated for 10.4 deg); on 15 deg
        #    (g*sin15 = 2.54 m/s^2, 1st-gear gain ~150 m/s^2/th), gravity balance needs ~0.017..0.024.
        if (
            self._high_torque_1st_gear
            and not self._ever_in_high_gear
            and not self._in_high_gear
            and not reverse
            and not force_hold
            and want_drive
            and slope_rad > math.radians(11.5)
            and (lead_distance is None or lead_distance > 4.5)
            and (stop_distance is None or stop_distance > 2.5)
            and out.gear == GearMode.DRIVE
            and eff_gear in (None, GearMode.DRIVE)
            and out.brake <= 0.0
            and ego_speed < 4.8
            and out.target_speed > ego_speed + 0.15
        ):
            a_grav = self.cfg.gravity * math.sin(slope_rad)
            steep_floor = clamp(0.0066 * a_grav, 0.012, 0.0185)
            steep_cap = clamp(0.0104 * a_grav, 0.014, 0.0265)
            if ego_speed > 4.25:
                # Hold below the shift point until the grade eases.
                th_slope = min(steep_cap, steep_floor + 0.0025)
            elif self._inst_accel > 2.6 or self._estimated_accel > 2.2:
                th_slope = min(out.throttle, prev_th_before * 0.85, steep_floor)
            elif self._inst_accel > 2.0 or self._estimated_accel > 1.7:
                th_slope = min(out.throttle, steep_floor)
            elif self._inst_accel < 1.20 and self._estimated_accel < 1.20:
                seed = max(out.throttle, prev_th_before, steep_floor * 0.80)
                th_slope = clamp(seed + 0.036 * dt_eff, out.throttle, steep_cap)
            else:
                th_slope = min(max(out.throttle, prev_th_before), steep_cap)
            self._sync_throttle(out, th_slope)
            self._accel_throttle_cmd = clamp(th_slope, 0.0, steep_cap)

        # 3b. Hard post-PARKING launch throttle clamp: makes 0.243..0.350 1st-gear slams impossible
        if (
            self._high_torque_1st_gear
            and self._post_parking_guard_time > 0.0
            and not self._in_high_gear
            and not reverse
            and out.gear == GearMode.DRIVE
            and ego_speed < 4.5
        ):
            if eff_gear is not None and eff_gear != GearMode.DRIVE:
                guard_ceil = 0.0
            else:
                guard_ceil = 0.032 if slope_rad > math.radians(8.0) else 0.018
            if out.throttle > guard_ceil:
                self._sync_throttle(out, guard_ceil)
                self._accel_throttle_cmd = min(self._accel_throttle_cmd, guard_ceil)

        # 4. BUG 2A FIX: 4.78 m/s 1st-gear rev-limiter STM upshift (fixes ContinuousTurn 174.9s trap!)
        #    Real MetaCar 1st-gear rev limiter at cTh=0.045 sits at 4.784 m/s (< core's 4.82 m/s!).
        self._rl_cooldown = max(0.0, self._rl_cooldown - dt_eff)
        rl_eligible = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and not self._confirmed_2nd_gear_low_v
            and not self.disable_kickdown_probe
            and not self.low_rate_mode
            and dt_eff <= 0.085
            and not reverse
            and not force_hold
            and slope_rad < 0.04
            and out.gear == GearMode.DRIVE
            and out.brake <= 0.0
            and out.target_speed > 5.15
            and abs(eff_steer) < 0.35
            and (stop_distance is None or stop_distance > 14.0)
            and (lead_distance is None or lead_distance > 18.0)
        )
        if self._rl_stm_stage == 0:
            if (
                rl_eligible
                and self._shift_stage == ShiftStage.IDLE
                and self._rl_cooldown <= 0.0
                and 4.72 <= ego_speed <= 4.86
                and abs(self._estimated_accel) < 0.25
                and abs(self._inst_accel) < 0.35
                and prev_th_before >= 0.024
            ):
                self._rl_plateau_time += dt_eff
                if self._rl_plateau_time >= 0.18:
                    self._rl_stm_stage = 1
                    self._rl_stm_frames = 0
                    self._rl_plateau_time = 0.0
            else:
                self._rl_plateau_time = max(0.0, self._rl_plateau_time - 2.0 * dt_eff)

        if self._rl_stm_stage == 1:  # KICK (2 frames @ 1.000, matching clean f=6467..6468 shift)
            if not rl_eligible or ego_speed < 4.66 or self._inst_accel > 0.50:
                if self._rl_stm_frames == 0:
                    self._rl_stm_stage = 0
                    self._rl_cooldown = 0.35
                else:
                    self._rl_stm_stage = 2
                    self._rl_stm_frames = 0
                    self._sync_throttle(out, 0.0)
                    out.shift_stage = ShiftStage.TORQUE_CUT
            else:
                self._rl_stm_frames += 1
                self._sync_throttle(out, 1.0)
                out.brake = 0.0
                out.shift_stage = ShiftStage.KICK
                if self._rl_stm_frames >= 2:
                    self._rl_stm_stage = 2
                    self._rl_stm_frames = 0
        elif self._rl_stm_stage == 2:  # TORQUE_CUT (4 frames @ 0.000)
            self._rl_stm_frames += 1
            if out.brake <= 0.0:
                self._sync_throttle(out, 0.0)
            out.shift_stage = ShiftStage.TORQUE_CUT
            if out.brake > 0.0:
                self._rl_stm_stage = 0
                self._rl_cooldown = 0.5
            elif self._rl_stm_frames >= 4 and self._inst_accel < 2.2:
                if ego_speed > 5.15 and self._inst_accel > 0.35:
                    self._in_high_gear = True
                    self._ever_in_high_gear = True
                    self._accel_throttle_cmd = max(self._accel_throttle_cmd, 0.075)
                    self._rl_stm_stage = 0
                else:
                    self._rl_stm_stage = 3
                    self._rl_stm_frames = 0
        elif self._rl_stm_stage == 3:  # VERIFY (rev-matched 2nd-gear probe)
            self._rl_stm_frames += 1
            if not rl_eligible or out.brake > 0.0:
                self._rl_stm_stage = 0
                self._rl_cooldown = 0.35
            elif self._inst_accel >= 3.2 and ego_speed < 4.82:
                # 1st gear re-engaged -> abort cleanly without latching high gear
                self._sync_throttle(out, 0.0)
                self._accel_throttle_cmd = 0.015
                self._rl_stm_stage = 0
                self._rl_cooldown = 1.0
            elif ego_speed > 5.05 or (
                self._rl_stm_frames >= 4 and ego_speed >= 4.78 and 0.45 <= self._inst_accel < 3.0
            ):
                self._in_high_gear = True
                self._ever_in_high_gear = True
                self._accel_throttle_cmd = max(self._accel_throttle_cmd, 0.065)
                self._rl_stm_stage = 0
                out.shift_stage = ShiftStage.IDLE
            else:
                verify_th = 0.055 if ego_speed >= 4.78 else 0.038
                self._sync_throttle(out, verify_th)
                out.shift_stage = ShiftStage.VERIFY
                if self._rl_stm_frames >= 18:
                    self._rl_stm_stage = 0
                    self._rl_cooldown = 0.5

        # 5. DISCOVERY B FIX (post-super): Smooth closed-loop 2nd-gear acceleration below 3.0 m/s
        #    Eliminates 11-18 s low-speed crawls after turns/red-lights without risking 1st-gear spikes!
        if (
            self._confirmed_2nd_gear_low_v
            and self._rl_stm_stage == 0
            and want_drive
            and out.gear == GearMode.DRIVE
            and out.brake <= 0.0
            and not reverse
            and not force_hold
            and slope_rad < 0.04
        ):
            if ego_speed < 3.10 and out.target_speed > ego_speed + 0.25:
                if self._inst_accel > 2.6 or self._estimated_accel > 2.3:
                    th_2nd = max(0.0, prev_th_before * 0.55)
                else:
                    a_des = clamp(0.65 * (out.target_speed - ego_speed), 0.5, 2.0)
                    a_meas = max(self._estimated_accel, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else self._estimated_accel
                    th_2nd = clamp(max(out.throttle, prev_th_before) + 0.22 * (a_des - a_meas) * dt_eff, out.throttle, 0.22)
                    th_2nd = min(th_2nd, prev_th_before + 0.45 * dt_eff)
                    if eff_th is not None:
                        th_2nd = min(th_2nd, max(eff_th + 0.12, 0.14))
                self._sync_throttle(out, th_2nd)
                self._accel_throttle_cmd = max(self._accel_throttle_cmd, th_2nd)
                self._in_high_gear = True
            elif ego_speed >= 3.10:
                self._in_high_gear = True
                self._confirmed_2nd_gear_low_v = False

        # 6. BUG 2B FIX: 2nd-gear cornering CRUISE drag compensation
        #    Prevents 5-10 s speed sag (-0.8..-1.2 m/s below v_target) in sustained CircularTurn arcs!
        if (
            self._high_torque_1st_gear
            and (self._in_high_gear or self._confirmed_2nd_gear_low_v)
            and self._rl_stm_stage == 0
            and out.state == LongitudinalState.CRUISE
            and out.gear == GearMode.DRIVE
            and out.brake <= 0.0
            and not reverse
            and not force_hold
            and slope_rad < 0.04
            and (stop_distance is None or stop_distance > 12.0)
        ):
            v_err = out.target_speed - ego_speed
            if v_err > 0.08 and self._estimated_accel < 0.35 and self._inst_accel < 0.70:
                corner_th = clamp(0.024 + 0.085 * abs(eff_steer) + 0.065 * v_err, out.throttle, 0.16)
                corner_th = min(corner_th, max(out.throttle, prev_th_before + 0.30 * dt_eff))
                if eff_th is not None:
                    corner_th = min(corner_th, max(eff_th + 0.10, 0.12))
                if corner_th > out.throttle:
                    self._sync_throttle(out, corner_th)
                    self._accel_throttle_cmd = max(self._accel_throttle_cmd, corner_th)

        # Final hard invariants: speed-limit cap & strict throttle/brake mutual exclusion
        if eff_lim is not None and not reverse and not force_hold and out.gear == GearMode.DRIVE:
            if ego_speed >= eff_lim - 0.10 and out.throttle > 0.0 and self._rl_stm_stage != 1:
                self._sync_throttle(out, 0.0)
        if out.throttle > 0.0 and out.brake > 0.0:
            self._sync_throttle(out, 0.0)

        return out


class SlopeFollowStopController(BaseSceneController):
    """Specialized controller for Continuous Scene 5 Element #7: 上下坡跟车 (15 deg slope follow + 5 m stop)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig(
            vehicle=VehicleConfig(max_speed_mps=45.0 / 3.6, default_cruise_margin_mps=0.8),
            lateral=LateralConfig(
                k_lookahead=0.60,
                min_lookahead=3.5,
                max_lookahead=18.0,
                pure_pursuit_weight=0.55,
                lane_border_margin=0.28,
            ),
            longitudinal=LongitudinalConfig(
                max_accel_target=2.4,
                accel_guard_start=2.0,
                accel_guard_hard=3.0,
                comfort_decel=1.65,
                max_lat_accel=1.8,
                min_follow_gap=6.5,
                follow_time_headway=1.35,
                precision_stop_enter_dist=14.0,
                precision_stop_tol=0.08,
                precision_stop_speed_tol=0.05,
                hold_duration_sec=5.3,
                hold_brake_flat=0.55,
                hold_brake_slope_extra=0.45,
                slope_throttle_gain=0.14,
                slope_brake_gain=0.14,
            ),
        )
        super().__init__(cfg)
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)
        self.ref_path: ReferencePath | None = None
        self._active_speed_limit: float | None = None
        self._pitch_sign: float = -1.0
        self._pitch_calibrated: bool = False
        self._locked_hold: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.ref_path = _FastReferencePath.from_reference_path(
            extract_reference_path(None, static_data, spacing=0.4, smooth_window=5)
        )
        self._active_speed_limit = None
        self._pitch_sign = -1.0
        self._pitch_calibrated = False
        self._locked_hold = False

    def _estimate_slope_rad(self, msg: SimCarMsg, path_slope: float, speed: float) -> float:
        """Fuse wrapped MetaCar `pose_gnss.ori_y` pitch with 3D path grade (+ = uphill)."""
        gnss_pitch = wrap_angle(deg_to_rad(float(msg.pose_gnss.ori_y)))
        gnss_valid = abs(gnss_pitch) <= math.radians(32.0)

        if gnss_valid and abs(gnss_pitch) > math.radians(2.0):
            if abs(path_slope) > math.radians(2.0):
                self._pitch_sign = 1.0 if (gnss_pitch * path_slope) >= 0.0 else -1.0
                self._pitch_calibrated = True
            elif not self._pitch_calibrated and speed > 1.0 and abs(msg.pose_gnss.vel_z) > 0.1:
                vel_slope = math.atan2(float(msg.pose_gnss.vel_z), max(speed, 0.5))
                self._pitch_sign = 1.0 if (gnss_pitch * vel_slope) >= 0.0 else -1.0
                self._pitch_calibrated = True

        signed_gnss = self._pitch_sign * gnss_pitch if gnss_valid else 0.0
        if abs(path_slope) > math.radians(1.5):
            fused = (0.35 * signed_gnss + 0.65 * path_slope) if (gnss_valid and abs(signed_gnss) > math.radians(1.5)) else path_slope
        elif gnss_valid and abs(signed_gnss) > math.radians(1.5):
            fused = signed_gnss
        else:
            fused = path_slope
        return clamp(fused, -math.radians(22.0), math.radians(22.0))

    def step(self, msg: SimCarMsg, frames: list[CameraFrame], dt: float) -> VehicleControl:
        if self.ref_path is None or len(self.ref_path) < 2:
            self.ref_path = _FastReferencePath.from_reference_path(
                extract_reference_path(msg, self.static_data, spacing=0.4, smooth_window=5)
            )
        path = self.ref_path
        pose = msg.pose_gnss
        ego_x, ego_y = float(pose.pos_x), float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )
        ego_s = lat_out.path_s

        _, _, _, path_h, _, path_slope = path.sample_at_s(ego_s)
        slope_rad = self._estimate_slope_rad(msg, path_slope, speed)

        sign_lim = parse_speed_limit_signs(msg.obstacles, path, ego_s)
        if sign_lim is not None:
            self._active_speed_limit = sign_lim
        eff_limit = min(
            self.config.vehicle.max_speed_mps,
            _CONTINUOUS_DEFAULT_SPEED_CAP_MPS,
            self._active_speed_limit or _CONTINUOUS_DEFAULT_SPEED_CAP_MPS,
        )

        projected = project_obstacles(msg.obstacles, path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

        stop_dist: float | None = None
        lead_dist: float | None = None
        lead_speed: float | None = None
        if lead is not None:
            if lead.lead_speed <= 0.35 and lead.gap <= 22.0:
                target_stop = max(0.0, lead.gap - 5.0)
                # If SceneStatus.end_point marks the exact slope stop spot ahead of ego and safely behind lead, use it!
                if msg.scene_status is not None and msg.scene_status.end_point is not None:
                    ep = msg.scene_status.end_point
                    ep_lon = (float(ep.x) - ego_x) * math.cos(path_h) + (float(ep.y) - ego_y) * math.sin(path_h)
                    if -0.5 <= ep_lon <= min(20.0, lead.gap - 0.35) and abs(ep_lon - target_stop) <= 5.5:
                        target_stop = max(0.0, ep_lon)
                stop_dist = min(target_stop, max(0.0, lead.gap - 0.35))

                lock_v_tol = 0.28 if abs(slope_rad) > math.radians(5.0) else 0.14
                lock_d_tol = 0.12 if abs(slope_rad) > math.radians(5.0) else 0.10
                if (stop_dist <= lock_d_tol and abs(speed) <= lock_v_tol) or stop_dist <= 0.02:
                    self._locked_hold = True
            else:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed
                if lead.lead_speed >= 1.0:
                    self._locked_hold = False
        else:
            self._locked_hold = False

        max_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 22.0, path.total_length))
        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=eff_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
            force_hold=self._locked_hold,
            hold_duration_sec=self.config.longitudinal.hold_duration_sec,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )
        steering = 0.0 if (self._locked_hold or speed < -0.05) else lat_out.steering
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=steering,
            gear=lon_out.gear,
        )


class ContinuousCrossroadController(CrossroadController):
    """Continuous-scene CrossroadController with stale-green protection, high-speed approach cap & robust ABS."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._refresh_reference_path(msg)
        if len(path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        dt_eff = max(dt, 1e-3)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )
        ego_s = lat_out.path_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        lookahead_curv = path.max_abs_curvature_ahead(ego_s, min(ego_s + 30.0, path.total_length))
        _, _, _, _, _, path_slope = path.sample_at_s(ego_s)

        projected = project_obstacles(
            msg.obstacles,
            path=path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
            traffic_light_groups=msg.traffic_light_groups,
        )
        lead = find_lead_vehicle(projected, ego_speed=speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        turn_intent = self._infer_turn_intent(path, ego_s)
        tl_decision = self._tl_monitor.evaluate(
            traffic_light_groups=msg.traffic_light_groups,
            path=path,
            ego_s=ego_s,
            ego_speed=speed,
            dt=dt_eff,
            projected_obstacles=projected,
            roads=roads,
            current_road_id=lane_match.road.id if lane_match is not None else None,
            turn_intent=turn_intent,
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        stop_dist: float | None = None
        stale_green_stop = False
        approach_cap: float = (
            min(self._active_speed_limit, _CONTINUOUS_DEFAULT_SPEED_CAP_MPS)
            if self._active_speed_limit is not None
            else _CONTINUOUS_DEFAULT_SPEED_CAP_MPS
        )

        if tl_decision.stop_line_s is not None:
            dist_to_line = tl_decision.stop_line_s - (ego_s + 0.5 * ego_len)
            if tl_decision.should_stop and tl_decision.stop_distance is not None:
                stop_dist = min(tl_decision.stop_distance, max(0.0, dist_to_line - 1.6))
            elif tl_decision.light_state == TrafficLightState.GREEN and dist_to_line > 2.0:
                rem = tl_decision.remaining_time
                # Proactive stale-green guard: if green will expire before ego crosses stop line,
                # begin braking immediately instead of arriving at 16 m/s right as red appears!
                if rem is not None:
                    eta_to_line = dist_to_line / max(speed, 4.5)
                    if rem < eta_to_line + 1.8 and dist_to_line <= 78.0:
                        stale_green_stop = True
                        stop_dist = max(0.0, dist_to_line - 1.8)
                    elif rem < 6.0 and dist_to_line <= 75.0:
                        approach_cap = min(approach_cap, 11.5)
            # Moderate high-speed entry into any un-cleared signalized intersection so stopping is effortless
            if 0.0 < dist_to_line <= 75.0 and not tl_decision.should_stop and not stale_green_stop:
                approach_cap = min(approach_cap, 13.5)

        if vrus:
            vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.5)
            stop_dist = vru_stop if stop_dist is None else min(stop_dist, vru_stop)

        conflict_stop = self._predict_intersection_conflict_stop(
            msg.obstacles,
            path=path,
            ego_s=ego_s,
            ego_x=ego_x,
            ego_y=ego_y,
            ego_speed=speed,
        )
        if conflict_stop is not None:
            self._conflict_yielding = True
            self._conflict_clear_timer = 0.0
            self._conflict_stop_s = ego_s + conflict_stop
        elif self._conflict_yielding:
            self._conflict_clear_timer += dt_eff
            if self._conflict_clear_timer >= 0.40:
                self._conflict_yielding = False
                self._conflict_stop_s = None

        if self._conflict_yielding and self._conflict_stop_s is not None:
            c_dist = max(0.0, self._conflict_stop_s - ego_s)
            stop_dist = c_dist if stop_dist is None else min(stop_dist, c_dist)

        force_hold = (
            ((tl_decision.should_stop or stale_green_stop) and stop_dist is not None and stop_dist <= 0.30 and speed <= 0.20)
            or (self._conflict_yielding and stop_dist is not None and stop_dist <= 0.35 and speed <= 0.20)
        )

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=approach_cap,
            max_abs_curvature=lookahead_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            force_hold=force_hold,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        state_sig = f"{turn_intent}|{tl_decision.reason}|sg={stale_green_stop}|{tl_decision.light_state}|c={self._conflict_yielding}"
        if state_sig != self._last_log_state:
            logger.info(
                "ContinuousCrossroad intent=%s tl=%s(%s, rem=%s, sl_s=%s) sg=%s stop_dist=%s ego_s=%.1f v=%.1f",
                turn_intent,
                tl_decision.reason,
                tl_decision.light_state.name if tl_decision.light_state else "None",
                f"{tl_decision.remaining_time:.1f}" if tl_decision.remaining_time is not None else "-",
                f"{tl_decision.stop_line_s:.1f}" if tl_decision.stop_line_s is not None else "-",
                stale_green_stop,
                f"{stop_dist:.2f}" if stop_dist is not None else "None",
                ego_s,
                speed,
            )
            self._last_log_state = state_sig

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=turn_intent == "left",
            right_blinker_on=turn_intent == "right",
        )


def _trajectory_obb_clear(
    cand_path: ReferencePath,
    s_len: float,
    ego_len: float,
    ego_w: float,
    obstacles: Sequence,
    ego_x: float,
    ego_y: float,
    min_clearance: float = 0.38,
) -> bool:
    """Verify 2D OBB clearance along a candidate lane-change / overtake S-curve."""
    n_samples = max(6, int(math.ceil(min(s_len + 3.0, cand_path.total_length) / 1.25)))
    obs_obbs: list[OBB2D] = []
    for obs in obstacles:
        if obs.type in _NON_BLOCKING_LC_TYPES:
            continue
        if math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) > s_len + 16.0:
            continue
        obs_obbs.append(
            OBB2D(
                cx=float(obs.pos_x),
                cy=float(obs.pos_y),
                yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
                length=max(float(obs.length), 0.7),
                width=max(float(obs.width), 0.7),
            )
        )
    if not obs_obbs:
        return True

    start = cand_path.project(ego_x, ego_y).s
    check_end = min(start + s_len + 2.0, cand_path.total_length)
    for i in range(n_samples + 1):
        sq = start + (check_end - start) * (i / n_samples)
        px, py, _, ph, _, _ = cand_path.sample_at_s(sq)
        ego_obb = OBB2D(cx=px, cy=py, yaw=ph, length=ego_len, width=ego_w)
        for o_obb in obs_obbs:
            if obb_distance(ego_obb, o_obb) < min_clearance:
                return False
    return True


class ContinuousLaneChangeController(LaneChangeController):
    """Continuous-scene LaneChangeController supporting dense/tight-gap obstacles & short zones (Scene 5)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)
        self._wait_timer: float = 0.0
        self._planned_s_trans: float = 14.0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._wait_timer = 0.0
        self._planned_s_trans = 14.0

    def _compute_s_transition(
        self,
        speed: float,
        rem_lane: float,
        rem_to_end: float,
        lead_gap: float | None,
    ) -> float:
        avail = min(rem_lane, max(7.2, rem_to_end - 1.5))
        if lead_gap is not None and lead_gap < 18.0:
            avail = min(avail, max(6.8, lead_gap + 2.2))
        nominal = max(speed, 3.8) * 1.95
        return clamp(min(22.0, nominal, avail), 6.8, 22.0)

    def _trajectory_obb_clear(
        self,
        cand_path: ReferencePath,
        s_len: float,
        ego_len: float,
        ego_w: float,
        obstacles: list,
        ego_x: float,
        ego_y: float,
        min_clearance: float = 0.38,
    ) -> bool:
        """Verify 2D OBB clearance along the entire candidate lane-change S-curve."""
        return _trajectory_obb_clear(
            cand_path=cand_path,
            s_len=s_len,
            ego_len=ego_len,
            ego_w=ego_w,
            obstacles=obstacles,
            ego_x=ego_x,
            ego_y=ego_y,
            min_clearance=min_clearance,
        )

    def _dense_gap_is_safe(
        self,
        projected_base: list,
        speed: float,
        lane_w: float,
        ego_len: float,
        ego_w: float,
        base_lane_path: ReferencePath,
        base_proj_s: float,
        base_proj_d: float,
        s_trans: float,
        obstacles: list,
        ego_x: float,
        ego_y: float,
    ) -> bool:
        """Adaptive tight-gap check for densely spaced obstacles in adjacent lane."""
        target_d = self._lc_target_d if abs(self._lc_target_d) > 1.0 else (self._lc_direction * lane_w)
        half_band = 0.55 * lane_w

        for po in projected_base:
            if not (po.is_vehicle or po.is_vulnerable or po.is_static_hazard):
                continue
            if abs(po.d - target_d) > half_band:
                continue
            half_sum = 0.5 * (ego_len + max(po.obstacle.length, 0.8))
            is_static_or_slow = abs(po.lon_speed) < 1.2
            if po.rel_s >= 0.0:
                gap = po.rel_s - half_sum
                req_front = max(1.8, 0.28 * speed + 1.1) if is_static_or_slow else max(3.2, 0.45 * speed + 2.0)
                if gap < req_front:
                    return False
                closing = speed - po.lon_speed
                if closing > 0.2 and (gap / closing) < (1.1 if is_static_or_slow else 1.45):
                    return False
            else:
                gap = (-po.rel_s) - half_sum
                req_rear = max(1.6, 0.25 * speed + 0.9) if is_static_or_slow else max(3.4, 0.55 * max(speed, po.lon_speed) + 2.0)
                if gap < req_rear:
                    return False
                closing = po.lon_speed - speed
                if closing > 0.2 and (gap / closing) < (1.1 if is_static_or_slow else 1.45):
                    return False

        # Verify actual S-curve 2D OBB clearance against all nearby obstacles
        cand = generate_lateral_offset_path(
            base_path=base_lane_path,
            s_start=base_proj_s,
            s_transition=s_trans,
            target_d=self._lc_target_d,
            start_d=base_proj_d,
            s_hold=max(base_lane_path.total_length - base_proj_s, 30.0),
            s_return=None,
            lane_match=None,
        )
        return self._trajectory_obb_clear(cand, s_trans, ego_len, ego_w, obstacles, ego_x, ego_y, min_clearance=0.36)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else self.config.vehicle.width
        dt_eff = max(dt, 1e-3)

        self._init_lane_goal(ego_x, ego_y, ego_yaw, msg)
        if self.route_path is None or len(self.route_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None

        base_lane_path = (
            self.initial_lane_path
            if self.initial_lane_path is not None and len(self.initial_lane_path) >= 2
            else self.route_path
        )
        base_proj = base_lane_path.project(ego_x, ego_y)
        lane_w = max(lane_match.lane.width, 3.5) if lane_match is not None else 3.5

        rem_to_end = float("inf")
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            rem_to_end = math.hypot(float(ep.x) - ego_x, float(ep.y) - ego_y)

        projected_base = project_obstacles(
            msg.obstacles,
            path=base_lane_path,
            ego_s=base_proj.s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_cur = find_lead_vehicle(projected_base, ego_speed=speed, ego_length=ego_len, cfg=self.config.perception)
        rem_lane = max(base_lane_path.total_length - base_proj.s, 12.0)
        cand_s_trans = self._compute_s_transition(speed, rem_lane, rem_to_end, lead_cur.gap if lead_cur else None)

        if self.state == LaneChangeState.WAIT_DASHED:
            self._wait_timer += dt_eff
            crossable = True
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable

            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            dense_ok = False
            if crossable and not gap_status.is_safe:
                tight_situation = (
                    self._wait_timer >= 0.70
                    or rem_to_end <= 34.0
                    or (lead_cur is not None and lead_cur.gap <= 15.0)
                )
                if tight_situation:
                    dense_ok = self._dense_gap_is_safe(
                        projected_base,
                        speed,
                        lane_w,
                        ego_len,
                        ego_w,
                        base_lane_path,
                        base_proj.s,
                        base_proj.d,
                        cand_s_trans,
                        msg.obstacles,
                        ego_x,
                        ego_y,
                    )
            if crossable and (gap_status.is_safe or dense_ok):
                self._planned_s_trans = cand_s_trans
                self.state = LaneChangeState.SIGNAL_PREP
                self._signal_timer = 0.0

        elif self.state == LaneChangeState.SIGNAL_PREP:
            self._signal_timer += dt_eff
            crossable = True
            if lane_match is not None:
                crossable = lane_match.left_crossable if self._lc_direction > 0 else lane_match.right_crossable
            gap_status = check_adjacent_lane_gap(
                projected_base,
                direction=self._lc_direction,
                ego_speed=speed,
                lane_width=lane_w,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            still_ok = gap_status.is_safe or self._dense_gap_is_safe(
                projected_base,
                speed,
                lane_w,
                ego_len,
                ego_w,
                base_lane_path,
                base_proj.s,
                base_proj.d,
                self._planned_s_trans,
                msg.obstacles,
                ego_x,
                ego_y,
            )
            prep_dur = 0.14 if (rem_to_end <= 26.0 or self._wait_timer >= 0.70) else 0.20
            if not crossable or not still_ok:
                self.state = LaneChangeState.WAIT_DASHED
                self._signal_timer = 0.0
            elif self._signal_timer >= prep_dur:
                s_trans = self._compute_s_transition(speed, rem_lane, rem_to_end, lead_cur.gap if lead_cur else None)
                self._planned_s_trans = s_trans
                self.active_lc_path = generate_lateral_offset_path(
                    base_path=base_lane_path,
                    s_start=base_proj.s,
                    s_transition=s_trans,
                    target_d=self._lc_target_d,
                    start_d=base_proj.d,
                    s_hold=max(base_lane_path.total_length - base_proj.s, 40.0),
                    s_return=None,
                    lane_match=None,
                )
                self._lc_end_s = base_proj.s + s_trans
                self.lat_ctrl.reset(keep_calibration=True)
                self.state = LaneChangeState.CHANGING
                logger.info(
                    "ContinuousLaneChange: SIGNAL_PREP -> CHANGING (dir=%+d, target_d=%.2f, s_trans=%.1f, rem_end=%.1f)",
                    self._lc_direction,
                    self._lc_target_d,
                    s_trans,
                    rem_to_end,
                )

        elif self.state == LaneChangeState.CHANGING:
            reached_target_lane = (
                abs(base_proj.d - self._lc_target_d) < 0.40
                or base_proj.s >= self._lc_end_s + 2.0
            )
            if reached_target_lane:
                self.state = LaneChangeState.FOLLOW_TARGET
                self.lat_ctrl.reset(keep_calibration=True)
                logger.info(
                    "ContinuousLaneChange: CHANGING -> FOLLOW_TARGET (d=%.2f, target_d=%.2f)",
                    base_proj.d,
                    self._lc_target_d,
                )

        if self.state in (LaneChangeState.WAIT_DASHED, LaneChangeState.SIGNAL_PREP):
            track_path = base_lane_path
            guard_match = lane_match
        elif self.state == LaneChangeState.CHANGING and self.active_lc_path is not None:
            track_path = self.active_lc_path
            guard_match = None
        else:
            if self.target_lane_path is not None and len(self.target_lane_path) >= 2:
                track_path = self.target_lane_path
            elif self.active_lc_path is not None and len(self.active_lc_path) >= 2:
                track_path = self.active_lc_path
            else:
                track_path = self.route_path
            guard_match = lane_match

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=track_path,
            dt=dt,
            lane_match=guard_match,
        )
        ego_s = lat_out.path_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=track_path, ego_s=ego_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        max_curv = track_path.max_abs_curvature_ahead(ego_s, min(ego_s + 28.0, track_path.total_length))
        _, _, _, _, _, path_slope = track_path.sample_at_s(ego_s)

        projected_track = project_obstacles(
            msg.obstacles,
            path=track_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_lat_margin = 1.15 if self.state == LaneChangeState.CHANGING else None
        lead = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=ego_len,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )

        speed_limit: float = (
            min(self._active_speed_limit, _CONTINUOUS_DEFAULT_SPEED_CAP_MPS)
            if self._active_speed_limit is not None
            else _CONTINUOUS_DEFAULT_SPEED_CAP_MPS
        )
        if self.state == LaneChangeState.CHANGING:
            lc_cap = 5.0 if self._planned_s_trans < 11.5 else 11.5
            speed_limit = min(speed_limit, lc_cap)
        elif self.state in (LaneChangeState.WAIT_DASHED, LaneChangeState.SIGNAL_PREP):
            # Active gap seeking: moderate speed when approaching tight checkpoint so we slide cleanly into gaps
            if rem_to_end <= 30.0 or self._wait_timer >= 0.70:
                speed_limit = min(speed_limit, 3.8)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead is not None else None,
            lead_speed=lead.lead_speed if lead is not None else None,
            slope_rad=path_slope,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        blinker_active = self.state in (LaneChangeState.SIGNAL_PREP, LaneChangeState.CHANGING)
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=blinker_active and self._lc_direction > 0,
            right_blinker_on=blinker_active and self._lc_direction < 0,
        )


class ContinuousEmergencyStopController(EmergencyStopController):
    """Continuous-scene EmergencyStopController with non-sawtooth ABS & high-speed entry margin."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)
        self._active_speed_limit: float | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._active_speed_limit = None

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._ensure_path(msg)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=path, ego_s=lat_out.path_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        lead_dist = None
        lead_speed = None
        stop_distance = None
        speed_limit = min(
            self.config.vehicle.max_speed_mps,
            _CONTINUOUS_DEFAULT_SPEED_CAP_MPS,
            self._active_speed_limit or _CONTINUOUS_DEFAULT_SPEED_CAP_MPS,
        )

        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)

            if lead is not None:
                obs = lead.obstacle
                center_dist = math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y)
                lead_len = float(obs.length) if obs.length > 0.5 else self.config.vehicle.length
                safe_center_target = max(self.TARGET_CENTER_DIST, 0.5 * (ego_len + lead_len) + 0.30)

                if lead.lead_speed <= 0.45 or (lead.lead_speed < 2.0 and center_dist < 22.0):
                    self._lead_stopped = True
                elif lead.lead_speed >= 1.8 and center_dist > 8.5:
                    self._lead_stopped = False
                    self._locked_hold = False

                if self._lead_stopped:
                    remaining = min(center_dist - safe_center_target, lead.gap - 0.30)
                    stop_distance = max(0.0, remaining)
                    if (
                        (remaining <= self.config.longitudinal.precision_stop_tol and abs(speed) <= 0.10)
                        or remaining <= 0.0
                        or lead.gap <= 0.30
                    ):
                        self._locked_hold = True
                else:
                    lead_dist = lead.gap
                    lead_speed = lead.lead_speed
                    if lead.gap < 28.0:
                        speed_limit = min(speed_limit, max(lead.lead_speed + 2.5, 10.5))

        s_end = min(lat_out.path_s + max(18.0, 1.8 * abs(speed)), path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_limit,
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            stop_distance=stop_distance,
            slope_rad=slope_rad,
            force_hold=self._locked_hold,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        steering = 0.0 if (lon_out.state == LongitudinalState.HOLD and abs(speed) < 0.1) else lat_out.steering
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=steering,
            gear=lon_out.gear,
        )


class ContinuousContinuousTurnController(ContinuousTurnController):
    """Continuous-scene ContinuousTurnController (e07): faster zero-drift cornering without 175s stall."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig(
            vehicle=VehicleConfig(
                max_speed_mps=60.0 / 3.6,
                default_cruise_margin_mps=0.8,
            ),
            lateral=LateralConfig(
                k_lookahead=0.42,
                min_lookahead=2.6,
                max_lookahead=15.0,
                k_stanley=0.84,
                k_heading=0.76,
                pure_pursuit_weight=0.54,
                curvature_ff_gain=1.00,
                max_steer_rate=2.4,
                lane_border_margin=0.26,
                border_repulsion_gain=0.28,
            ),
            longitudinal=LongitudinalConfig(
                max_accel_target=3.0,
                accel_guard_start=2.3,
                accel_guard_hard=3.2,
                comfort_decel=1.9,
                max_lat_accel=2.80,
            ),
        )
        super().__init__(cfg)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._ensure_path(msg)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )

        lead_dist = None
        lead_speed = None
        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed

        abs_v = abs(speed)
        lookahead_m = max(13.0, 2.2 * abs_v, (abs_v * abs_v) / 5.2)
        s_end = min(lat_out.path_s + lookahead_m, path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=min(self.config.vehicle.max_speed_mps, _CONTINUOUS_DEFAULT_SPEED_CAP_MPS),
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            slope_rad=slope_rad,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


class ContinuousCircularTurnController(CircularTurnController):
    """Continuous-scene CircularTurnController (e08): eliminates 200s timeout while keeping zero lane crossing."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig(
            vehicle=VehicleConfig(
                max_speed_mps=60.0 / 3.6,
                default_cruise_margin_mps=0.8,
            ),
            lateral=LateralConfig(
                k_lookahead=0.40,
                min_lookahead=2.5,
                max_lookahead=14.5,
                k_stanley=0.85,
                k_heading=0.76,
                pure_pursuit_weight=0.52,
                curvature_ff_gain=1.02,
                max_steer_rate=2.4,
                lane_border_margin=0.26,
                border_repulsion_gain=0.28,
            ),
            longitudinal=LongitudinalConfig(
                max_accel_target=3.0,
                accel_guard_start=2.3,
                accel_guard_hard=3.2,
                comfort_decel=1.9,
                max_lat_accel=7.8,
            ),
        )
        super().__init__(cfg)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        path = self._ensure_path(msg)
        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        lane_match = None
        if self.static_data and self.static_data.roads:
            lane_match = match_ego_to_lane(ego_x, ego_y, self.static_data.roads, ego_yaw_rad=ego_yaw)

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=path,
            dt=dt,
            lane_match=lane_match,
        )

        lead_dist = None
        lead_speed = None
        if msg.obstacles and len(path) >= 2:
            projected = project_obstacles(msg.obstacles, path, lat_out.path_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            if lead is not None:
                lead_dist = lead.gap
                lead_speed = lead.lead_speed

        abs_v = abs(speed)
        lookahead_m = max(12.0, 2.3 * abs_v, (abs_v * abs_v) / 5.2)
        s_end = min(lat_out.path_s + lookahead_m, path.total_length)
        max_curv = path.max_abs_curvature_ahead(lat_out.path_s, s_end)
        _, _, _, _, _, slope_rad = path.sample_at_s(lat_out.path_s)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=min(self.config.vehicle.max_speed_mps, _CONTINUOUS_DEFAULT_SPEED_CAP_MPS),
            max_abs_curvature=max_curv,
            lead_distance=lead_dist,
            lead_speed=lead_speed,
            slope_rad=slope_rad,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


class ContinuousComplexOvertakeController(ComplexOvertakeController):
    """Continuous-scene ComplexOvertakeController (e15): resolves staggered-obstacle deadlock (Scene 5 Seg 10)."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config
        if cfg is None:
            cfg = CoreConfig()
            cfg.vehicle.max_speed_mps = 60.0 / 3.6
            cfg.lateral.k_lookahead = 0.50
            cfg.lateral.min_lookahead = 2.8
            cfg.lateral.k_stanley = 0.72
            cfg.lateral.k_heading = 0.65
            cfg.lateral.pure_pursuit_weight = 0.55
            cfg.lateral.curvature_ff_gain = 0.95
            cfg.lateral.lane_border_margin = 0.28
            cfg.longitudinal.max_lat_accel = 2.2
            cfg.perception.lane_change_front_gap = 7.5
            cfg.perception.lane_change_rear_gap = 9.5
            cfg.perception.lane_change_ttc_min = 2.4
        super().__init__(cfg)
        self.lon_ctrl = _TelemetryAwareRobustLon(self.config.vehicle, self.config.longitudinal)
        self.lon_ctrl.attach_lateral_ref(self.lat_ctrl)
        self._planned_s_trans: float = 14.0
        self._state_wait_time: float = 0.0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._planned_s_trans = 14.0
        self._state_wait_time = 0.0

    def _adaptive_gap_and_path(
        self,
        projected_cur: list,
        direction: int,
        target_offset_d: float,
        ego_base_s: float,
        ego_base_d: float,
        rem_route: float,
        speed: float,
        ego_len: float,
        ego_w: float,
        obstacles: Sequence,
        ego_x: float,
        ego_y: float,
        min_clearance: float = 0.38,
    ) -> tuple[ReferencePath | None, float]:
        """Adaptive gap + 2D OBB trajectory search for staggered stationary/slow vehicles.

        Preserves strict safety margins against faster approaching rear traffic while allowing
        clean weaves past stationary cars separated by < 25 m (where fixed rear_gap=9.5m deadlocks).
        """
        assert self.base_path is not None
        target_d_rel = float(direction) * self._lane_width
        half_band = 0.55 * self._lane_width

        for po in projected_cur:
            if not (po.is_vehicle or po.is_vulnerable or po.is_static_hazard):
                continue
            if abs(po.d - target_d_rel) > half_band:
                continue
            half_sum = 0.5 * (ego_len + max(float(po.obstacle.length), 0.8))
            is_stationary = abs(po.lon_speed) < 0.6
            is_slower = po.lon_speed < max(speed - 0.5, 1.5)
            if po.rel_s >= 0.0:
                gap = po.rel_s - half_sum
                req_front = (
                    max(2.2, 0.30 * max(speed, 0.0) + 1.2)
                    if is_stationary
                    else max(4.0, 0.55 * max(speed, 0.0) + 2.2)
                )
                if gap < req_front:
                    return None, 0.0
                closing = speed - po.lon_speed
                if closing > 0.25 and (gap / closing) < (1.2 if is_stationary else 1.8):
                    return None, 0.0
            else:
                gap = (-po.rel_s) - half_sum
                if is_stationary:
                    req_rear = 1.8
                elif is_slower:
                    req_rear = max(3.0, 0.35 * max(po.lon_speed, 0.0) + 1.8)
                else:
                    req_rear = max(6.5, 0.65 * max(po.lon_speed, 0.0) + 2.5)
                # Beside a parked car, bumper separation alone cannot tell
                # whether the lane change is safe. Check the swept bodies below.
                if gap < req_rear and not is_stationary:
                    return None, 0.0
                closing = po.lon_speed - speed
                if closing > 0.20:
                    ttc_req = 1.6 if is_slower else 2.2
                    if (gap / closing) < ttc_req:
                        return None, 0.0

        nom_s = max(10.5, min(24.0, max(speed, 4.0) * 2.2, max(8.5, 0.65 * rem_route)))
        cand_s_list: list[float] = []
        for s_val in (nom_s, 14.0, 11.5, 10.0, 9.0, 8.0):
            if s_val <= nom_s + 0.5 and (not cand_s_list or abs(s_val - cand_s_list[-1]) > 0.4):
                cand_s_list.append(s_val)

        for s_cand in cand_s_list:
            cand = generate_lateral_offset_path(
                base_path=self.base_path,
                s_start=ego_base_s,
                s_transition=s_cand,
                target_d=target_offset_d,
                start_d=ego_base_d,
                s_hold=max(rem_route, 60.0),
                s_return=None,
                lane_match=None,
            )
            if _trajectory_obb_clear(
                cand,
                s_len=s_cand,
                ego_len=ego_len,
                ego_w=ego_w,
                obstacles=obstacles,
                ego_x=ego_x,
                ego_y=ego_y,
                min_clearance=min_clearance,
            ):
                return _FastReferencePath.from_reference_path(cand), s_cand
        return None, 0.0

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        if self.base_path is None or len(self.base_path) < 2:
            self.base_path = _FastReferencePath.from_reference_path(
                extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
            )
            self.active_path = self.base_path
        if self.base_path is None or len(self.base_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.5, steering=0.0)

        dt_eff = max(dt, 1e-3)
        if self._cooldown_sec > 0.0:
            self._cooldown_sec = max(0.0, self._cooldown_sec - dt_eff)

        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else self.config.vehicle.width

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        if lane_match is not None and lane_match.lane.width >= 2.8:
            self._lane_width = float(lane_match.lane.width)

        base_proj = self.base_path.project(ego_x, ego_y)
        ego_base_s = base_proj.s
        ego_base_d = base_proj.d
        rem_route = self.base_path.total_length - ego_base_s

        sign_limit = parse_speed_limit_signs(msg.obstacles, path=self.base_path, ego_s=ego_base_s, lookahead=80.0)
        if sign_limit is not None:
            self._active_speed_limit = sign_limit

        v_cap = min(
            self._active_speed_limit if self._active_speed_limit is not None else self.config.vehicle.max_speed_mps,
            _CONTINUOUS_DEFAULT_SPEED_CAP_MPS,
        )
        v_cruise_nom = v_cap - self.config.vehicle.default_cruise_margin_mps

        projected_base = project_obstacles(
            msg.obstacles,
            path=self.base_path,
            ego_s=ego_base_s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_base = find_lead_vehicle(
            projected_base,
            ego_speed=speed,
            ego_length=ego_len,
            cfg=self.config.perception,
        )
        left_gap = check_adjacent_lane_gap(
            projected_base,
            direction=+1,
            ego_speed=speed,
            lane_width=self._lane_width,
            ego_length=ego_len,
            cfg=self.config.perception,
        )

        # State transitions
        if self.state == ComplexOvertakeState.CRUISE_FOLLOW:
            self._state_wait_time = 0.0
            lead_stopped = lead_base is not None and lead_base.lead_speed < 1.2 and lead_base.gap < 20.0
            min_rem_for_overtake = 15.0 if lead_stopped else 22.0
            trigger_gap = max(18.0, min(28.0, 2.2 * max(speed, 0.0) + 10.0))
            ready_to_initiate = speed >= 1.0 or (lead_base is not None and lead_base.gap < 15.0)
            if (
                (self._cooldown_sec <= 0.0 or lead_stopped)
                and lead_base is not None
                and ready_to_initiate
                and lead_base.gap < trigger_gap
                and (lead_base.lead_speed < v_cruise_nom - 1.0 or lead_base.gap < 18.0)
                and rem_route > min_rem_for_overtake
            ):
                self.state = ComplexOvertakeState.WAIT_LEFT_GAP
                self._gap_stable_time = 0.0
                self._state_wait_time = 0.0
                logger.info(
                    "ContinuousComplexOvertake: CRUISE_FOLLOW -> WAIT_LEFT_GAP (gap=%.1f, lead_v=%.2f, rem=%.1f)",
                    lead_base.gap,
                    lead_base.lead_speed,
                    rem_route,
                )

        elif self.state == ComplexOvertakeState.WAIT_LEFT_GAP:
            self._state_wait_time += dt_eff
            if lead_base is None or lead_base.gap > 45.0 or rem_route <= 14.0:
                self.state = ComplexOvertakeState.CRUISE_FOLLOW
                self._gap_stable_time = 0.0
                self._state_wait_time = 0.0
            else:
                left_ok = (
                    lane_match.left_crossable
                    if (lane_match is not None and lane_match.projection.distance <= 2.5)
                    else True
                )
                adaptive_path: ReferencePath | None = None
                adaptive_s = 0.0
                if left_ok and left_gap.is_safe and lead_base.gap >= 16.0:
                    self._gap_stable_time += dt_eff
                elif left_ok and (
                    (lead_base.lead_speed < 1.5 and lead_base.gap < 20.0)
                    or self._state_wait_time >= 1.2
                ):
                    adaptive_path, adaptive_s = self._adaptive_gap_and_path(
                        projected_cur=projected_base,
                        direction=+1,
                        target_offset_d=self._lane_width,
                        ego_base_s=ego_base_s,
                        ego_base_d=ego_base_d,
                        rem_route=rem_route,
                        speed=speed,
                        ego_len=ego_len,
                        ego_w=ego_w,
                        obstacles=msg.obstacles,
                        ego_x=ego_x,
                        ego_y=ego_y,
                    )
                    if adaptive_path is not None:
                        self._gap_stable_time += dt_eff
                    else:
                        self._gap_stable_time = 0.0
                else:
                    self._gap_stable_time = 0.0

                if self._gap_stable_time >= 0.15:
                    self._target_offset_d = self._lane_width
                    if adaptive_path is not None:
                        s_trans = adaptive_s
                        self.active_path = adaptive_path
                    else:
                        nom_s = max(11.0, min(26.0, max(speed, 4.0) * 2.3, max(10.0, 0.45 * rem_route)))
                        if lead_base.gap < 16.0:
                            cand_p, cand_s = self._adaptive_gap_and_path(
                                projected_cur=projected_base,
                                direction=+1,
                                target_offset_d=self._target_offset_d,
                                ego_base_s=ego_base_s,
                                ego_base_d=ego_base_d,
                                rem_route=rem_route,
                                speed=speed,
                                ego_len=ego_len,
                                ego_w=ego_w,
                                obstacles=msg.obstacles,
                                ego_x=ego_x,
                                ego_y=ego_y,
                            )
                            if cand_p is not None:
                                s_trans = cand_s
                                self.active_path = cand_p
                            else:
                                s_trans = nom_s
                                self.active_path = _FastReferencePath.from_reference_path(
                                    generate_lateral_offset_path(
                                        base_path=self.base_path,
                                        s_start=ego_base_s,
                                        s_transition=s_trans,
                                        target_d=self._target_offset_d,
                                        start_d=ego_base_d,
                                        s_hold=max(rem_route, 60.0),
                                        s_return=None,
                                        lane_match=None,
                                    )
                                )
                        else:
                            s_trans = nom_s
                            self.active_path = _FastReferencePath.from_reference_path(
                                generate_lateral_offset_path(
                                    base_path=self.base_path,
                                    s_start=ego_base_s,
                                    s_transition=s_trans,
                                    target_d=self._target_offset_d,
                                    start_d=ego_base_d,
                                    s_hold=max(rem_route, 60.0),
                                    s_return=None,
                                    lane_match=None,
                                )
                            )
                    self._planned_s_trans = s_trans
                    self._lc_end_s = ego_base_s + s_trans
                    self._gap_stable_time = 0.0
                    self._state_wait_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.CHANGE_LEFT
                    logger.info(
                        "ContinuousComplexOvertake: WAIT_LEFT_GAP -> CHANGE_LEFT (target_d=%.2f, s_trans=%.1f, adaptive=%s)",
                        self._target_offset_d,
                        s_trans,
                        adaptive_path is not None,
                    )

        elif self.state == ComplexOvertakeState.CHANGE_LEFT:
            # A parked car behind us does not close on the car. Avoid
            # aborting an already checked S-curve solely due to bumper overlap.
            moving_conflict = any(
                abs(p.d - self._lane_width) <= 0.55 * self._lane_width
                and (abs(p.lon_speed) >= 0.6 or p.is_vulnerable)
                and -30.0 < p.rel_s < 35.0 for p in projected_base
            )
            if (ego_base_d < 0.35 * self._lane_width and not left_gap.is_safe and left_gap.min_ttc < 2.0
                    and (moving_conflict or left_gap.front_gap < 2.2)):
                self._target_offset_d = 0.0
                self._abort_to_original_lane(ego_base_s, ego_base_d, rem_route, speed)
                if self.active_path is not None:
                    self.active_path = _FastReferencePath.from_reference_path(self.active_path)
                self._planned_s_trans = max(8.0, self._lc_end_s - ego_base_s)
                logger.info("ContinuousComplexOvertake: CHANGE_LEFT -> ABORT RETURN_RIGHT")
            elif abs(ego_base_d - self._target_offset_d) < 0.45 or ego_base_s >= self._lc_end_s + 2.0:
                self.state = ComplexOvertakeState.PASSING
                self._gap_stable_time = 0.0
                self._state_wait_time = 0.0
                logger.info(
                    "ContinuousComplexOvertake: CHANGE_LEFT -> PASSING (d=%.2f, rem=%.1f)",
                    ego_base_d,
                    rem_route,
                )

        elif self.state == ComplexOvertakeState.PASSING:
            self._state_wait_time += dt_eff
            active_ref = self.active_path if self.active_path is not None else self.base_path
            proj_active = active_ref.project(ego_x, ego_y)
            projected_active = project_obstacles(
                msg.obstacles,
                path=active_ref,
                ego_s=proj_active.s,
                ego_speed=speed,
                ego_length=ego_len,
            )
            lead_in_passing = find_lead_vehicle(
                projected_active,
                ego_speed=speed,
                ego_length=ego_len,
                cfg=self.config.perception,
            )
            # In 3-lane dense traffic, shift into 2nd left lane first if blocked & crossable
            if (
                self._target_offset_d < 1.5 * self._lane_width
                and lead_in_passing is not None
                and lead_in_passing.gap < 20.0
                and lead_in_passing.lead_speed < v_cruise_nom - 1.5
                and rem_route > 30.0
                and lane_match is not None
                and lane_match.left_crossable
            ):
                left2_gap = check_adjacent_lane_gap(
                    projected_active,
                    direction=+1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=ego_len,
                    cfg=self.config.perception,
                )
                l2_path: ReferencePath | None = None
                l2_s = 0.0
                if left2_gap.is_safe:
                    l2_s = max(11.0, min(24.0, max(speed, 4.0) * 2.2))
                    l2_path = _FastReferencePath.from_reference_path(
                        generate_lateral_offset_path(
                            base_path=self.base_path,
                            s_start=ego_base_s,
                            s_transition=l2_s,
                            target_d=2.0 * self._lane_width,
                            start_d=ego_base_d,
                            s_hold=max(rem_route, 60.0),
                            s_return=None,
                            lane_match=None,
                        )
                    )
                elif lead_in_passing.lead_speed < 1.5:
                    l2_path, l2_s = self._adaptive_gap_and_path(
                        projected_cur=projected_active,
                        direction=+1,
                        target_offset_d=2.0 * self._lane_width,
                        ego_base_s=ego_base_s,
                        ego_base_d=ego_base_d,
                        rem_route=rem_route,
                        speed=speed,
                        ego_len=ego_len,
                        ego_w=ego_w,
                        obstacles=msg.obstacles,
                        ego_x=ego_x,
                        ego_y=ego_y,
                    )
                if l2_path is not None:
                    self._target_offset_d = 2.0 * self._lane_width
                    self.active_path = l2_path
                    self._planned_s_trans = l2_s
                    self._lc_end_s = ego_base_s + l2_s
                    self._gap_stable_time = 0.0
                    self._state_wait_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.CHANGE_LEFT
                    logger.info(
                        "ContinuousComplexOvertake: PASSING -> CHANGE_LEFT (2nd left lane, target_d=%.2f, s=%.1f)",
                        self._target_offset_d,
                        l2_s,
                    )

            if self.state == ComplexOvertakeState.PASSING:
                right_gap = check_adjacent_lane_gap(
                    projected_active,
                    direction=-1,
                    ego_speed=speed,
                    lane_width=self._lane_width,
                    ego_length=ego_len,
                    cfg=self.config.perception,
                )
                right_ok = (
                    lane_match.right_crossable
                    if (lane_match is not None and lane_match.projection.distance <= 2.5)
                    else True
                )
                next_d = max(0.0, self._target_offset_d - self._lane_width)
                blocked_in_passing = (
                    lead_in_passing is not None
                    and lead_in_passing.gap < 26.0
                    and lead_in_passing.lead_speed < 1.5
                )

                # Standard clean return check first; adaptive staggered-obstacle check when blocked or near end
                orig_lane_clear_ahead = right_gap.front_gap >= 10.0 or rem_route < 35.0 or blocked_in_passing
                adaptive_ret_path: ReferencePath | None = None
                adaptive_ret_s = 0.0
                if right_ok and right_gap.is_safe and orig_lane_clear_ahead:
                    self._gap_stable_time += dt_eff
                elif right_ok and (blocked_in_passing or rem_route < 36.0 or self._state_wait_time >= 1.2):
                    adaptive_ret_path, adaptive_ret_s = self._adaptive_gap_and_path(
                        projected_cur=projected_active,
                        direction=-1,
                        target_offset_d=next_d,
                        ego_base_s=ego_base_s,
                        ego_base_d=ego_base_d,
                        rem_route=rem_route,
                        speed=speed,
                        ego_len=ego_len,
                        ego_w=ego_w,
                        obstacles=msg.obstacles,
                        ego_x=ego_x,
                        ego_y=ego_y,
                    )
                    if adaptive_ret_path is not None:
                        self._gap_stable_time += dt_eff
                    else:
                        self._gap_stable_time = 0.0
                else:
                    self._gap_stable_time = 0.0

                urgent_return = rem_route < 22.0 and right_gap.front_gap > 2.5 and right_gap.rear_gap > 2.0
                confirm_req = 0.10 if blocked_in_passing else 0.20
                trigger_return = (
                    self._gap_stable_time >= confirm_req
                    or (rem_route < 32.0 and right_ok and right_gap.is_safe)
                    or (urgent_return and right_ok)
                )
                if trigger_return:
                    ret_path: ReferencePath | None = adaptive_ret_path
                    s_ret = adaptive_ret_s
                    if ret_path is None:
                        # Even on strict right_gap pass, verify OBB clearance against any close passing-lane lead
                        if lead_in_passing is not None and lead_in_passing.gap < 18.0:
                            ret_path, s_ret = self._adaptive_gap_and_path(
                                projected_cur=projected_active,
                                direction=-1,
                                target_offset_d=next_d,
                                ego_base_s=ego_base_s,
                                ego_base_d=ego_base_d,
                                rem_route=rem_route,
                                speed=speed,
                                ego_len=ego_len,
                                ego_w=ego_w,
                                obstacles=msg.obstacles,
                                ego_x=ego_x,
                                ego_y=ego_y,
                            )
                        if ret_path is None:
                            s_ret = max(10.0, min(24.0, max(speed, 4.0) * 2.2, max(8.0, 0.70 * rem_route)))
                            ret_path = _FastReferencePath.from_reference_path(
                                generate_lateral_offset_path(
                                    base_path=self.base_path,
                                    s_start=ego_base_s,
                                    s_transition=s_ret,
                                    target_d=next_d,
                                    start_d=ego_base_d,
                                    s_hold=max(rem_route, 60.0),
                                    s_return=None,
                                    lane_match=None,
                                )
                            )
                    self._target_offset_d = next_d
                    self.active_path = ret_path
                    self._planned_s_trans = s_ret
                    self._lc_end_s = ego_base_s + s_ret
                    self._gap_stable_time = 0.0
                    self._state_wait_time = 0.0
                    self.lat_ctrl.reset(keep_calibration=True)
                    self.state = ComplexOvertakeState.RETURN_RIGHT
                    logger.info(
                        "ContinuousComplexOvertake: PASSING -> RETURN_RIGHT (next_d=%.2f, s_ret=%.1f, rem=%.1f, blocked=%s, rear=%.1f)",
                        next_d,
                        s_ret,
                        rem_route,
                        blocked_in_passing,
                        right_gap.rear_gap,
                    )

        elif self.state == ComplexOvertakeState.RETURN_RIGHT:
            if abs(ego_base_d - self._target_offset_d) < 0.40 or ego_base_s >= self._lc_end_s + 2.0:
                if self._target_offset_d > 0.5:
                    self.state = ComplexOvertakeState.PASSING
                    self._gap_stable_time = 0.0
                    self._state_wait_time = 0.0
                else:
                    self.active_path = self.base_path
                    self.lat_ctrl.reset(keep_calibration=True)
                    self._cooldown_sec = 1.5
                    self.state = ComplexOvertakeState.CRUISE_FOLLOW
                    self._state_wait_time = 0.0
                    logger.info("ContinuousComplexOvertake: RETURN_RIGHT -> CRUISE_FOLLOW (d=%.2f)", ego_base_d)

        track_path = self.active_path if self.active_path is not None else self.base_path
        guard_match = (
            lane_match
            if self.state in (ComplexOvertakeState.CRUISE_FOLLOW, ComplexOvertakeState.WAIT_LEFT_GAP, ComplexOvertakeState.PASSING)
            else None
        )

        lat_out = self.lat_ctrl.compute(
            ego_x=ego_x,
            ego_y=ego_y,
            ego_yaw_rad=ego_yaw,
            speed=speed,
            path=track_path,
            dt=dt,
            lane_match=guard_match,
        )
        ego_s = lat_out.path_s

        max_curv = track_path.max_abs_curvature_ahead(ego_s, min(ego_s + 26.0, track_path.total_length))
        _, _, _, _, _, path_slope = track_path.sample_at_s(ego_s)

        projected_track = project_obstacles(
            msg.obstacles,
            path=track_path,
            ego_s=ego_s,
            ego_speed=speed,
            ego_length=ego_len,
        )
        lead_lat_margin = (
            1.15
            if self.state in (ComplexOvertakeState.CHANGE_LEFT, ComplexOvertakeState.RETURN_RIGHT)
            else None
        )
        lead_track = find_lead_vehicle(
            projected_track,
            ego_speed=speed,
            ego_length=ego_len,
            cfg=self.config.perception,
            lateral_margin=lead_lat_margin,
        )
        vrus = find_vulnerable_road_users(projected_track, cfg=self.config.perception)
        stop_dist = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.5) if vrus else None

        speed_lim = v_cap
        if self.state in (ComplexOvertakeState.CHANGE_LEFT, ComplexOvertakeState.RETURN_RIGHT) and self._planned_s_trans < 11.5:
            speed_lim = min(speed_lim, 5.5)

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=speed_lim,
            max_abs_curvature=max_curv,
            lead_distance=lead_track.gap if lead_track is not None else None,
            lead_speed=lead_track.lead_speed if lead_track is not None else None,
            stop_distance=stop_dist,
            slope_rad=path_slope,
            steering_cmd=lat_out.steering,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )

        left_blinker = self.state in (ComplexOvertakeState.WAIT_LEFT_GAP, ComplexOvertakeState.CHANGE_LEFT)
        right_blinker = self.state == ComplexOvertakeState.RETURN_RIGHT
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
            left_blinker_on=left_blinker,
            right_blinker_on=right_blinker,
        )


# Ordered from MOST SPECIFIC to MOST GENERAL so compound names always match the exact controller!
_ELEMENT_MATCH_RULES: tuple[tuple[tuple[str, ...], Type[BaseSceneController]], ...] = (
    # Special continuous-only & compound slope / parking / intersection names first
    (("上下坡跟车", "slope_follow", "slopefollow"), SlopeFollowStopController),
    (("斜坡泊车", "slope_bay", "slopebay", "e24"), SlopeBayParkingController),
    (("上下坡驻车", "上下坡", "slope_park", "slopepark", "e16"), SlopeParkingController),
    (("绿灯禁行", "green_no_entry", "greennoentry", "e25"), GreenNoEntryController),
    (("无保护左转", "unprotected_left", "e19"), UnprotectedLeftController),
    (("有行人右转", "行人右转", "pedestrian_right", "e20"), PedestrianRightController),
    (("异形车道泊车", "异形泊车", "irregular_park", "e23"), IrregularParkingController),
    (("垂直车道泊车", "垂直泊车", "vertical_park", "e21"), VerticalParkingController),
    (("平行车道泊车", "平行泊车", "侧方泊车", "parallel_park", "e22"), ParallelParkingController),
    (("复杂路况超车", "复杂超车", "complex_overtake", "e15"), ComplexOvertakeController),
    (("左侧车道超车", "左侧超车", "left_overtake", "e14"), LeftOvertakeController),
    (("车辆紧急停止", "紧急停止", "急停", "emergency_stop", "e04"), EmergencyStopController),
    (("连续环形转弯", "环形转弯", "circular_turn", "e08"), CircularTurnController),
    (("连续转弯", "continuous_turn", "e07"), ContinuousTurnController),
    (("直角转弯", "right_angle", "e05"), RightAngleTurnController),
    (("u型弯", "u_turn", "uturn", "掉头", "e06"), UTurnController),
    (("丁字路口", "t_junction", "tjunction", "e17"), TJunctionController),
    (("十字路口", "crossroad", "e18"), CrossroadController),
    (("环岛", "roundabout", "e13"), RoundaboutController),
    (("辅路", "auxiliary", "e12"), AuxiliaryRoadController),
    (("匝道", "ramp", "e10"), RampController),
    (("车辆汇入", "汇入", "merge_in", "e26"), MergeInController),
    (("车辆切出", "切出", "局部路径规划", "cut_out", "e27"), CutOutController),
    (("车辆变道", "变道", "lane_change", "e11"), LaneChangeController),
    (("限速行驶", "限速", "speed_limit", "e09"), SpeedLimitController),
    (("车辆跟随", "跟车", "follow", "e03"), FollowController),
    (("车辆停止", "定点停止", "stop", "e02"), StopController),
    (("车辆直行", "直行", "straight", "e01"), StraightController),
)

# Continuous-mode subclass overrides (all are subclasses of their element controller so isinstance() holds!)
_CONTINUOUS_OVERRIDES: dict[Type[BaseSceneController], Type[BaseSceneController]] = {
    ContinuousTurnController: ContinuousContinuousTurnController,
    CircularTurnController: ContinuousCircularTurnController,
    ComplexOvertakeController: ContinuousComplexOvertakeController,
    CrossroadController: ContinuousCrossroadController,
    LaneChangeController: ContinuousLaneChangeController,
    EmergencyStopController: ContinuousEmergencyStopController,
}

_PARKING_ELEMENT_CLASSES = (
    VerticalParkingController,
    ParallelParkingController,
    IrregularParkingController,
    SlopeBayParkingController,
)

_OVERTAKE_ELEMENT_CLASSES = (
    LeftOvertakeController,
    ComplexOvertakeController,
)

_TRAFFIC_LIGHT_ELEMENT_CLASSES = (
    CrossroadController,
    GreenNoEntryController,
    UnprotectedLeftController,
    PedestrianRightController,
)


def resolve_element_controller_cls(sub_scene_name: str) -> Type[BaseSceneController]:
    """Resolve a MetaCar `sub_scene_name` (Chinese or English) to its matching element controller class."""
    norm = (sub_scene_name or "").strip().lower().replace(" ", "")
    for keywords, cls in _ELEMENT_MATCH_RULES:
        for kw in keywords:
            if kw in norm:
                return cls
    logger.warning("Unknown continuous sub_scene_name='%s'; falling back to StraightController.", sub_scene_name)
    return StraightController


def _get_lon_ctrl(ctrl: BaseSceneController | None) -> LongitudinalController | None:
    if ctrl is None:
        return None
    for attr in ("lon_ctrl", "lon"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LongitudinalController):
            return val
    return None


def _get_parking_lon_ctrl(ctrl: BaseSceneController | None) -> LongitudinalController | None:
    if ctrl is None:
        return None
    parking = getattr(ctrl, "parking", None)
    if parking is None:
        return None
    for pattr in ("lon_ctrl", "lon"):
        val = getattr(parking, pattr, None)
        if isinstance(val, LongitudinalController):
            return val
    return None


def _get_lat_ctrl(ctrl: BaseSceneController | None) -> LateralController | None:
    if ctrl is None:
        return None
    for attr in ("lat_ctrl", "lat"):
        val = getattr(ctrl, attr, None)
        if isinstance(val, LateralController):
            return val
    return None


def _upgrade_lon_ctrl_to_robust(ctrl: BaseSceneController) -> None:
    """Upgrade a sub-scene controller's LongitudinalController(s) to _TelemetryAwareRobustLon."""
    lat_ref = _get_lat_ctrl(ctrl)
    for attr in ("lon_ctrl", "lon"):
        cur = getattr(ctrl, attr, None)
        if isinstance(cur, LongitudinalController):
            if not isinstance(cur, _TelemetryAwareRobustLon):
                rob = _TelemetryAwareRobustLon(cur.vcfg, cur.cfg)
                rob.copy_full_state_from(cur)
                rob.attach_lateral_ref(lat_ref)
                setattr(ctrl, attr, rob)
            else:
                cur.attach_lateral_ref(lat_ref)

    parking = getattr(ctrl, "parking", None)
    if parking is not None:
        p_lat = getattr(parking, "lat", None)
        if not isinstance(p_lat, LateralController):
            p_lat = None
        for pattr in ("lon_ctrl", "lon"):
            pcur = getattr(parking, pattr, None)
            if isinstance(pcur, LongitudinalController):
                if not isinstance(pcur, _TelemetryAwareRobustLon):
                    prob = _TelemetryAwareRobustLon(pcur.vcfg, pcur.cfg)
                    prob.copy_full_state_from(pcur)
                    prob.attach_lateral_ref(p_lat)
                    setattr(parking, pattr, prob)
                else:
                    pcur.attach_lateral_ref(p_lat)


def _transfer_plant_and_calibration(
    old_ctrl: BaseSceneController | None,
    new_ctrl: BaseSceneController,
    is_restart: bool = False,
    ego_speed: float | None = None,
    actual_gear: GearMode | None = None,
) -> str:
    """Transfer learned plant ID & calibration across sub-scenes or clean restarts.

    - Flying sub-scene handoff (`is_restart=False`, moving in DRIVE): transfers FULL TC/ABS/STM/gear/velocity
      state and full lateral yaw + steering continuity.
    - Parked / stopped handoff (e.g., `上下坡驻车 -> 丁字路口通行` where MetaCar locked `PARKING` gear,
      physically resetting the transmission back to 1st gear): preserves plant ID & lateral yaw convention
      while explicitly resetting gear/STM memory via `reset_for_parked_relaunch()` so 2nd-gear slope FF
      never slams 1st gear!
    - True restart/respawn (`is_restart=True`): preserves ONLY learned plant ID and lateral yaw convention.
    """
    old_lon = _get_lon_ctrl(old_ctrl)
    new_lon = _get_lon_ctrl(new_ctrl)
    parked_handoff = (
        not is_restart
        and (
            actual_gear == GearMode.PARKING
            or (
                old_lon is not None
                and (
                    getattr(old_lon, "_saw_cmd_parking", False)
                    or (
                        old_lon.state == LongitudinalState.HOLD
                        and float(getattr(old_lon, "_prev_brake", 0.0)) >= 0.50
                        and (ego_speed is None or abs(ego_speed) < 0.30)
                    )
                )
            )
        )
    )
    reset_dynamic = is_restart or parked_handoff

    if old_lon is not None and new_lon is not None:
        if reset_dynamic:
            new_lon.copy_plant_identification_from(old_lon)
            if isinstance(new_lon, _TelemetryAwareRobustLon):
                new_lon.reset_for_parked_relaunch()
        elif isinstance(new_lon, RobustLongitudinalController):
            new_lon.copy_full_state_from(old_lon)
        else:
            new_lon.copy_plant_identification_from(old_lon)
            for attr in (
                "_in_high_gear",
                "_ever_in_high_gear",
                "_prev_speed",
                "_prev_throttle",
                "_prev_brake",
                "_estimated_accel",
                "_inst_accel",
                "_prev_inst_accel",
                "_accel_throttle_cmd",
            ):
                if hasattr(old_lon, attr) and hasattr(new_lon, attr):
                    setattr(new_lon, attr, getattr(old_lon, attr))
    elif new_lon is not None and parked_handoff and isinstance(new_lon, _TelemetryAwareRobustLon):
        new_lon.reset_for_parked_relaunch()

    # Also propagate plant-ID to ParkingController's internal lon_ctrl if present
    plon = _get_parking_lon_ctrl(new_ctrl)
    if old_lon is not None and plon is not None:
        if reset_dynamic:
            plon.copy_plant_identification_from(old_lon)
            if isinstance(plon, _TelemetryAwareRobustLon):
                plon.reset_for_parked_relaunch()
        elif isinstance(plon, RobustLongitudinalController):
            plon.copy_full_state_from(old_lon)
        else:
            plon.copy_plant_identification_from(old_lon)

    old_lat = _get_lat_ctrl(old_ctrl)
    new_lat = _get_lat_ctrl(new_ctrl)
    if old_lat is not None and new_lat is not None:
        yaw_attrs = ("_yaw_sign", "_yaw_offset", "_yaw_sign_locked", "_yaw_offset_initialized")
        for attr in yaw_attrs:
            if hasattr(old_lat, attr) and hasattr(new_lat, attr):
                setattr(new_lat, attr, getattr(old_lat, attr))
        if not reset_dynamic:
            for attr in ("_prev_steering", "_filtered_steer"):
                if hasattr(old_lat, attr) and hasattr(new_lat, attr):
                    setattr(new_lat, attr, getattr(old_lat, attr))

    if is_restart:
        return "plant_id_only_restart"
    if parked_handoff:
        if (isinstance(old_ctrl, SlopeParkingController) and isinstance(new_ctrl, TJunctionController)
                and isinstance(new_lon, _TelemetryAwareRobustLon)):
            new_lon._hill_exit = True
        return "parked_relaunch_reset"
    return "full_TC_ABS_STM_transferred"


class ContinuousSceneController(BaseSceneController):
    """Unified controller for Continuous Scenarios 1~5 dispatching dynamically to e01~e27."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__(config or CoreConfig())
        self._active_name: str = ""
        self._active_ctrl: BaseSceneController | None = None
        self._prev_ego_xy: tuple[float, float] | None = None
        self._prev_speed: float | None = None
        self._prev_actual_gear: GearMode | None = None
        self._prev_used_time: float | None = None
        self._prev_steer_out: float = 0.0

        # Spatial indexing & route slicing state
        self._road_index: _SpatialRoadIndex | None = None
        self._spatial_proxy: _SpatialStaticDataProxy | None = None
        self._global_route_pts: np.ndarray | None = None
        self._global_route_s: np.ndarray | None = None
        self._global_route_ref: ReferencePath | None = None
        self._route_idx_cursor: int | None = None
        self._active_slice_end_s: float | None = None
        self._active_slice_target_end_xy: tuple[float, float] | None = None

        # Continuous-level speed limit & actuator pipeline lag supervision
        self._observed_sign_limit: float | None = None
        self._cmd_history: deque[tuple[float, float, float]] = deque(maxlen=6)
        self._prev_cmd_throttle: float = 0.0
        self._prev_cmd_brake: float = 0.0
        self._lag_streak: int = 0
        self._lag_events: int = 0
        self._lag_warn_cooldown: int = 0

        # Frame-step timing & road-filtering diagnostics
        self._step_count: int = 0
        self._step_ms_sum: float = 0.0
        self._step_ms_max: float = 0.0
        self._nearby_roads_sum: int = 0
        self._nearby_roads_max: int = 0

    @property
    def active_controller(self) -> BaseSceneController | None:
        return self._active_ctrl

    @property
    def active_sub_scene(self) -> str:
        return self._active_name

    @property
    def spatial_proxy(self) -> _SpatialStaticDataProxy | None:
        return self._spatial_proxy

    def _find_sub_scene_info(
        self,
        sub_scene_name: str,
        ref_xy: tuple[float, float] | None = None,
    ):
        if self.static_data is None or not self.static_data.sub_scenes:
            return None
        matches = [s for s in self.static_data.sub_scenes if s.name == sub_scene_name]
        if not matches:
            return None
        if len(matches) == 1 or ref_xy is None:
            return matches[0]
        rx, ry = ref_xy
        return min(
            matches,
            key=lambda s: math.hypot(float(s.start_point.x) - rx, float(s.start_point.y) - ry)
            if s.start_point is not None
            else float("inf"),
        )

    def _select_sub_scene_route(
        self,
        sub_scene_name: str,
        ctrl_cls: Type[BaseSceneController],
        ego_xy: tuple[float, float] | None = None,
        end_xy: tuple[float, float] | None = None,
        is_restart: bool = False,
    ) -> tuple[list, float | None, tuple[float, float] | None]:
        """Slice long global StaticRoute to the active sub-scene window when endpoints match cleanly."""
        if self.static_data is None or not self.static_data.route:
            return [], None, None
        full_route = self.static_data.route
        if (
            len(full_route) <= 300
            or self._global_route_pts is None
            or self._global_route_s is None
            or self._global_route_ref is None
        ):
            return full_route, None, None

        sub_info = self._find_sub_scene_info(sub_scene_name, ref_xy=ego_xy)
        start_xy = ego_xy
        if start_xy is None and sub_info is not None and sub_info.start_point is not None:
            start_xy = (float(sub_info.start_point.x), float(sub_info.start_point.y))
        target_end_xy = end_xy
        if target_end_xy is None and sub_info is not None and sub_info.end_point is not None:
            target_end_xy = (float(sub_info.end_point.x), float(sub_info.end_point.y))

        if start_xy is None or target_end_xy is None:
            return full_route, None, None

        # Project start_xy monotonically (or globally on restart / big deviation)
        if not is_restart and self._route_idx_cursor is not None:
            start_proj = self._global_route_ref.project(
                start_xy[0], start_xy[1], hint_index=self._route_idx_cursor, search_window=250
            )
            if start_proj.distance > 25.0:
                start_proj = self._global_route_ref.project(start_xy[0], start_xy[1])
        else:
            start_proj = self._global_route_ref.project(start_xy[0], start_xy[1])

        if start_proj.distance > 25.0:
            return full_route, None, None

        # Find end_xy strictly downstream of start_proj.index along the global route.
        # On looped/self-crossing maps (e.g. Continuous Scene 4/5), take the FIRST pass within
        # 15 m after at least 15 m of travel so a later return crossing 2 km away is never chosen.
        i_start = int(start_proj.index)
        xy_fwd = self._global_route_pts[i_start:, :2]
        if len(xy_fwd) < 4:
            return full_route, None, None
        d2_end = (xy_fwd[:, 0] - target_end_xy[0]) ** 2 + (xy_fwd[:, 1] - target_end_xy[1]) ** 2
        s_start = float(start_proj.s)
        s_fwd = self._global_route_s[i_start:] - s_start

        near_hits = np.flatnonzero((d2_end <= 15.0 * 15.0) & (s_fwd >= 15.0))
        if len(near_hits) > 0:
            run_start = int(near_hits[0])
            run_end = run_start + 1
            while run_end < len(d2_end) and float(d2_end[run_end]) <= 20.0 * 20.0:
                run_end += 1
            rel_end = run_start + int(np.argmin(d2_end[run_start:run_end]))
        else:
            rel_end = int(np.argmin(d2_end))

        end_dist = math.sqrt(float(d2_end[rel_end]))
        idx_end = i_start + rel_end
        if end_dist > 25.0 or idx_end <= i_start + 2:
            return full_route, None, None

        s_end = float(self._global_route_s[idx_end])
        if s_end - s_start < 15.0:
            return full_route, None, None

        is_overtake = issubclass(ctrl_cls, _OVERTAKE_ELEMENT_CLASSES)
        lead_m = 30.0
        tail_m = 4.0 if is_overtake else 80.0
        total_s = float(self._global_route_s[-1])
        s0 = max(0.0, s_start - lead_m)
        s1 = min(total_s, s_end + tail_m)

        i0 = max(0, int(np.searchsorted(self._global_route_s, s0, side="left")))
        i1 = min(len(full_route) - 1, int(np.searchsorted(self._global_route_s, s1, side="right")))
        if i1 - i0 < 5:
            return full_route, None, None

        self._route_idx_cursor = i_start
        return full_route[i0 : i1 + 1], s1, target_end_xy

    def _activate_sub_scene(
        self,
        sub_scene_name: str,
        reason: str = "switch",
        is_restart: bool = False,
        ego_xy: tuple[float, float] | None = None,
        end_xy: tuple[float, float] | None = None,
        tl_road_ids: tuple[str, ...] = (),
        ego_speed: float | None = None,
        actual_gear: GearMode | None = None,
    ) -> None:
        base_cls = resolve_element_controller_cls(sub_scene_name)
        eff_cls = _CONTINUOUS_OVERRIDES.get(base_cls, base_cls)
        new_ctrl = eff_cls()
        _upgrade_lon_ctrl_to_robust(new_ctrl)

        is_parking_ctrl = issubclass(eff_cls, _PARKING_ELEMENT_CLASSES)
        is_tl_ctrl = issubclass(eff_cls, _TRAFFIC_LIGHT_ELEMENT_CLASSES)
        use_compact = not is_parking_ctrl
        need_end_roads = is_parking_ctrl or issubclass(eff_cls, LaneChangeController)

        init_sd: Any = self.static_data
        if self._spatial_proxy is not None:
            ref_xy = ego_xy if ego_xy is not None else self._prev_ego_xy
            sub_info = self._find_sub_scene_info(sub_scene_name, ref_xy=ref_xy)
            if ref_xy is None:
                if sub_info is not None and sub_info.start_point is not None:
                    ref_xy = (float(sub_info.start_point.x), float(sub_info.start_point.y))
                elif self.static_data is not None and self.static_data.route:
                    p0 = self.static_data.route[0]
                    ref_xy = (float(p0.x), float(p0.y))

            tgt_end = end_xy
            if tgt_end is None and sub_info is not None and sub_info.end_point is not None:
                tgt_end = (float(sub_info.end_point.x), float(sub_info.end_point.y))

            route_slice, slice_end_s, slice_tgt_end = self._select_sub_scene_route(
                sub_scene_name=sub_scene_name,
                ctrl_cls=eff_cls,
                ego_xy=ref_xy,
                end_xy=tgt_end,
                is_restart=is_restart,
            )
            self._spatial_proxy.set_route(route_slice)
            self._active_slice_end_s = slice_end_s
            self._active_slice_target_end_xy = slice_tgt_end

            if ref_xy is not None:
                extra_pts = (tgt_end,) if (tgt_end is not None and need_end_roads) else ()
                req_tl = tl_road_ids if is_tl_ctrl else ()
                self._spatial_proxy.update_roads(
                    ref_xy[0],
                    ref_xy[1],
                    extra_points=extra_pts,
                    required_road_ids=req_tl,
                    use_compact=use_compact,
                    force=True,
                )
            init_sd = self._spatial_proxy

        if init_sd is not None:
            new_ctrl.on_start(init_sd)
            _upgrade_lon_ctrl_to_robust(new_ctrl)
            _wrap_controller_paths(new_ctrl)

        eff_speed = ego_speed if ego_speed is not None else self._prev_speed
        eff_gear = actual_gear if actual_gear is not None else self._prev_actual_gear
        transfer_tag = _transfer_plant_and_calibration(
            self._active_ctrl,
            new_ctrl,
            is_restart=is_restart,
            ego_speed=eff_speed,
            actual_gear=eff_gear,
        )
        logger.info(
            "ContinuousDispatcher [%s]: '%s' -> %s (%s, route_pts=%d, nearby_roads=%d/%d)",
            reason,
            sub_scene_name,
            eff_cls.__name__,
            transfer_tag,
            len(self._spatial_proxy.route) if self._spatial_proxy is not None else 0,
            len(self._spatial_proxy.roads) if self._spatial_proxy is not None else 0,
            self._road_index.total_roads if self._road_index is not None else 0,
        )
        self._active_name = sub_scene_name
        self._active_ctrl = new_ctrl
        self._observed_sign_limit = None
        # Reset per-sub-scene used_time tracker so switching to a new sub-scene whose timer starts at 0.0
        # never falsely triggers `[auto_restart_detected]` on frame 0!
        self._prev_used_time = None
        if is_restart or transfer_tag == "parked_relaunch_reset":
            self._prev_steer_out = 0.0
            self._prev_cmd_throttle = 0.0
            self._prev_cmd_brake = 0.0
            self._cmd_history.clear()
            self._lag_streak = 0

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._active_name = ""
        self._active_ctrl = None
        self._prev_ego_xy = None
        self._prev_speed = None
        self._prev_actual_gear = None
        self._prev_used_time = None
        self._prev_steer_out = 0.0
        self._route_idx_cursor = None
        self._active_slice_end_s = None
        self._active_slice_target_end_xy = None
        self._observed_sign_limit = None
        self._cmd_history.clear()
        self._prev_cmd_throttle = 0.0
        self._prev_cmd_brake = 0.0
        self._lag_streak = 0
        self._lag_events = 0
        self._lag_warn_cooldown = 0
        self._step_count = 0
        self._step_ms_sum = 0.0
        self._step_ms_max = 0.0
        self._nearby_roads_sum = 0
        self._nearby_roads_max = 0

        t0 = time.perf_counter()
        self._road_index = _SpatialRoadIndex(static_data.roads or [], cell_size=40.0)
        self._spatial_proxy = _SpatialStaticDataProxy(
            static_data,
            self._road_index,
            query_radius=24.0,
            refresh_dist=5.0,
        )

        if static_data.route and len(static_data.route) >= 2:
            pts = points_to_array(static_data.route)
            cum_s = compute_cumulative_s(pts)
            zeros = np.zeros(len(pts), dtype=np.float64)
            self._global_route_pts = pts
            self._global_route_s = cum_s
            self._global_route_ref = _FastReferencePath(pts, cum_s, zeros, zeros, zeros)
        else:
            self._global_route_pts = None
            self._global_route_s = None
            self._global_route_ref = None

        init_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "ContinuousScene spatial index ready in %.2f ms (roads=%d, route_pts=%d, sub_scenes=%d)",
            init_ms,
            self._road_index.total_roads,
            len(static_data.route or ()),
            len(static_data.sub_scenes or ()),
        )

        if static_data.sub_scenes:
            first_name = static_data.sub_scenes[0].name
            logger.info(
                "ContinuousScene static sub_scenes (%d): %s",
                len(static_data.sub_scenes),
                [s.name for s in static_data.sub_scenes],
            )
            self._activate_sub_scene(first_name, reason="start")
        else:
            self._activate_sub_scene("车辆直行", reason="default")

    def on_sub_scene_change(self, old_name: str, new_name: str) -> None:
        if new_name and new_name != self._active_name:
            self._activate_sub_scene(new_name, reason=f"change:{old_name}->{new_name}")

    def _filter_msg_spatial(
        self,
        msg: SimCarMsg,
        ego_x: float,
        ego_y: float,
        end_xy: tuple[float, float] | None,
        is_parking: bool = False,
        is_tl_scene: bool = False,
    ) -> tuple[SimCarMsg | _FilteredMsgProxy, tuple[str, ...]]:
        """Filter distant/non-blocking obstacles & distant traffic-light groups (> 220 m) and extract nearby TL road IDs."""
        obs_list = msg.obstacles or []
        tl_groups = msg.traffic_light_groups or []

        # Collect ONLY nearby traffic light groups & their road IDs (never pull in 2 km away TL roads!)
        tl_road_ids_list: list[str] = []
        nearby_tl_groups = tl_groups
        if tl_groups:
            filt_groups = []
            for grp in tl_groups:
                lights = grp.traffic_lights or []
                near_grp = False
                for lt in lights:
                    if lt.position is not None:
                        d_lt = math.hypot(float(lt.position.x) - ego_x, float(lt.position.y) - ego_y)
                        if d_lt <= 220.0:
                            near_grp = True
                    else:
                        near_grp = True
                if near_grp:
                    filt_groups.append(grp)
                    for lt in lights:
                        if lt.road_id:
                            tl_road_ids_list.append(str(lt.road_id))
            nearby_tl_groups = filt_groups

        tl_road_ids = tuple(sorted(set(tl_road_ids_list)))

        if not obs_list and len(nearby_tl_groups) == len(tl_groups):
            return msg, tl_road_ids

        obs_r = 155.0 if is_tl_scene else 115.0
        obs_r2 = obs_r * obs_r
        end_slot_r2 = 40.0 * 40.0
        nearby_obs = []
        all_kept = True
        for obs in obs_list:
            otype = obs.type
            if otype in _ALWAYS_IGNORED_OBS_TYPES:
                all_kept = False
                continue
            if otype == ObstacleType.PARKING_SLOT and not is_parking:
                all_kept = False
                continue
            dx = float(obs.pos_x) - ego_x
            dy = float(obs.pos_y) - ego_y
            if dx * dx + dy * dy <= obs_r2:
                nearby_obs.append(obs)
                continue
            if is_parking and end_xy is not None and otype == ObstacleType.PARKING_SLOT:
                ex = float(obs.pos_x) - end_xy[0]
                ey = float(obs.pos_y) - end_xy[1]
                if ex * ex + ey * ey <= end_slot_r2:
                    nearby_obs.append(obs)
                    continue
            all_kept = False

        if all_kept and len(nearby_tl_groups) == len(tl_groups):
            return msg, tl_road_ids
        return _FilteredMsgProxy(msg, nearby_obs, nearby_tl_groups), tl_road_ids

    def _update_lag_detector(
        self,
        act_throttle: float | None,
        act_brake: float | None,
        act_steer: float | None,
        dt_eff: float,
    ) -> bool:
        """Detect sustained actuator pipeline lag (e.g., host stutter or queue pileup)."""
        if act_throttle is None or not self._cmd_history:
            return False

        recent_th = [c[0] for c in self._cmd_history]
        recent_st = [c[2] for c in self._cmd_history]
        th_lagging = (
            self._prev_cmd_throttle - act_throttle > 0.15
            and act_throttle < min(recent_th) - 0.10
        ) or (
            self._prev_cmd_throttle > 0.22
            and act_throttle < 0.02
            and len(self._cmd_history) >= 4
            and min(recent_th[-4:]) > 0.14
        )
        st_lagging = (
            act_steer is not None
            and len(self._cmd_history) >= 5
            and abs(self._prev_steer_out) > 0.22
            and (act_steer < min(recent_st) - 0.16 or act_steer > max(recent_st) + 0.16)
        )

        if th_lagging or st_lagging:
            self._lag_streak += 1
            if self._lag_streak == 4:
                self._lag_events += 1
            if self._lag_streak >= 4 and self._lag_warn_cooldown <= 0:
                logger.warning(
                    "ContinuousSceneController: sustained actuator pipeline lag detected "
                    "(streak=%d, prev_cmd_th=%.3f, act_th=%.3f, prev_cmd_st=%.3f, act_st=%s, dt=%.3f)",
                    self._lag_streak,
                    self._prev_cmd_throttle,
                    act_throttle,
                    self._prev_steer_out,
                    f"{act_steer:.3f}" if act_steer is not None else "-",
                    dt_eff,
                )
                self._lag_warn_cooldown = 30
        else:
            self._lag_streak = max(0, self._lag_streak - 2)

        if self._lag_warn_cooldown > 0:
            self._lag_warn_cooldown -= 1

        return self._lag_streak >= 4

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        t_step_start = time.perf_counter()

        pose = msg.pose_gnss
        ego_x = float(pose.pos_x)
        ego_y = float(pose.pos_y)
        ego_xy = (ego_x, ego_y)
        speed = float(msg.main_vehicle.speed)
        dt_eff = max(dt, 1e-3)

        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        actual_steer = float(msg.main_vehicle.steering) if msg.main_vehicle else None

        sub_name = msg.scene_status.sub_scene_name if msg.scene_status else ""
        used_t = float(msg.scene_status.used_time) if msg.scene_status else 0.0
        end_xy: tuple[float, float] | None = None
        if msg.scene_status is not None and msg.scene_status.end_point is not None:
            ep = msg.scene_status.end_point
            end_xy = (float(ep.x), float(ep.y))

        # 1. Spatially filter obstacles & traffic lights and determine required nearby TL road IDs
        next_cls = (
            resolve_element_controller_cls(sub_name)
            if sub_name
            else (type(self._active_ctrl) if self._active_ctrl is not None else StraightController)
        )
        is_parking_scene = issubclass(next_cls, _PARKING_ELEMENT_CLASSES)
        is_tl_scene = issubclass(next_cls, _TRAFFIC_LIGHT_ELEMENT_CLASSES)
        step_msg, tl_road_ids = self._filter_msg_spatial(
            msg,
            ego_x,
            ego_y,
            end_xy,
            is_parking=is_parking_scene,
            is_tl_scene=is_tl_scene,
        )

        # 2. Sub-scene sync check BEFORE restart check so a normal msg_sync switch never double-triggers restart
        switched_this_step = bool(sub_name and (self._active_ctrl is None or sub_name != self._active_name))
        if switched_this_step:
            self._activate_sub_scene(
                sub_name,
                reason="msg_sync",
                is_restart=False,
                ego_xy=ego_xy,
                end_xy=end_xy,
                tl_road_ids=tl_road_ids,
                ego_speed=speed,
                actual_gear=actual_gear,
            )

        # 3. Robust true-restart / teleport detection (immune to high-speed frame drops like dt=0.4s @ 23 m/s!)
        restarted = False
        if not switched_this_step and (not sub_name or sub_name == self._active_name):
            dt_move = max(dt, 0.35)
            if self._prev_used_time is not None and used_t > self._prev_used_time:
                dt_move = max(dt_move, min(used_t - self._prev_used_time, 2.0))
            if self._prev_ego_xy is not None:
                jump = math.hypot(ego_x - self._prev_ego_xy[0], ego_y - self._prev_ego_xy[1])
                jump_thresh = max(16.0, abs(speed) * dt_move + 10.0)
                if jump > jump_thresh:
                    restarted = True
            if (
                self._prev_used_time is not None
                and self._prev_used_time > 2.0
                and used_t + 1.0 < self._prev_used_time
            ):
                restarted = True

        self._prev_ego_xy = ego_xy
        self._prev_speed = speed
        self._prev_actual_gear = actual_gear
        self._prev_used_time = used_t

        if restarted and self._active_name:
            self._activate_sub_scene(
                self._active_name,
                reason="auto_restart_detected",
                is_restart=True,
                ego_xy=ego_xy,
                end_xy=end_xy,
                tl_road_ids=tl_road_ids,
                ego_speed=speed,
                actual_gear=actual_gear,
            )
            self._prev_used_time = used_t

        # 4. Update spatial road proxy in-place (compact RDP polylines for driving, raw for parking)
        nearby_road_count = 0
        if self._spatial_proxy is not None:
            active_is_parking = isinstance(self._active_ctrl, _PARKING_ELEMENT_CLASSES)
            active_is_tl = isinstance(self._active_ctrl, _TRAFFIC_LIGHT_ELEMENT_CLASSES)
            need_end_roads = active_is_parking or (
                isinstance(self._active_ctrl, LaneChangeController)
                and not getattr(self._active_ctrl, "_initialized_lanes", False)
            )
            extra_pts = (end_xy,) if (end_xy is not None and need_end_roads) else ()
            req_tl = tl_road_ids if active_is_tl else ()
            nearby_road_count = self._spatial_proxy.update_roads(
                ego_x,
                ego_y,
                extra_points=extra_pts,
                required_road_ids=req_tl,
                use_compact=not active_is_parking,
            )

            # Safety fallback if live end_point disagrees significantly with our sliced route window
            if (
                self._active_slice_target_end_xy is not None
                and end_xy is not None
                and math.hypot(
                    end_xy[0] - self._active_slice_target_end_xy[0],
                    end_xy[1] - self._active_slice_target_end_xy[1],
                )
                > 30.0
                and self.static_data is not None
                and self._active_ctrl is not None
            ):
                self._spatial_proxy.set_route(self.static_data.route)
                self._active_slice_end_s = None
                self._active_slice_target_end_xy = None
                full_ref = _FastReferencePath.from_reference_path(
                    extract_reference_path(None, self.static_data, spacing=0.5, smooth_window=5)
                )
                for pattr in ("ref_path", "base_path", "route_path"):
                    if getattr(self._active_ctrl, pattr, None) is not None:
                        setattr(self._active_ctrl, pattr, full_ref)

        # 5. Parse speed-limit signs globally across ALL continuous elements & evaluate pipeline lag
        if step_msg.obstacles and any(
            o.type in (ObstacleType.SPEED_LIMIT_SIGN, ObstacleType.TRAFFIC_SIGN) for o in step_msg.obstacles
        ):
            active_path_hint = (
                getattr(self._active_ctrl, "ref_path", None)
                or getattr(self._active_ctrl, "base_path", None)
                or getattr(self._active_ctrl, "route_path", None)
            )
            ego_s_hint = 0.0
            if isinstance(active_path_hint, ReferencePath) and len(active_path_hint) >= 2:
                lat_c = _get_lat_ctrl(self._active_ctrl)
                hint_i = getattr(lat_c, "_last_index", None) if lat_c is not None else None
                ego_s_hint = active_path_hint.project(ego_x, ego_y, hint_index=hint_i).s
            sign_lim = parse_speed_limit_signs(step_msg.obstacles, path=active_path_hint, ego_s=ego_s_hint, lookahead=80.0)
            if sign_lim is not None:
                self._observed_sign_limit = sign_lim

        lag_active = self._update_lag_detector(actual_throttle, actual_brake, actual_steer, dt_eff)

        eff_global_cap = _CONTINUOUS_DEFAULT_SPEED_CAP_MPS
        if self._observed_sign_limit is not None:
            eff_global_cap = min(eff_global_cap, max(2.0, self._observed_sign_limit - 0.30))
        if lag_active:
            eff_global_cap = min(eff_global_cap, _CONTINUOUS_DEFAULT_SPEED_CAP_MPS - 1.15)

        # 6. Inject live telemetry & speed-limit ceiling into active longitudinal controller(s)
        assert self._active_ctrl is not None
        for lon_c in (_get_lon_ctrl(self._active_ctrl), _get_parking_lon_ctrl(self._active_ctrl)):
            if isinstance(lon_c, _TelemetryAwareRobustLon):
                pitch = -wrap_angle(deg_to_rad(float(step_msg.pose_gnss.ori_y)))
                lon_c._junction_pitch = (
                    pitch if isinstance(self._active_ctrl, TJunctionController) and pitch <= math.radians(22) else 0.0
                )
                lon_c.set_runtime_telemetry(
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                    speed_limit_cap=eff_global_cap,
                )

        # 7. Step active sub-scene controller
        res = self._active_ctrl.step(step_msg, frames, dt)
        vc = res[0] if isinstance(res, tuple) else res
        _wrap_controller_paths(self._active_ctrl)

        # 8. Continuous-level safety guards:
        #    (a) Sustained pipeline-lag command damping
        if lag_active and vc.gear == GearMode.DRIVE:
            if vc.throttle > 0.0 and actual_throttle is not None:
                lag_th_cap = max(actual_throttle + 0.08, 0.12)
                vc.throttle = min(vc.throttle, lag_th_cap)

        #    (b) Hard global speed-limit safety net (never exceed 58.5 km/h or observed sign limit!)
        if vc.gear == GearMode.DRIVE:
            if speed >= eff_global_cap - 0.10 and vc.throttle > 0.0:
                vc.throttle = 0.0
            if speed > eff_global_cap + 0.15 and vc.brake <= 0.0:
                lon_c = _get_lon_ctrl(self._active_ctrl)
                inst_a = float(getattr(lon_c, "_inst_accel", 0.0)) if lon_c is not None else 0.0
                if (-inst_a) < 2.6:
                    vc.brake = clamp(0.032 + 0.025 * (speed - eff_global_cap), 0.032, 0.065)

        #    (c) High-speed steering slew guard on non-parking elements (prevents -5.2 m/s^2 tire-scrub spikes)
        abs_speed = abs(speed)
        if abs_speed > 5.0 and not isinstance(self._active_ctrl, _PARKING_ELEMENT_CLASSES):
            steer_rate = 1.5 if lag_active else (2.2 if abs_speed > 6.0 else 3.0)
            max_ds = steer_rate * dt_eff
            vc.steering = clamp(vc.steering, self._prev_steer_out - max_ds, self._prev_steer_out + max_ds)
        self._prev_steer_out = float(vc.steering)

        #    (d) Strict mutual exclusion between throttle and brake
        if vc.throttle > 0.0 and vc.brake > 0.0:
            vc.throttle = 0.0

        self._prev_cmd_throttle = float(vc.throttle)
        self._prev_cmd_brake = float(vc.brake)
        self._cmd_history.append((self._prev_cmd_throttle, self._prev_cmd_brake, self._prev_steer_out))

        # 9. Record per-frame latency & road-filter statistics
        step_ms = (time.perf_counter() - t_step_start) * 1000.0
        self._step_count += 1
        self._step_ms_sum += step_ms
        if step_ms > self._step_ms_max:
            self._step_ms_max = step_ms
        self._nearby_roads_sum += nearby_road_count
        if nearby_road_count > self._nearby_roads_max:
            self._nearby_roads_max = nearby_road_count

        if self._step_count % 100 == 0:
            logger.info(
                "ContinuousPerf [Frame %d]: avg_step=%.2fms max_step=%.2fms roads=%d->avg %.1f (max %d) lag_events=%d",
                self._step_count,
                self._step_ms_sum / self._step_count,
                self._step_ms_max,
                self._road_index.total_roads if self._road_index is not None else 0,
                self._nearby_roads_sum / self._step_count,
                self._nearby_roads_max,
                self._lag_events,
            )

        return vc

    def on_finish(self, telemetry: TelemetryStats) -> None:
        if self._step_count > 0:
            logger.info(
                "ContinuousPerf Summary: frames=%d avg_step=%.2fms max_step=%.2fms roads=%d->avg %.1f (max %d) lag_events=%d",
                self._step_count,
                self._step_ms_sum / self._step_count,
                self._step_ms_max,
                self._road_index.total_roads if self._road_index is not None else 0,
                self._nearby_roads_sum / self._step_count,
                self._nearby_roads_max,
                self._lag_events,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(ContinuousSceneController()).run()


if __name__ == "__main__":
    main()
