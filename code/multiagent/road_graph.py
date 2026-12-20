"""Zero-hardcode dynamic road-network graph, role-based exclusion, and narrow-gate corridor offset planner.

Constructed purely at runtime from `MultiVehicleSceneStaticData.roads` so it automatically adapts
to any map layout, dynamic roadblock closure (East/West/F), or competition geometry adjustments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Iterable, Sequence

import numpy as np

from metacar import LaneInfo, LineType, RoadInfo

from core import (
    LaneMatch,
    OBB2D,
    ReferencePath,
    angle_diff,
    build_reference_path,
    clamp,
    compute_cumulative_s,
    is_border_crossable,
    metacar_ori_z_to_yaw,
    obb_distance,
    project_point_to_polyline,
    world_to_ego,
)


_HARD_BORDER_TYPES = frozenset({LineType.MIDDLE_LINE, LineType.SIDE_LINE, LineType.SOLID_LINE})


@dataclass(frozen=True)
class LaneNode:
    """One directed lane inside the dynamic road network."""

    key: str  # f"{road_id}:{lane_id}"
    road_id: str
    lane_id: str
    lane: LaneInfo
    road: RoadInfo
    points: np.ndarray  # (N, 2)
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    start_yaw: float
    end_yaw: float
    length_m: float
    width_m: float
    cum_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    left_border_pts: np.ndarray | None = None
    left_border_cum_s: np.ndarray | None = None
    right_border_pts: np.ndarray | None = None
    right_border_cum_s: np.ndarray | None = None
    left_crossable: bool = True
    right_crossable: bool = True


def _segments_intersect_2d(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Fast 2D proper segment intersection test (excludes shared endpoints)."""
    ax, ay = a2[0] - a1[0], a2[1] - a1[1]
    bx, by = b2[0] - b1[0], b2[1] - b1[1]
    denom = ax * by - ay * bx
    if abs(denom) < 1e-9:
        return False
    cx, cy = b1[0] - a1[0], b1[1] - a1[1]
    t = (cx * by - cy * bx) / denom
    u = (cx * ay - cy * ax) / denom
    return 0.08 < t < 0.92 and 0.02 < u < 0.98


def _polyline_aabb(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Return `(min_x, max_x, min_y, max_y)` for an (N, >=2) float polyline."""
    return (
        float(pts[:, 0].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].min()),
        float(pts[:, 1].max()),
    )


def _point_to_aabb_dist(x: float, y: float, aabb: tuple[float, float, float, float]) -> float:
    """Exact Euclidean distance from `(x, y)` to axis-aligned box `(min_x, max_x, min_y, max_y)`."""
    dx = 0.0
    if x < aabb[0]:
        dx = aabb[0] - x
    elif x > aabb[1]:
        dx = x - aabb[1]
    dy = 0.0
    if y < aabb[2]:
        dy = aabb[2] - y
    elif y > aabb[3]:
        dy = y - aabb[3]
    return math.hypot(dx, dy)


def _chord_crosses_hard_border(
    p0: tuple[float, float],
    p1: tuple[float, float],
    hard_borders: Sequence[np.ndarray],
    border_aabbs: Sequence[tuple[float, float, float, float]] | None = None,
) -> bool:
    """Return True if straight segment p0->p1 crosses any non-crossable solid/yellow border."""
    if not hard_borders:
        return False
    min_x = min(p0[0], p1[0]) - 0.5
    max_x = max(p0[0], p1[0]) + 0.5
    min_y = min(p0[1], p1[1]) - 0.5
    max_y = max(p0[1], p1[1]) + 0.5
    for idx, bpts in enumerate(hard_borders):
        if len(bpts) < 2:
            continue
        if border_aabbs is not None:
            bx0, bx1, by0, by1 = border_aabbs[idx]
        else:
            bx0, bx1 = float(bpts[:, 0].min()), float(bpts[:, 0].max())
            by0, by1 = float(bpts[:, 1].min()), float(bpts[:, 1].max())
        if bx1 < min_x or bx0 > max_x or by1 < min_y or by0 > max_y:
            continue
        for i in range(len(bpts) - 1):
            b1 = (float(bpts[i, 0]), float(bpts[i, 1]))
            b2 = (float(bpts[i + 1, 0]), float(bpts[i + 1, 1]))
            if _segments_intersect_2d(p0, p1, b1, b2):
                return True
    return False


def extract_yellow_border_segments(roads: Sequence[RoadInfo]) -> list[np.ndarray]:
    """Extract all non-crossable road boundary polylines (yellow outer edge / center solid lines)."""
    segments: list[np.ndarray] = []
    for rd in roads:
        for lane in rd.lanes or []:
            for border in (lane.left_border, lane.right_border):
                if border is None or border.type not in _HARD_BORDER_TYPES:
                    continue
                pts = border.path_points or []
                if len(pts) >= 2:
                    segments.append(np.array([[float(p.x), float(p.y)] for p in pts], dtype=np.float64))
    return segments


class DynamicRoadGraph:
    """Directed road/lane graph built from `static_data.roads` with 2D spatial grid & A* routing."""

    def __init__(self, roads: Sequence[RoadInfo], cell_size_m: float = 40.0, *, prefer_local_links: bool = False) -> None:
        self.prefer_local_links = prefer_local_links
        self.roads: list[RoadInfo] = list(roads)
        self.road_by_id: dict[str, RoadInfo] = {str(r.id): r for r in self.roads}
        self.nodes: dict[str, LaneNode] = {}
        self.road_to_nodes: dict[str, list[str]] = {}
        self.adj: dict[str, list[tuple[str, float, str]]] = {}  # u -> [(v, transition_cost, kind)]
        self.hard_borders: list[np.ndarray] = []
        self.hard_border_is_outer: list[bool] = []
        self.hard_border_cum_s: list[np.ndarray] = []
        for rd in self.roads:
            for lane in rd.lanes or []:
                for border in (lane.left_border, lane.right_border):
                    if border is None or border.type not in _HARD_BORDER_TYPES:
                        continue
                    pts = border.path_points or []
                    if len(pts) >= 2:
                        arr = np.array([[float(p.x), float(p.y)] for p in pts], dtype=np.float64)
                        self.hard_borders.append(arr)
                        self.hard_border_is_outer.append(border.type != LineType.MIDDLE_LINE)
                        self.hard_border_cum_s.append(compute_cumulative_s(arr))
        self.hard_border_aabbs: list[tuple[float, float, float, float]] = [
            _polyline_aabb(b) for b in self.hard_borders
        ]
        self.map_bounds: tuple[float, float, float, float] = (-1000.0, 1000.0, -1000.0, 1000.0)

        # 2D spatial grid indices (cell_size_m x cell_size_m) for O(1) local queries on 500+ road maps
        self._cell_size: float = max(10.0, float(cell_size_m))
        self._road_aabbs: list[tuple[float, float, float, float]] = []
        self._road_grid: dict[tuple[int, int], list[int]] = {}
        self._node_aabbs: dict[str, tuple[float, float, float, float]] = {}
        self._node_grid: dict[tuple[int, int], list[str]] = {}
        self._border_grid: dict[tuple[int, int], list[int]] = {}
        self._build_border_grid()
        self._build_graph()

    def _cell_range(
        self, min_x: float, max_x: float, min_y: float, max_y: float
    ) -> tuple[int, int, int, int]:
        inv = 1.0 / self._cell_size
        return (
            math.floor(min_x * inv),
            math.floor(max_x * inv),
            math.floor(min_y * inv),
            math.floor(max_y * inv),
        )

    def _build_border_grid(self) -> None:
        self._border_grid.clear()
        for idx, (bx0, bx1, by0, by1) in enumerate(self.hard_border_aabbs):
            ix0, ix1, iy0, iy1 = self._cell_range(bx0, bx1, by0, by1)
            for cx in range(ix0, ix1 + 1):
                for cy in range(iy0, iy1 + 1):
                    self._border_grid.setdefault((cx, cy), []).append(idx)

    def _build_graph(self) -> None:
        all_xs: list[float] = []
        all_ys: list[float] = []
        start_grid: dict[tuple[int, int], list[str]] = {}

        for rd_idx, rd in enumerate(self.roads):
            rid = str(rd.id)
            node_keys: list[str] = []
            r_min_x = min(float(rd.begin_pos.x), float(rd.end_pos.x))
            r_max_x = max(float(rd.begin_pos.x), float(rd.end_pos.x))
            r_min_y = min(float(rd.begin_pos.y), float(rd.end_pos.y))
            r_max_y = max(float(rd.begin_pos.y), float(rd.end_pos.y))

            for lane in rd.lanes or []:
                pts_raw = lane.path_points or []
                if len(pts_raw) < 2:
                    continue
                pts = np.array([[float(p.x), float(p.y)] for p in pts_raw], dtype=np.float64)
                diffs = np.diff(pts, axis=0)
                seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
                total_len = float(seg_lens.sum())
                if total_len < 0.2:
                    continue
                aabb = _polyline_aabb(pts)
                all_xs.extend((aabb[0], aabb[1]))
                all_ys.extend((aabb[2], aabb[3]))
                r_min_x = min(r_min_x, aabb[0])
                r_max_x = max(r_max_x, aabb[1])
                r_min_y = min(r_min_y, aabb[2])
                r_max_y = max(r_max_y, aabb[3])

                # Compute start/end tangents safely
                s_dx, s_dy = float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1])
                e_dx, e_dy = float(pts[-1, 0] - pts[-2, 0]), float(pts[-1, 1] - pts[-2, 1])
                s_yaw = math.atan2(s_dy, s_dx)
                e_yaw = math.atan2(e_dy, e_dx)

                lid = str(lane.id)
                key = f"{rid}:{lid}"
                start_xy = (float(pts[0, 0]), float(pts[0, 1]))
                cum_s = np.empty(len(pts), dtype=np.float64)
                cum_s[0] = 0.0
                np.cumsum(seg_lens, out=cum_s[1:])

                lb_pts: np.ndarray | None = None
                lb_cum_s: np.ndarray | None = None
                if lane.left_border and lane.left_border.path_points and len(lane.left_border.path_points) >= 2:
                    lb_pts = np.array(
                        [[float(p.x), float(p.y)] for p in lane.left_border.path_points], dtype=np.float64
                    )
                    lb_cum_s = compute_cumulative_s(lb_pts)

                rb_pts: np.ndarray | None = None
                rb_cum_s: np.ndarray | None = None
                if lane.right_border and lane.right_border.path_points and len(lane.right_border.path_points) >= 2:
                    rb_pts = np.array(
                        [[float(p.x), float(p.y)] for p in lane.right_border.path_points], dtype=np.float64
                    )
                    rb_cum_s = compute_cumulative_s(rb_pts)

                self.nodes[key] = LaneNode(
                    key=key,
                    road_id=rid,
                    lane_id=lid,
                    lane=lane,
                    road=rd,
                    points=pts,
                    start_xy=start_xy,
                    end_xy=(float(pts[-1, 0]), float(pts[-1, 1])),
                    start_yaw=s_yaw,
                    end_yaw=e_yaw,
                    length_m=total_len,
                    width_m=max(float(lane.width or 3.5), 2.5),
                    cum_s=cum_s,
                    left_border_pts=lb_pts,
                    left_border_cum_s=lb_cum_s,
                    right_border_pts=rb_pts,
                    right_border_cum_s=rb_cum_s,
                    left_crossable=is_border_crossable(lane.left_border.type if lane.left_border else None),
                    right_crossable=is_border_crossable(lane.right_border.type if lane.right_border else None),
                )
                self._node_aabbs[key] = aabb
                ix0, ix1, iy0, iy1 = self._cell_range(*aabb)
                for cx in range(ix0, ix1 + 1):
                    for cy in range(iy0, iy1 + 1):
                        self._node_grid.setdefault((cx, cy), []).append(key)
                scx = math.floor(start_xy[0] / self._cell_size)
                scy = math.floor(start_xy[1] / self._cell_size)
                start_grid.setdefault((scx, scy), []).append(key)

                self.adj[key] = []
                node_keys.append(key)

            self.road_to_nodes[rid] = node_keys
            r_aabb = (r_min_x, r_max_x, r_min_y, r_max_y)
            self._road_aabbs.append(r_aabb)
            rx0, rx1, ry0, ry1 = self._cell_range(*r_aabb)
            for cx in range(rx0, rx1 + 1):
                for cy in range(ry0, ry1 + 1):
                    self._road_grid.setdefault((cx, cy), []).append(rd_idx)

        if all_xs and all_ys:
            self.map_bounds = (min(all_xs), max(all_xs), min(all_ys), max(all_ys))

        # 1. Explicit road-level successor links
        for key, node in self.nodes.items():
            rd = node.road
            for succ_rid in rd.successor_ids or []:
                succ_keys = self.road_to_nodes.get(str(succ_rid), [])
                if not succ_keys:
                    continue
                # Connect to all lanes on successor road weighted by endpoint distance + heading smoothness
                for sk in succ_keys:
                    if sk == key:
                        continue
                    snode = self.nodes[sk]
                    gap = math.hypot(snode.start_xy[0] - node.end_xy[0], snode.start_xy[1] - node.end_xy[1])
                    d_ang = abs(angle_diff(snode.start_yaw, node.end_yaw))
                    cost = gap + 1.5 * d_ang
                    self.adj[key].append((sk, cost, "successor"))

            # 2. Same-road adjacent lane-change links (only across crossable dashed/empty borders)
            same_road = self.road_to_nodes.get(node.road_id, [])
            same_by_lid = {self.nodes[k].lane_id: k for k in same_road}
            for neighbor_lid, border in (
                (str(node.lane.left_lane_id or ""), node.lane.left_border),
                (str(node.lane.right_lane_id or ""), node.lane.right_border),
            ):
                if not neighbor_lid or neighbor_lid not in same_by_lid:
                    continue
                if border is not None and border.type in _HARD_BORDER_TYPES:
                    continue
                nk = same_by_lid[neighbor_lid]
                if nk != key:
                    self.adj[key].append((nk, 4.0, "lane_change"))

        # 3. Geometric proximity fallback ONLY for roads lacking explicit successor links (or tiny seam gaps)
        # Uses start_grid + spatial border query so startup on 522+ roads takes <30 ms instead of >1 s!
        all_keys = list(self.nodes.keys())
        is_large_real_map = len(all_keys) > 40
        for key in all_keys:
            node = self.nodes[key]
            has_explicit_succ = any(kind == "successor" for _, _, kind in self.adj[key])
            max_gap = 2.8 if (is_large_real_map and has_explicit_succ) else (12.0 if is_large_real_map else 20.0)
            max_ang = math.radians(45.0) if (is_large_real_map and has_explicit_succ) else (
                math.radians(110.0) if is_large_real_map else math.radians(135.0)
            )
            existing_targets = {dst for dst, _, _ in self.adj[key]}
            ex, ey = node.end_xy
            ix0, ix1, iy0, iy1 = self._cell_range(ex - max_gap, ex + max_gap, ey - max_gap, ey + max_gap)
            for cx in range(ix0, ix1 + 1):
                for cy in range(iy0, iy1 + 1):
                    for other_key in start_grid.get((cx, cy), ()):
                        if other_key == key or other_key in existing_targets:
                            continue
                        other = self.nodes[other_key]
                        if other.road_id == node.road_id:
                            continue
                        gap = math.hypot(other.start_xy[0] - ex, other.start_xy[1] - ey)
                        if gap > max_gap:
                            continue
                        d_ang = abs(angle_diff(other.start_yaw, node.end_yaw))
                        if d_ang > max_ang:
                            continue
                        if gap > 2.5:
                            conn_ang = math.atan2(other.start_xy[1] - ey, other.start_xy[0] - ex)
                            if abs(angle_diff(conn_ang, node.end_yaw)) > (
                                math.radians(85.0) if is_large_real_map else math.radians(105.0)
                            ):
                                continue
                            if is_large_real_map and self.chord_crosses_hard_border(node.end_xy, other.start_xy):
                                continue
                        self.adj[key].append((other_key, gap + 2.5 * d_ang + 1.5, "geom_link"))

    def query_roads_near(self, x: float, y: float, radius_m: float = 35.0) -> list[RoadInfo]:
        """Return roads whose AABB is within `radius_m` of `(x, y)` via the 2D spatial grid."""
        if not self.roads:
            return []
        if len(self.roads) <= 24:
            return self.roads
        ix0, ix1, iy0, iy1 = self._cell_range(x - radius_m, x + radius_m, y - radius_m, y + radius_m)
        seen: set[int] = set()
        out: list[RoadInfo] = []
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                for r_idx in self._road_grid.get((cx, cy), ()):
                    if r_idx in seen:
                        continue
                    seen.add(r_idx)
                    aabb = self._road_aabbs[r_idx]
                    if (
                        x + radius_m >= aabb[0]
                        and x - radius_m <= aabb[1]
                        and y + radius_m >= aabb[2]
                        and y - radius_m <= aabb[3]
                    ):
                        out.append(self.roads[r_idx])
        if not out:
            return self.roads
        return out

    def query_nodes_near(self, x: float, y: float, radius_m: float = 40.0) -> list[str]:
        """Return lane-node keys whose AABB overlaps `[x-r, x+r] x [y-r, y+r]`."""
        if len(self.nodes) <= 48:
            return list(self.nodes.keys())
        ix0, ix1, iy0, iy1 = self._cell_range(x - radius_m, x + radius_m, y - radius_m, y + radius_m)
        seen: set[str] = set()
        out: list[str] = []
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                for key in self._node_grid.get((cx, cy), ()):
                    if key in seen:
                        continue
                    seen.add(key)
                    aabb = self._node_aabbs[key]
                    if (
                        x + radius_m >= aabb[0]
                        and x - radius_m <= aabb[1]
                        and y + radius_m >= aabb[2]
                        and y - radius_m <= aabb[3]
                    ):
                        out.append(key)
        return out

    def query_hard_borders_in_aabb(
        self, min_x: float, max_x: float, min_y: float, max_y: float
    ) -> list[np.ndarray]:
        """Return deduplicated hard-border polylines whose AABB overlaps the query box."""
        if not self.hard_borders:
            return []
        ix0, ix1, iy0, iy1 = self._cell_range(min_x, max_x, min_y, max_y)
        seen: set[int] = set()
        out: list[np.ndarray] = []
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                for b_idx in self._border_grid.get((cx, cy), ()):
                    if b_idx in seen:
                        continue
                    seen.add(b_idx)
                    bx0, bx1, by0, by1 = self.hard_border_aabbs[b_idx]
                    if bx1 < min_x or bx0 > max_x or by1 < min_y or by0 > max_y:
                        continue
                    out.append(self.hard_borders[b_idx])
        return out

    def query_hard_border_indices_in_aabb(
        self, min_x: float, max_x: float, min_y: float, max_y: float
    ) -> list[int]:
        """Return deduplicated hard-border indices whose AABB overlaps the query box."""
        if not self.hard_borders:
            return []
        ix0, ix1, iy0, iy1 = self._cell_range(min_x, max_x, min_y, max_y)
        seen: set[int] = set()
        out: list[int] = []
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                for b_idx in self._border_grid.get((cx, cy), ()):
                    if b_idx in seen:
                        continue
                    seen.add(b_idx)
                    bx0, bx1, by0, by1 = self.hard_border_aabbs[b_idx]
                    if bx1 < min_x or bx0 > max_x or by1 < min_y or by0 > max_y:
                        continue
                    out.append(b_idx)
        return out

    def match_ego_to_lane(
        self,
        x: float,
        y: float,
        ego_yaw_rad: float | None = None,
    ) -> LaneMatch | None:
        """Spatial-indexed lane matcher using pre-cached numpy polylines (eliminates per-tick Vector2 copies)."""
        if not self.nodes:
            return None
        best_node: LaneNode | None = None
        best_proj = None
        best_score = float("inf")
        checked: set[str] = set()

        def _scan(keys: Iterable[str]) -> None:
            nonlocal best_node, best_proj, best_score
            for key in keys:
                if key in checked:
                    continue
                checked.add(key)
                naabb = self._node_aabbs.get(key)
                if naabb is not None and _point_to_aabb_dist(x, y, naabb) >= best_score:
                    continue
                node = self.nodes[key]
                proj = project_point_to_polyline(x, y, node.points, cum_s=node.cum_s)
                score = proj.distance
                if ego_yaw_rad is not None:
                    dh = abs(angle_diff(proj.heading, ego_yaw_rad))
                    if dh > math.pi * 0.6:
                        score += 10.0 + dh * 2.0
                if score < best_score:
                    best_score = score
                    best_node = node
                    best_proj = proj

        if len(self.nodes) <= 48:
            _scan(self.nodes.keys())
        else:
            for rad in (14.0, 32.0):
                _scan(self.query_nodes_near(x, y, radius_m=rad))
                if best_node is not None and best_score <= rad:
                    break
            if best_node is None:
                _scan(self.nodes.keys())

        if best_node is None or best_proj is None:
            return None

        half_w = 0.5 * max(best_node.width_m, 2.5)
        dist_left = half_w - best_proj.d
        dist_right = half_w + best_proj.d
        if best_node.left_border_pts is not None:
            dist_left = project_point_to_polyline(
                x, y, best_node.left_border_pts, cum_s=best_node.left_border_cum_s
            ).distance
        if best_node.right_border_pts is not None:
            dist_right = project_point_to_polyline(
                x, y, best_node.right_border_pts, cum_s=best_node.right_border_cum_s
            ).distance
        return LaneMatch(
            road=best_node.road,
            lane=best_node.lane,
            projection=best_proj,
            left_crossable=best_node.left_crossable,
            right_crossable=best_node.right_crossable,
            dist_to_left_border=dist_left,
            dist_to_right_border=dist_right,
        )

    def chord_crosses_hard_border(self, p0: tuple[float, float], p1: tuple[float, float]) -> bool:
        """Spatial-indexed check whether straight chord `p0 -> p1` crosses any hard border."""
        if not self.hard_borders:
            return False
        min_x = min(p0[0], p1[0]) - 0.5
        max_x = max(p0[0], p1[0]) + 0.5
        min_y = min(p0[1], p1[1]) - 0.5
        max_y = max(p0[1], p1[1]) + 0.5
        ix0, ix1, iy0, iy1 = self._cell_range(min_x, max_x, min_y, max_y)
        seen: set[int] = set()
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                for b_idx in self._border_grid.get((cx, cy), ()):
                    if b_idx in seen:
                        continue
                    seen.add(b_idx)
                    bx0, bx1, by0, by1 = self.hard_border_aabbs[b_idx]
                    if bx1 < min_x or bx0 > max_x or by1 < min_y or by0 > max_y:
                        continue
                    bpts = self.hard_borders[b_idx]
                    for i in range(len(bpts) - 1):
                        b1 = (float(bpts[i, 0]), float(bpts[i, 1]))
                        b2 = (float(bpts[i + 1, 0]), float(bpts[i + 1, 1]))
                        if _segments_intersect_2d(p0, p1, b1, b2):
                            return True
        return False

    def is_inside_map(self, x: float, y: float, margin: float = 1.5) -> bool:
        x0, x1, y0, y1 = self.map_bounds
        return (x0 - margin) <= x <= (x1 + margin) and (y0 - margin) <= y <= (y1 + margin)

    def _node_hits_forbidden(self, node: LaneNode, forbidden_zones: Sequence[OBB2D]) -> bool:
        if not forbidden_zones:
            return False
        # Fast AABB pre-filter skips 99% of non-overlapping zones in O(1)
        naabb = self._node_aabbs.get(node.key)
        active_zones: list[OBB2D] = []
        if naabb is not None:
            nx0, nx1, ny0, ny1 = naabb
            for z in forbidden_zones:
                zr = 0.5 * math.hypot(z.length, z.width) + 0.2
                if z.cx + zr < nx0 or z.cx - zr > nx1 or z.cy + zr < ny0 or z.cy - zr > ny1:
                    continue
                active_zones.append(z)
        else:
            active_zones = list(forbidden_zones)
        if not active_zones:
            return False

        # Sample along lane points (every point + segment midpoints)
        pts = node.points
        for idx in range(len(pts)):
            px, py = float(pts[idx, 0]), float(pts[idx, 1])
            for z in active_zones:
                ex, ey = world_to_ego(px, py, z.cx, z.cy, z.yaw)
                if abs(ex) <= 0.5 * z.length and abs(ey) <= 0.5 * z.width:
                    return True
            if idx + 1 < len(pts):
                mx = 0.5 * (px + float(pts[idx + 1, 0]))
                my = 0.5 * (py + float(pts[idx + 1, 1]))
                for z in active_zones:
                    ex, ey = world_to_ego(mx, my, z.cx, z.cy, z.yaw)
                    if abs(ex) <= 0.5 * z.length and abs(ey) <= 0.5 * z.width:
                        return True
        return False

    def _subpolyline_hits_forbidden(
        self,
        pts: np.ndarray,
        s0: float,
        s1: float,
        forbidden_zones: Sequence[OBB2D],
    ) -> bool:
        """Return True if the sub-segment `[s0, s1]` of polyline `pts` intersects any forbidden OBB."""
        if not forbidden_zones or len(pts) < 2:
            return False
        lo, hi = (s0, s1) if s0 <= s1 else (s1, s0)
        diffs = np.diff(pts, axis=0)
        cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        # Interpolate exact endpoints s=lo and s=hi plus all interior vertices/midpoints
        sample_pts: list[tuple[float, float]] = []
        for target_s in (lo, hi):
            ts = clamp(target_s, 0.0, float(cum_s[-1]))
            idx = int(np.searchsorted(cum_s, ts, side="right")) - 1
            idx = max(0, min(len(pts) - 2, idx))
            seg_l = float(cum_s[idx + 1] - cum_s[idx])
            frac = clamp((ts - float(cum_s[idx])) / seg_l, 0.0, 1.0) if seg_l > 1e-6 else 0.0
            sample_pts.append(
                (
                    float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0])),
                    float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1])),
                )
            )
        for idx in range(len(pts)):
            si = float(cum_s[idx])
            if lo <= si <= hi:
                sample_pts.append((float(pts[idx, 0]), float(pts[idx, 1])))
            if idx + 1 < len(pts):
                sm = 0.5 * (si + float(cum_s[idx + 1]))
                if lo <= sm <= hi:
                    sample_pts.append(
                        (
                            0.5 * (float(pts[idx, 0]) + float(pts[idx + 1, 0])),
                            0.5 * (float(pts[idx, 1]) + float(pts[idx + 1, 1])),
                        )
                    )
        for px, py in sample_pts:
            for z in forbidden_zones:
                ex, ey = world_to_ego(px, py, z.cx, z.cy, z.yaw)
                if abs(ex) <= 0.5 * z.length and abs(ey) <= 0.5 * z.width:
                    return True
        return False

    def find_nearest_nodes(
        self,
        x: float,
        y: float,
        yaw_rad: float | None = None,
        blocked_roads: set[str] | None = None,
        blocked_lanes: set[str] | None = None,
        forbidden_zones: Sequence[OBB2D] = (),
        top_k: int = 4,
        allow_prefix_before_forbidden: bool = False,
    ) -> list[tuple[float, str, float]]:
        """Return top-K closest legal lane nodes as `(score, node_key, proj_s)` using spatial indexing.

        When `allow_prefix_before_forbidden=True`, also permits terminal goal lanes whose upstream
        prefix `[0, proj_s]` is completely free of `forbidden_zones` (even if a forbidden zone sits
        downstream past the goal point, e.g., staging before a roadblock or roundabout stop line).
        """
        b_roads = blocked_roads or set()
        b_lanes = blocked_lanes or set()
        scored: list[tuple[float, str, float]] = []
        checked: set[str] = set()

        def _eval_keys(keys: Iterable[str]) -> None:
            for key in keys:
                if key in checked:
                    continue
                checked.add(key)
                node = self.nodes[key]
                if node.road_id in b_roads or node.lane_id in b_lanes or key in b_lanes:
                    continue
                proj = project_point_to_polyline(x, y, node.points, cum_s=node.cum_s)
                if forbidden_zones and self._node_hits_forbidden(node, forbidden_zones):
                    if not allow_prefix_before_forbidden:
                        continue
                    if proj.distance > 5.0 or self._subpolyline_hits_forbidden(
                        node.points, 0.0, proj.s, forbidden_zones
                    ):
                        continue
                hdg_pen = 0.0
                if yaw_rad is not None:
                    d_ang = abs(angle_diff(proj.heading, yaw_rad))
                    if d_ang > math.radians(100.0):
                        hdg_pen = 18.0 + 6.0 * d_ang
                    else:
                        hdg_pen = 2.0 * d_ang
                # A distant parallel road is not a shortcut. Prefer a local
                # connection, even if it requires turning around at the start.
                jump_pen = 4.0 * max(0.0, proj.distance - 6.0) if self.prefer_local_links else 0.0
                scored.append((proj.distance + hdg_pen + jump_pen, key, proj.s))

        if len(self.nodes) <= 48:
            _eval_keys(self.nodes.keys())
            scored.sort(key=lambda item: item[0])
            return scored[:top_k]

        for radius in (30.0, 75.0, 160.0):
            _eval_keys(self.query_nodes_near(x, y, radius_m=radius))
            if len(scored) >= top_k:
                scored.sort(key=lambda item: item[0])
                if scored[top_k - 1][0] <= radius:
                    return scored[:top_k]

        # Full fallback if target is far from all legal roads
        _eval_keys(self.nodes.keys())
        scored.sort(key=lambda item: item[0])
        return scored[:top_k]

    def plan_route(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        start_yaw: float | None = None,
        blocked_roads: Iterable[str] = (),
        blocked_lanes: Iterable[str] = (),
        forbidden_zones: Sequence[OBB2D] = (),
        spacing: float = 0.5,
    ) -> tuple[ReferencePath, list[str]]:
        """Plan a legal road-network route from `start_xy` to `goal_xy`, avoiding all blocked/forbidden elements.

        Returns `(ReferencePath, list_of_road_ids)`.
        """
        b_roads = {str(r) for r in blocked_roads}
        b_lanes = {str(l) for l in blocked_lanes}

        if not self.nodes:
            arr = np.array([[start_xy[0], start_xy[1], 0.0], [goal_xy[0], goal_xy[1], 0.0]], dtype=np.float64)
            return build_reference_path(arr, spacing=spacing, smooth_window=5), []

        # 0. Fast direct same-lane legal sub-segment check:
        # Handles approaching a point strictly BEFORE a downstream forbidden zone on the same road
        # (e.g., scanning Roadblock_F or staging before a roundabout stop line!).
        best_direct: tuple[float, LaneNode, float, float] | None = None
        for key in self.query_nodes_near(start_xy[0], start_xy[1], radius_m=25.0):
            node = self.nodes[key]
            if node.road_id in b_roads or node.lane_id in b_lanes or key in b_lanes:
                continue
            ps = project_point_to_polyline(start_xy[0], start_xy[1], node.points, cum_s=node.cum_s)
            if ps.distance > 4.5:
                continue
            if start_yaw is not None and abs(angle_diff(ps.heading, start_yaw)) > math.radians(95.0):
                continue
            pg = project_point_to_polyline(goal_xy[0], goal_xy[1], node.points, cum_s=node.cum_s)
            if pg.distance > 4.5 or pg.s + 1.5 < ps.s:
                continue
            if forbidden_zones and self._subpolyline_hits_forbidden(node.points, ps.s, pg.s, forbidden_zones):
                continue
            direct_cost = ps.distance + pg.distance + max(0.0, pg.s - ps.s)
            if best_direct is None or direct_cost < best_direct[0]:
                best_direct = (direct_cost, node, ps.s, pg.s)

        if best_direct is not None:
            _, dnode, s0, s1 = best_direct
            pts = dnode.points
            diffs = np.diff(pts, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
            waypoints: list[tuple[float, float]] = [start_xy]
            for p_i in range(len(pts)):
                si = float(cum_s[p_i])
                if si < s0 - 0.1 or si > s1 + 0.1:
                    continue
                pt = (float(pts[p_i, 0]), float(pts[p_i, 1]))
                if math.hypot(pt[0] - waypoints[-1][0], pt[1] - waypoints[-1][1]) >= 0.45:
                    waypoints.append(pt)
            if math.hypot(goal_xy[0] - waypoints[-1][0], goal_xy[1] - waypoints[-1][1]) >= 0.35:
                if len(self.nodes) <= 40 or not self.chord_crosses_hard_border(waypoints[-1], goal_xy):
                    waypoints.append(goal_xy)
            if len(waypoints) < 2:
                waypoints = [start_xy, goal_xy]
            arr = np.array([[p[0], p[1], 0.0] for p in waypoints], dtype=np.float64)
            return build_reference_path(arr, spacing=spacing, smooth_window=5, smooth_passes=1), [dnode.road_id]

        starts = self.find_nearest_nodes(
            start_xy[0], start_xy[1], yaw_rad=start_yaw, blocked_roads=b_roads, blocked_lanes=b_lanes,
            forbidden_zones=forbidden_zones, top_k=4,
        )
        goals = self.find_nearest_nodes(
            goal_xy[0], goal_xy[1], yaw_rad=None, blocked_roads=b_roads, blocked_lanes=b_lanes,
            forbidden_zones=forbidden_zones, top_k=6, allow_prefix_before_forbidden=True,
        )
        if not starts or not goals:
            arr = np.array([[start_xy[0], start_xy[1], 0.0], [goal_xy[0], goal_xy[1], 0.0]], dtype=np.float64)
            return build_reference_path(arr, spacing=spacing, smooth_window=5), []

        # Penalize start candidates whose direct jump from start_xy to the lane cuts across a forbidden zone
        # (prevents jumping across a closed road / roundabout onto an opposite-side lane!).
        non_start_forbidden: list[OBB2D] = []
        for z in forbidden_zones:
            ex_s, ey_s = world_to_ego(start_xy[0], start_xy[1], z.cx, z.cy, z.yaw)
            if abs(ex_s) > 0.5 * z.length or abs(ey_s) > 0.5 * z.width:
                non_start_forbidden.append(z)
        if non_start_forbidden:
            penalized_starts: list[tuple[float, str, float]] = []
            for s_cost, sk, ps in starts:
                extra_pen = 0.0
                if s_cost > 2.5:
                    proj_s = project_point_to_polyline(start_xy[0], start_xy[1], self.nodes[sk].points, cum_s=self.nodes[sk].cum_s)
                    p1x, p1y = proj_s.proj_x, proj_s.proj_y
                    for frac in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                        qx = start_xy[0] + frac * (p1x - start_xy[0])
                        qy = start_xy[1] + frac * (p1y - start_xy[1])
                        for z in non_start_forbidden:
                            ex_q, ey_q = world_to_ego(qx, qy, z.cx, z.cy, z.yaw)
                            if abs(ex_q) <= 0.5 * z.length and abs(ey_q) <= 0.5 * z.width:
                                extra_pen = 500.0
                                break
                        if extra_pen > 0.0:
                            break
                penalized_starts.append((s_cost + extra_pen, sk, ps))
            starts = penalized_starts

        # Penalize goal candidates whose direct tail segment from lane to goal_xy cuts across a non-goal
        # forbidden zone (e.g., routing straight across a roundabout geofence to reach a blocked north road!)
        non_goal_forbidden: list[OBB2D] = []
        for z in forbidden_zones:
            ex_g, ey_g = world_to_ego(goal_xy[0], goal_xy[1], z.cx, z.cy, z.yaw)
            if abs(ex_g) > 0.5 * z.length or abs(ey_g) > 0.5 * z.width:
                non_goal_forbidden.append(z)

        goal_set: dict[str, tuple[float, float]] = {}
        partial_goal_only: set[str] = set()
        for score, k, ps in goals:
            extra_pen = 0.0
            if forbidden_zones and self._node_hits_forbidden(self.nodes[k], forbidden_zones):
                partial_goal_only.add(k)
            if non_goal_forbidden and score > 2.5:
                proj_g = project_point_to_polyline(goal_xy[0], goal_xy[1], self.nodes[k].points, cum_s=self.nodes[k].cum_s)
                p0x, p0y = proj_g.proj_x, proj_g.proj_y
                for frac in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                    qx = p0x + frac * (goal_xy[0] - p0x)
                    qy = p0y + frac * (goal_xy[1] - p0y)
                    for z in non_goal_forbidden:
                        ex_q, ey_q = world_to_ego(qx, qy, z.cx, z.cy, z.yaw)
                        if abs(ex_q) <= 0.5 * z.length and abs(ey_q) <= 0.5 * z.width:
                            extra_pen = 500.0
                            break
                    if extra_pen > 0.0:
                        break
            goal_set[k] = (score + extra_pen, ps)
        allowed_cache: dict[str, bool] = {}

        def _is_allowed(k: str) -> bool:
            if k in allowed_cache:
                return allowed_cache[k]
            if k in partial_goal_only:
                allowed_cache[k] = True
                return True
            node = self.nodes[k]
            ok = (
                node.road_id not in b_roads
                and node.lane_id not in b_lanes
                and k not in b_lanes
                and not self._node_hits_forbidden(node, forbidden_zones)
            )
            allowed_cache[k] = ok
            return ok

        # Multi-source A* over LaneNodes
        open_heap: list[tuple[float, float, str]] = []
        g_score: dict[str, float] = {}
        came_from: dict[str, str] = {}
        start_proj_s: dict[str, float] = {}

        for s_cost, sk, ps in starts:
            node = self.nodes[sk]
            init_g = s_cost + max(0.0, node.length_m - ps)
            g_score[sk] = init_g
            start_proj_s[sk] = ps
            h = math.hypot(goal_xy[0] - node.end_xy[0], goal_xy[1] - node.end_xy[1])
            heapq.heappush(open_heap, (init_g + h, init_g, sk))

        best_goal_key: str | None = None
        best_goal_total = float("inf")

        # Direct same-lane check first (when start & goal lie on the same legal lane and goal is ahead)
        for s_cost, sk, ps in starts:
            if sk in goal_set:
                g_extra, gs = goal_set[sk]
                if gs + 1.5 >= ps:
                    tot = s_cost + g_extra + max(0.0, gs - ps)
                    if tot < best_goal_total:
                        best_goal_total = tot
                        best_goal_key = sk

        while open_heap:
            f_cur, g_cur, cur = heapq.heappop(open_heap)
            if f_cur > best_goal_total:
                break
            if g_cur > g_score.get(cur, float("inf")) + 1e-6:
                continue

            if cur in goal_set and cur in came_from:
                g_extra, gs = goal_set[cur]
                node = self.nodes[cur]
                # Replace full lane length with actual prefix up to goal projection
                tot = g_cur - node.length_m + gs + g_extra
                if tot < best_goal_total:
                    best_goal_total = tot
                    best_goal_key = cur

            # Never expand outgoing edges PAST a partial-only terminal goal node into a forbidden zone!
            if cur in partial_goal_only:
                continue

            for nxt, trans_cost, kind in self.adj.get(cur, ()):
                if not _is_allowed(nxt):
                    continue
                nnode = self.nodes[nxt]
                edge_len = nnode.length_m if kind != "lane_change" else max(2.0, nnode.length_m * 0.5)
                ng = g_cur + trans_cost + edge_len
                if ng < g_score.get(nxt, float("inf")):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(goal_xy[0] - nnode.end_xy[0], goal_xy[1] - nnode.end_xy[1])
                    # A terminal lane can end far beyond the actual goal.
                    # Include its prefix cost before pruning the A* queue.
                    if self.prefer_local_links and nxt in goal_set:
                        extra, prefix = goal_set[nxt]
                        h = min(h, prefix + extra - nnode.length_m)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))

        if best_goal_key is None:
            # Fallback: reach node closest to goal_xy
            best_goal_key = min(
                g_score.keys(),
                key=lambda k: math.hypot(
                    goal_xy[0] - self.nodes[k].end_xy[0], goal_xy[1] - self.nodes[k].end_xy[1]
                ),
            )

        # Reconstruct node sequence
        seq: list[str] = [best_goal_key]
        cur = best_goal_key
        while cur in came_from:
            cur = came_from[cur]
            seq.append(cur)
        seq.reverse()

        waypoints: list[tuple[float, float]] = [start_xy]
        road_ids: list[str] = []

        for idx, k in enumerate(seq):
            node = self.nodes[k]
            if not road_ids or road_ids[-1] != node.road_id:
                road_ids.append(node.road_id)
            pts = node.points
            # Compute cumulative s on this lane
            diffs = np.diff(pts, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
            s0 = start_proj_s.get(k, 0.0) if idx == 0 else 0.0
            s1 = goal_set[k][1] if (idx == len(seq) - 1 and k in goal_set) else float(cum_s[-1])

            for p_i in range(len(pts)):
                si = float(cum_s[p_i])
                if si < s0 - 0.1 or si > s1 + 0.1:
                    continue
                pt = (float(pts[p_i, 0]), float(pts[p_i, 1]))
                if math.hypot(pt[0] - waypoints[-1][0], pt[1] - waypoints[-1][1]) >= 0.45:
                    waypoints.append(pt)

        # On large real maps, append exact goal_xy if reachable from the legal lane endpoint (<= 10.0 m)
        # without crossing a hard solid border or non-goal forbidden zone (allows pulling cleanly into berths
        # and <= 3 m signal zones while preventing off-road curb cutting).
        goal_tail_d = math.hypot(goal_xy[0] - waypoints[-1][0], goal_xy[1] - waypoints[-1][1])
        if len(self.nodes) <= 40:
            if goal_tail_d >= 0.35:
                waypoints.append(goal_xy)
        elif 0.35 <= goal_tail_d <= 10.0:
            tail_hits_forb = False
            if non_goal_forbidden:
                w0x, w0y = waypoints[-1]
                for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
                    qx = w0x + frac * (goal_xy[0] - w0x)
                    qy = w0y + frac * (goal_xy[1] - w0y)
                    for z in non_goal_forbidden:
                        ex_q, ey_q = world_to_ego(qx, qy, z.cx, z.cy, z.yaw)
                        if abs(ex_q) <= 0.5 * z.length and abs(ey_q) <= 0.5 * z.width:
                            tail_hits_forb = True
                            break
                    if tail_hits_forb:
                        break
            if not tail_hits_forb and not self.chord_crosses_hard_border(waypoints[-1], goal_xy):
                waypoints.append(goal_xy)

        if len(waypoints) < 2:
            waypoints = [start_xy, goal_xy]

        arr = np.array([[p[0], p[1], 0.0] for p in waypoints], dtype=np.float64)
        return build_reference_path(arr, spacing=spacing, smooth_window=5, smooth_passes=1), road_ids

    def snap_to_legal_road(
        self,
        x: float,
        y: float,
        blocked_roads: Iterable[str] = (),
        blocked_lanes: Iterable[str] = (),
        forbidden_zones: Sequence[OBB2D] = (),
    ) -> tuple[float, float] | None:
        """Project `(x, y)` onto the nearest legal drivable lane centerline point using spatial indexing."""
        b_roads = {str(r) for r in blocked_roads}
        b_lanes = {str(l) for l in blocked_lanes}
        best_d = float("inf")
        best_xy: tuple[float, float] | None = None
        checked: set[str] = set()

        def _eval(keys: Iterable[str]) -> None:
            nonlocal best_d, best_xy
            for key in keys:
                if key in checked:
                    continue
                checked.add(key)
                node = self.nodes[key]
                if node.road_id in b_roads or node.lane_id in b_lanes or key in b_lanes:
                    continue
                naabb = self._node_aabbs.get(key)
                if naabb is not None and _point_to_aabb_dist(x, y, naabb) >= best_d:
                    continue
                if forbidden_zones and self._node_hits_forbidden(node, forbidden_zones):
                    continue
                proj = project_point_to_polyline(x, y, node.points, cum_s=node.cum_s)
                if proj.distance < best_d:
                    best_d = proj.distance
                    best_xy = (proj.proj_x, proj.proj_y)

        if len(self.nodes) <= 48:
            _eval(self.nodes.keys())
            return best_xy

        for radius in (30.0, 75.0, 160.0):
            _eval(self.query_nodes_near(x, y, radius_m=radius))
            if best_xy is not None and best_d <= radius:
                return best_xy

        _eval(self.nodes.keys())
        return best_xy


def apply_narrow_gate_offsets(
    base_path: ReferencePath,
    static_obbs: Sequence[OBB2D],
    ego_width_m: float,
    hard_borders: Sequence[np.ndarray] = (),
    lateral_margin_m: float = 0.28,
    border_margin_m: float = 0.24,
    max_shift_m: float = 2.6,
    blend_dist_m: float = 11.0,
    road_graph: DynamicRoadGraph | None = None,
) -> ReferencePath:
    """Smoothly shift `base_path` laterally around static road barriers / narrow water-barrier gates."""
    shifted, _ = apply_narrow_gate_offsets_with_zones(
        base_path=base_path,
        static_obbs=static_obbs,
        ego_width_m=ego_width_m,
        hard_borders=hard_borders,
        lateral_margin_m=lateral_margin_m,
        border_margin_m=border_margin_m,
        max_shift_m=max_shift_m,
        blend_dist_m=blend_dist_m,
        road_graph=road_graph,
    )
    return shifted


def apply_narrow_gate_offsets_with_zones(
    base_path: ReferencePath,
    static_obbs: Sequence[OBB2D],
    ego_width_m: float,
    hard_borders: Sequence[np.ndarray] = (),
    lateral_margin_m: float = 0.28,
    border_margin_m: float = 0.24,
    max_shift_m: float = 2.6,
    blend_dist_m: float = 11.0,
    road_graph: DynamicRoadGraph | None = None,
) -> tuple[ReferencePath, list[tuple[float, float]]]:
    """Smoothly shift `base_path` around narrow gates strictly inside hard yellow borders, returning gate s-ranges."""
    if len(base_path) < 4 or not static_obbs:
        return base_path, []

    n = len(base_path)
    half_ego = 0.5 * ego_width_m + lateral_margin_m
    shifts = np.zeros(n, dtype=np.float64)
    gate_ranges: list[tuple[float, float]] = []

    p_min_x, p_max_x, p_min_y, p_max_y = _polyline_aabb(base_path.points)
    local_border_aabbs: list[tuple[float, float, float, float]] | None = None
    if road_graph is None and hard_borders:
        local_border_aabbs = [_polyline_aabb(b) for b in hard_borders]

    for obb in static_obbs:
        obs_half_span = 0.5 * math.hypot(obb.length, obb.width)
        pad = obs_half_span + half_ego + 2.0
        if obb.cx < p_min_x - pad or obb.cx > p_max_x + pad or obb.cy < p_min_y - pad or obb.cy > p_max_y + pad:
            continue

        proj = base_path.project(obb.cx, obb.cy)
        if proj.distance > obs_half_span + half_ego + 1.5:
            continue

        _, _, _, ph, _, _ = base_path.sample_at_s(proj.s)
        d_ang = obb.yaw - ph
        lat_half = 0.5 * (abs(obb.length * math.sin(d_ang)) + abs(obb.width * math.cos(d_ang)))
        lon_half = 0.5 * (abs(obb.length * math.cos(d_ang)) + abs(obb.width * math.sin(d_ang)))

        obs_d = proj.d
        obs_left = obs_d + lat_half
        obs_right = obs_d - lat_half

        if obs_right > half_ego or obs_left < -half_ego:
            continue

        need_left = obs_left + half_ego
        need_right = obs_right - half_ego

        # Dynamically allow wider lateral shift for wide road-narrowing guardrails (e.g. 8m ob_axis_narrow on 14m road)
        # while always staying clamped by parallel outer SIDE_LINE road boundaries.
        eff_max_shift = max(max_shift_m, min(10.5, abs(obs_d) + lat_half + half_ego + 2.0))
        left_limit = eff_max_shift
        right_limit = -eff_max_shift
        outer_left_limit = eff_max_shift
        outer_right_limit = -eff_max_shift

        if road_graph is not None or hard_borders:
            p_idx = int(np.searchsorted(base_path.s, proj.s).clip(0, n - 1))
            px, py = float(base_path.points[p_idx, 0]), float(base_path.points[p_idx, 1])
            nx = -math.sin(ph)
            ny = math.cos(ph)
            q_rad = max(10.5, eff_max_shift + 4.0)
            if road_graph is not None:
                cand_indices = road_graph.query_hard_border_indices_in_aabb(
                    px - q_rad, px + q_rad, py - q_rad, py + q_rad
                )
                for b_idx in cand_indices:
                    bpts = road_graph.hard_borders[b_idx]
                    bproj = project_point_to_polyline(px, py, bpts, cum_s=road_graph.hard_border_cum_s[b_idx])
                    if bproj.distance > q_rad:
                        continue
                    # Ignore perpendicular crossroad borders (only parallel borders constrain lateral road width!)
                    hdg_diff = abs(angle_diff(bproj.heading, ph))
                    if math.radians(38.0) < hdg_diff < math.radians(142.0):
                        continue
                    b_d = (bproj.proj_x - px) * nx + (bproj.proj_y - py) * ny
                    if bproj.distance > abs(b_d) + 2.2:
                        continue
                    is_outer = road_graph.hard_border_is_outer[b_idx]
                    if b_d > 0.3:
                        lim = b_d - 0.5 * ego_width_m - border_margin_m
                        left_limit = min(left_limit, lim)
                        if is_outer:
                            outer_left_limit = min(outer_left_limit, lim)
                    elif b_d < -0.3:
                        lim = b_d + 0.5 * ego_width_m + border_margin_m
                        right_limit = max(right_limit, lim)
                        if is_outer:
                            outer_right_limit = max(outer_right_limit, lim)
            else:
                assert local_border_aabbs is not None
                for b_idx, bpts in enumerate(hard_borders):
                    bx0, bx1, by0, by1 = local_border_aabbs[b_idx]
                    if bx1 < px - q_rad or bx0 > px + q_rad or by1 < py - q_rad or by0 > py + q_rad:
                        continue
                    bproj = project_point_to_polyline(px, py, bpts)
                    if bproj.distance > q_rad:
                        continue
                    hdg_diff = abs(angle_diff(bproj.heading, ph))
                    if math.radians(38.0) < hdg_diff < math.radians(142.0):
                        continue
                    b_d = (bproj.proj_x - px) * nx + (bproj.proj_y - py) * ny
                    if bproj.distance > abs(b_d) + 2.2:
                        continue
                    if b_d > 0.3:
                        lim = b_d - 0.5 * ego_width_m - border_margin_m
                        left_limit = min(left_limit, lim)
                        outer_left_limit = min(outer_left_limit, lim)
                    elif b_d < -0.3:
                        lim = b_d + 0.5 * ego_width_m + border_margin_m
                        right_limit = max(right_limit, lim)
                        outer_right_limit = max(outer_right_limit, lim)

        # Prefer strictly respecting ALL hard borders (including MIDDLE_LINE).
        # ONLY if BOTH sides are physically impassable inside MIDDLE_LINE (e.g., 8m guardrail ob_axis_narrow
        # or full-lane parked vehicle), fall back to outer SIDE_LINE road limits to avoid crashing!
        strict_left_ok = left_limit > obs_left + 0.5 * ego_width_m + 0.08
        strict_right_ok = right_limit < obs_right - 0.5 * ego_width_m - 0.08
        eff_left_lim = left_limit
        eff_right_lim = right_limit
        if not strict_left_ok and not strict_right_ok:
            if (
                outer_left_limit > obs_left + 0.5 * ego_width_m + 0.08
                or outer_right_limit < obs_right - 0.5 * ego_width_m - 0.08
            ):
                eff_left_lim = outer_left_limit
                eff_right_lim = outer_right_limit

        safe_lo = min(0.0, eff_right_lim)
        safe_hi = max(0.0, eff_left_lim)
        left_clear = eff_left_lim - need_left
        right_clear = need_right - eff_right_lim

        if left_clear >= right_clear and eff_left_lim > obs_left + 0.5 * ego_width_m:
            target_shift = clamp(
                0.5 * (obs_left + 0.5 * ego_width_m + eff_left_lim), need_left, max(need_left, eff_left_lim)
            )
            target_shift = clamp(target_shift, safe_lo, safe_hi)
        elif eff_right_lim < obs_right - 0.5 * ego_width_m:
            target_shift = clamp(
                0.5 * (obs_right - 0.5 * ego_width_m + eff_right_lim), min(need_right, eff_right_lim), need_right
            )
            target_shift = clamp(target_shift, safe_lo, safe_hi)
        else:
            raw_shift = need_left if left_clear >= right_clear else need_right
            target_shift = clamp(raw_shift, safe_lo, safe_hi)

        # Extended downstream plateau (+4.2m) prevents Pure Pursuit lookahead from cutting back early into cone/guardrail!
        s_lo = proj.s - lon_half - 2.8
        s_hi = proj.s + lon_half + 4.2
        eff_blend = max(blend_dist_m, abs(target_shift) * 3.0) if abs(target_shift) > 3.0 else blend_dist_m
        gate_ranges.append((max(0.0, s_lo - 6.0), s_hi + 4.0))

        s_arr = base_path.s
        w = np.zeros(n, dtype=np.float64)
        mask_mid = (s_arr >= s_lo) & (s_arr <= s_hi)
        w[mask_mid] = 1.0
        mask_in = (s_arr > s_lo - eff_blend) & (s_arr < s_lo)
        if np.any(mask_in):
            u = (s_arr[mask_in] - (s_lo - eff_blend)) / eff_blend
            w[mask_in] = 0.5 * (1.0 - np.cos(math.pi * u))
        mask_out = (s_arr > s_hi) & (s_arr < s_hi + eff_blend)
        if np.any(mask_out):
            u = ((s_hi + eff_blend) - s_arr[mask_out]) / eff_blend
            w[mask_out] = 0.5 * (1.0 - np.cos(math.pi * u))
        cand = target_shift * w
        better = np.abs(cand) > np.abs(shifts)
        shifts[better] = cand[better]

    if float(np.max(np.abs(shifts))) < 0.05:
        return base_path, gate_ranges

    new_pts = base_path.points.copy()
    new_pts[:, 0] += -np.sin(base_path.headings) * shifts
    new_pts[:, 1] += np.cos(base_path.headings) * shifts

    return build_reference_path(new_pts, spacing=0.5, smooth_window=7, smooth_passes=1), gate_ranges
