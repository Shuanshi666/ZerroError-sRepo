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
    OBB2D,
    ReferencePath,
    angle_diff,
    build_reference_path,
    clamp,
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


def _chord_crosses_hard_border(
    p0: tuple[float, float],
    p1: tuple[float, float],
    hard_borders: Sequence[np.ndarray],
) -> bool:
    """Return True if straight segment p0->p1 crosses any non-crossable solid/yellow border."""
    if not hard_borders:
        return False
    min_x = min(p0[0], p1[0]) - 0.5
    max_x = max(p0[0], p1[0]) + 0.5
    min_y = min(p0[1], p1[1]) - 0.5
    max_y = max(p0[1], p1[1]) + 0.5
    for bpts in hard_borders:
        if len(bpts) < 2:
            continue
        if float(bpts[:, 0].max()) < min_x or float(bpts[:, 0].min()) > max_x:
            continue
        if float(bpts[:, 1].max()) < min_y or float(bpts[:, 1].min()) > max_y:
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
    """Directed road/lane graph built from `static_data.roads` with dynamic exclusion & A* routing."""

    def __init__(self, roads: Sequence[RoadInfo]) -> None:
        self.roads: list[RoadInfo] = list(roads)
        self.road_by_id: dict[str, RoadInfo] = {str(r.id): r for r in self.roads}
        self.nodes: dict[str, LaneNode] = {}
        self.road_to_nodes: dict[str, list[str]] = {}
        self.adj: dict[str, list[tuple[str, float, str]]] = {}  # u -> [(v, transition_cost, kind)]
        self.hard_borders: list[np.ndarray] = extract_yellow_border_segments(self.roads)
        self.map_bounds: tuple[float, float, float, float] = (-1000.0, 1000.0, -1000.0, 1000.0)
        self._build_graph()

    def _build_graph(self) -> None:
        all_xs: list[float] = []
        all_ys: list[float] = []

        for rd in self.roads:
            rid = str(rd.id)
            node_keys: list[str] = []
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
                all_xs.extend(pts[:, 0].tolist())
                all_ys.extend(pts[:, 1].tolist())

                # Compute start/end tangents safely
                s_dx, s_dy = float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1])
                e_dx, e_dy = float(pts[-1, 0] - pts[-2, 0]), float(pts[-1, 1] - pts[-2, 1])
                s_yaw = math.atan2(s_dy, s_dx)
                e_yaw = math.atan2(e_dy, e_dx)

                lid = str(lane.id)
                key = f"{rid}:{lid}"
                self.nodes[key] = LaneNode(
                    key=key,
                    road_id=rid,
                    lane_id=lid,
                    lane=lane,
                    road=rd,
                    points=pts,
                    start_xy=(float(pts[0, 0]), float(pts[0, 1])),
                    end_xy=(float(pts[-1, 0]), float(pts[-1, 1])),
                    start_yaw=s_yaw,
                    end_yaw=e_yaw,
                    length_m=total_len,
                    width_m=max(float(lane.width or 3.5), 2.5),
                )
                self.adj[key] = []
                node_keys.append(key)
            self.road_to_nodes[rid] = node_keys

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
        # Never create illegal shortcuts across solid/yellow road borders on real multi-road maps!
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
            for other_key in all_keys:
                if other_key == key or other_key in existing_targets:
                    continue
                other = self.nodes[other_key]
                if other.road_id == node.road_id:
                    continue
                gap = math.hypot(other.start_xy[0] - node.end_xy[0], other.start_xy[1] - node.end_xy[1])
                if gap > max_gap:
                    continue
                d_ang = abs(angle_diff(other.start_yaw, node.end_yaw))
                if d_ang > max_ang:
                    continue
                if gap > 2.5:
                    conn_ang = math.atan2(other.start_xy[1] - node.end_xy[1], other.start_xy[0] - node.end_xy[0])
                    if abs(angle_diff(conn_ang, node.end_yaw)) > (math.radians(85.0) if is_large_real_map else math.radians(105.0)):
                        continue
                    if is_large_real_map and _chord_crosses_hard_border(node.end_xy, other.start_xy, self.hard_borders):
                        continue
                self.adj[key].append((other_key, gap + 2.5 * d_ang + 1.5, "geom_link"))

    def is_inside_map(self, x: float, y: float, margin: float = 1.5) -> bool:
        x0, x1, y0, y1 = self.map_bounds
        return (x0 - margin) <= x <= (x1 + margin) and (y0 - margin) <= y <= (y1 + margin)

    def _node_hits_forbidden(self, node: LaneNode, forbidden_zones: Sequence[OBB2D]) -> bool:
        if not forbidden_zones:
            return False
        # Sample along lane points (every point + segment midpoints)
        pts = node.points
        for idx in range(len(pts)):
            px, py = float(pts[idx, 0]), float(pts[idx, 1])
            for z in forbidden_zones:
                ex, ey = world_to_ego(px, py, z.cx, z.cy, z.yaw)
                if abs(ex) <= 0.5 * z.length and abs(ey) <= 0.5 * z.width:
                    return True
            if idx + 1 < len(pts):
                mx = 0.5 * (px + float(pts[idx + 1, 0]))
                my = 0.5 * (py + float(pts[idx + 1, 1]))
                for z in forbidden_zones:
                    ex, ey = world_to_ego(mx, my, z.cx, z.cy, z.yaw)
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
    ) -> list[tuple[float, str, float]]:
        """Return top-K closest legal lane nodes as `(score, node_key, proj_s)`."""
        b_roads = blocked_roads or set()
        b_lanes = blocked_lanes or set()
        scored: list[tuple[float, str, float]] = []

        for key, node in self.nodes.items():
            if node.road_id in b_roads or node.lane_id in b_lanes or key in b_lanes:
                continue
            if forbidden_zones and self._node_hits_forbidden(node, forbidden_zones):
                continue
            proj = project_point_to_polyline(x, y, node.points)
            # Heading cost encourages matching same-direction lane on bidirectional roads
            hdg_pen = 0.0
            if yaw_rad is not None:
                d_ang = abs(angle_diff(proj.heading, yaw_rad))
                if d_ang > math.radians(100.0):
                    hdg_pen = 18.0 + 6.0 * d_ang
                else:
                    hdg_pen = 2.0 * d_ang
            scored.append((proj.distance + hdg_pen, key, proj.s))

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

        starts = self.find_nearest_nodes(
            start_xy[0], start_xy[1], yaw_rad=start_yaw, blocked_roads=b_roads, blocked_lanes=b_lanes,
            forbidden_zones=forbidden_zones, top_k=4,
        )
        goals = self.find_nearest_nodes(
            goal_xy[0], goal_xy[1], yaw_rad=None, blocked_roads=b_roads, blocked_lanes=b_lanes,
            forbidden_zones=forbidden_zones, top_k=6,
        )
        if not starts or not goals:
            arr = np.array([[start_xy[0], start_xy[1], 0.0], [goal_xy[0], goal_xy[1], 0.0]], dtype=np.float64)
            return build_reference_path(arr, spacing=spacing, smooth_window=5), []

        # Penalize goal candidates whose direct tail segment from lane to goal_xy cuts across a non-goal
        # forbidden zone (e.g., routing straight across a roundabout geofence to reach a blocked north road!)
        non_goal_forbidden: list[OBB2D] = []
        for z in forbidden_zones:
            ex_g, ey_g = world_to_ego(goal_xy[0], goal_xy[1], z.cx, z.cy, z.yaw)
            if abs(ex_g) > 0.5 * z.length or abs(ey_g) > 0.5 * z.width:
                non_goal_forbidden.append(z)

        goal_set: dict[str, tuple[float, float]] = {}
        for score, k, ps in goals:
            extra_pen = 0.0
            if non_goal_forbidden and score > 2.5:
                proj_g = project_point_to_polyline(goal_xy[0], goal_xy[1], self.nodes[k].points)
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

        # On large real maps, only append exact goal_xy if it is close to the legal lane endpoint (<= 4.2 m)
        # and does not cross a solid border (prevents driving off-road across curbs into buildings!).
        # On compact maps (<= 40 lanes), keep direct tail connection to support partial-road approaches before zones.
        goal_tail_d = math.hypot(goal_xy[0] - waypoints[-1][0], goal_xy[1] - waypoints[-1][1])
        if len(self.nodes) <= 40:
            if goal_tail_d >= 0.35:
                waypoints.append(goal_xy)
        elif 0.35 <= goal_tail_d <= 4.2:
            if not _chord_crosses_hard_border(waypoints[-1], goal_xy, self.hard_borders):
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
        """Project `(x, y)` onto the nearest legal drivable lane centerline point."""
        b_roads = {str(r) for r in blocked_roads}
        b_lanes = {str(l) for l in blocked_lanes}
        best_d = float("inf")
        best_xy: tuple[float, float] | None = None
        for key, node in self.nodes.items():
            if node.road_id in b_roads or node.lane_id in b_lanes or key in b_lanes:
                continue
            if forbidden_zones and self._node_hits_forbidden(node, forbidden_zones):
                continue
            proj = project_point_to_polyline(x, y, node.points)
            if proj.distance < best_d:
                best_d = proj.distance
                best_xy = (proj.proj_x, proj.proj_y)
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
) -> tuple[ReferencePath, list[tuple[float, float]]]:
    """Smoothly shift `base_path` around narrow gates strictly inside hard yellow borders, returning gate s-ranges."""
    if len(base_path) < 4 or not static_obbs:
        return base_path, []

    n = len(base_path)
    half_ego = 0.5 * ego_width_m + lateral_margin_m
    shifts = np.zeros(n, dtype=np.float64)
    gate_ranges: list[tuple[float, float]] = []

    for obb in static_obbs:
        proj = base_path.project(obb.cx, obb.cy)
        obs_half_span = 0.5 * math.hypot(obb.length, obb.width)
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

        left_limit = max_shift_m
        right_limit = -max_shift_m
        if hard_borders:
            px, py = float(base_path.points[int(np.searchsorted(base_path.s, proj.s).clip(0, n - 1)), 0]), float(
                base_path.points[int(np.searchsorted(base_path.s, proj.s).clip(0, n - 1)), 1]
            )
            nx = -math.sin(ph)
            ny = math.cos(ph)
            for bpts in hard_borders:
                bproj = project_point_to_polyline(px, py, bpts)
                if bproj.distance > 10.0:
                    continue
                b_d = (bproj.proj_x - px) * nx + (bproj.proj_y - py) * ny
                if b_d > 0.3:
                    left_limit = min(left_limit, b_d - 0.5 * ego_width_m - border_margin_m)
                elif b_d < -0.3:
                    right_limit = max(right_limit, b_d + 0.5 * ego_width_m + border_margin_m)

        safe_lo = min(0.0, right_limit)
        safe_hi = max(0.0, left_limit)
        left_clear = left_limit - need_left
        right_clear = need_right - right_limit

        if left_clear >= right_clear and left_limit > obs_left + 0.5 * ego_width_m:
            target_shift = clamp(0.5 * (obs_left + 0.5 * ego_width_m + left_limit), need_left, max(need_left, left_limit))
            target_shift = clamp(target_shift, safe_lo, safe_hi)
        elif right_limit < obs_right - 0.5 * ego_width_m:
            target_shift = clamp(0.5 * (obs_right - 0.5 * ego_width_m + right_limit), min(need_right, right_limit), need_right)
            target_shift = clamp(target_shift, safe_lo, safe_hi)
        else:
            # Strictly respect yellow solid borders even in tight squeeze (never cross hard border!)
            raw_shift = need_left if left_clear >= right_clear else need_right
            target_shift = clamp(raw_shift, safe_lo, safe_hi)

        s_lo = proj.s - lon_half - 1.5
        s_hi = proj.s + lon_half + 1.5
        gate_ranges.append((max(0.0, s_lo - 6.0), s_hi + 4.0))
        for i in range(n):
            si = float(base_path.s[i])
            if s_lo <= si <= s_hi:
                w = 1.0
            elif s_lo - blend_dist_m < si < s_lo:
                u = (si - (s_lo - blend_dist_m)) / blend_dist_m
                w = 0.5 * (1.0 - math.cos(math.pi * u))
            elif s_hi < si < s_hi + blend_dist_m:
                u = ((s_hi + blend_dist_m) - si) / blend_dist_m
                w = 0.5 * (1.0 - math.cos(math.pi * u))
            else:
                continue
            cand = target_shift * w
            if abs(cand) > abs(shifts[i]):
                shifts[i] = cand

    if float(np.max(np.abs(shifts))) < 0.05:
        return base_path, gate_ranges

    new_pts = base_path.points.copy()
    for i in range(n):
        d = float(shifts[i])
        if abs(d) < 1e-4:
            continue
        hdg = float(base_path.headings[i])
        new_pts[i, 0] += -math.sin(hdg) * d
        new_pts[i, 1] += math.cos(hdg) * d

    return build_reference_path(new_pts, spacing=0.5, smooth_window=7, smooth_passes=1), gate_ranges
