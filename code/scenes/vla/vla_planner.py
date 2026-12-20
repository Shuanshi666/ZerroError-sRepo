"""Shared planning, patrol routing, and static-vehicle tracking utilities for VLA Tasks 1, 2, and 3."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Sequence

import numpy as np

from metacar import BuildingInfo, ObstacleInfo, ObstacleType, RegionInfo, RegionType

from core import (
    OBB2D,
    ParkingSlot,
    ParkingType,
    ReferencePath,
    angle_diff,
    build_reference_path,
    metacar_ori_z_to_yaw,
    obb_intersects,
    obstacle_world_velocity,
    world_to_ego,
    wrap_angle,
)

NON_BLOCKING_OBS_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)

TASK_VEHICLE_OBS_TYPES = frozenset(
    {
        ObstacleType.CAR,
        ObstacleType.TRUCK,
        ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE,
        ObstacleType.MOTORCYCLE,
        ObstacleType.RIDER,
        ObstacleType.BICYCLE,
        ObstacleType.BICYCLE_STATIC,
        ObstacleType.DYNAMIC,
        ObstacleType.UNKNOWN,
    }
)

_OCCUPIED_TOKENS = ("occupied", "restricted", "unavailable", "disabled", "no_parking", "false")


def building_to_obb(bld: BuildingInfo) -> OBB2D:
    return OBB2D(
        cx=float(bld.pos_x),
        cy=float(bld.pos_y),
        yaw=metacar_ori_z_to_yaw(float(bld.ori_z)),
        length=max(float(bld.length), 2.0),
        width=max(float(bld.width), 2.0),
    )


def region_to_obb(reg: RegionInfo) -> OBB2D:
    return OBB2D(
        cx=float(reg.pos_x),
        cy=float(reg.pos_y),
        yaw=metacar_ori_z_to_yaw(float(reg.ori_z)),
        length=max(float(reg.length), 2.0),
        width=max(float(reg.width), 2.0),
    )


def obstacle_to_obb(obs: ObstacleInfo, min_size: float = 0.7) -> OBB2D:
    return OBB2D(
        cx=float(obs.pos_x),
        cy=float(obs.pos_y),
        yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
        length=max(float(obs.length), min_size),
        width=max(float(obs.width), min_size),
    )


def point_in_obb_margin(x: float, y: float, obb: OBB2D, margin: float = 0.0) -> bool:
    ex, ey = world_to_ego(x, y, obb.cx, obb.cy, obb.yaw)
    return abs(ex) <= 0.5 * obb.length + margin and abs(ey) <= 0.5 * obb.width + margin


class StaticVehicleTracker:
    """Distinguishes stationary VLA task vehicles from moving dynamic traffic.

    Per VLA Task 2 & Task 3 rules, moving dynamic vehicles carry no sticker IDs and
    must only be yielded/avoided, NEVER reported.
    """

    def __init__(
        self,
        speed_thresh_mps: float = 0.25,
        disp_thresh_m: float = 0.65,
        min_confirm_frames: int = 2,
    ) -> None:
        self.speed_thresh_mps = speed_thresh_mps
        self.disp_thresh_m = disp_thresh_m
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self._first_pos: dict[int, tuple[float, float]] = {}
        self._seen_frames: dict[int, int] = {}
        self._dynamic_ids: set[int] = set()
        self._latest_obs: dict[int, ObstacleInfo] = {}

    def reset(self) -> None:
        self._first_pos.clear()
        self._seen_frames.clear()
        self._dynamic_ids.clear()
        self._latest_obs.clear()

    def update(self, obstacles: Sequence[ObstacleInfo]) -> list[ObstacleInfo]:
        """Update tracker with current frame obstacles and return confirmed static vehicles."""
        for obs in obstacles:
            if obs.type not in TASK_VEHICLE_OBS_TYPES:
                continue
            oid = int(obs.id)
            px, py = float(obs.pos_x), float(obs.pos_y)
            vx_w, vy_w = obstacle_world_velocity(obs)
            spd = math.hypot(vx_w, vy_w)

            if oid not in self._first_pos:
                self._first_pos[oid] = (px, py)
                self._seen_frames[oid] = 1
            else:
                self._seen_frames[oid] += 1
                x0, y0 = self._first_pos[oid]
                if math.hypot(px - x0, py - y0) > self.disp_thresh_m:
                    self._dynamic_ids.add(oid)

            if spd > self.speed_thresh_mps:
                self._dynamic_ids.add(oid)
            self._latest_obs[oid] = obs

        return self.get_static_vehicles()

    def is_dynamic(self, obs_id: int) -> bool:
        return int(obs_id) in self._dynamic_ids

    def get_static_vehicles(self) -> list[ObstacleInfo]:
        result: list[ObstacleInfo] = []
        for oid, obs in self._latest_obs.items():
            if oid in self._dynamic_ids:
                continue
            if self._seen_frames.get(oid, 0) >= self.min_confirm_frames:
                result.append(obs)
        result.sort(key=lambda o: int(o.id))
        return result


def _extract_compass_direction(location_phrase: str) -> tuple[float, float] | None:
    """Parse Chinese compass cues (东/南/西/北) in MetaCar world coords (+X=East, -X=West, +Y=North, -Y=South)."""
    if not location_phrase:
        return None
    # Check specific doorway/entrance directional compounds first, then general directional cues
    for token, vec in (
        ("东北", (0.707, 0.707)),
        ("东南", (0.707, -0.707)),
        ("西北", (-0.707, 0.707)),
        ("西南", (-0.707, -0.707)),
        ("东入口", (1.0, 0.0)),
        ("西入口", (-1.0, 0.0)),
        ("北入口", (0.0, 1.0)),
        ("南入口", (0.0, -1.0)),
        ("东门", (1.0, 0.0)),
        ("西门", (-1.0, 0.0)),
        ("北门", (0.0, 1.0)),
        ("南门", (0.0, -1.0)),
        ("东侧", (1.0, 0.0)),
        ("西侧", (-1.0, 0.0)),
        ("北侧", (0.0, 1.0)),
        ("南侧", (0.0, -1.0)),
    ):
        if token in location_phrase:
            return vec
    return None


def _min_distance_to_roads(px: float, py: float, roads: Sequence[Any]) -> float:
    if not roads:
        return 0.0
    best = float("inf")
    for rd in roads:
        lanes = getattr(rd, "lanes", None) or []
        if lanes:
            for lane in lanes:
                pts = getattr(lane, "path_points", None) or []
                for p in pts[:: max(1, len(pts) // 8)]:
                    d = math.hypot(float(p.x) - px, float(p.y) - py)
                    if d < best:
                        best = d
        else:
            bp = getattr(rd, "begin_pos", None)
            ep = getattr(rd, "end_pos", None)
            if bp is not None and ep is not None:
                for p in (bp, ep):
                    d = math.hypot(float(p.x) - px, float(p.y) - py)
                    if d < best:
                        best = d
    return best if math.isfinite(best) else 0.0


def _extract_unit_number(location_phrase: str) -> int | None:
    """Parse Chinese residential unit number ('一单元'->1, '二单元'->2, '三单元'->3)."""
    if not location_phrase:
        return None
    for tok, num in (
        ("一单元", 1),
        ("1单元", 1),
        ("甲单元", 1),
        ("A单元", 1),
        ("二单元", 2),
        ("2单元", 2),
        ("乙单元", 2),
        ("B单元", 2),
        ("三单元", 3),
        ("3单元", 3),
        ("丙单元", 3),
        ("C单元", 3),
    ):
        if tok in location_phrase:
            return num
    return None


def compute_building_entrance_candidates(
    building: BuildingInfo,
    ego_x: float,
    ego_y: float,
    all_buildings: Sequence[BuildingInfo] = (),
    regions: Sequence[RegionInfo] = (),
    obstacles: Sequence[ObstacleInfo] = (),
    clearance_m: float = 4.2,
    location_phrase: str = "",
    roads: Sequence[Any] = (),
) -> list[tuple[float, float]]:
    """Rank all unobstructed doorway stopping points around `building` from most to least likely.

    Incorporates:
    1. Explicit compass cues in `location_phrase` (e.g. '西入口', '南门', '东门', '北门').
    2. Interior courtyard / road-facing primary facade detection so ALL points along the primary
       long facade are tried consecutively BEFORE driving around to the opposite facade.
    3. Chinese residential 2-unit symmetric facade ordering along the long facade:
       West -> Center -> East for 一单元, East -> Center -> West for 二单元 / 三单元.
    4. Center of the 8m x 8m doorway zone (`clearance_m = 4.2`).
    """
    obb = building_to_obb(building)
    hl = 0.5 * obb.length + clearance_m
    hw = 0.5 * obb.width + clearance_m
    c = math.cos(obb.yaw)
    s = math.sin(obb.yaw)

    other_obbs = [building_to_obb(b) for b in all_buildings if b.id != building.id]
    restricted_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
    compass_vec = _extract_compass_direction(location_phrase)
    unit_num = _extract_unit_number(location_phrase)
    has_unit_cue = (unit_num is not None) or ("单元" in (location_phrase or ""))

    is_elongated = max(obb.length, obb.width) / max(min(obb.length, obb.width), 1.0) >= 1.30
    l_is_long = obb.length >= obb.width
    long_span = obb.length if l_is_long else obb.width

    def _to_world(lx: float, ly: float) -> tuple[float, float]:
        return obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c

    def _normal_world(nlx: float, nly: float) -> tuple[float, float]:
        return nlx * c - nly * s, nlx * s + nly * c

    def _is_blocked(wx: float, wy: float) -> bool:
        if any(point_in_obb_margin(wx, wy, b_obb, margin=1.6) for b_obb in other_obbs):
            return True
        if any(point_in_obb_margin(wx, wy, r_obb, margin=0.6) for r_obb in restricted_obbs):
            return True
        for obs in obstacles:
            if obs.type in NON_BLOCKING_OBS_TYPES:
                continue
            if math.hypot(float(obs.pos_x) - wx, float(obs.pos_y) - wy) < 2.6:
                return True
        return False

    def _faces_interior_courtyard(wx: float, wy: float, nwx: float, nwy: float) -> bool:
        """Detect if a facade faces another building row across an open 10..45 m courtyard avenue."""
        if not other_obbs:
            return False
        # Must NOT be blocked immediately in front (0..9 m)
        for d_near in (3.0, 6.0):
            px, py = wx + d_near * nwx, wy + d_near * nwy
            if any(point_in_obb_margin(px, py, b_obb, margin=1.0) for b_obb in other_obbs):
                return False
        # Check if another building sits across the interior courtyard (12..45 m ahead)
        tx_w, ty_w = -nwy, nwx
        for d_far in (14.0, 20.0, 26.0, 34.0, 42.0):
            for lat in (0.0, -8.0, 8.0):
                px = wx + d_far * nwx + lat * tx_w
                py = wy + d_far * nwy + lat * ty_w
                if any(point_in_obb_margin(px, py, b_obb, margin=1.5) for b_obb in other_obbs):
                    return True
        return False

    # Case 1: Explicit compass cue (e.g. '147培训基地西入口') -> compass alignment dominates
    if compass_vec is not None:
        local_specs: list[tuple[float, float, float, float, bool]] = [
            (hl, 0.0, 1.0, 0.0, not l_is_long),
            (-hl, 0.0, -1.0, 0.0, not l_is_long),
            (0.0, hw, 0.0, 1.0, l_is_long),
            (0.0, -hw, 0.0, -1.0, l_is_long),
        ]
        if long_span >= 14.0 or has_unit_cue:
            off = 0.29 * long_span
            if l_is_long and obb.length >= 12.0:
                for lx_off in (-off, off):
                    local_specs.append((lx_off, hw, 0.0, 1.0, True))
                    local_specs.append((lx_off, -hw, 0.0, -1.0, True))
            elif (not l_is_long) and obb.width >= 12.0:
                for ly_off in (-off, off):
                    local_specs.append((hl, ly_off, 1.0, 0.0, True))
                    local_specs.append((-hl, ly_off, -1.0, 0.0, True))

        scored: list[tuple[float, tuple[float, float]]] = []
        for lx, ly, nlx, nly, _ in local_specs:
            wx, wy = _to_world(lx, ly)
            nwx, nwy = _normal_world(nlx, nly)
            blocked = _is_blocked(wx, wy)
            probe_x, probe_y = wx + 3.5 * nwx, wy + 3.5 * nwy
            corridor_tight = any(point_in_obb_margin(probe_x, probe_y, b_obb, margin=1.2) for b_obb in other_obbs)
            dot = nwx * compass_vec[0] + nwy * compass_vec[1]
            cost = (
                math.hypot(wx - ego_x, wy - ego_y)
                + (1000.0 if blocked else 0.0)
                + (40.0 if corridor_tight else 0.0)
                - 85.0 * dot
            )
            if roads:
                cost += 1.4 * min(_min_distance_to_roads(wx, wy, roads), 35.0)
            scored.append((cost, (wx, wy)))
        scored.sort(key=lambda item: item[0])
        unique: list[tuple[float, float]] = []
        for _, pt in scored:
            if all(math.hypot(pt[0] - u[0], pt[1] - u[1]) >= 3.2 for u in unique):
                unique.append(pt)
        return unique if unique else [(obb.cx, obb.cy)]

    # Case 2: No compass cue -> group ALL points along the primary courtyard/road-facing long facade
    # consecutively BEFORE jumping to the opposite facade, ordered by Chinese residential unit convention!
    if l_is_long:
        long_faces = [(0.0, hw, 0.0, 1.0), (0.0, -hw, 0.0, -1.0)]
        gable_faces = [(hl, 0.0, 1.0, 0.0), (-hl, 0.0, -1.0, 0.0)]
        tan_wx, tan_wy = c, s
    else:
        long_faces = [(hl, 0.0, 1.0, 0.0), (-hl, 0.0, -1.0, 0.0)]
        gable_faces = [(0.0, hw, 0.0, 1.0), (0.0, -hw, 0.0, -1.0)]
        tan_wx, tan_wy = -s, c

    # Determine which tangent sign points West (-X, or South -Y for N-S buildings)
    east_proj = tan_wx if abs(tan_wx) >= 0.35 else tan_wy
    west_sign = -1.0 if east_proj >= 0.0 else 1.0
    use_three_pts = (long_span >= 14.0) or (has_unit_cue and long_span >= 10.0)
    off = min(0.355 * long_span, max(0.28 * long_span, 0.5 * long_span - 5.0))

    def _face_offsets(mid_wx: float, mid_wy: float) -> list[float]:
        if not use_three_pts:
            return [0.0]
        u_west = west_sign * off
        u_east = -west_sign * off
        if unit_num == 1:
            return [u_west, 0.0, u_east]
        if unit_num == 2:
            return [u_east, 0.0, u_west]
        if unit_num == 3:
            return [u_east, 0.0, u_west]
        # No specific unit number: start with center, then nearer end, then farther end
        p_w = (mid_wx + u_west * tan_wx, mid_wy + u_west * tan_wy)
        p_e = (mid_wx + u_east * tan_wx, mid_wy + u_east * tan_wy)
        d_w = math.hypot(p_w[0] - ego_x, p_w[1] - ego_y)
        d_e = math.hypot(p_e[0] - ego_x, p_e[1] - ego_y)
        return [0.0, u_west, u_east] if d_w <= d_e else [0.0, u_east, u_west]

    def _score_facade(mid_lx: float, mid_ly: float, nlx: float, nly: float) -> tuple[float, list[tuple[bool, tuple[float, float]]]]:
        mid_wx, mid_wy = _to_world(mid_lx, mid_ly)
        nwx, nwy = _normal_world(nlx, nly)
        offsets = _face_offsets(mid_wx, mid_wy)
        pts: list[tuple[bool, tuple[float, float]]] = []
        blocked_cnt = 0
        for u_off in offsets:
            if l_is_long:
                wx, wy = _to_world(u_off, mid_ly)
            else:
                wx, wy = _to_world(mid_lx, u_off)
            blk = _is_blocked(wx, wy)
            if blk:
                blocked_cnt += 1
            pts.append((blk, (wx, wy)))

        probe_x, probe_y = mid_wx + 3.5 * nwx, mid_wy + 3.5 * nwy
        corridor_tight = any(point_in_obb_margin(probe_x, probe_y, b_obb, margin=1.2) for b_obb in other_obbs)
        courtyard = _faces_interior_courtyard(mid_wx, mid_wy, nwx, nwy)

        face_cost = 0.9 * math.hypot(mid_wx - ego_x, mid_wy - ego_y)
        if blocked_cnt == len(pts):
            face_cost += 1000.0
        elif blocked_cnt > 0:
            face_cost += 40.0 * (blocked_cnt / len(pts))
        if corridor_tight:
            face_cost += 45.0
        if courtyard:
            face_cost -= 38.0
        if roads:
            face_cost += 1.4 * min(_min_distance_to_roads(mid_wx, mid_wy, roads), 35.0)
        return face_cost, pts

    ranked_long = sorted((_score_facade(*spec) for spec in long_faces), key=lambda item: item[0])

    gable_scored: list[tuple[float, bool, tuple[float, float]]] = []
    for gx_l, gy_l, nlx, nly in gable_faces:
        wx, wy = _to_world(gx_l, gy_l)
        nwx, nwy = _normal_world(nlx, nly)
        blk = _is_blocked(wx, wy)
        probe_x, probe_y = wx + 3.5 * nwx, wy + 3.5 * nwy
        tight = any(point_in_obb_margin(probe_x, probe_y, b_obb, margin=1.2) for b_obb in other_obbs)
        gcost = (
            math.hypot(wx - ego_x, wy - ego_y)
            + (1000.0 if blk else 0.0)
            + (45.0 if tight else 0.0)
            + (35.0 if (is_elongated or has_unit_cue) else 0.0)
        )
        if roads:
            gcost += 1.4 * min(_min_distance_to_roads(wx, wy, roads), 35.0)
        gable_scored.append((gcost, blk, (wx, wy)))
    gable_scored.sort(key=lambda item: item[0])

    ordered_pts: list[tuple[float, float]] = []
    blocked_fallback: list[tuple[float, float]] = []

    if is_elongated or has_unit_cue:
        # All unobstructed points on primary long facade, then secondary long facade, then gables
        for _, face_pts in ranked_long:
            for blk, pt in face_pts:
                (blocked_fallback if blk else ordered_pts).append(pt)
        for _, blk, pt in gable_scored:
            (blocked_fallback if blk else ordered_pts).append(pt)
    else:
        # Compact/square building without unit cue: mix all 4 facades purely by face score
        combined: list[tuple[float, list[tuple[bool, tuple[float, float]]]]] = list(ranked_long)
        for gcost, blk, pt in gable_scored:
            combined.append((gcost, [(blk, pt)]))
        combined.sort(key=lambda item: item[0])
        for _, face_pts in combined:
            for blk, pt in face_pts:
                (blocked_fallback if blk else ordered_pts).append(pt)

    unique_out: list[tuple[float, float]] = []
    for pt in ordered_pts + blocked_fallback:
        if all(math.hypot(pt[0] - u[0], pt[1] - u[1]) >= 3.0 for u in unique_out):
            unique_out.append(pt)
    return unique_out if unique_out else [(obb.cx, obb.cy)]


def compute_building_entrance_goal(
    building: BuildingInfo,
    ego_x: float,
    ego_y: float,
    all_buildings: Sequence[BuildingInfo] = (),
    regions: Sequence[RegionInfo] = (),
    obstacles: Sequence[ObstacleInfo] = (),
    clearance_m: float = 4.2,
    location_phrase: str = "",
    roads: Sequence[Any] = (),
) -> tuple[float, float]:
    """Compute the top-ranked unobstructed stopping point inside the 8m x 8m doorway zone of a building."""
    cands = compute_building_entrance_candidates(
        building=building,
        ego_x=ego_x,
        ego_y=ego_y,
        all_buildings=all_buildings,
        regions=regions,
        obstacles=obstacles,
        clearance_m=clearance_m,
        location_phrase=location_phrase,
        roads=roads,
    )
    return cands[0]


def find_nearest_empty_vla_slot(
    ego_x: float,
    ego_y: float,
    regions: Sequence[RegionInfo],
    obstacles: Sequence[ObstacleInfo],
    near_point: tuple[float, float] | None = None,
    ego_yaw: float | None = None,
) -> ParkingSlot | None:
    """Locate the closest unoccupied parking slot and auto-infer VERTICAL vs PARALLEL type."""
    ref_x, ref_y = near_point if near_point is not None else (ego_x, ego_y)
    restricted_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

    blocking_obbs: list[OBB2D] = []
    for obs in obstacles:
        if obs.type in NON_BLOCKING_OBS_TYPES:
            continue
        blocking_obbs.append(obstacle_to_obb(obs, min_size=0.8))

    def _infer_slot_type(sx: float, sy: float, syaw: float, slen: float, sw: float) -> ParkingType:
        # Parallel bays are longer relative to aisle alignment; vertical bays sit roughly perpendicular to approach.
        if slen >= 5.8 and sw <= 2.65 and ego_yaw is not None:
            d_ang = abs(angle_diff(syaw, ego_yaw))
            if d_ang < math.radians(35.0) or d_ang > math.radians(145.0):
                return ParkingType.PARALLEL
        return ParkingType.VERTICAL

    candidates: list[tuple[float, ParkingSlot]] = []

    # 1. Explicit PARKING_SLOT obstacles
    for obs in obstacles:
        if obs.type != ObstacleType.PARKING_SLOT:
            continue
        info = (obs.extra_info or "").lower()
        if any(tok in info for tok in _OCCUPIED_TOKENS):
            continue
        slot_yaw = metacar_ori_z_to_yaw(float(obs.ori_z))
        slot_len = max(float(obs.length), 5.2)
        slot_w = max(float(obs.width), 2.4)
        slot_obb = OBB2D(float(obs.pos_x), float(obs.pos_y), slot_yaw, slot_len * 0.85, slot_w * 0.85)
        if any(obb_intersects(slot_obb, b) for b in blocking_obbs):
            continue
        if any(obb_intersects(slot_obb, r) for r in restricted_obbs):
            continue
        _, ey = world_to_ego(ego_x, ego_y, float(obs.pos_x), float(obs.pos_y), slot_yaw)
        dist = math.hypot(float(obs.pos_x) - ref_x, float(obs.pos_y) - ref_y)
        candidates.append(
            (
                dist,
                ParkingSlot(
                    center_x=float(obs.pos_x),
                    center_y=float(obs.pos_y),
                    center_z=float(obs.pos_z),
                    yaw_rad=slot_yaw,
                    length=slot_len,
                    width=slot_w,
                    parking_type=_infer_slot_type(float(obs.pos_x), float(obs.pos_y), slot_yaw, slot_len, slot_w),
                    entry_side=1 if ey >= 0.0 else -1,
                ),
            )
        )

    # 2. VLA RegionType.NORMAL_PARKING regions
    for reg in regions:
        if reg.type != RegionType.NORMAL_PARKING:
            continue
        reg_yaw = metacar_ori_z_to_yaw(float(reg.ori_z))
        reg_len = max(float(reg.length), 5.2)
        reg_w = max(float(reg.width), 2.4)

        sub_centers: list[tuple[float, float, float, float, float, ParkingType]] = []
        if reg_len <= 8.0 and reg_w <= 4.2:
            ptype = _infer_slot_type(float(reg.pos_x), float(reg.pos_y), reg_yaw, reg_len, reg_w)
            sub_centers.append((float(reg.pos_x), float(reg.pos_y), reg_yaw, reg_len, reg_w, ptype))
        else:
            c = math.cos(reg_yaw)
            s = math.sin(reg_yaw)
            if reg_w > reg_len:
                n_bays = max(1, int(reg_w // 2.8))
                step = reg_w / n_bays
                for i in range(n_bays):
                    ly = -0.5 * reg_w + (i + 0.5) * step
                    sub_centers.append(
                        (
                            float(reg.pos_x) - ly * s,
                            float(reg.pos_y) + ly * c,
                            reg_yaw,
                            min(reg_len, 5.5),
                            min(step, 2.7),
                            ParkingType.VERTICAL,
                        )
                    )
            else:
                n_bays = max(1, int(reg_len // 5.8))
                step = reg_len / n_bays
                for i in range(n_bays):
                    lx = -0.5 * reg_len + (i + 0.5) * step
                    sub_centers.append(
                        (
                            float(reg.pos_x) + lx * c,
                            float(reg.pos_y) + lx * s,
                            reg_yaw,
                            min(step, 5.8),
                            min(reg_w, 2.7),
                            ParkingType.PARALLEL,
                        )
                    )

        for cx, cy, syaw, slen, sw, ptype in sub_centers:
            bay_obb = OBB2D(cx, cy, syaw, slen * 0.85, sw * 0.85)
            if any(obb_intersects(bay_obb, b) for b in blocking_obbs):
                continue
            if any(obb_intersects(bay_obb, r) for r in restricted_obbs):
                continue
            _, ey = world_to_ego(ego_x, ego_y, cx, cy, syaw)
            dist = math.hypot(cx - ref_x, cy - ref_y)
            candidates.append(
                (
                    dist,
                    ParkingSlot(
                        center_x=cx,
                        center_y=cy,
                        center_z=float(reg.pos_z),
                        yaw_rad=syaw,
                        length=slen,
                        width=sw,
                        parking_type=ptype,
                        entry_side=1 if ey >= 0.0 else -1,
                    ),
                )
            )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def plan_vla_grid_path(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    buildings: Sequence[BuildingInfo] = (),
    regions: Sequence[RegionInfo] = (),
    obstacles: Sequence[ObstacleInfo] = (),
    resolution: float = 1.0,
    ego_radius: float = 1.55,
    ego_yaw: float | None = None,
    avoid_parking_bays: bool = True,
) -> ReferencePath:
    """Plan a smooth collision-free 2D path using turn-penalized A* with progressive fallback."""
    sx, sy = start_xy
    gx, gy = goal_xy

    def _run_astar(radius_eff: float) -> tuple[bool, list[tuple[float, float]]]:
        static_obbs: list[tuple[OBB2D, float]] = []
        soft_obbs: list[OBB2D] = []

        bld_extra = 0.70 if radius_eff >= ego_radius - 0.05 else 0.38
        for bld in buildings:
            static_obbs.append((building_to_obb(bld), radius_eff + bld_extra))
        for reg in regions:
            r_obb = region_to_obb(reg)
            if reg.type == RegionType.RESTRICTED_PARKING:
                static_obbs.append((r_obb, radius_eff * 0.65))
            elif avoid_parking_bays and reg.type in (RegionType.NORMAL_PARKING, RegionType.FUNCTION_ZONE):
                # Prefer driving on aisles rather than cutting through bays unless start/goal is inside
                if not (point_in_obb_margin(sx, sy, r_obb, 1.0) or point_in_obb_margin(gx, gy, r_obb, 1.0)):
                    soft_obbs.append(r_obb)
        for obs in obstacles:
            if obs.type in NON_BLOCKING_OBS_TYPES:
                continue
            vx_w, vy_w = obstacle_world_velocity(obs)
            if math.hypot(vx_w, vy_w) > 0.5:
                continue
            if math.hypot(float(obs.pos_x) - gx, float(obs.pos_y) - gy) < 1.3:
                continue
            static_obbs.append((obstacle_to_obb(obs, min_size=0.8), radius_eff + 0.30))

        def _is_point_blocked(px: float, py: float) -> bool:
            for obb, margin in static_obbs:
                if point_in_obb_margin(px, py, obb, margin=margin):
                    return True
            return False

        def _segment_clear(p0: tuple[float, float], p1: tuple[float, float]) -> bool:
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            steps = max(2, int(math.ceil(dist / (0.55 * resolution))))
            for k in range(1, steps):
                u = k / steps
                px = p0[0] + u * (p1[0] - p0[0])
                py = p0[1] + u * (p1[1] - p0[1])
                if _is_point_blocked(px, py):
                    return False
            return True

        def _prepend_tangent_arc(pts_in: list[tuple[float, float]]) -> list[tuple[float, float]]:
            """Replace sharp initial heading kink with a smooth cubic-Hermite departure curve tangent to ego_yaw.

            Eliminates full-lock ±1.000 launch steering & tire-scrub stall when goal lies 30..150 deg off nose!
            """
            if ego_yaw is None or len(pts_in) < 2:
                return pts_in
            p0 = pts_in[0]
            # Locate a join point 6..12 m along the polyline
            cum = 0.0
            join_idx = 1
            join_pt = pts_in[1]
            join_tan = math.atan2(pts_in[1][1] - p0[1], pts_in[1][0] - p0[0])
            init_err = abs(angle_diff(join_tan, ego_yaw))
            if init_err <= math.radians(18.0):
                return pts_in

            # Guard against 1D collinear Hermite cusp when goal is directly behind ego (>135 deg):
            # route a smooth lateral U-turn waypoint strictly AWAY from buildings/obstacles instead!
            if init_err > math.radians(135.0):
                left_nx, left_ny = -math.sin(ego_yaw), math.cos(ego_yaw)
                best_uturn: list[tuple[float, float]] | None = None
                for lat_r in (7.5, 6.2, 5.2):
                    for side in (1.0, -1.0):
                        mid1 = (
                            p0[0] + 2.8 * math.cos(ego_yaw) + side * 0.55 * lat_r * left_nx,
                            p0[1] + 2.8 * math.sin(ego_yaw) + side * 0.55 * lat_r * left_ny,
                        )
                        mid2 = (
                            p0[0] + 0.5 * math.cos(ego_yaw) + side * lat_r * left_nx,
                            p0[1] + 0.5 * math.sin(ego_yaw) + side * lat_r * left_ny,
                        )
                        mid3 = (
                            p0[0] - 3.5 * math.cos(ego_yaw) + side * 0.75 * lat_r * left_nx,
                            p0[1] - 3.5 * math.sin(ego_yaw) + side * 0.75 * lat_r * left_ny,
                        )
                        if (
                            not _is_point_blocked(mid1[0], mid1[1])
                            and not _is_point_blocked(mid2[0], mid2[1])
                            and not _is_point_blocked(mid3[0], mid3[1])
                            and _segment_clear(p0, mid1)
                            and _segment_clear(mid1, mid2)
                            and _segment_clear(mid2, mid3)
                            and _segment_clear(mid3, pts_in[-1])
                        ):
                            best_uturn = [p0, mid1, mid2, mid3] + pts_in[1:]
                            break
                    if best_uturn is not None:
                        break
                return best_uturn if best_uturn is not None else pts_in

            total_d = sum(
                math.hypot(pts_in[i + 1][0] - pts_in[i][0], pts_in[i + 1][1] - pts_in[i][1])
                for i in range(len(pts_in) - 1)
            )
            if total_d < 4.5:
                return pts_in

            for lead_dist in (min(13.5, 0.48 * total_d), min(9.0, 0.40 * total_d), min(5.5, 0.30 * total_d)):
                if lead_dist < 3.5:
                    continue
                cum = 0.0
                for idx in range(len(pts_in) - 1):
                    seg = math.hypot(pts_in[idx + 1][0] - pts_in[idx][0], pts_in[idx + 1][1] - pts_in[idx][1])
                    if cum + seg >= lead_dist or idx == len(pts_in) - 2:
                        u = (lead_dist - cum) / max(seg, 1e-6)
                        u = max(0.0, min(1.0, u))
                        join_pt = (
                            pts_in[idx][0] + u * (pts_in[idx + 1][0] - pts_in[idx][0]),
                            pts_in[idx][1] + u * (pts_in[idx + 1][1] - pts_in[idx][1]),
                        )
                        join_tan = math.atan2(pts_in[idx + 1][1] - pts_in[idx][1], pts_in[idx + 1][0] - pts_in[idx][0])
                        join_idx = idx + 1
                        break
                    cum += seg

                chord = math.hypot(join_pt[0] - p0[0], join_pt[1] - p0[1])
                if chord < 2.5:
                    continue
                m_scale = 0.85 * chord
                m0x, m0y = m_scale * math.cos(ego_yaw), m_scale * math.sin(ego_yaw)
                m1x, m1y = m_scale * math.cos(join_tan), m_scale * math.sin(join_tan)

                arc_pts: list[tuple[float, float]] = [p0]
                clear = True
                n_steps = max(8, int(math.ceil(chord / 0.9)))
                for k in range(1, n_steps + 1):
                    t = k / n_steps
                    t2 = t * t
                    t3 = t2 * t
                    h00 = 2 * t3 - 3 * t2 + 1
                    h10 = t3 - 2 * t2 + t
                    h01 = -2 * t3 + 3 * t2
                    h11 = t3 - t2
                    ax = h00 * p0[0] + h10 * m0x + h01 * join_pt[0] + h11 * m1x
                    ay = h00 * p0[1] + h10 * m0y + h01 * join_pt[1] + h11 * m1y
                    if k < n_steps and _is_point_blocked(ax, ay):
                        clear = False
                        break
                    arc_pts.append((ax, ay))
                if clear:
                    tail = [p for p in pts_in[join_idx:] if math.hypot(p[0] - join_pt[0], p[1] - join_pt[1]) > 0.4]
                    return arc_pts + tail
            return pts_in

        # Straight-line shortcut if completely clear (curved smoothly from ego_yaw if bearing > 18 deg!)
        seg_dist = math.hypot(gx - sx, gy - sy)
        if _segment_clear(start_xy, goal_xy):
            if ego_yaw is None or seg_dist <= 4.0:
                return True, [start_xy, goal_xy]
            ang_to_goal = math.atan2(gy - sy, gx - sx)
            if abs(angle_diff(ang_to_goal, ego_yaw)) < math.radians(18.0):
                return True, [start_xy, goal_xy]
            curved = _prepend_tangent_arc([start_xy, goal_xy])
            if len(curved) > 2:
                return True, curved

        xs = [sx, gx] + [obb.cx for obb, _ in static_obbs]
        ys = [sy, gy] + [obb.cy for obb, _ in static_obbs]
        pad = 24.0
        min_x = min(xs) - pad
        max_x = max(xs) + pad
        min_y = min(ys) - pad
        max_y = max(ys) + pad

        nx = max(10, min(420, int(math.ceil((max_x - min_x) / resolution)) + 1))
        ny = max(10, min(420, int(math.ceil((max_y - min_y) / resolution)) + 1))
        res_x = (max_x - min_x) / max(nx - 1, 1)
        res_y = (max_y - min_y) / max(ny - 1, 1)

        def to_cell(x: float, y: float) -> tuple[int, int]:
            ix = max(0, min(nx - 1, int(round((x - min_x) / res_x))))
            iy = max(0, min(ny - 1, int(round((y - min_y) / res_y))))
            return ix, iy

        def to_world(ix: int, iy: int) -> tuple[float, float]:
            return min_x + ix * res_x, min_y + iy * res_y

        start_cell = to_cell(sx, sy)
        goal_cell = to_cell(gx, gy)

        blocked_grid = np.zeros((nx, ny), dtype=bool)
        for obb, margin in static_obbs:
            rad = 0.5 * math.hypot(obb.length, obb.width) + margin
            ix0, iy0 = to_cell(obb.cx - rad, obb.cy - rad)
            ix1, iy1 = to_cell(obb.cx + rad, obb.cy + rad)
            for ix in range(ix0, ix1 + 1):
                wx = min_x + ix * res_x
                for iy in range(iy0, iy1 + 1):
                    wy = min_y + iy * res_y
                    if point_in_obb_margin(wx, wy, obb, margin=margin):
                        blocked_grid[ix, iy] = True

        soft_grid = np.zeros((nx, ny), dtype=bool)
        for obb in soft_obbs:
            rad = 0.5 * math.hypot(obb.length, obb.width)
            ix0, iy0 = to_cell(obb.cx - rad, obb.cy - rad)
            ix1, iy1 = to_cell(obb.cx + rad, obb.cy + rad)
            for ix in range(ix0, ix1 + 1):
                wx = min_x + ix * res_x
                for iy in range(iy0, iy1 + 1):
                    wy = min_y + iy * res_y
                    if point_in_obb_margin(wx, wy, obb, margin=0.0):
                        soft_grid[ix, iy] = True

        blocked_grid[start_cell] = False
        blocked_grid[goal_cell] = False

        neighbors = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        ]

        open_heap: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start_cell)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start_cell: 0.0}
        found = False
        best_cell = start_cell
        best_h = math.hypot(goal_cell[0] - start_cell[0], goal_cell[1] - start_cell[1])
        max_expansions = 35000
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, g_cur, cur = heapq.heappop(open_heap)
            if cur == goal_cell:
                found = True
                best_cell = cur
                break
            if g_cur > g_score.get(cur, float("inf")) + 1e-6:
                continue
            expansions += 1
            cx_i, cy_i = cur
            h_cur = math.hypot(goal_cell[0] - cx_i, goal_cell[1] - cy_i)
            if h_cur < best_h:
                best_h = h_cur
                best_cell = cur

            prev = came_from.get(cur)
            for dx, dy, step_cost in neighbors:
                nx_i, ny_i = cx_i + dx, cy_i + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                if blocked_grid[nx_i, ny_i]:
                    continue
                extra = 0.0
                if soft_grid[nx_i, ny_i]:
                    extra += 1.5 * step_cost
                # Smoothness turn penalty + initial heading alignment preference
                if prev is not None:
                    pdx = cx_i - prev[0]
                    pdy = cy_i - prev[1]
                    if (pdx, pdy) != (dx, dy):
                        extra += 0.18
                elif ego_yaw is not None:
                    step_ang = math.atan2(dy * res_y, dx * res_x)
                    extra += 0.35 * abs(angle_diff(step_ang, ego_yaw))

                nxt = (nx_i, ny_i)
                ng = g_cur + step_cost + extra
                if ng < g_score.get(nxt, float("inf")):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(goal_cell[0] - nx_i, goal_cell[1] - ny_i)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))

        end_cell = goal_cell if found else best_cell
        if end_cell == start_cell and not found:
            return False, []

        cells: list[tuple[int, int]] = [end_cell]
        cur = end_cell
        while cur in came_from:
            cur = came_from[cur]
            cells.append(cur)
        cells.reverse()

        raw_pts: list[tuple[float, float]] = [start_xy]
        for cell in cells[1:-1]:
            raw_pts.append(to_world(cell[0], cell[1]))
        raw_pts.append(goal_xy if found else to_world(end_cell[0], end_cell[1]))

        pruned: list[tuple[float, float]] = [raw_pts[0]]
        anchor = 0
        while anchor < len(raw_pts) - 1:
            furthest = anchor + 1
            for probe in range(len(raw_pts) - 1, anchor, -1):
                if _segment_clear(raw_pts[anchor], raw_pts[probe]):
                    furthest = probe
                    break
            pruned.append(raw_pts[furthest])
            anchor = furthest

        def _round_polyline_corners(pts_in: list[tuple[float, float]]) -> list[tuple[float, float]]:
            """Replace sharp A* polygonal corners with unobstructed C1 quadratic Bezier corner fillets.

            When an A* corner hugs an inner obstacle corner (e.g. a building corner), shifts the apex
            outward into open intersection space before applying a C1 tangent-continuous fillet,
            lowering corner curvature from ~0.40 to <=0.12 so vehicles cruise turns at 4.5-5.5 m/s!
            """
            if len(pts_in) < 3:
                return pts_in

            # Step 0: Collapse short grid-aliasing micro-edges (< 3.5 m) flanked by long segments (>= 5.0 m)
            # into their clean ray-intersection apex so minor start offsets never skip corner filleting!
            collapsed = list(pts_in)
            changed = True
            while changed and len(collapsed) >= 4:
                changed = False
                for i in range(1, len(collapsed) - 2):
                    p0, p1, p2, p3 = collapsed[i - 1], collapsed[i], collapsed[i + 1], collapsed[i + 2]
                    l01 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    l12 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    l23 = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
                    if l12 < 3.5 and l01 >= 5.0 and l23 >= 5.0:
                        d1x, d1y = (p1[0] - p0[0]) / l01, (p1[1] - p0[1]) / l01
                        d2x, d2y = (p3[0] - p2[0]) / l23, (p3[1] - p2[1]) / l23
                        denom = d1x * d2y - d1y * d2x
                        if abs(denom) > 0.15:
                            rx, ry = p2[0] - p1[0], p2[1] - p1[1]
                            t = (rx * d2y - ry * d2x) / denom
                            if -1.0 <= t <= 6.0:
                                apex = (p1[0] + t * d1x, p1[1] + t * d1y)
                                if (
                                    not _is_point_blocked(apex[0], apex[1])
                                    and _segment_clear(p0, apex)
                                    and _segment_clear(apex, p3)
                                ):
                                    collapsed = collapsed[:i] + [apex] + collapsed[i + 2 :]
                                    changed = True
                                    break

            # Step 1: Push tight inner-obstacle corners outward into open space when clear
            adjusted = list(collapsed)
            for i in range(1, len(adjusted) - 1):
                p_prev = adjusted[i - 1]
                p_cur = adjusted[i]
                p_next = adjusted[i + 1]
                v_in_x, v_in_y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
                v_out_x, v_out_y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
                l_in = math.hypot(v_in_x, v_in_y)
                l_out = math.hypot(v_out_x, v_out_y)
                if l_in < 3.0 or l_out < 3.0:
                    continue
                turn_ang = abs(angle_diff(math.atan2(v_out_y, v_out_x), math.atan2(v_in_y, v_in_x)))
                if turn_ang < math.radians(18.0):
                    continue
                u_in_x, u_in_y = v_in_x / l_in, v_in_y / l_in
                u_out_x, u_out_y = v_out_x / l_out, v_out_y / l_out
                bx, by = u_in_x - u_out_x, u_in_y - u_out_y
                bnorm = math.hypot(bx, by)
                if bnorm < 1e-4:
                    continue
                bx /= bnorm
                by /= bnorm
                # Check if shifting the corner outward into open intersection space is completely clear
                for shift in (5.0, 3.5, 2.2):
                    cand = (p_cur[0] + shift * bx, p_cur[1] + shift * by)
                    if (
                        not _is_point_blocked(cand[0], cand[1])
                        and _segment_clear(p_prev, cand)
                        and _segment_clear(cand, p_next)
                    ):
                        adjusted[i] = cand
                        break

            # Step 2: Apply C1 tangent-continuous quadratic Bezier fillets at every corner > 12 deg
            out_pts: list[tuple[float, float]] = [adjusted[0]]
            for i in range(1, len(adjusted) - 1):
                p_prev = out_pts[-1]
                p_cur = adjusted[i]
                p_next = adjusted[i + 1]
                v_in_x, v_in_y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
                v_out_x, v_out_y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
                l_in = math.hypot(v_in_x, v_in_y)
                l_out = math.hypot(v_out_x, v_out_y)
                if l_in < 2.2 or l_out < 2.2:
                    out_pts.append(p_cur)
                    continue
                ang_in = math.atan2(v_in_y, v_in_x)
                ang_out = math.atan2(v_out_y, v_out_x)
                turn_ang = abs(angle_diff(ang_out, ang_in))
                if turn_ang < math.radians(12.0):
                    out_pts.append(p_cur)
                    continue

                u_in_x, u_in_y = v_in_x / l_in, v_in_y / l_in
                u_out_x, u_out_y = v_out_x / l_out, v_out_y / l_out
                max_cut = min(0.45 * l_in, 0.45 * l_out)
                placed_fillet = False
                for desired_cut in (10.5, 8.0, 6.0, 4.2, 2.6):
                    d_cut = min(desired_cut, max_cut)
                    if d_cut < 1.6:
                        continue
                    ax, ay = p_cur[0] - d_cut * u_in_x, p_cur[1] - d_cut * u_in_y
                    bx, by = p_cur[0] + d_cut * u_out_x, p_cur[1] + d_cut * u_out_y
                    n_seg = max(8, int(math.ceil(2.0 * d_cut / 1.2)))
                    arc: list[tuple[float, float]] = []
                    clear = True
                    for k in range(n_seg + 1):
                        t = k / n_seg
                        omt = 1.0 - t
                        qx = omt * omt * ax + 2.0 * omt * t * p_cur[0] + t * t * bx
                        qy = omt * omt * ay + 2.0 * omt * t * p_cur[1] + t * t * by
                        if _is_point_blocked(qx, qy):
                            clear = False
                            break
                        arc.append((qx, qy))
                    if clear:
                        for pt in arc:
                            if math.hypot(pt[0] - out_pts[-1][0], pt[1] - out_pts[-1][1]) >= 0.4:
                                out_pts.append(pt)
                        placed_fillet = True
                        break
                if not placed_fillet:
                    out_pts.append(p_cur)
            if math.hypot(adjusted[-1][0] - out_pts[-1][0], adjusted[-1][1] - out_pts[-1][1]) >= 0.2:
                out_pts.append(adjusted[-1])
            return out_pts

        pruned = _round_polyline_corners(pruned)
        pruned = _prepend_tangent_arc(pruned)
        return found, pruned

    # Progressive clearance fallback: never blindly cut through buildings!
    best_partial: list[tuple[float, float]] = []
    for rad in (ego_radius, max(1.15, ego_radius - 0.30), 0.95):
        ok, pts_list = _run_astar(rad)
        if ok and len(pts_list) >= 2:
            arr = np.array([[p[0], p[1], 0.0] for p in pts_list], dtype=np.float64)
            return build_reference_path(arr, spacing=0.5, smooth_window=7, smooth_passes=2)
        if len(pts_list) > len(best_partial):
            best_partial = pts_list

    if len(best_partial) >= 2:
        arr = np.array([[p[0], p[1], 0.0] for p in best_partial], dtype=np.float64)
        return build_reference_path(arr, spacing=0.5, smooth_window=7, smooth_passes=2)

    pts = np.array([[sx, sy, 0.0], [gx, gy, 0.0]], dtype=np.float64)
    return build_reference_path(pts, spacing=0.5, smooth_window=5)


@dataclass(frozen=True)
class InspectionWaypoint:
    """Optimal camera vantage pose to visually inspect a target static vehicle."""

    target_id: int
    target_xy: tuple[float, float]
    vantage_xy: tuple[float, float]
    look_yaw_rad: float


def compute_inspection_vantage(
    target_obs: ObstacleInfo,
    buildings: Sequence[BuildingInfo] = (),
    regions: Sequence[RegionInfo] = (),
    obstacles: Sequence[ObstacleInfo] = (),
    preferred_dist_m: float = 5.8,
    ego_xy: tuple[float, float] | None = None,
) -> InspectionWaypoint:
    """Select an unobstructed vantage point facing a static vehicle for crisp sticker/badge capture."""
    tx, ty = float(target_obs.pos_x), float(target_obs.pos_y)
    tyaw = metacar_ori_z_to_yaw(float(target_obs.ori_z))
    tid = int(target_obs.id)

    bld_obbs = [building_to_obb(b) for b in buildings]
    res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
    other_obbs = [
        obstacle_to_obb(o, min_size=0.8)
        for o in obstacles
        if o.type not in NON_BLOCKING_OBS_TYPES and int(o.id) != tid
    ]

    # Sample 8 radial bearings around vehicle (front, rear, sides, diagonals) at 3 distances
    cands: list[tuple[float, tuple[float, float], float]] = []
    for dist in (preferred_dist_m, 4.4, 7.6):
        for k in range(8):
            ang = wrap_angle(tyaw + k * (math.pi / 4.0))
            vx = tx + dist * math.cos(ang)
            vy = ty + dist * math.sin(ang)
            blocked = any(point_in_obb_margin(vx, vy, b, 1.8) for b in bld_obbs)
            if not blocked:
                blocked = any(point_in_obb_margin(vx, vy, r, 0.9) for r in res_obbs)
            if not blocked:
                blocked = any(point_in_obb_margin(vx, vy, o, 1.65) for o in other_obbs)
            # Also check midpoint of line-of-sight isn't blocked by another parked car
            mx, my = 0.5 * (vx + tx), 0.5 * (vy + ty)
            los_blocked = any(point_in_obb_margin(mx, my, o, 0.3) for o in other_obbs)
            # Slightly prefer front/rear/side views (even k), preferred_dist_m, and ego-facing aisle side
            cardinal_bonus = 0.0 if (k % 2 == 0) else 0.8
            dist_pen = abs(dist - preferred_dist_m) * 0.6
            ego_pen = 0.25 * math.hypot(vx - ego_xy[0], vy - ego_xy[1]) if ego_xy is not None else 0.0
            cost = dist_pen + cardinal_bonus + ego_pen + (1000.0 if blocked else 0.0) + (200.0 if los_blocked else 0.0)
            look_yaw = math.atan2(ty - vy, tx - vx)
            cands.append((cost, (vx, vy), look_yaw))

    cands.sort(key=lambda item: item[0])
    _, best_xy, best_yaw = cands[0]
    return InspectionWaypoint(
        target_id=tid,
        target_xy=(tx, ty),
        vantage_xy=best_xy,
        look_yaw_rad=best_yaw,
    )


def solve_patrol_tsp(
    start_xy: tuple[float, float],
    waypoints: Sequence[InspectionWaypoint],
) -> list[InspectionWaypoint]:
    """Order inspection waypoints via Nearest-Neighbor + 2-opt to minimize total patrol time."""
    if len(waypoints) <= 1:
        return list(waypoints)

    remaining = list(waypoints)
    ordered: list[InspectionWaypoint] = []
    cur_xy = start_xy
    while remaining:
        best_i = min(
            range(len(remaining)),
            key=lambda i: math.hypot(remaining[i].vantage_xy[0] - cur_xy[0], remaining[i].vantage_xy[1] - cur_xy[1]),
        )
        nxt = remaining.pop(best_i)
        ordered.append(nxt)
        cur_xy = nxt.vantage_xy

    # 2-opt refinement (open path starting at start_xy)
    def _route_len(seq: list[InspectionWaypoint]) -> float:
        total = math.hypot(seq[0].vantage_xy[0] - start_xy[0], seq[0].vantage_xy[1] - start_xy[1])
        for a, b in zip(seq[:-1], seq[1:]):
            total += math.hypot(b.vantage_xy[0] - a.vantage_xy[0], b.vantage_xy[1] - a.vantage_xy[1])
        return total

    improved = True
    n = len(ordered)
    while improved and n >= 3:
        improved = False
        best_len = _route_len(ordered)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = ordered[:i] + list(reversed(ordered[i : j + 1])) + ordered[j + 1 :]
                cand_len = _route_len(cand)
                if cand_len + 1e-4 < best_len:
                    ordered = cand
                    best_len = cand_len
                    improved = True
    return ordered


def _order_points_tsp(
    start_xy: tuple[float, float],
    points: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Order 2D patrol points via Nearest-Neighbor + 2-opt to minimize total patrol distance."""
    if len(points) <= 1:
        return list(points)
    remaining = list(points)
    ordered: list[tuple[float, float]] = []
    cur = start_xy
    while remaining:
        best_i = min(range(len(remaining)), key=lambda i: math.hypot(remaining[i][0] - cur[0], remaining[i][1] - cur[1]))
        nxt = remaining.pop(best_i)
        ordered.append(nxt)
        cur = nxt

    def _route_len(seq: list[tuple[float, float]]) -> float:
        total = math.hypot(seq[0][0] - start_xy[0], seq[0][1] - start_xy[1])
        for a, b in zip(seq[:-1], seq[1:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
        return total

    improved = True
    n = len(ordered)
    while improved and n >= 3:
        improved = False
        best_len = _route_len(ordered)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = ordered[:i] + list(reversed(ordered[i : j + 1])) + ordered[j + 1 :]
                cand_len = _route_len(cand)
                if cand_len + 1e-4 < best_len:
                    ordered = cand
                    best_len = cand_len
                    improved = True
    return ordered


def generate_region_coverage_waypoints(
    regions: Sequence[RegionInfo],
    target_types: Sequence[RegionType] = (RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING),
    buildings: Sequence[BuildingInfo] = (),
    start_xy: tuple[float, float] = (0.0, 0.0),
    spacing_m: float = 14.0,
    standoff_m: float = 4.2,
    avoid_restricted: bool = True,
) -> list[tuple[float, float]]:
    """Generate safe, unobstructed TSP-ordered patrol waypoints covering every target VLA region.

    Essential for MetaCar VLA Tasks 2 & 3 where `msg.obstacles` is perception-range-limited at spawn:
    guarantees ego systematically sweeps every parking / restricted / function-zone area so every
    static task vehicle enters sensor and camera range before submitting final results.
    """
    type_set = set(target_types)
    target_regions = [r for r in regions if r.type in type_set]
    if not target_regions:
        return []

    bld_obbs = [building_to_obb(b) for b in buildings]
    res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
    all_normal_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.NORMAL_PARKING]

    def _is_safe(px: float, py: float, strict_normal: bool = False) -> bool:
        if any(point_in_obb_margin(px, py, b, margin=2.1) for b in bld_obbs):
            return False
        if avoid_restricted and any(point_in_obb_margin(px, py, r, margin=1.8) for r in res_obbs):
            return False
        if strict_normal and any(point_in_obb_margin(px, py, n, margin=0.4) for n in all_normal_obbs):
            return False
        return True

    def _region_sample_axis(span: float, step: float) -> list[float]:
        if span <= step:
            return [0.0]
        n = max(2, int(math.ceil(span / step)))
        margin = min(0.5 * step, 0.25 * span)
        usable = max(0.0, span - 2.0 * margin)
        if usable < 1.0:
            return [0.0]
        return [-0.5 * usable + usable * (i / max(1, n - 1)) for i in range(n)]

    raw_candidates: list[tuple[float, float]] = []
    must_cover_anchors: list[tuple[float, float]] = []

    # Map centroid helps bias single-sided standoff choices toward interior driving aisles
    map_cx = sum(float(r.pos_x) for r in target_regions) / len(target_regions)
    map_cy = sum(float(r.pos_y) for r in target_regions) / len(target_regions)

    for reg in target_regions:
        obb = region_to_obb(reg)
        c = math.cos(obb.yaw)
        s = math.sin(obb.yaw)

        def _reg_world(lx: float, ly: float) -> tuple[float, float]:
            return obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c

        l_is_long = obb.length >= obb.width
        long_span = obb.length if l_is_long else obb.width
        short_span = obb.width if l_is_long else obb.length

        # Large interior area (e.g., FUNCTION_ZONE 24x18 or big NORMAL_PARKING lot): sweep interior aisles
        if reg.type != RegionType.RESTRICTED_PARKING and short_span >= 10.0 and long_span >= 12.0:
            xs_l = _region_sample_axis(obb.length, spacing_m)
            ys_l = _region_sample_axis(obb.width, spacing_m)
            added_any = False
            for lx in xs_l:
                for ly in ys_l:
                    wx, wy = _reg_world(lx, ly)
                    must_cover_anchors.append((wx, wy))
                    if _is_safe(wx, wy, strict_normal=False):
                        raw_candidates.append((wx, wy))
                        added_any = True
            if added_any:
                continue

        # Individual bay, narrow parking strip, or RESTRICTED_PARKING: generate open-aisle standoff points
        offsets = _region_sample_axis(long_span, spacing_m)
        side_dist = 0.5 * short_span + standoff_m
        for u in offsets:
            anchor = _reg_world(u, 0.0) if l_is_long else _reg_world(0.0, u)
            must_cover_anchors.append(anchor)

            side_options: list[tuple[float, tuple[float, float]]] = []
            for sign in (-1.0, 1.0):
                pt = _reg_world(u, sign * side_dist) if l_is_long else _reg_world(sign * side_dist, u)
                if not _is_safe(pt[0], pt[1], strict_normal=False):
                    continue
                in_normal_pen = 25.0 if not _is_safe(pt[0], pt[1], strict_normal=True) else 0.0
                center_dist = math.hypot(pt[0] - map_cx, pt[1] - map_cy)
                start_dist = math.hypot(pt[0] - start_xy[0], pt[1] - start_xy[1])
                side_options.append((in_normal_pen + 0.6 * center_dist + 0.25 * start_dist, pt))

            if side_options:
                side_options.sort(key=lambda kv: kv[0])
                raw_candidates.append(side_options[0][1])
            elif reg.type != RegionType.RESTRICTED_PARKING and _is_safe(anchor[0], anchor[1], strict_normal=False):
                raw_candidates.append(anchor)

    if not raw_candidates:
        return []

    # Merge dense nearby aisle points (e.g. rows of adjacent 2.6 m bays) while preserving full coverage
    merge_radius = max(6.0, 0.65 * spacing_m)
    clusters: list[list[tuple[float, float]]] = []
    for pt in raw_candidates:
        placed = False
        for cl in clusters:
            cx = sum(p[0] for p in cl) / len(cl)
            cy = sum(p[1] for p in cl) / len(cl)
            if math.hypot(pt[0] - cx, pt[1] - cy) <= merge_radius:
                cl.append(pt)
                placed = True
                break
        if not placed:
            clusters.append([pt])

    merged: list[tuple[float, float]] = []
    for cl in clusters:
        cx = sum(p[0] for p in cl) / len(cl)
        cy = sum(p[1] for p in cl) / len(cl)
        if _is_safe(cx, cy, strict_normal=False):
            merged.append((cx, cy))
        else:
            # Pick the cluster member closest to centroid that is guaranteed safe
            best_pt = min(cl, key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
            merged.append(best_pt)

    # Guarantee every region anchor lies within max_cover_dist of at least one retained waypoint
    max_cover_dist = max(14.0, spacing_m * 1.15)
    for anc in must_cover_anchors:
        if all(math.hypot(anc[0] - wp[0], anc[1] - wp[1]) > max_cover_dist for wp in merged):
            best_cand = min(raw_candidates, key=lambda p: math.hypot(p[0] - anc[0], p[1] - anc[1]))
            if all(math.hypot(best_cand[0] - wp[0], best_cand[1] - wp[1]) > 2.5 for wp in merged):
                merged.append(best_cand)

    return _order_points_tsp(start_xy, merged)
