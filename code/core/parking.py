"""Unified collision-aware parking planner and state machine (vertical, parallel, irregular, slope).

Supports both exact geometric reverse-in and forward-in (nose-in) circular-arc + straight-line
maneuvers, evaluating swept vehicle OBB clearances against parked neighbor vehicles and road
boundaries (`MIDDLE_LINE` / `SOLID_LINE`) to achieve zero line crossings and zero collisions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Sequence

import numpy as np
from metacar import GearMode, LineType, ObstacleInfo, ObstacleType, RoadInfo, VehicleControl

from .config import CoreConfig, ParkingConfig
from .geometry import (
    OBB2D,
    angle_diff,
    clamp,
    ego_to_world,
    metacar_ori_z_to_yaw,
    obb_corners,
    obb_distance,
    world_to_ego,
    wrap_angle,
)
from .lateral_controller import LateralController
from .longitudinal_controller import LongitudinalController, LongitudinalState
from .path_utils import ReferencePath, build_reference_path

logger = logging.getLogger(__name__)

_NON_COLLIDABLE_OBS_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)


class ParkingType(Enum):
    """Supported parking slot geometries."""

    VERTICAL = "vertical"
    PARALLEL = "parallel"
    IRREGULAR = "irregular"  # angled / non-orthogonal slot
    SLOPE_PARALLEL = "slope_parallel"  # 15-degree slope parallel parking


class ParkingPhase(Enum):
    """Unified multi-stage parking state machine."""

    APPROACH = "APPROACH"
    REVERSE_ARC = "REVERSE_ARC"
    STRAIGHTEN = "STRAIGHTEN"
    HOLD = "HOLD"
    DONE = "DONE"


@dataclass
class ParkingSlot:
    """Target parking slot definition in world coordinates."""

    center_x: float
    center_y: float
    center_z: float = 0.0
    yaw_rad: float = 0.0  # desired final vehicle heading inside slot (radians)
    length: float = 5.5  # slot length along yaw_rad (meters)
    width: float = 2.5  # slot width perpendicular to yaw_rad (meters)
    parking_type: ParkingType = ParkingType.VERTICAL
    slope_rad: float = 0.0  # road grade along slot heading (positive = uphill)
    entry_side: int = 1  # +1 if approach aisle is on +x (front) or +y (left) of slot, -1 opposite


@dataclass
class ParkingPlan:
    """Generated multi-phase paths for a parking maneuver."""

    approach_path: ReferencePath
    reverse_path: ReferencePath
    straighten_path: ReferencePath
    staging_point: tuple[float, float, float]  # (x, y, yaw_rad)
    goal_point: tuple[float, float, float]  # (x, y, yaw_rad)
    entry_reverse: bool = True  # True = reverse-in, False = forward-in (nose-in)
    guide_entry_path: ReferencePath | None = None  # continuous arc + extended straight tail
    pullup_path: ReferencePath | None = None  # optional forward straight centerline for tight parallel pull-up
    arc_end_s: float = 0.0  # arc length along guide_entry_path where curved arc transitions to straight line
    goal_s: float = 0.0  # arc length along guide_entry_path corresponding to vehicle center at slot.center
    min_obs_clearance: float = float("inf")
    min_border_clearance: float = float("inf")


def _cubic_hermite_polyline(
    p0: tuple[float, float],
    t0: tuple[float, float],
    p1: tuple[float, float],
    t1: tuple[float, float],
    num_samples: int = 30,
    z0: float = 0.0,
    z1: float = 0.0,
) -> np.ndarray:
    """Generate a smooth C1 cubic Hermite curve from p0 to p1 with tangent vectors t0, t1."""
    u = np.linspace(0.0, 1.0, max(num_samples, 5))
    h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
    h10 = u**3 - 2.0 * u**2 + u
    h01 = -2.0 * u**3 + 3.0 * u**2
    h11 = u**3 - u**2

    x = h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0]
    y = h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1]
    z = (1.0 - u) * z0 + u * z1
    return np.column_stack([x, y, z])


def _monotone_lane_approach_polyline(
    p0: tuple[float, float],
    p1: tuple[float, float],
    stage_yaw: float,
    num_samples: int,
    z0: float,
    z1: float,
    straight_tail_m: float = 3.0,
) -> np.ndarray:
    """Generate a strictly monotone lateral-shift approach ending with a straight alignment tail.

    Unlike cubic Hermite with mismatched tangents, this never bulges outward across a double yellow line
    and guarantees near-zero heading error upon reaching the staging point.
    """
    # Express p0 in stage frame (origin = p1, +x = stage_yaw)
    ex0, ey0 = world_to_ego(p0[0], p0[1], p1[0], p1[1], stage_yaw)
    # p0 should be behind p1 (ex0 < 0)
    dist_lon = max(-ex0, 1.0)
    tail = min(straight_tail_m, 0.35 * dist_lon)
    trans_len = max(dist_lon - tail, 0.5)

    n = max(num_samples, 10)
    xs_local = np.linspace(ex0, 0.0, n)
    ys_local = np.zeros(n, dtype=np.float64)
    for i, xl in enumerate(xs_local):
        progress = xl - ex0
        if progress <= trans_len:
            u = clamp(progress / trans_len, 0.0, 1.0)
            # Quintic smoothstep: C2 smooth, strictly monotone in [0, 1]
            s_u = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            ys_local[i] = ey0 * (1.0 - s_u)
        else:
            ys_local[i] = 0.0

    zs = np.linspace(z0, z1, n)
    pts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        wx, wy = ego_to_world(float(xs_local[i]), float(ys_local[i]), p1[0], p1[1], stage_yaw)
        pts[i, 0] = wx
        pts[i, 1] = wy
        pts[i, 2] = zs[i]
    return pts


def _local_to_world_array(local_xy: np.ndarray, cx: float, cy: float, yaw: float, z: float) -> np.ndarray:
    """Transform an (N, 2) slot-local array into a (N, 3) world array."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    wx = cx + local_xy[:, 0] * c - local_xy[:, 1] * s
    wy = cy + local_xy[:, 0] * s + local_xy[:, 1] * c
    wz = np.full(len(local_xy), z, dtype=np.float64)
    return np.column_stack([wx, wy, wz])


def _extract_obstacle_obbs_local(
    obstacles: Sequence[ObstacleInfo] | None,
    slot_cx: float,
    slot_cy: float,
    slot_yaw: float,
    max_radius: float = 18.0,
) -> list[OBB2D]:
    """Return nearby collidable obstacle OBBs transformed into the slot-local frame."""
    if not obstacles:
        return []
    obbs: list[OBB2D] = []
    for obs in obstacles:
        if obs.type in _NON_COLLIDABLE_OBS_TYPES:
            continue
        if math.hypot(obs.pos_x - slot_cx, obs.pos_y - slot_cy) > max_radius:
            continue
        lx, ly = world_to_ego(float(obs.pos_x), float(obs.pos_y), slot_cx, slot_cy, slot_yaw)
        obs_yaw_world = metacar_ori_z_to_yaw(float(obs.ori_z))
        lyaw = wrap_angle(obs_yaw_world - slot_yaw)
        obbs.append(
            OBB2D(
                cx=lx,
                cy=ly,
                yaw=lyaw,
                length=max(float(obs.length), 0.5),
                width=max(float(obs.width), 0.5),
            )
        )
    return obbs


def _resolve_irregular_road_frame(
    roads: Sequence[RoadInfo] | None,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    slot: ParkingSlot,
) -> tuple[float, float, float, float | None]:
    """Resolve true drivable road heading & reference point beside an IRREGULAR angled slot.

    Prefers the **actual driving lane ego is currently on** (never an off-road parking pocket
    passing through the bay itself!), then projects `(slot.center_x, slot.center_y)` onto that
    lane (or its straight extension if the lane ends upstream).
    Returns `(aisle_yaw_world, ref_x, ref_y, lane_half_width | None)`.
    """
    ego_lane_best_d = float("inf")
    ego_lane_ref: tuple[float, float, float, float | None] | None = None
    slot_lane_best_d = float("inf")
    slot_lane_ref: tuple[float, float, float, float | None] | None = None

    if roads:
        for road in roads:
            for lane in road.lanes:
                pts = lane.path_points
                if not pts or len(pts) < 2:
                    continue
                # Closest point on this lane to EGO (identifies ego's actual driving lane)
                ego_d = float("inf")
                ego_idx = 0
                slot_d = float("inf")
                slot_idx = 0
                for idx, pt in enumerate(pts):
                    px, py = float(pt.x), float(pt.y)
                    de = math.hypot(px - ego_x, py - ego_y)
                    if de < ego_d:
                        ego_d = de
                        ego_idx = idx
                    ds = math.hypot(px - slot.center_x, py - slot.center_y)
                    if ds < slot_d:
                        slot_d = ds
                        slot_idx = idx

                # Estimate lane heading near ego (and near slot)
                ei0, ei1 = max(0, ego_idx - 1), min(len(pts) - 1, ego_idx + 1)
                if ei1 == ei0:
                    continue
                edx = float(pts[ei1].x - pts[ei0].x)
                edy = float(pts[ei1].y - pts[ei0].y)
                if math.hypot(edx, edy) < 1e-3:
                    continue
                lane_h_ego = math.atan2(edy, edx)
                if math.cos(lane_h_ego - ego_yaw_rad) <= 0.35:
                    continue

                lw = float(lane.width) if getattr(lane, "width", 0.0) and float(lane.width) > 1.5 else None
                hw = (0.5 * lw) if lw is not None else None

                # Compute reference point beside slot along this lane
                si0, si1 = max(0, slot_idx - 1), min(len(pts) - 1, slot_idx + 1)
                sdx = float(pts[si1].x - pts[si0].x) if si1 > si0 else edx
                sdy = float(pts[si1].y - pts[si0].y) if si1 > si0 else edy
                lane_h_slot = math.atan2(sdy, sdx) if math.hypot(sdx, sdy) >= 1e-3 else lane_h_ego
                # If lane covers the slot longitudinally (slot_idx not stuck at lane endpoints), use lane point;
                # otherwise extend perpendicularly from ego's point along lane_h_ego.
                if 0 < slot_idx < len(pts) - 1 and slot_d <= 14.0:
                    rx, ry = float(pts[slot_idx].x), float(pts[slot_idx].y)
                    rh = lane_h_slot if math.cos(lane_h_slot - ego_yaw_rad) > 0.35 else lane_h_ego
                else:
                    ux, uy = math.cos(lane_h_ego), math.sin(lane_h_ego)
                    ex_l, ey_l = float(pts[ego_idx].x), float(pts[ego_idx].y)
                    t_p = (slot.center_x - ex_l) * ux + (slot.center_y - ey_l) * uy
                    rx, ry, rh = ex_l + t_p * ux, ey_l + t_p * uy, lane_h_ego

                # Ignore degenerate lanes that run right through the slot center (dist < 0.8 m)
                if math.hypot(rx - slot.center_x, ry - slot.center_y) < 0.8:
                    continue

                if ego_d <= 4.5 and ego_d < ego_lane_best_d:
                    ego_lane_best_d = ego_d
                    ego_lane_ref = (rh, rx, ry, hw)
                if slot_d <= 14.0 and slot_d < slot_lane_best_d:
                    slot_lane_best_d = slot_d
                    slot_lane_ref = (rh, rx, ry, hw)

    if ego_lane_ref is not None:
        return ego_lane_ref
    if slot_lane_ref is not None:
        return slot_lane_ref

    # Fallback without HD-map lanes: perpendicular foot from slot onto ego's travel line
    ux = math.cos(ego_yaw_rad)
    uy = math.sin(ego_yaw_rad)
    t_proj = (slot.center_x - ego_x) * ux + (slot.center_y - ego_y) * uy
    return ego_yaw_rad, ego_x + t_proj * ux, ego_y + t_proj * uy, None


def _extract_aisle_inner_curb_local(
    roads: Sequence[RoadInfo] | None,
    slot: ParkingSlot,
    slot_yaw: float,
    ref_lx: float,
    ref_ly: float,
    normal_local: tuple[float, float],
    lane_half_width: float | None = None,
) -> float | None:
    """Estimate bay-side curb/road-edge projection along `normal_local` for IRREGULAR parking.

    Staging points must stay at or above `inner_curb_n + 0.5 * veh_width` so the ego vehicle
    never drives onto the sidewalk/step beside an angled parking bay.
    """
    nx, ny = normal_local
    ref_n = ref_lx * nx + ref_ly * ny
    best_curb: float | None = None

    if roads:
        for road in roads:
            for lane in road.lanes:
                for border in (lane.left_border, lane.right_border):
                    if border is None or not border.path_points:
                        continue
                    if border.type not in (LineType.SIDE_LINE, LineType.SOLID_LINE):
                        continue
                    step = max(1, len(border.path_points) // 60)
                    for pt in border.path_points[::step]:
                        bx, by = float(pt.x), float(pt.y)
                        if math.hypot(bx - slot.center_x, by - slot.center_y) > 20.0:
                            continue
                        lx, ly = world_to_ego(bx, by, slot.center_x, slot.center_y, slot_yaw)
                        pn = lx * nx + ly * ny
                        # Curb sits on the bay side of the adjacent driving lane centerline
                        if pn < ref_n - 0.6 and pn > ref_n - 3.5:
                            if best_curb is None or pn > best_curb:
                                best_curb = pn

    if best_curb is not None:
        return best_curb
    if lane_half_width is not None:
        return ref_n - lane_half_width
    return None


def _extract_aisle_outer_limit_local(
    roads: Sequence[RoadInfo] | None,
    slot: ParkingSlot,
    slot_yaw: float,
    ex_ego: float,
    ey_ego: float,
    side: float,
    normal_local: tuple[float, float],
) -> float:
    """Compute the outer aisle boundary distance along `normal_local` (e.g. double yellow `MIDDLE_LINE`).

    Points on the bay mouth (between the bay and ego) are ignored so the vehicle can enter the bay,
    while `MIDDLE_LINE` and far-side `SOLID_LINE` / `SIDE_LINE` borders form a hard no-cross limit.
    """
    nx, ny = normal_local
    ego_n = ex_ego * nx + ey_ego * ny
    bay_half_n = (
        slot.width * 0.5
        if slot.parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL)
        else slot.length * 0.5
    )

    # Conservative fallback if roads/borders are not provided (matches real MetaCar ~3.8-4.3 m lane)
    if slot.parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL):
        default_limit = max(ego_n + 1.80, bay_half_n + 3.45)
    else:
        default_limit = max(ego_n + 2.05, bay_half_n + 4.90)

    if not roads:
        return default_limit

    best_limit = float("inf")
    found_middle = False
    for road in roads:
        for lane in road.lanes:
            for border in (lane.left_border, lane.right_border):
                if border is None or not border.path_points:
                    continue
                btype = border.type
                if btype not in (LineType.MIDDLE_LINE, LineType.SOLID_LINE, LineType.SIDE_LINE):
                    continue
                step = max(1, len(border.path_points) // 60)
                for pt in border.path_points[::step]:
                    bx, by = float(pt.x), float(pt.y)
                    if math.hypot(bx - slot.center_x, by - slot.center_y) > 20.0:
                        continue
                    lx, ly = world_to_ego(bx, by, slot.center_x, slot.center_y, slot_yaw)
                    # Restrict to border points longitudinally near the parking zone
                    if slot.parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL):
                        if abs(lx) > 13.0:
                            continue
                    else:
                        if abs(ly) > 13.0:
                            continue
                    pn = lx * nx + ly * ny
                    if btype == LineType.MIDDLE_LINE:
                        # Double yellow line on the aisle side of the bay
                        if pn > bay_half_n + 0.5:
                            found_middle = True
                            if pn < best_limit:
                                best_limit = pn
                    elif btype == LineType.SOLID_LINE:
                        # Far-side solid line only (ignore bay-side border)
                        if pn > max(bay_half_n + 1.6, ego_n - 0.3):
                            if pn < best_limit:
                                best_limit = pn
                    elif btype == LineType.SIDE_LINE:
                        # Opposite curb only (well past ego center away from bay)
                        if pn > ego_n + 0.9:
                            if pn < best_limit:
                                best_limit = pn

    if math.isfinite(best_limit):
        # Slightly protect against noise when only non-middle border was found very far away
        return best_limit if found_middle else min(best_limit, default_limit + 1.5)
    return default_limit


def _evaluate_swept_poses_local(
    poses: list[tuple[float, float, float]],
    obs_obbs: list[OBB2D],
    normal_local: tuple[float, float],
    outer_limit_n: float,
    veh_length: float,
    veh_width: float,
) -> tuple[float, float]:
    """Return `(min_obs_clearance, min_border_clearance)` across a sequence of slot-local car poses."""
    nx, ny = normal_local
    hl = 0.5 * veh_length
    hw = 0.5 * veh_width
    r_car = math.hypot(hl, hw)
    obs_meta = [(ob, 0.5 * math.hypot(ob.length, ob.width)) for ob in obs_obbs]

    min_border = float("inf")
    for cx, cy, yaw in poses:
        c = math.cos(yaw)
        s = math.sin(yaw)
        # Exact max projection of the 4 OBB corners onto normal (nx, ny) in O(1) without array allocation
        n_center = cx * nx + cy * ny
        # Project local +x (c, s) and +y (-s, c) axes onto (nx, ny)
        proj_x = abs(c * nx + s * ny) * hl
        proj_y = abs(-s * nx + c * ny) * hw
        b_clr = outer_limit_n - (n_center + proj_x + proj_y)
        if b_clr < min_border:
            min_border = b_clr

    min_obs = float("inf")
    if obs_meta:
        for cx, cy, yaw in poses:
            car: OBB2D | None = None
            for ob, r_ob in obs_meta:
                # Fast bounding-circle rejection (skips > 70% of OBB SAT calls)
                if math.hypot(cx - ob.cx, cy - ob.cy) - (r_car + r_ob) >= min(min_obs, 1.2):
                    continue
                if car is None:
                    car = OBB2D(cx=cx, cy=cy, yaw=yaw, length=veh_length, width=veh_width)
                d = obb_distance(car, ob)
                if d < min_obs:
                    min_obs = d
                    if min_obs <= 0.0:
                        return 0.0, min_border
    return min_obs, min_border


@dataclass
class _CandidatePlanData:
    entry_reverse: bool
    stage_center_local: tuple[float, float]
    stage_yaw_local: float
    goal_yaw_local: float
    arc_local: np.ndarray  # rear-axle coords (reverse) or center coords (forward)
    straight_local: np.ndarray  # segment from arc end to slot center (for API compat)
    guide_local: np.ndarray  # continuous arc + extended straight tail (3.5 m past stop)
    arc_end_s: float
    goal_s: float
    radius: float
    turn_angle_rad: float
    min_obs_clearance: float
    min_border_clearance: float
    needs_pullup: bool
    score: float


class ParkingPlanner:
    """Generates collision-free, line-safe approach and entry paths for all parking types."""

    def __init__(self, cfg: ParkingConfig | None = None, core_cfg: CoreConfig | None = None) -> None:
        base = core_cfg or CoreConfig()
        self.cfg = cfg or base.parking
        self.vcfg = base.vehicle

    def _build_vertical_or_irregular_candidates(
        self,
        slot: ParkingSlot,
        slot_yaw: float,
        ex_ego: float,
        ey_ego: float,
        ego_yaw_local: float,
        side: float,
        obs_obbs: list[OBB2D],
        outer_limit_n: float,
        normal_local: tuple[float, float],
        aisle_yaw_local: float,
        inner_curb_n: float | None = None,
    ) -> list[_CandidatePlanData]:
        """Generate exact circular-arc + straight-line reverse-in and forward-in candidates."""
        half_wb = 0.5 * self.vcfg.wheelbase
        veh_l = self.vcfg.length
        veh_w = self.vcfg.width
        sp = self.cfg.waypoint_spacing
        tail_extra = 3.5

        candidates: list[_CandidatePlanData] = []
        nx, ny = normal_local
        is_irregular = slot.parking_type == ParkingType.IRREGULAR
        u_ax = math.cos(aisle_yaw_local)
        u_ay = math.sin(aisle_yaw_local)

        # Compute how much X_s corresponds to staying comfortably inside outer_limit_n
        # For VERTICAL, normal is (1, 0), so X_s max is outer_limit_n - 1.05
        if is_irregular:
            xs_min = max(slot.length * 0.5 + 1.25, 3.85)
            xs_by_limit = (outer_limit_n - 0.5 * veh_w) / max(abs(nx), 0.22)
            xs_max = clamp(max(xs_min + 2.5, xs_by_limit), xs_min + 0.5, 13.5)
            xs_grid = sorted(
                set([round(v, 2) for v in np.linspace(xs_min, xs_max, 15)])
            )
        else:
            xs_min = max(slot.length * 0.5 + 1.85, 4.35)
            xs_max = min(max(xs_min + 1.3, ex_ego + 0.6), slot.length * 0.5 + 3.25)
            if abs(nx) > 0.7:
                xs_max = min(xs_max, outer_limit_n - 1.10)
            xs_grid = sorted(
                set(
                    [round(v, 2) for v in np.linspace(xs_min, max(xs_min + 0.2, xs_max), 7)]
                    + ([round(ex_ego, 2)] if xs_min - 0.3 <= ex_ego <= xs_max + 0.3 else [])
                )
            )
        r_grid = [3.70, 3.95, 4.15, 4.40]

        # ---- 1) Reverse-in candidates (rear axle follows exact circular arc + straight line) ----
        # Arc starts at phi0 = aisle_yaw_local + side*pi/2, sweeps to phi1 = side*pi/2
        phi0_rev = wrap_angle(aisle_yaw_local + side * math.pi * 0.5)
        phi1_rev = side * math.pi * 0.5
        dphi_rev = phi1_rev - phi0_rev
        # Ensure sweep direction matches +side (turning rear into -X)
        if side > 0.0 and dphi_rev <= 0.0:
            dphi_rev += 2.0 * math.pi
        elif side < 0.0 and dphi_rev >= 0.0:
            dphi_rev -= 2.0 * math.pi

        if math.radians(8.0) <= abs(dphi_rev) <= math.radians(150.0):
            cos_p0 = math.cos(phi0_rev)
            sin_p0 = math.sin(phi0_rev)
            for xs in xs_grid:
                for R in r_grid:
                    xe = xs - R * cos_p0
                    if xe < -half_wb + 0.35:
                        continue
                    ys_rear = -side * R + R * sin_p0
                    stage_cx = xs + half_wb * math.cos(aisle_yaw_local)
                    stage_cy = ys_rear + half_wb * math.sin(aisle_yaw_local)
                    # Verify staging point stays strictly on the drivable road (neither over yellow line nor onto curb)
                    stage_n = stage_cx * nx + stage_cy * ny
                    if stage_n > outer_limit_n - 0.5 * veh_w - 0.05:
                        continue
                    if is_irregular and inner_curb_n is not None and stage_n < inner_curb_n + 0.5 * veh_w - 0.05:
                        continue

                    n_arc = max(14, int(abs(dphi_rev) * R / sp) + 1)
                    phis = np.linspace(phi0_rev, phi0_rev + dphi_rev, n_arc)
                    rx_arc = xe + R * np.cos(phis)
                    ry_arc = -side * R + R * np.sin(phis)
                    arc_local = np.column_stack([rx_arc, ry_arc])

                    # Straight segment for rear axle: xe -> -half_wb (goal) -> -half_wb - tail_extra
                    x_r_goal = -half_wb
                    x_r_tail = x_r_goal - tail_extra
                    n_tail = max(10, int((xe - x_r_tail) / sp) + 1)
                    rx_str = np.linspace(xe, x_r_tail, n_tail)[1:]
                    ry_str = np.zeros_like(rx_str)
                    guide_local = np.vstack([arc_local, np.column_stack([rx_str, ry_str])])

                    # API-compatible straighten_path ending at slot center (0, 0)
                    str_start_x = max(xe + half_wb, 0.8) if xe > -0.5 else 1.2
                    n_api_str = max(6, int(str_start_x / sp) + 1)
                    straight_local = np.column_stack(
                        [np.linspace(str_start_x, 0.0, n_api_str), np.zeros(n_api_str)]
                    )

                    # Evaluate vehicle OBB sweep along arc + straight into goal
                    poses: list[tuple[float, float, float]] = []
                    for phi, rx, ry in zip(phis[::3], rx_arc[::3], ry_arc[::3]):
                        yaw = wrap_angle(float(phi) - side * math.pi * 0.5)
                        poses.append((float(rx) + half_wb * math.cos(yaw), float(ry) + half_wb * math.sin(yaw), yaw))
                    for rx in np.linspace(xe, x_r_goal, 6):
                        poses.append((float(rx) + half_wb, 0.0, 0.0))

                    min_obs, min_line = _evaluate_swept_poses_local(
                        poses, obs_obbs, normal_local, outer_limit_n, veh_l, veh_w
                    )
                    arc_end_s = abs(dphi_rev) * R
                    goal_s = arc_end_s + max(0.0, xe - x_r_goal)
                    score = self._score_candidate(
                        min_obs=min_obs,
                        min_line=min_line,
                        radius=R,
                        turn_angle_rad=abs(dphi_rev),
                        entry_reverse=True,
                        needs_pullup=False,
                        parking_type=slot.parking_type,
                    )
                    candidates.append(
                        _CandidatePlanData(
                            entry_reverse=True,
                            stage_center_local=(stage_cx, stage_cy),
                            stage_yaw_local=aisle_yaw_local,
                            goal_yaw_local=0.0,
                            arc_local=arc_local,
                            straight_local=straight_local,
                            guide_local=guide_local,
                            arc_end_s=arc_end_s,
                            goal_s=goal_s,
                            radius=R,
                            turn_angle_rad=abs(dphi_rev),
                            min_obs_clearance=min_obs,
                            min_border_clearance=min_line,
                            needs_pullup=False,
                            score=score,
                        )
                    )

        # ---- 2) Forward-in (nose-in) candidates (car center follows exact forward arc + straight line) ----
        # Arc starts at phi0 = aisle_yaw_local + side*pi/2, sweeps in -side direction to phi1 = -side*pi/2
        phi0_fwd = wrap_angle(aisle_yaw_local + side * math.pi * 0.5)
        phi1_fwd = -side * math.pi * 0.5
        dphi_fwd = phi1_fwd - phi0_fwd
        if side > 0.0 and dphi_fwd >= 0.0:
            dphi_fwd -= 2.0 * math.pi
        elif side < 0.0 and dphi_fwd <= 0.0:
            dphi_fwd += 2.0 * math.pi

        if math.radians(8.0) <= abs(dphi_fwd) <= math.radians(135.0):
            cos_p0 = math.cos(phi0_fwd)
            sin_p0 = math.sin(phi0_fwd)
            xe_grid = [1.8, 2.3, 2.8, 3.3, 3.9, 4.5, 5.2, 6.2, 7.5] if is_irregular else [2.6, 3.2, 3.8, 4.4, 5.0]
            for xe in xe_grid:
                for R in r_grid:
                    xs_rear = xe + R * cos_p0
                    ys_rear = side * R + R * sin_p0
                    stage_cx = xs_rear + half_wb * math.cos(aisle_yaw_local)
                    stage_cy = ys_rear + half_wb * math.sin(aisle_yaw_local)
                    # Check staging point stays strictly on the drivable road and ahead of ego
                    stage_n = stage_cx * nx + stage_cy * ny
                    if stage_n > outer_limit_n - 0.5 * veh_w - 0.05:
                        continue
                    if is_irregular:
                        if inner_curb_n is not None and stage_n < inner_curb_n + 0.5 * veh_w - 0.05:
                            continue
                        if stage_cx < 1.5:
                            continue
                        along_from_ego = (stage_cx - ex_ego) * u_ax + (stage_cy - ey_ego) * u_ay
                        if along_from_ego < -2.0:
                            continue
                    else:
                        if stage_cx < slot.length * 0.5 + 1.0:
                            continue
                        # Do not pick a forward-in turn-in point that ego has already driven well past!
                        if side * (ey_ego - stage_cy) < -2.0:
                            continue

                    n_arc = max(14, int(abs(dphi_fwd) * R / sp) + 1)
                    phis = np.linspace(phi0_fwd, phi0_fwd + dphi_fwd, n_arc)
                    rx_arc = xe + R * np.cos(phis)
                    ry_arc = side * R + R * np.sin(phis)
                    yaws_arc = np.array([wrap_angle(float(p) - side * math.pi * 0.5) for p in phis])
                    cx_arc = rx_arc + half_wb * np.cos(yaws_arc)
                    cy_arc = ry_arc + half_wb * np.sin(yaws_arc)
                    # Rear-axle trajectory has zero kinematic sideslip on tight circular arcs!
                    arc_local = np.column_stack([rx_arc, ry_arc])

                    # Straight tail for rear axle: xe -> +half_wb (vehicle center at 0) -> +half_wb - tail_extra
                    cx_end = xe - half_wb
                    if cx_end < 0.4:
                        continue
                    x_r_goal = half_wb
                    x_r_tail = x_r_goal - tail_extra
                    n_tail = max(10, int((xe - x_r_tail) / sp) + 1)
                    rx_str = np.linspace(xe, x_r_tail, n_tail)[1:]
                    ry_str = np.zeros_like(rx_str)
                    guide_local = np.vstack([arc_local, np.column_stack([rx_str, ry_str])])

                    n_api_str = max(6, int(cx_end / sp) + 1)
                    straight_local = np.column_stack([np.linspace(cx_end, 0.0, n_api_str), np.zeros(n_api_str)])

                    poses = [
                        (float(cx), float(cy), float(yw))
                        for cx, cy, yw in zip(cx_arc[::2], cy_arc[::2], yaws_arc[::2])
                    ]
                    for cx_p in np.linspace(cx_end, 0.0, 6):
                        poses.append((float(cx_p), 0.0, math.pi))

                    min_obs, min_line = _evaluate_swept_poses_local(
                        poses, obs_obbs, normal_local, outer_limit_n, veh_l, veh_w
                    )
                    arc_end_s = abs(dphi_fwd) * R
                    goal_s = arc_end_s + max(0.0, xe - x_r_goal)

                    score = self._score_candidate(
                        min_obs=min_obs,
                        min_line=min_line,
                        radius=R,
                        turn_angle_rad=abs(dphi_fwd),
                        entry_reverse=False,
                        needs_pullup=False,
                        parking_type=slot.parking_type,
                    )
                    candidates.append(
                        _CandidatePlanData(
                            entry_reverse=False,
                            stage_center_local=(stage_cx, stage_cy),
                            stage_yaw_local=aisle_yaw_local,
                            goal_yaw_local=math.pi,
                            arc_local=arc_local,
                            straight_local=straight_local,
                            guide_local=guide_local,
                            arc_end_s=arc_end_s,
                            goal_s=goal_s,
                            radius=R,
                            turn_angle_rad=abs(dphi_fwd),
                            min_obs_clearance=min_obs,
                            min_border_clearance=min_line,
                            needs_pullup=False,
                            score=score,
                        )
                    )

        return candidates

    def _build_parallel_candidates(
        self,
        slot: ParkingSlot,
        ex_ego: float,
        ey_ego: float,
        side: float,
        obs_obbs: list[OBB2D],
        outer_limit_n: float,
        normal_local: tuple[float, float],
    ) -> list[_CandidatePlanData]:
        """Generate exact 2-tangent-arc reverse S-curve candidates for parallel / slope parallel bays."""
        half_wb = 0.5 * self.vcfg.wheelbase
        veh_l = self.vcfg.length
        veh_w = self.vcfg.width
        sp = self.cfg.waypoint_spacing
        tail_extra = 3.5

        candidates: list[_CandidatePlanData] = []
        dy_min = max(slot.width * 0.5 + 1.05, 2.30)
        dy_max = min(max(dy_min + 0.9, abs(ey_ego) + 0.25), outer_limit_n - 0.5 * veh_w - 0.10)
        dy_grid = [round(v, 2) for v in np.linspace(dy_min, max(dy_min + 0.1, dy_max), 4)]
        r_grid = [3.75, 4.10, 4.50]
        # Direct finish (-1.30..-0.95) + deep S-curve with gentle straight pull-up (-2.15..-1.65)
        x_end_grid = [-2.15, -1.85, -1.55, -1.25]

        for dy in dy_grid:
            for R in r_grid:
                cos_th = 1.0 - dy / (2.0 * R)
                if cos_th < 0.42 or cos_th >= 0.995:
                    continue
                theta = math.acos(cos_th)
                dx = 2.0 * R * math.sin(theta)

                for x_end in x_end_grid:
                    x_start = x_end + dx
                    stage_cx = x_start + half_wb
                    stage_cy = side * dy

                    n_half = max(10, int(R * theta / sp) + 1)
                    a1 = np.linspace(0.0, theta, n_half)
                    rx1 = x_start - R * np.sin(a1)
                    ry1 = side * (dy - R * (1.0 - np.cos(a1)))
                    yaw1 = side * a1

                    a2 = np.linspace(theta, 0.0, n_half)[1:]
                    rx2 = x_end + R * np.sin(a2)
                    ry2 = side * (R * (1.0 - np.cos(a2)))
                    yaw2 = side * a2

                    rx_arc = np.concatenate([rx1, rx2])
                    ry_arc = np.concatenate([ry1, ry2])
                    yaws_arc = np.concatenate([yaw1, yaw2])
                    arc_local = np.column_stack([rx_arc, ry_arc])

                    # Extended straight tail along -X beyond whichever is deeper (x_end or -half_wb)
                    x_r_goal = -half_wb
                    x_r_tail = min(x_end, x_r_goal) - tail_extra
                    n_tail = max(8, int((x_end - x_r_tail) / sp) + 1)
                    rx_str = np.linspace(x_end, x_r_tail, n_tail)[1:]
                    ry_str = np.zeros_like(rx_str)
                    guide_local = np.vstack([arc_local, np.column_stack([rx_str, ry_str])])

                    # API-compatible straighten_path terminating at slot center (0, 0)
                    str_start_x = x_end + half_wb
                    if abs(str_start_x) < 0.4:
                        str_start_x = 0.8
                    n_api_str = max(6, int(abs(str_start_x) / sp) + 1)
                    straight_local = np.column_stack([np.linspace(str_start_x, 0.0, n_api_str), np.zeros(n_api_str)])

                    # Evaluate full OBB sweep (S-curve + final straight to x_r_goal)
                    poses: list[tuple[float, float, float]] = [
                        (float(rx) + half_wb * math.cos(float(yw)), float(ry) + half_wb * math.sin(float(yw)), float(yw))
                        for rx, ry, yw in zip(rx_arc[::3], ry_arc[::3], yaws_arc[::3])
                    ]
                    for rx in np.linspace(x_end, x_r_goal, 5):
                        poses.append((float(rx) + half_wb, 0.0, 0.0))

                    min_obs, min_line = _evaluate_swept_poses_local(
                        poses, obs_obbs, normal_local, outer_limit_n, veh_l, veh_w
                    )
                    arc_end_s = 2.0 * R * theta
                    needs_pullup = x_end < x_r_goal - 0.15
                    goal_s = arc_end_s if needs_pullup else (arc_end_s + max(0.0, x_end - x_r_goal))

                    score = self._score_candidate(
                        min_obs=min_obs,
                        min_line=min_line,
                        radius=R,
                        turn_angle_rad=2.0 * theta,
                        entry_reverse=True,
                        needs_pullup=needs_pullup,
                        parking_type=slot.parking_type,
                    )
                    candidates.append(
                        _CandidatePlanData(
                            entry_reverse=True,
                            stage_center_local=(stage_cx, stage_cy),
                            stage_yaw_local=0.0,
                            goal_yaw_local=0.0,
                            arc_local=arc_local,
                            straight_local=straight_local,
                            guide_local=guide_local,
                            arc_end_s=arc_end_s,
                            goal_s=goal_s,
                            radius=R,
                            turn_angle_rad=2.0 * theta,
                            min_obs_clearance=min_obs,
                            min_border_clearance=min_line,
                            needs_pullup=needs_pullup,
                            score=score,
                        )
                    )

        return candidates

    @staticmethod
    def _score_candidate(
        min_obs: float,
        min_line: float,
        radius: float,
        turn_angle_rad: float,
        entry_reverse: bool,
        needs_pullup: bool,
        parking_type: ParkingType,
    ) -> float:
        """Score a parking candidate: strictly prioritize zero collision and zero line crossing."""
        score = 0.0
        if min_obs <= 0.03:
            score -= 1000.0 - 100.0 * min_obs
        if min_line < 0.05:
            score -= 600.0 - 100.0 * min_line

        eff_obs = min(min_obs, 0.50) if math.isfinite(min_obs) else 0.50
        eff_line = min(min_line, 0.50) if math.isfinite(min_line) else 0.50
        bottleneck = min(eff_obs, eff_line)
        score += 12.0 * bottleneck + 2.0 * eff_obs + 2.0 * eff_line

        # Prefer comfortable turning radius (strictly <= 34.5 deg steer, R >= 4.15 m) when clearances are safe
        if radius >= 4.15:
            score += 1.50 if bottleneck >= 0.30 else 0.55
        elif radius >= 3.95:
            score += 0.65 if bottleneck >= 0.35 else 0.30
        else:
            score += 0.15 * clamp((radius - 3.4) / 0.55, 0.0, 1.0)

        # Prefer shorter turning sweep (automatically chooses nose-in for forward-angled irregular bays!)
        score -= 0.70 * turn_angle_rad

        # Small preference for direct single-reverse finish when equally safe
        if not needs_pullup:
            score += 0.18

        # Slight tie-breaker for standard reverse-in on orthogonal vertical bays
        if parking_type == ParkingType.VERTICAL and entry_reverse:
            score += 0.12

        return score

    def plan(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        slot: ParkingSlot,
        ego_z: float = 0.0,
        roads: Sequence[RoadInfo] | None = None,
        obstacles: Sequence[ObstacleInfo] | None = None,
    ) -> ParkingPlan:
        """Compute a collision-aware multi-stage parking plan (reverse-in or forward-in)."""
        slot_yaw = wrap_angle(slot.yaw_rad)
        ex_ego, ey_ego = world_to_ego(ego_x, ego_y, slot.center_x, slot.center_y, slot_yaw)

        # Disambiguate slot_yaw (0 vs pi) so staging is always on the drivable aisle side
        inner_curb_n: float | None = None
        irr_aisle_yaw_world: float | None = None
        irr_ref_xy: tuple[float, float] | None = None
        irr_lane_hw: float | None = None
        irr_use_parallel: bool = False

        if slot.parking_type == ParkingType.VERTICAL:
            if ex_ego < 0.0:
                slot_yaw = wrap_angle(slot_yaw + math.pi)
                ex_ego, ey_ego = world_to_ego(ego_x, ego_y, slot.center_x, slot.center_y, slot_yaw)
            side = 1.0 if ey_ego >= 0.0 else -1.0
        elif slot.parking_type == ParkingType.IRREGULAR:
            # Resolve ego's actual driving lane beside the slot (purely perpendicular to travel road)
            # so upstream longitudinal offset `dy` NEVER flips `slot_yaw` 180 deg into the curb/step!
            irr_aisle_yaw_world, ref_x, ref_y, irr_lane_hw = _resolve_irregular_road_frame(
                roads, ego_x, ego_y, ego_yaw_rad, slot
            )
            irr_ref_xy = (ref_x, ref_y)
            vx_aisle = ref_x - slot.center_x
            vy_aisle = ref_y - slot.center_y
            # Detect near-parallel irregular bays (within +/-12 deg of road heading -> use proven S-curve!)
            # Note: skip parallel routing only if ego is at a degenerate synthetic test pose with roads=None
            # where slot_yaw == ego_yaw (preserved for backward compat when roads is None and |dy| >= 3.5).
            ang_to_road = abs(angle_diff(slot_yaw, irr_aisle_yaw_world))
            near_parallel = min(ang_to_road, abs(math.pi - ang_to_road)) < math.radians(12.0)
            if near_parallel:
                irr_use_parallel = True
                if abs(angle_diff(slot_yaw, irr_aisle_yaw_world)) > math.pi * 0.5:
                    slot_yaw = wrap_angle(slot_yaw + math.pi)
                ex_ego, ey_ego = world_to_ego(ego_x, ego_y, slot.center_x, slot.center_y, slot_yaw)
                _, ref_ly_par = world_to_ego(ref_x, ref_y, slot.center_x, slot.center_y, slot_yaw)
                side = 1.0 if (ref_ly_par >= 0.0 if abs(ref_ly_par) > 0.2 else ey_ego >= 0.0) else -1.0
            else:
                dot_aisle = vx_aisle * math.cos(slot_yaw) + vy_aisle * math.sin(slot_yaw)
                if abs(dot_aisle) >= 0.15:
                    if dot_aisle < 0.0:
                        slot_yaw = wrap_angle(slot_yaw + math.pi)
                elif ex_ego < 0.0:
                    slot_yaw = wrap_angle(slot_yaw + math.pi)
                ex_ego, ey_ego = world_to_ego(ego_x, ego_y, slot.center_x, slot.center_y, slot_yaw)
                raw_aisle_local = wrap_angle(irr_aisle_yaw_world - slot_yaw)
                if math.radians(-172.0) <= raw_aisle_local <= math.radians(-8.0):
                    side = 1.0
                elif math.radians(8.0) <= raw_aisle_local <= math.radians(172.0):
                    side = -1.0
                else:
                    side = 1.0 if ey_ego >= 0.0 else -1.0
        else:
            # Parallel / slope parallel: align slot heading with ego travel direction
            if abs(angle_diff(slot_yaw, ego_yaw_rad)) > math.pi * 0.5:
                slot_yaw = wrap_angle(slot_yaw + math.pi)
                ex_ego, ey_ego = world_to_ego(ego_x, ego_y, slot.center_x, slot.center_y, slot_yaw)
            side = 1.0 if (ey_ego >= 0.0 if abs(ey_ego) > 0.3 else slot.entry_side >= 0) else -1.0

        ego_yaw_local = wrap_angle(ego_yaw_rad - slot_yaw)
        obs_obbs = _extract_obstacle_obbs_local(obstacles, slot.center_x, slot.center_y, slot_yaw)

        if slot.parking_type == ParkingType.VERTICAL or (
            slot.parking_type == ParkingType.IRREGULAR and not irr_use_parallel
        ):
            if slot.parking_type == ParkingType.VERTICAL:
                aisle_yaw_local = -side * math.pi * 0.5
                ref_lx, ref_ly = ex_ego, ey_ego
            else:
                assert irr_aisle_yaw_world is not None and irr_ref_xy is not None
                raw_aisle_local = wrap_angle(irr_aisle_yaw_world - slot_yaw)
                if side > 0.0 and math.radians(-172.0) <= raw_aisle_local <= math.radians(-8.0):
                    aisle_yaw_local = raw_aisle_local
                elif side < 0.0 and math.radians(8.0) <= raw_aisle_local <= math.radians(172.0):
                    aisle_yaw_local = raw_aisle_local
                else:
                    aisle_yaw_local = -side * math.radians(60.0)
                ref_lx, ref_ly = world_to_ego(irr_ref_xy[0], irr_ref_xy[1], slot.center_x, slot.center_y, slot_yaw)

            # Outward aisle normal (perpendicular to aisle_yaw_local, pointing strictly toward the road)
            n1 = (-math.sin(aisle_yaw_local), math.cos(aisle_yaw_local))
            ref_dot = n1[0] * ref_lx + n1[1] * ref_ly
            if (ref_dot < -1e-3) or (abs(ref_dot) <= 1e-3 and (n1[0] * ex_ego + n1[1] * ey_ego) < 0.0):
                normal_local = (-n1[0], -n1[1])
            else:
                normal_local = n1

            outer_limit_n = _extract_aisle_outer_limit_local(
                roads, slot, slot_yaw, ref_lx, ref_ly, side, normal_local
            )
            if slot.parking_type == ParkingType.IRREGULAR:
                inner_curb_n = _extract_aisle_inner_curb_local(
                    roads, slot, slot_yaw, ref_lx, ref_ly, normal_local, lane_half_width=irr_lane_hw
                )
            candidates = self._build_vertical_or_irregular_candidates(
                slot=slot,
                slot_yaw=slot_yaw,
                ex_ego=ex_ego,
                ey_ego=ey_ego,
                ego_yaw_local=ego_yaw_local,
                side=side,
                obs_obbs=obs_obbs,
                outer_limit_n=outer_limit_n,
                normal_local=normal_local,
                aisle_yaw_local=aisle_yaw_local,
                inner_curb_n=inner_curb_n,
            )
            if not candidates and slot.parking_type == ParkingType.IRREGULAR:
                # Retry with relaxed inner curb margin (still strictly on road side of bay) before fallback
                candidates = self._build_vertical_or_irregular_candidates(
                    slot=slot,
                    slot_yaw=slot_yaw,
                    ex_ego=ex_ego,
                    ey_ego=ey_ego,
                    ego_yaw_local=ego_yaw_local,
                    side=side,
                    obs_obbs=obs_obbs,
                    outer_limit_n=outer_limit_n + 0.6,
                    normal_local=normal_local,
                    aisle_yaw_local=aisle_yaw_local,
                    inner_curb_n=0.0,
                )
            if slot.parking_type == ParkingType.IRREGULAR:
                logger.info(
                    "IrregularPlanDiag slot=(%.2f,%.2f,yaw=%.1f->%.1fdeg,L=%.1f,W=%.1f) ego=(%.2f,%.2f,%.1fdeg) "
                    "ref=(%.2f,%.2f,aisle=%.1fdeg) side=%+.0f out_n=%.2f curb_n=%s cands=%d",
                    slot.center_x,
                    slot.center_y,
                    math.degrees(slot.yaw_rad),
                    math.degrees(slot_yaw),
                    slot.length,
                    slot.width,
                    ego_x,
                    ego_y,
                    math.degrees(ego_yaw_rad),
                    irr_ref_xy[0],
                    irr_ref_xy[1],
                    math.degrees(irr_aisle_yaw_world),
                    side,
                    outer_limit_n,
                    f"{inner_curb_n:.2f}" if inner_curb_n is not None else "None",
                    len(candidates),
                )
        else:
            normal_local = (0.0, side)
            if irr_use_parallel and irr_ref_xy is not None:
                ref_lx_p, ref_ly_p = world_to_ego(irr_ref_xy[0], irr_ref_xy[1], slot.center_x, slot.center_y, slot_yaw)
            else:
                ref_lx_p, ref_ly_p = ex_ego, ey_ego
            outer_limit_n = _extract_aisle_outer_limit_local(
                roads, slot, slot_yaw, ref_lx_p, ref_ly_p, side, normal_local
            )
            candidates = self._build_parallel_candidates(
                slot=slot,
                ex_ego=ref_lx_p,
                ey_ego=ref_ly_p,
                side=side,
                obs_obbs=obs_obbs,
                outer_limit_n=outer_limit_n,
                normal_local=normal_local,
            )
            if irr_use_parallel and irr_ref_xy is not None and irr_aisle_yaw_world is not None:
                logger.info(
                    "IrregularPlanDiag[PARALLEL] slot=(%.2f,%.2f,yaw=%.1f->%.1fdeg) ref=(%.2f,%.2f,aisle=%.1fdeg) "
                    "side=%+.0f out_n=%.2f cands=%d",
                    slot.center_x,
                    slot.center_y,
                    math.degrees(slot.yaw_rad),
                    math.degrees(slot_yaw),
                    irr_ref_xy[0],
                    irr_ref_xy[1],
                    math.degrees(irr_aisle_yaw_world),
                    side,
                    outer_limit_n,
                    len(candidates),
                )

        if not candidates:
            return self._fallback_plan(
                ego_x,
                ego_y,
                ego_yaw_rad,
                ego_z,
                slot,
                slot_yaw,
                side,
                irr_ref_xy=irr_ref_xy,
                irr_aisle_yaw_world=irr_aisle_yaw_world,
            )

        best = max(candidates, key=lambda c: c.score)

        sx, sy = ego_to_world(
            best.stage_center_local[0], best.stage_center_local[1], slot.center_x, slot.center_y, slot_yaw
        )
        stage_yaw = wrap_angle(slot_yaw + best.stage_yaw_local)
        goal_yaw = wrap_angle(slot_yaw + best.goal_yaw_local)

        # 1. Approach path (forward): ego -> staging point (monotone lane shift when aligned, no yellow-line bulge)
        dist_app = max(math.hypot(sx - ego_x, sy - ego_y), 1.0)
        ex_ego_in_stage, _ = world_to_ego(ego_x, ego_y, sx, sy, stage_yaw)
        heading_aligned = abs(angle_diff(ego_yaw_rad, stage_yaw)) <= math.radians(30.0)
        if heading_aligned and ex_ego_in_stage < -3.0:
            app_pts = _monotone_lane_approach_polyline(
                p0=(ego_x, ego_y),
                p1=(sx, sy),
                stage_yaw=stage_yaw,
                num_samples=max(14, int(dist_app / self.cfg.waypoint_spacing) + 1),
                z0=ego_z,
                z1=slot.center_z,
                straight_tail_m=3.0 if best.entry_reverse else 2.0,
            )
        else:
            app_pts = _cubic_hermite_polyline(
                p0=(ego_x, ego_y),
                t0=(dist_app * 0.50 * math.cos(ego_yaw_rad), dist_app * 0.50 * math.sin(ego_yaw_rad)),
                p1=(sx, sy),
                t1=(dist_app * 0.50 * math.cos(stage_yaw), dist_app * 0.50 * math.sin(stage_yaw)),
                num_samples=max(12, int(dist_app / self.cfg.waypoint_spacing) + 1),
                z0=ego_z,
                z1=slot.center_z,
            )
        approach_path = build_reference_path(app_pts, spacing=self.cfg.waypoint_spacing, smooth_passes=0)

        # 2. Entry arc path (API compat) + continuous extended guide path (eliminates rear-axle overrun!)
        arc_world = _local_to_world_array(best.arc_local, slot.center_x, slot.center_y, slot_yaw, slot.center_z)
        guide_world = _local_to_world_array(best.guide_local, slot.center_x, slot.center_y, slot_yaw, slot.center_z)
        str_world = _local_to_world_array(best.straight_local, slot.center_x, slot.center_y, slot_yaw, slot.center_z)

        reverse_path = build_reference_path(arc_world, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        guide_entry_path = build_reference_path(guide_world, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        straighten_path = build_reference_path(str_world, spacing=self.cfg.waypoint_spacing, smooth_passes=0)

        # Forward pull-up centerline path (used if a tight parallel S-curve finishes behind slot center)
        pullup_local = np.column_stack([np.linspace(-3.5, 4.5, 21), np.zeros(21)])
        pullup_world = _local_to_world_array(pullup_local, slot.center_x, slot.center_y, slot_yaw, slot.center_z)
        pullup_path = build_reference_path(pullup_world, spacing=self.cfg.waypoint_spacing, smooth_passes=0)

        # Recompute exact arc_end_s and goal_s on the resampled rear-axle guide_entry_path
        arc_end_pt = arc_world[-1]
        arc_end_s = float(guide_entry_path.project(float(arc_end_pt[0]), float(arc_end_pt[1])).s)
        x_r_goal_local = -0.5 * self.vcfg.wheelbase if best.entry_reverse else 0.5 * self.vcfg.wheelbase
        gx_r, gy_r = ego_to_world(x_r_goal_local, 0.0, slot.center_x, slot.center_y, slot_yaw)
        goal_s = float(guide_entry_path.project(gx_r, gy_r).s)

        return ParkingPlan(
            approach_path=approach_path,
            reverse_path=reverse_path,
            straighten_path=straighten_path,
            staging_point=(sx, sy, stage_yaw),
            goal_point=(slot.center_x, slot.center_y, goal_yaw),
            entry_reverse=best.entry_reverse,
            guide_entry_path=guide_entry_path,
            pullup_path=pullup_path,
            arc_end_s=arc_end_s,
            goal_s=goal_s,
            min_obs_clearance=best.min_obs_clearance,
            min_border_clearance=best.min_border_clearance,
        )

    def _fallback_plan(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        ego_z: float,
        slot: ParkingSlot,
        slot_yaw: float,
        side: float,
        irr_ref_xy: tuple[float, float] | None = None,
        irr_aisle_yaw_world: float | None = None,
    ) -> ParkingPlan:
        """Conservative fallback plan if no geometric grid candidate passed bounds."""
        half_wb = 0.5 * self.vcfg.wheelbase
        if slot.parking_type == ParkingType.VERTICAL:
            stage_local = (slot.length * 0.5 + 2.4, -side * (4.05 + half_wb))
            stage_yaw = wrap_angle(slot_yaw - side * (math.pi * 0.5))
            pre_goal_local = (1.2, 0.0)
            sx, sy = ego_to_world(stage_local[0], stage_local[1], slot.center_x, slot.center_y, slot_yaw)
        elif slot.parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL):
            stage_local = (slot.length * 0.5 + 3.8, side * (slot.width * 0.5 + 1.5))
            stage_yaw = slot_yaw
            pre_goal_local = (0.8, 0.0)
            sx, sy = ego_to_world(stage_local[0], stage_local[1], slot.center_x, slot.center_y, slot_yaw)
        elif irr_ref_xy is not None and irr_aisle_yaw_world is not None:
            # Road-anchored fallback for IRREGULAR: stage strictly on the driving lane 5.5 m past slot!
            stage_yaw = irr_aisle_yaw_world
            sx = irr_ref_xy[0] + 5.5 * math.cos(stage_yaw)
            sy = irr_ref_xy[1] + 5.5 * math.sin(stage_yaw)
            pre_goal_local = (1.2, 0.0)
        else:
            stage_local = (slot.length * 0.5 + 2.6, -side * 4.5)
            stage_yaw = wrap_angle(slot_yaw - side * math.radians(60.0))
            pre_goal_local = (1.2, 0.0)
            sx, sy = ego_to_world(stage_local[0], stage_local[1], slot.center_x, slot.center_y, slot_yaw)

        px, py = ego_to_world(pre_goal_local[0], pre_goal_local[1], slot.center_x, slot.center_y, slot_yaw)
        tx, ty = ego_to_world(-half_wb - 3.5, 0.0, slot.center_x, slot.center_y, slot_yaw)

        dist_app = max(math.hypot(sx - ego_x, sy - ego_y), 1.0)
        app_pts = _cubic_hermite_polyline(
            p0=(ego_x, ego_y),
            t0=(dist_app * 0.5 * math.cos(ego_yaw_rad), dist_app * 0.5 * math.sin(ego_yaw_rad)),
            p1=(sx, sy),
            t1=(dist_app * 0.5 * math.cos(stage_yaw), dist_app * 0.5 * math.sin(stage_yaw)),
            num_samples=max(12, int(dist_app / self.cfg.waypoint_spacing)),
            z0=ego_z,
            z1=slot.center_z,
        )
        dist_rev = max(math.hypot(px - sx, py - sy), 1.0)
        rev_pts = _cubic_hermite_polyline(
            p0=(sx, sy),
            t0=(-dist_rev * 0.70 * math.cos(stage_yaw), -dist_rev * 0.70 * math.sin(stage_yaw)),
            p1=(px, py),
            t1=(-dist_rev * 0.70 * math.cos(slot_yaw), -dist_rev * 0.70 * math.sin(slot_yaw)),
            num_samples=max(15, int(dist_rev / self.cfg.waypoint_spacing)),
            z0=slot.center_z,
            z1=slot.center_z,
        )
        n_str = max(6, int(max(math.hypot(slot.center_x - px, slot.center_y - py), 0.5) / self.cfg.waypoint_spacing) + 1)
        str_pts = np.column_stack(
            [
                np.linspace(px, slot.center_x, n_str),
                np.linspace(py, slot.center_y, n_str),
                np.full(n_str, slot.center_z),
            ]
        )
        n_tail = max(10, int(math.hypot(tx - px, ty - py) / self.cfg.waypoint_spacing) + 1)
        tail_pts = np.column_stack(
            [np.linspace(px, tx, n_tail)[1:], np.linspace(py, ty, n_tail)[1:], np.full(n_tail - 1, slot.center_z)]
        )
        guide_pts = np.vstack([rev_pts, tail_pts])
        pullup_local = np.column_stack([np.linspace(-3.5, 4.5, 21), np.zeros(21)])
        pullup_world = _local_to_world_array(pullup_local, slot.center_x, slot.center_y, slot_yaw, slot.center_z)

        approach_path = build_reference_path(app_pts, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        reverse_path = build_reference_path(rev_pts, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        straighten_path = build_reference_path(str_pts, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        guide_entry_path = build_reference_path(guide_pts, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        pullup_path = build_reference_path(pullup_world, spacing=self.cfg.waypoint_spacing, smooth_passes=0)
        gx_r, gy_r = ego_to_world(-half_wb, 0.0, slot.center_x, slot.center_y, slot_yaw)
        return ParkingPlan(
            approach_path=approach_path,
            reverse_path=reverse_path,
            straighten_path=straighten_path,
            staging_point=(sx, sy, stage_yaw),
            goal_point=(slot.center_x, slot.center_y, slot_yaw),
            entry_reverse=True,
            guide_entry_path=guide_entry_path,
            pullup_path=pullup_path,
            arc_end_s=float(guide_entry_path.project(px, py).s),
            goal_s=float(guide_entry_path.project(gx_r, gy_r).s),
        )


class ParkingController:
    """State-machine controller executing a ParkingPlan with 5s hold verification."""

    def __init__(
        self,
        core_cfg: CoreConfig | None = None,
    ) -> None:
        self.core_cfg = core_cfg or CoreConfig()
        self.cfg = self.core_cfg.parking
        self.planner = ParkingPlanner(self.cfg, core_cfg=self.core_cfg)
        # Tighter low-speed lookahead & responsive steering tailored for precision parking arcs
        park_lat_cfg = replace(
            self.core_cfg.lateral,
            min_lookahead=1.15,
            k_lookahead=0.25,
            k_stanley=1.40,
            k_heading=1.15,
            pure_pursuit_weight=0.45,
            curvature_ff_gain=1.0,
            max_steer_rate=6.5,
            reverse_lookahead=1.40,
            reverse_heading_gain=0.65,
            reverse_max_steer_rate=8.0,
        )
        self.lat = LateralController(self.core_cfg.vehicle, park_lat_cfg)
        self.lon = LongitudinalController(self.core_cfg.vehicle, self.core_cfg.longitudinal)
        self.phase: ParkingPhase = ParkingPhase.APPROACH
        self.plan: ParkingPlan | None = None
        self.slot: ParkingSlot | None = None
        self._pullup_mode: bool = False
        self._slope_slot_latched: bool = False

    def start(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        slot: ParkingSlot,
        ego_z: float = 0.0,
        roads: Sequence[RoadInfo] | None = None,
        obstacles: Sequence[ObstacleInfo] | None = None,
        approach_lon: LongitudinalController | None = None,
    ) -> ParkingPlan:
        """Initialize a new collision-aware parking maneuver."""
        self.slot = slot
        self.plan = self.planner.plan(
            ego_x,
            ego_y,
            ego_yaw_rad,
            slot,
            ego_z=ego_z,
            roads=roads,
            obstacles=obstacles,
        )
        self.phase = ParkingPhase.APPROACH
        self._pullup_mode = False
        self._slope_slot_latched = False
        self.lat.reset()
        self.lon.reset()
        if approach_lon is not None:
            self.lon.copy_plant_identification_from(approach_lon)
        logger.info(
            "Parking plan [%s, %s]: stage=(%.2f,%.2f,%.1f deg) goal=(%.2f,%.2f,%.1f deg) "
            "obs_clr=%.2fm border_clr=%.2fm",
            slot.parking_type.value,
            "REVERSE" if self.plan.entry_reverse else "FORWARD",
            self.plan.staging_point[0],
            self.plan.staging_point[1],
            math.degrees(self.plan.staging_point[2]),
            self.plan.goal_point[0],
            self.plan.goal_point[1],
            math.degrees(self.plan.goal_point[2]),
            self.plan.min_obs_clearance,
            self.plan.min_border_clearance,
        )
        return self.plan

    def _obstacle_clearance_pair(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        obstacles: Sequence[ObstacleInfo] | None,
        reverse: bool,
        lookahead_m: float = 0.40,
        steering: float = 0.0,
    ) -> tuple[float, float]:
        """Return `(min_clearance_now, min_clearance_closing_predicted)` to collidable obstacles.

        Predicts the next pose along the actual steering arc (bicycle kinematics) so curved
        entry maneuvers do not falsely brake for outside neighbor cars they are curving away from.
        """
        if not obstacles:
            return float("inf"), float("inf")
        sign = -1.0 if reverse else 1.0
        half_wb = 0.5 * self.core_cfg.vehicle.wheelbase
        max_steer_rad = math.radians(self.core_cfg.vehicle.max_steer_deg)
        delta = -clamp(steering, -1.0, 1.0) * max_steer_rad
        if abs(delta) > 1e-3:
            dyaw = sign * (lookahead_m / self.core_cfg.vehicle.wheelbase) * math.tan(delta)
            rx = ego_x - half_wb * math.cos(ego_yaw_rad)
            ry = ego_y - half_wb * math.sin(ego_yaw_rad)
            mid_yaw = ego_yaw_rad + 0.5 * dyaw
            rx_p = rx + sign * lookahead_m * math.cos(mid_yaw)
            ry_p = ry + sign * lookahead_m * math.sin(mid_yaw)
            pred_yaw = wrap_angle(ego_yaw_rad + dyaw)
            pred_x = rx_p + half_wb * math.cos(pred_yaw)
            pred_y = ry_p + half_wb * math.sin(pred_yaw)
        else:
            pred_yaw = ego_yaw_rad
            pred_x = ego_x + sign * lookahead_m * math.cos(ego_yaw_rad)
            pred_y = ego_y + sign * lookahead_m * math.sin(ego_yaw_rad)
        ego_now = OBB2D(
            cx=ego_x,
            cy=ego_y,
            yaw=ego_yaw_rad,
            length=self.core_cfg.vehicle.length,
            width=self.core_cfg.vehicle.width,
        )
        ego_pred = OBB2D(
            cx=pred_x,
            cy=pred_y,
            yaw=pred_yaw,
            length=self.core_cfg.vehicle.length,
            width=self.core_cfg.vehicle.width,
        )
        min_now = float("inf")
        min_closing_pred = float("inf")
        for obs in obstacles:
            if obs.type in _NON_COLLIDABLE_OBS_TYPES:
                continue
            if math.hypot(obs.pos_x - ego_x, obs.pos_y - ego_y) > 12.0:
                continue
            obs_obb = OBB2D(
                cx=float(obs.pos_x),
                cy=float(obs.pos_y),
                yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
                length=max(float(obs.length), 0.5),
                width=max(float(obs.width), 0.5),
            )
            d_now = obb_distance(ego_now, obs_obb)
            d_pred = obb_distance(ego_pred, obs_obb)
            if d_now < min_now:
                min_now = d_now
            if d_pred < d_now - 0.01 and d_pred < min_closing_pred:
                min_closing_pred = d_pred
        return min_now, min_closing_pred

    def _min_predicted_obstacle_clearance(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        obstacles: Sequence[ObstacleInfo] | None,
        reverse: bool,
        lookahead_m: float = 0.45,
    ) -> float:
        """Backward-compatible minimum clearance helper."""
        d_now, d_close = self._obstacle_clearance_pair(
            ego_x, ego_y, ego_yaw_rad, obstacles, reverse=reverse, lookahead_m=lookahead_m
        )
        return min(d_now, d_close)

    def _is_ego_inside_slot(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        ego_length: float | None = None,
        ego_width: float | None = None,
        margin_l: float = 0.14,
        margin_w: float = 0.08,
    ) -> bool:
        """Return True iff all 4 corners of ego OBB lie strictly inside `self.slot` with safety margins."""
        if self.slot is None or self.plan is None:
            return False
        gx, gy, gyaw = self.plan.goal_point
        eff_l = float(ego_length) if (ego_length is not None and ego_length > 1.0) else self.core_cfg.vehicle.length
        eff_w = float(ego_width) if (ego_width is not None and ego_width > 0.5) else self.core_cfg.vehicle.width
        ego_obb = OBB2D(cx=ego_x, cy=ego_y, yaw=ego_yaw_rad, length=eff_l, width=eff_w)
        corners = obb_corners(ego_obb)
        # Use physical bay length (<= 5.5 m if inflated to 5.8 m by planner padding) so all 4 corners
        # are guaranteed strictly inside the actual painted slot rectangle.
        phys_sl = min(self.slot.length, 5.5) if self.slot.parking_type == ParkingType.SLOPE_PARALLEL else self.slot.length
        half_sl = 0.5 * phys_sl - margin_l
        half_sw = 0.5 * self.slot.width - margin_w
        if half_sl <= 0.0 or half_sw <= 0.0:
            return False
        for cx, cy in corners:
            lx, ly = world_to_ego(float(cx), float(cy), gx, gy, gyaw)
            if abs(lx) > half_sl or abs(ly) > half_sw:
                return False
        return True

    def step(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed: float,
        dt: float = 0.05,
        obstacles: Sequence[ObstacleInfo] | None = None,
        actual_gear: GearMode | None = None,
        ego_length: float | None = None,
        ego_width: float | None = None,
    ) -> VehicleControl:
        """Advance parking state machine and return VehicleControl."""
        if self.plan is None or self.slot is None:
            return VehicleControl(throttle=0.0, brake=0.35, steering=0.0, gear=GearMode.DRIVE)

        is_rev = self.plan.entry_reverse
        guide = self.plan.guide_entry_path or self.plan.reverse_path

        if self.phase == ParkingPhase.APPROACH:
            sx, sy, _ = self.plan.staging_point
            dist = math.hypot(sx - ego_x, sy - ego_y)
            proj_app = self.plan.approach_path.project(ego_x, ego_y)
            rem_app = max(0.0, self.plan.approach_path.total_length - proj_app.s)
            # For forward-in entry, flow seamlessly into the turn arc without stopping at staging!
            stop_d: float | None = min(dist, rem_app) if is_rev else None

            d_now, d_close = self._obstacle_clearance_pair(
                ego_x, ego_y, ego_yaw_rad, obstacles, reverse=False, lookahead_m=0.60
            )
            if d_now < 0.14 or d_close < 0.22:
                stop_d = 0.0

            lat_out = self.lat.compute(
                ego_x, ego_y, ego_yaw_rad, speed, self.plan.approach_path, dt=dt, reverse=False
            )
            app_limit = (
                self.cfg.approach_speed + self.core_cfg.vehicle.default_cruise_margin_mps
                if is_rev
                else min(self.cfg.approach_speed, 1.35) + self.core_cfg.vehicle.default_cruise_margin_mps
            )
            lon_out = self.lon.compute(
                ego_speed=speed,
                dt=dt,
                speed_limit_mps=app_limit,
                stop_distance=stop_d,
                slope_rad=self.slot.slope_rad,
                reverse=False,
                actual_gear=actual_gear,
            )
            ready_to_enter = (
                ((rem_app <= 0.30 or dist <= 0.40) and abs(speed) <= 0.15)
                if is_rev
                else (rem_app <= 0.45 or dist <= 0.65)
            )
            if ready_to_enter:
                self.phase = ParkingPhase.REVERSE_ARC
                self.lat.reset(keep_calibration=True)
                if is_rev:
                    prev_ht = self.lon._high_torque_1st_gear
                    prev_hb = self.lon._high_gain_brake
                    prev_tc = self.lon._tc_1st_gain_scale
                    prev_abs = self.lon._abs_brake_ceiling
                    self.lon.reset()
                    self.lon._high_torque_1st_gear = prev_ht
                    self.lon._high_gain_brake = prev_hb
                    self.lon._tc_1st_gain_scale = prev_tc
                    self.lon._abs_brake_ceiling = prev_abs
            return VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear if lon_out.gear == GearMode.PARKING else GearMode.DRIVE,
                right_blinker_on=(self.slot.entry_side > 0),
                left_blinker_on=(self.slot.entry_side < 0),
            )

        if self.phase == ParkingPhase.REVERSE_ARC:
            gx, gy, gyaw = self.plan.goal_point
            _, ey_goal = world_to_ego(ego_x, ego_y, gx, gy, gyaw)
            yaw_err = abs(angle_diff(gyaw, ego_yaw_rad))
            half_wb = 0.5 * self.core_cfg.vehicle.wheelbase
            rear_x = ego_x - half_wb * math.cos(ego_yaw_rad)
            rear_y = ego_y - half_wb * math.sin(ego_yaw_rad)
            proj = guide.project(rear_x, rear_y, hint_index=self.lat._last_index)
            arc_end_s = self.plan.arc_end_s if self.plan.guide_entry_path is not None else guide.total_length
            rem_arc = max(0.0, arc_end_s - proj.s)

            if is_rev:
                needs_stop_at_arc_end = (
                    self.plan.guide_entry_path is not None and self.plan.arc_end_s > self.plan.goal_s + 0.15
                )
                target_s = max(self.plan.goal_s, arc_end_s) if self.plan.guide_entry_path is not None else (
                    guide.total_length + self.plan.straighten_path.total_length
                )
                stop_d_arc = max(0.0, target_s - proj.s)
                lat_out = self.lat.compute(ego_x, ego_y, ego_yaw_rad, speed, guide, dt=dt, reverse=True)
            else:
                needs_stop_at_arc_end = False
                stop_d_arc = max(0.0, self.plan.goal_s - proj.s)
                # Forward-in tracks exact rear-axle guide path (zero kinematic sideslip on tight arcs!)
                lat_out = self.lat.compute(rear_x, rear_y, ego_yaw_rad, speed, guide, dt=dt, reverse=False)

            d_now, d_close = self._obstacle_clearance_pair(
                ego_x, ego_y, ego_yaw_rad, obstacles, reverse=is_rev, lookahead_m=0.40, steering=lat_out.steering
            )
            if d_now < 0.10 or d_close < 0.16:
                stop_d_arc = 0.0

            fwd_margin = self.core_cfg.vehicle.default_cruise_margin_mps
            arc_speed_limit = self.cfg.reverse_speed if is_rev else (min(self.cfg.approach_speed, 1.25) + fwd_margin)
            lon_out = self.lon.compute(
                ego_speed=speed,
                dt=dt,
                speed_limit_mps=arc_speed_limit,
                stop_distance=stop_d_arc,
                slope_rad=self.slot.slope_rad,
                reverse=is_rev,
                actual_gear=actual_gear,
            )
            aligned_early = (
                not needs_stop_at_arc_end
                and proj.s >= 0.70 * max(arc_end_s, 1.0)
                and yaw_err <= math.radians(5.0)
                and abs(ey_goal) <= 0.25
            )
            arc_done = (rem_arc <= 0.25 and abs(speed) <= 0.15) if needs_stop_at_arc_end else (rem_arc <= 0.30 or aligned_early)
            if arc_done:
                self.phase = ParkingPhase.STRAIGHTEN
                if needs_stop_at_arc_end:
                    self._pullup_mode = True
                    self.lat.reset(keep_calibration=True)
                    prev_ht = self.lon._high_torque_1st_gear
                    prev_hb = self.lon._high_gain_brake
                    prev_tc = self.lon._tc_1st_gain_scale
                    prev_abs = self.lon._abs_brake_ceiling
                    self.lon.reset()
                    self.lon._high_torque_1st_gear = prev_ht
                    self.lon._high_gain_brake = prev_hb
                    self.lon._tc_1st_gain_scale = prev_tc
                    self.lon._abs_brake_ceiling = prev_abs
            return VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear if lon_out.gear == GearMode.PARKING else (GearMode.REVERSE if is_rev else GearMode.DRIVE),
                hazard_lights_on=is_rev,
                right_blinker_on=(not is_rev and self.slot.entry_side > 0),
                left_blinker_on=(not is_rev and self.slot.entry_side < 0),
            )

        if self.phase == ParkingPhase.STRAIGHTEN:
            gx, gy, gyaw = self.plan.goal_point
            dist_goal = math.hypot(gx - ego_x, gy - ego_y)
            ex_goal, _ = world_to_ego(ego_x, ego_y, gx, gy, gyaw)
            yaw_err = abs(angle_diff(gyaw, ego_yaw_rad))

            # Result-oriented early lock for SLOPE_PARALLEL: once all 4 corners of the ego vehicle
            # are strictly inside the real 5.5x2.5 parking bay lines with clean alignment, stop climbing
            # immediately and lock PARKING (avoids unnecessary uphill crawl/rollback spikes on 10 deg hills!).
            if self.slot.parking_type == ParkingType.SLOPE_PARALLEL and not self._slope_slot_latched:
                eff_l_slot = float(ego_length) if (ego_length is not None and ego_length > 1.0) else self.core_cfg.vehicle.length
                eff_w_slot = float(ego_width) if (ego_width is not None and ego_width > 0.5) else self.core_cfg.vehicle.width
                # Adapt safety margins to real vehicle-to-bay clearance (MetaCar ego is 4.81x2.18 in 5.5x2.5,
                # leaving only 0.16 m lateral slack per side; fixed 0.14/0.08 prevented latching at f=1245!).
                marg_w = clamp(0.15 * (self.slot.width - eff_w_slot), 0.03, 0.08)
                marg_l = 0.045 if eff_w_slot > 2.0 else 0.17
                if speed >= -0.05 and yaw_err <= math.radians(4.5) and self._is_ego_inside_slot(
                    ego_x,
                    ego_y,
                    ego_yaw_rad,
                    ego_length=ego_length,
                    ego_width=ego_width,
                    margin_l=marg_l,
                    margin_w=marg_w,
                ):
                    self._slope_slot_latched = True

            if self._slope_slot_latched and abs(speed) <= 0.10:
                self.phase = ParkingPhase.HOLD
                return VehicleControl(
                    throttle=0.0,
                    brake=1.0,
                    steering=0.0,
                    gear=GearMode.PARKING,
                    hazard_lights_on=True,
                )

            # If reverse parking finished significantly behind slot center (e.g. tight parallel S-curve),
            # latch smooth forward pull-up to center cleanly inside the bay.
            if (
                is_rev
                and not self._pullup_mode
                and not self._slope_slot_latched
                and ex_goal < -(self.cfg.position_tol + 0.10)
                and abs(speed) <= 0.15
            ):
                self._pullup_mode = True
                self.lat.reset(keep_calibration=True)
                prev_ht = self.lon._high_torque_1st_gear
                prev_hb = self.lon._high_gain_brake
                prev_tc = self.lon._tc_1st_gain_scale
                prev_abs = self.lon._abs_brake_ceiling
                self.lon.reset()
                self.lon._high_torque_1st_gear = prev_ht
                self.lon._high_gain_brake = prev_hb
                self.lon._tc_1st_gain_scale = prev_tc
                self.lon._abs_brake_ceiling = prev_abs

            if is_rev and self._pullup_mode:
                step_reverse = False
                track_path = self.plan.pullup_path or self.plan.straighten_path
                stop_d_str = max(0.0, -ex_goal) if ex_goal <= 0.02 else 0.0
                overshot = ex_goal >= -0.04 and dist_goal <= 0.65
            elif is_rev:
                step_reverse = True
                track_path = guide
                # High-gain MetaCar hydraulic brakes stop crisply (0.04 m lead keeps ex inside
                # position_tol=0.15 m without deadlocking at 0.17..0.22 m); lower-gain plants
                # keep the original 0.12 m lead so reverse flare lands dead-center on ex=0.
                rev_lead = 0.04 if (self.lon._high_gain_brake or self.lon._high_torque_1st_gear) else 0.12
                stop_d_str = max(0.0, ex_goal - rev_lead) if ex_goal >= rev_lead else 0.0
                overshot = ex_goal <= rev_lead and abs(ex_goal) <= 0.25 and dist_goal <= 0.65
            else:
                step_reverse = False
                track_path = guide
                stop_d_str = max(0.0, -ex_goal) if ex_goal <= 0.03 else 0.0
                overshot = ex_goal >= -0.04 and abs(ex_goal) <= 0.25 and dist_goal <= 0.65

            if step_reverse or self._pullup_mode:
                lat_out = self.lat.compute(ego_x, ego_y, ego_yaw_rad, speed, track_path, dt=dt, reverse=step_reverse)
            else:
                half_wb = 0.5 * self.core_cfg.vehicle.wheelbase
                rear_x = ego_x - half_wb * math.cos(ego_yaw_rad)
                rear_y = ego_y - half_wb * math.sin(ego_yaw_rad)
                lat_out = self.lat.compute(rear_x, rear_y, ego_yaw_rad, speed, track_path, dt=dt, reverse=False)

            d_now, d_close = self._obstacle_clearance_pair(
                ego_x, ego_y, ego_yaw_rad, obstacles, reverse=step_reverse, lookahead_m=0.35, steering=lat_out.steering
            )
            # Only block on an obstacle we are closing in on (d_close < 0.16), near-scraping during
            # a turn (d_now < 0.10 and d_close < 0.35), or already contacting (d_now < 0.03) — never
            # freeze forward pull-up away from a close rear bumper when ahead clearance is wide open!
            blocked = (d_now < 0.03) or (d_now < 0.10 and d_close < 0.35) or (d_close < 0.16)
            if blocked or self._slope_slot_latched:
                stop_d_str = 0.0
            fwd_margin = self.core_cfg.vehicle.default_cruise_margin_mps
            str_speed_limit = (
                min(self.cfg.fine_speed, 0.60 if stop_d_str < 1.2 else self.cfg.fine_speed)
                if step_reverse
                else (self.cfg.fine_speed + fwd_margin)
            )
            lon_out = self.lon.compute(
                ego_speed=speed,
                dt=dt,
                speed_limit_mps=str_speed_limit,
                stop_distance=stop_d_str,
                slope_rad=self.slot.slope_rad,
                reverse=step_reverse,
                actual_gear=actual_gear,
            )
            in_slot_hold = (
                lon_out.state == LongitudinalState.HOLD
                and abs(ex_goal) <= self.cfg.position_tol + 0.08
                and dist_goal <= 0.45
                and yaw_err <= math.radians(max(self.cfg.heading_tol_deg * 2.5, 10.0))
            )
            reached_slot = (
                (abs(ex_goal) <= self.cfg.position_tol and dist_goal <= 0.45 and yaw_err <= math.radians(max(self.cfg.heading_tol_deg * 2.5, 10.0)))
                or overshot
                or in_slot_hold
                or self._slope_slot_latched
                or (blocked and dist_goal <= 0.85)
            )
            if reached_slot and abs(speed) <= 0.15:
                self.phase = ParkingPhase.HOLD
            return VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear if lon_out.gear == GearMode.PARKING else (GearMode.REVERSE if step_reverse else GearMode.DRIVE),
                hazard_lights_on=step_reverse,
            )

        # HOLD or DONE
        lon_out = self.lon.compute(
            ego_speed=speed,
            dt=dt,
            slope_rad=self.slot.slope_rad,
            force_hold=True,
            hold_duration_sec=self.cfg.hold_duration_sec,
        )
        if lon_out.hold_complete:
            self.phase = ParkingPhase.DONE
        return VehicleControl(
            throttle=0.0,
            brake=lon_out.brake,
            steering=0.0,
            gear=GearMode.PARKING if self.phase == ParkingPhase.DONE else lon_out.gear,
            hazard_lights_on=(self.phase == ParkingPhase.HOLD),
        )


def infer_parking_slot_from_endpoint(
    end_point: object | None,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    obstacles: Sequence[ObstacleInfo],
    parking_type: ParkingType,
    slope_rad: float = 0.0,
    max_trigger_dist: float = 24.0,
) -> ParkingSlot | None:
    """Synthesize a ParkingSlot from `scene_status.end_point` and adjacent parked vehicles.

    Used as a resilient fallback when the simulator does not emit `ObstacleType.PARKING_SLOT`
    markers for the target bay.
    """
    if end_point is None:
        return None
    gx = float(getattr(end_point, "x", 0.0))
    gy = float(getattr(end_point, "y", 0.0))
    gz = float(getattr(end_point, "z", 0.0))
    if math.hypot(gx - ego_x, gy - ego_y) > max_trigger_dist:
        return None

    # Infer bay orientation from nearest parked vehicle adjacent to end_point
    nearest_yaw: float | None = None
    nearest_d = float("inf")
    for obs in obstacles:
        if obs.type in _NON_COLLIDABLE_OBS_TYPES:
            continue
        if math.hypot(obs.vel_x, obs.vel_y) > 0.5:
            continue
        d = math.hypot(obs.pos_x - gx, obs.pos_y - gy)
        if 1.5 <= d <= 10.0 and d < nearest_d:
            nearest_d = d
            nearest_yaw = metacar_ori_z_to_yaw(float(obs.ori_z))

    if nearest_yaw is not None:
        slot_yaw = nearest_yaw
    elif parking_type == ParkingType.VERTICAL:
        # Perpendicular to road heading, pointing back toward ego aisle
        _, ey = world_to_ego(gx, gy, ego_x, ego_y, ego_yaw_rad)
        slot_yaw = wrap_angle(ego_yaw_rad + (math.pi * 0.5 if ey < 0.0 else -math.pi * 0.5))
    elif parking_type == ParkingType.IRREGULAR:
        _, ey = world_to_ego(gx, gy, ego_x, ego_y, ego_yaw_rad)
        slot_yaw = wrap_angle(ego_yaw_rad + (math.radians(60.0) if ey < 0.0 else -math.radians(60.0)))
    else:
        slot_yaw = ego_yaw_rad

    _, ey_slot = world_to_ego(ego_x, ego_y, gx, gy, slot_yaw)
    entry_side = 1 if ey_slot >= 0.0 else -1
    slot_len = 5.8 if parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL) else 5.2
    return ParkingSlot(
        center_x=gx,
        center_y=gy,
        center_z=gz,
        yaw_rad=slot_yaw,
        length=slot_len,
        width=2.5,
        parking_type=parking_type,
        slope_rad=slope_rad,
        entry_side=entry_side,
    )
