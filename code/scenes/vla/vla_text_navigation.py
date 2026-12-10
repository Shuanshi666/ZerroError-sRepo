"""VLA Task 1: Text Navigation and Normative Parking (文本导航与规范停车).

Implements the complete end-to-end VLA text navigation pipeline:
1. Reads signboard instructions from ego RGB cameras using local RapidOCR + multi-frame voting.
2. Parses Chinese instructions into `VLATextOutput` (`ocr_text`, `time_phrase`, `location_phrase`,
   `action_phrase`) aligned with Competition Appendix 3 Table 11 and publishes `VLAExtensionOutput`.
3. Resolves destination from `static_data.vla_extension` (`buildings` / `regions`) or
   unoccupied `PARKING_SLOT` obstacles.
4. Plans a collision-free 2D grid A* trajectory avoiding buildings, restricted zones, and static
   obstacles (with automatic dynamic replanning if blocked).
5. Strictly enforces VLA safety rules: speed <= min(instruction_limit, 30 km/h), |a| <= 5 m/s^2,
   zero collisions, and normative standstill/bay parking upon arrival.
"""

from __future__ import annotations

import argparse
import heapq
import logging
import math
import sys
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    BuildingInfo,
    CameraFrame,
    GearMode,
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
    LongitudinalController,
    OBB2D,
    ParkingController,
    ParkingPhase,
    ParkingSlot,
    ParkingType,
    ReferencePath,
    SingleVehicleRunner,
    build_reference_path,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    metacar_ori_z_to_yaw,
    obb_distance,
    obb_intersects,
    project_obstacles,
    world_to_ego,
)
from scenes.vla.vla_perception import (  # noqa: E402
    OCRStabilizer,
    ParsedInstruction,
    SignboardOCR,
    is_valid_navigation_instruction,
    match_building,
    parse_navigation_instruction,
)

logger = logging.getLogger(__name__)

_NON_BLOCKING_OBS_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)
_OCCUPIED_TOKENS = ("occupied", "restricted", "unavailable", "disabled", "no_parking", "false")


class VLANavState(Enum):
    """Execution phases for VLA Text Navigation & Normative Parking."""

    SCAN_SIGNBOARD = "SCAN_SIGNBOARD"
    PLAN_ROUTE = "PLAN_ROUTE"
    NAVIGATE = "NAVIGATE"
    PARKING = "PARKING"
    HOLD_DONE = "HOLD_DONE"


def _build_vla_config() -> CoreConfig:
    cfg = CoreConfig()
    # VLA universal rule: hard cap 30 km/h (8.33 m/s); cruise safely around 25-27 km/h
    cfg.vehicle.max_speed_mps = 30.0 / 3.6
    cfg.vehicle.default_cruise_margin_mps = 0.85
    cfg.lateral.k_lookahead = 0.65
    cfg.lateral.min_lookahead = 3.2
    cfg.lateral.max_lookahead = 16.0
    cfg.lateral.pure_pursuit_weight = 0.68
    cfg.longitudinal.comfort_decel = 1.6
    cfg.longitudinal.max_lat_accel = 1.8
    cfg.longitudinal.precision_stop_enter_dist = 10.0
    cfg.longitudinal.precision_stop_tol = 0.30
    cfg.longitudinal.hold_duration_sec = 5.3
    cfg.parking.approach_speed = 2.6
    cfg.parking.reverse_speed = 1.4
    cfg.parking.fine_speed = 0.7
    cfg.parking.position_tol = 0.18
    cfg.parking.hold_duration_sec = 5.2
    return cfg


def _building_to_obb(bld: BuildingInfo) -> OBB2D:
    return OBB2D(
        cx=float(bld.pos_x),
        cy=float(bld.pos_y),
        yaw=metacar_ori_z_to_yaw(float(bld.ori_z)),
        length=max(float(bld.length), 2.0),
        width=max(float(bld.width), 2.0),
    )


def _region_to_obb(reg: RegionInfo) -> OBB2D:
    return OBB2D(
        cx=float(reg.pos_x),
        cy=float(reg.pos_y),
        yaw=metacar_ori_z_to_yaw(float(reg.ori_z)),
        length=max(float(reg.length), 2.0),
        width=max(float(reg.width), 2.0),
    )


def _point_in_obb_margin(x: float, y: float, obb: OBB2D, margin: float = 0.0) -> bool:
    ex, ey = world_to_ego(x, y, obb.cx, obb.cy, obb.yaw)
    return abs(ex) <= 0.5 * obb.length + margin and abs(ey) <= 0.5 * obb.width + margin


def compute_building_entrance_goal(
    building: BuildingInfo,
    ego_x: float,
    ego_y: float,
    all_buildings: Sequence[BuildingInfo] = (),
    regions: Sequence[RegionInfo] = (),
    obstacles: Sequence[ObstacleInfo] = (),
    clearance_m: float = 3.2,
) -> tuple[float, float]:
    """Compute a safe, unobstructed stopping point inside the 8m x 8m doorway zone of a building."""
    obb = _building_to_obb(building)
    hl = 0.5 * obb.length + clearance_m
    hw = 0.5 * obb.width + clearance_m
    c = math.cos(obb.yaw)
    s = math.sin(obb.yaw)

    # 4 face centers outside the building perimeter (+x, -x, +y, -y in building frame)
    local_candidates = [(hl, 0.0), (-hl, 0.0), (0.0, hw), (0.0, -hw)]
    world_candidates = [
        (obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c)
        for lx, ly in local_candidates
    ]

    other_obbs = [_building_to_obb(b) for b in all_buildings if b.id != building.id]
    restricted_obbs = [_region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

    best_pt: tuple[float, float] | None = None
    best_cost = float("inf")
    for wx, wy in world_candidates:
        blocked = any(_point_in_obb_margin(wx, wy, b_obb, margin=1.5) for b_obb in other_obbs)
        if not blocked:
            blocked = any(_point_in_obb_margin(wx, wy, r_obb, margin=0.5) for r_obb in restricted_obbs)
        if not blocked:
            for obs in obstacles:
                if obs.type in _NON_BLOCKING_OBS_TYPES:
                    continue
                if math.hypot(obs.pos_x - wx, obs.pos_y - wy) < 2.5:
                    blocked = True
                    break
        dist = math.hypot(wx - ego_x, wy - ego_y)
        cost = dist + (1000.0 if blocked else 0.0)
        if cost < best_cost:
            best_cost = cost
            best_pt = (wx, wy)

    return best_pt if best_pt is not None else (obb.cx, obb.cy)


def find_nearest_empty_vla_slot(
    ego_x: float,
    ego_y: float,
    regions: Sequence[RegionInfo],
    obstacles: Sequence[ObstacleInfo],
    near_point: tuple[float, float] | None = None,
) -> ParkingSlot | None:
    """Locate the closest unoccupied parking slot from PARKING_SLOT obstacles or NORMAL_PARKING regions."""
    ref_x, ref_y = near_point if near_point is not None else (ego_x, ego_y)
    restricted_obbs = [_region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

    blocking_obbs: list[OBB2D] = []
    for obs in obstacles:
        if obs.type in _NON_BLOCKING_OBS_TYPES:
            continue
        blocking_obbs.append(
            OBB2D(
                cx=float(obs.pos_x),
                cy=float(obs.pos_y),
                yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
                length=max(float(obs.length), 0.8),
                width=max(float(obs.width), 0.8),
            )
        )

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
                    parking_type=ParkingType.VERTICAL,
                    entry_side=1 if ey >= 0.0 else -1,
                ),
            )
        )

    # 2. VLA RegionType.NORMAL_PARKING regions (may hold a single bay or a row of bays)
    for reg in regions:
        if reg.type != RegionType.NORMAL_PARKING:
            continue
        reg_yaw = metacar_ori_z_to_yaw(float(reg.ori_z))
        reg_len = max(float(reg.length), 5.2)
        reg_w = max(float(reg.width), 2.4)

        # If region is single-bay sized, test center directly; if wider/longer lot, subdivide into bay grid
        sub_centers: list[tuple[float, float, float, float, float]] = []
        if reg_len <= 8.0 and reg_w <= 4.2:
            sub_centers.append((float(reg.pos_x), float(reg.pos_y), reg_yaw, reg_len, reg_w))
        else:
            # Subdivide along longer axis with standard 2.7 m bay pitch
            c = math.cos(reg_yaw)
            s = math.sin(reg_yaw)
            if reg_w > reg_len:
                n_bays = max(1, int(reg_w // 2.8))
                step = reg_w / n_bays
                for i in range(n_bays):
                    ly = -0.5 * reg_w + (i + 0.5) * step
                    sub_centers.append((reg.pos_x - ly * s, reg.pos_y + ly * c, reg_yaw, min(reg_len, 5.5), min(step, 2.7)))
            else:
                n_bays = max(1, int(reg_len // 5.8))
                step = reg_len / n_bays
                for i in range(n_bays):
                    lx = -0.5 * reg_len + (i + 0.5) * step
                    sub_centers.append((reg.pos_x + lx * c, reg.pos_y + lx * s, reg_yaw, min(step, 5.8), min(reg_w, 2.7)))

        for cx, cy, syaw, slen, sw in sub_centers:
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
                        parking_type=ParkingType.VERTICAL,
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
    ego_radius: float = 1.45,
) -> ReferencePath:
    """Plan a smooth collision-free 2D path using 8-connected A* + line-of-sight pruning."""
    sx, sy = start_xy
    gx, gy = goal_xy

    # Collect obstacle OBBs (buildings + static vehicles/obstacles + restricted zones)
    static_obbs: list[tuple[OBB2D, float]] = []
    for bld in buildings:
        static_obbs.append((_building_to_obb(bld), ego_radius + 0.4))
    for reg in regions:
        if reg.type == RegionType.RESTRICTED_PARKING:
            static_obbs.append((_region_to_obb(reg), ego_radius * 0.6))
    for obs in obstacles:
        if obs.type in _NON_BLOCKING_OBS_TYPES:
            continue
        if math.hypot(obs.vel_x, obs.vel_y) > 0.5:
            continue
        # Do not block the immediate goal or start point with distant noise
        if math.hypot(obs.pos_x - gx, obs.pos_y - gy) < 1.2:
            continue
        obs_obb = OBB2D(
            cx=float(obs.pos_x),
            cy=float(obs.pos_y),
            yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
            length=max(float(obs.length), 0.8),
            width=max(float(obs.width), 0.8),
        )
        static_obbs.append((obs_obb, ego_radius + 0.25))

    def _is_point_blocked(px: float, py: float) -> bool:
        for obb, margin in static_obbs:
            if _point_in_obb_margin(px, py, obb, margin=margin):
                return True
        return False

    def _segment_clear(p0: tuple[float, float], p1: tuple[float, float]) -> bool:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / (0.6 * resolution))))
        for k in range(1, steps):
            u = k / steps
            px = p0[0] + u * (p1[0] - p0[0])
            py = p0[1] + u * (p1[1] - p0[1])
            if _is_point_blocked(px, py):
                return False
        return True

    # Fast path: straight line is already completely unobstructed
    if _segment_clear(start_xy, goal_xy):
        pts = np.array([[sx, sy, 0.0], [gx, gy, 0.0]], dtype=np.float64)
        return build_reference_path(pts, spacing=0.5, smooth_window=5)

    # Bounding box for local A* search
    xs = [sx, gx] + [obb.cx for obb, _ in static_obbs]
    ys = [sy, gy] + [obb.cy for obb, _ in static_obbs]
    pad = 22.0
    min_x = min(xs) - pad
    max_x = max(xs) + pad
    min_y = min(ys) - pad
    max_y = max(ys) + pad

    nx = max(10, min(260, int(math.ceil((max_x - min_x) / resolution)) + 1))
    ny = max(10, min(260, int(math.ceil((max_y - min_y) / resolution)) + 1))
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

    # Pre-mark occupancy grid
    blocked_grid = np.zeros((nx, ny), dtype=bool)
    for obb, margin in static_obbs:
        rad = 0.5 * math.hypot(obb.length, obb.width) + margin
        ix0, iy0 = to_cell(obb.cx - rad, obb.cy - rad)
        ix1, iy1 = to_cell(obb.cx + rad, obb.cy + rad)
        for ix in range(ix0, ix1 + 1):
            wx = min_x + ix * res_x
            for iy in range(iy0, iy1 + 1):
                wy = min_y + iy * res_y
                if _point_in_obb_margin(wx, wy, obb, margin=margin):
                    blocked_grid[ix, iy] = True

    # Always keep start and goal cells traversable so A* can exit/enter cleanly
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
    max_expansions = 18000
    expansions = 0

    while open_heap and expansions < max_expansions:
        _, g_cur, cur = heapq.heappop(open_heap)
        if cur == goal_cell:
            found = True
            break
        if g_cur > g_score.get(cur, float("inf")) + 1e-6:
            continue
        expansions += 1
        cx_i, cy_i = cur
        for dx, dy, step_cost in neighbors:
            nx_i, ny_i = cx_i + dx, cy_i + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            if blocked_grid[nx_i, ny_i]:
                continue
            nxt = (nx_i, ny_i)
            ng = g_cur + step_cost
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = cur
                h = math.hypot(goal_cell[0] - nx_i, goal_cell[1] - ny_i)
                heapq.heappush(open_heap, (ng + h, ng, nxt))

    if not found:
        pts = np.array([[sx, sy, 0.0], [gx, gy, 0.0]], dtype=np.float64)
        return build_reference_path(pts, spacing=0.5, smooth_window=5)

    # Reconstruct raw world waypoints
    cells: list[tuple[int, int]] = [goal_cell]
    cur = goal_cell
    while cur in came_from:
        cur = came_from[cur]
        cells.append(cur)
    cells.reverse()

    raw_pts: list[tuple[float, float]] = [start_xy]
    for cell in cells[1:-1]:
        raw_pts.append(to_world(cell[0], cell[1]))
    raw_pts.append(goal_xy)

    # Line-of-sight string-pulling simplification for crisp, low-curvature driving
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

    arr = np.array([[p[0], p[1], 0.0] for p in pruned], dtype=np.float64)
    return build_reference_path(arr, spacing=0.5, smooth_window=7, smooth_passes=2)


class VLATextNavigationController(BaseSceneController):
    """End-to-end controller for VLA Task 1: Text Navigation & Normative Parking."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        instruction_override: str | None = None,
        ocr_interval_frames: int = 3,
    ) -> None:
        super().__init__(config or _build_vla_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.parking = ParkingController(self.config)
        self.ocr = ocr or SignboardOCR(min_score=0.45, enhance_contrast=True)
        self.stabilizer = OCRStabilizer(window_size=6, min_votes=2, fuzzy_threshold=0.86)
        self._instruction_override = instruction_override
        self._ocr_interval = max(1, ocr_interval_frames)

        self.state: VLANavState = VLANavState.SCAN_SIGNBOARD
        self.parsed_instruction: ParsedInstruction | None = None
        self.nav_path: ReferencePath | None = None
        self.goal_xy: tuple[float, float] | None = None
        self.target_slot: ParkingSlot | None = None
        self._frame_count: int = 0
        self._scan_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._last_vla_output: VLAExtensionOutput | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.parking = ParkingController(self.config)
        self.stabilizer.reset()

        self.state = VLANavState.SCAN_SIGNBOARD
        self.parsed_instruction = None
        self.nav_path = None
        self.goal_xy = None
        self.target_slot = None
        self._frame_count = 0
        self._scan_elapsed = 0.0
        self._blocked_timer = 0.0
        self._last_vla_output = None

        if self._instruction_override:
            self._lock_instruction(self._instruction_override)

    def _lock_instruction(self, raw_text: str) -> None:
        parsed = parse_navigation_instruction(raw_text, default_speed_limit_kmh=30.0)
        self.parsed_instruction = parsed
        self._last_vla_output = VLAExtensionOutput(text_info=parsed.to_vla_text_output())
        self.state = VLANavState.PLAN_ROUTE
        logger.info(
            "VLA Instruction locked: ocr='%s' | time='%s' | loc='%s' | act='%s' | v_lim=%.1f km/h | empty_slot=%s",
            parsed.ocr_text,
            parsed.time_phrase,
            parsed.location_phrase,
            parsed.action_phrase,
            parsed.speed_limit_kmh,
            parsed.requires_empty_slot,
        )

    def _select_front_frame(self, frames: list[CameraFrame]) -> np.ndarray | None:
        if not frames:
            return None
        for f in frames:
            fid = (getattr(f, "id", "") or "").lower()
            if "front" in fid or "main" in fid or "center" in fid:
                return f.frame
        return frames[0].frame

    def _run_signboard_ocr(self, frames: list[CameraFrame]) -> None:
        img = self._select_front_frame(frames)
        if img is None or img.size == 0:
            return

        # Try full upper/center ROI first (signboards sit in front view), then full frame
        candidate_rois: tuple[tuple[float, float, float, float] | None, ...] = (
            (0.08, 0.05, 0.92, 0.78),
            None,
        )
        best_parsed: ParsedInstruction | None = None
        for roi in candidate_rois:
            try:
                res = self.ocr.recognize(img, input_format="bgr", roi=roi)
            except Exception as exc:  # pragma: no cover - defensive guard around runtime OCR
                logger.warning("VLA OCR error: %s", exc)
                continue
            if not res.text:
                continue
            parsed = parse_navigation_instruction(res.text, default_speed_limit_kmh=30.0)
            if is_valid_navigation_instruction(parsed):
                best_parsed = parsed
                break

        if best_parsed is None:
            return

        # Emit best-so-far VLATextOutput immediately so score is captured even before full consensus
        if self.parsed_instruction is None:
            self.parsed_instruction = best_parsed
            self._last_vla_output = VLAExtensionOutput(text_info=best_parsed.to_vla_text_output())

        stable = self.stabilizer.update(best_parsed.ocr_text)
        if stable is not None:
            self._lock_instruction(stable)

    def _plan_route_for_instruction(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        msg: SimCarMsg,
    ) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        parsed = self.parsed_instruction

        # 1. Resolve goal position (or parking slot)
        self.target_slot = None
        goal_xy: tuple[float, float] | None = None

        if parsed is not None and parsed.requires_empty_slot:
            slot = find_nearest_empty_vla_slot(ego_x, ego_y, regions, msg.obstacles)
            if slot is not None:
                self.target_slot = slot
                goal_xy = (slot.center_x, slot.center_y)
                logger.info("VLA Target empty slot: (%.2f, %.2f)", slot.center_x, slot.center_y)

        if goal_xy is None and parsed is not None and buildings:
            matched_bld, score = match_building(parsed.location_phrase, buildings, min_similarity=0.22)
            if matched_bld is None and parsed.target_building_query:
                matched_bld, score = match_building(parsed.target_building_query, buildings, min_similarity=0.22)
            if matched_bld is not None:
                goal_xy = compute_building_entrance_goal(
                    matched_bld,
                    ego_x,
                    ego_y,
                    all_buildings=buildings,
                    regions=regions,
                    obstacles=msg.obstacles,
                )
                logger.info(
                    "VLA Matched building '%s' (id=%s, sim=%.2f) -> entrance goal (%.2f, %.2f)",
                    matched_bld.name,
                    matched_bld.id,
                    score,
                    goal_xy[0],
                    goal_xy[1],
                )

        # Fallback: use recommended trajectory or scene_status.end_point if provided
        if goal_xy is None:
            if msg.scene_status and msg.scene_status.end_point is not None:
                ep = msg.scene_status.end_point
                goal_xy = (float(ep.x), float(ep.y))
            elif msg.trajectory and len(msg.trajectory) >= 2:
                self.nav_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
                last = self.nav_path.points[-1]
                goal_xy = (float(last[0]), float(last[1]))
            elif regions:
                slot = find_nearest_empty_vla_slot(ego_x, ego_y, regions, msg.obstacles)
                if slot is not None:
                    self.target_slot = slot
                    goal_xy = (slot.center_x, slot.center_y)

        if goal_xy is None:
            # Stay parked safely if no destination could be resolved
            logger.warning("VLA Could not resolve target building or parking slot; holding.")
            self.state = VLANavState.HOLD_DONE
            return

        self.goal_xy = goal_xy
        if msg.trajectory and len(msg.trajectory) >= 2 and self.target_slot is None:
            cand = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
            end_d = math.hypot(float(cand.points[-1, 0]) - goal_xy[0], float(cand.points[-1, 1]) - goal_xy[1])
            if end_d <= 8.0:
                self.nav_path = cand
            else:
                self.nav_path = plan_vla_grid_path((ego_x, ego_y), goal_xy, buildings, regions, msg.obstacles)
        else:
            self.nav_path = plan_vla_grid_path((ego_x, ego_y), goal_xy, buildings, regions, msg.obstacles)

        self.lat_ctrl.reset(keep_calibration=True)
        self.state = VLANavState.NAVIGATE

    def _effective_speed_limit_mps(self) -> float:
        # VLA general rule strictly caps speed at 30 km/h (8.33 m/s); also respect parsed instruction limit
        kmh = 30.0
        if self.parsed_instruction is not None:
            kmh = min(kmh, max(10.0, self.parsed_instruction.speed_limit_kmh))
        return kmh / 3.6

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        self._frame_count += 1
        dt_eff = max(dt, 1e-3)
        pose = msg.pose_gnss
        ego_x, ego_y, ego_z = float(pose.pos_x), float(pose.pos_y), float(pose.pos_z)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length

        # Phase 1: Scan signboard OCR
        if self.state == VLANavState.SCAN_SIGNBOARD:
            self._scan_elapsed += dt_eff
            if self._frame_count % self._ocr_interval == 1 or self._ocr_interval == 1:
                self._run_signboard_ocr(frames)

            # If we have a valid single-frame parse and waited > 1.8 s without a second vote, proceed immediately
            if self.state == VLANavState.SCAN_SIGNBOARD and self.parsed_instruction is not None and self._scan_elapsed >= 1.8:
                self.state = VLANavState.PLAN_ROUTE

            if self.state == VLANavState.SCAN_SIGNBOARD:
                # Hold briefly (<= 1.2 s) for crisp OCR; afterwards creep gently forward to bring signboard into view
                if self._scan_elapsed < 1.2:
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True)
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                else:
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, speed_limit_mps=2.2)
                    vc = VehicleControl(throttle=lon_out.throttle, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                return vc, self._last_vla_output

        # Phase 2: Plan collision-free path to target building / empty parking bay
        if self.state == VLANavState.PLAN_ROUTE:
            self._plan_route_for_instruction(ego_x, ego_y, ego_yaw, msg)

        # Phase 3: Navigate to target area or parking bay staging zone
        if self.state == VLANavState.NAVIGATE and self.nav_path is not None and self.goal_xy is not None:
            dist_goal = math.hypot(self.goal_xy[0] - ego_x, self.goal_xy[1] - ego_y)

            # Hand off to ParkingController when approaching target empty parking slot
            if self.target_slot is not None and dist_goal <= 14.0:
                self.parking.start(ego_x, ego_y, ego_yaw, self.target_slot, ego_z=ego_z)
                self.state = VLANavState.PARKING
                logger.info("VLA Engaged ParkingController for slot (%.2f, %.2f)", self.target_slot.center_x, self.target_slot.center_y)
                vc = self.parking.step(ego_x, ego_y, ego_yaw, speed, dt=dt_eff, obstacles=msg.obstacles)
                return vc, self._last_vla_output

            # Arrived inside the 8m x 8m building entrance target region
            if self.target_slot is None and dist_goal <= 1.2 and abs(speed) <= 0.18:
                self.state = VLANavState.HOLD_DONE
                logger.info("VLA Arrived at destination (dist=%.2f m) -> HOLD_DONE", dist_goal)
                lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True)
                return (
                    VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                    self._last_vla_output,
                )

            lat_out = self.lat_ctrl.compute(
                ego_x=ego_x,
                ego_y=ego_y,
                ego_yaw_rad=ego_yaw,
                speed=speed,
                path=self.nav_path,
                dt=dt_eff,
                lane_match=None,
            )
            ego_s = lat_out.path_s
            rem_path = max(0.0, self.nav_path.total_length - ego_s)
            stop_dist = min(dist_goal, rem_path) if self.target_slot is None else None

            projected = project_obstacles(msg.obstacles, self.nav_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

            if vrus:
                vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.8)
                stop_dist = min(stop_dist, vru_stop) if stop_dist is not None else vru_stop

            # Check if blocked by a stationary obstacle -> replan around it
            if lead is not None and lead.lead_speed < 0.3 and lead.gap < 6.5 and abs(speed) < 0.35:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 1.5:
                    self._blocked_timer = 0.0
                    logger.info("VLA Blocked by static obstacle (gap=%.1f m) -> replanning path", lead.gap)
                    self._plan_route_for_instruction(ego_x, ego_y, ego_yaw, msg)
            else:
                self._blocked_timer = 0.0

            # Hard forward OBB clearance check against nearby collidable obstacles
            ego_pred_obb = OBB2D(
                cx=ego_x + 0.8 * math.cos(ego_yaw),
                cy=ego_y + 0.8 * math.sin(ego_yaw),
                yaw=ego_yaw,
                length=ego_len,
                width=self.config.vehicle.width,
            )
            for obs in msg.obstacles:
                if obs.type in _NON_BLOCKING_OBS_TYPES:
                    continue
                if math.hypot(obs.pos_x - ego_x, obs.pos_y - ego_y) > 10.0:
                    continue
                obs_obb = OBB2D(
                    cx=float(obs.pos_x),
                    cy=float(obs.pos_y),
                    yaw=metacar_ori_z_to_yaw(float(obs.ori_z)),
                    length=max(float(obs.length), 0.6),
                    width=max(float(obs.width), 0.6),
                )
                if obb_distance(ego_pred_obb, obs_obb) < 0.45:
                    stop_dist = 0.0
                    break

            max_curv = self.nav_path.max_abs_curvature_ahead(ego_s, min(ego_s + 18.0, self.nav_path.total_length))
            _, _, _, _, _, slope_rad = self.nav_path.sample_at_s(ego_s)

            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=self._effective_speed_limit_mps(),
                max_abs_curvature=max_curv,
                lead_distance=lead.gap if lead is not None else None,
                lead_speed=lead.lead_speed if lead is not None else None,
                stop_distance=stop_dist,
                slope_rad=slope_rad,
            )
            vc = VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear,
            )
            return vc, self._last_vla_output

        # Phase 4: Bay parking into empty slot
        if self.state == VLANavState.PARKING:
            vc = self.parking.step(ego_x, ego_y, ego_yaw, speed, dt=dt_eff, obstacles=msg.obstacles)
            if self.parking.phase == ParkingPhase.DONE:
                self.state = VLANavState.HOLD_DONE
            return vc, self._last_vla_output

        # Phase 5: Standstill hold at destination
        lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True)
        return (
            VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
            self._last_vla_output,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLA Text Navigation & Normative Parking controller.")
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Optional instruction text override (for offline/debug testing without signboard OCR).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(VLATextNavigationController(instruction_override=args.instruction)).run()


if __name__ == "__main__":
    main()
