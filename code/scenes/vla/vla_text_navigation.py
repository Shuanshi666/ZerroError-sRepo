"""VLA Task 1: Text Navigation and Normative Parking (文本导航与规范停车).

Upgraded end-to-end controller:
1. Pre-warmed fast local RapidOCR + HSV yellow signboard cropper + building-dictionary OCR repair
   (`normalize_vla_ocr_text`) + semantic splitter (`VLATextOutput`).
2. `RobustLongitudinalController` TC + non-sawtooth ABS supervision (fixes `0.0040 > 0.004` launch
   creeping, high-steering scrub, and smooth handoff into `ParkingController`).
3. Tangent-aligned smooth Hermite + turn-penalized 2D A* planning, compass/unit/road-aware building
   doorway ranking with self-healing multi-face doorway probe, and automatic auto-restart detection.
4. Strict safety enforcement: speed <= min(instruction_limit, 30 km/h), |a| <= 5 m/s^2, zero collisions.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
import math
import sys
from enum import Enum
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
    ObstacleInfo,
    ObstacleType,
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
    ParkingController,
    ParkingPhase,
    ParkingSlot,
    ParkingType,
    ReferencePath,
    SingleVehicleRunner,
    angle_diff,
    build_reference_path,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    metacar_ori_z_to_yaw,
    obb_distance,
    project_obstacles,
    world_to_ego,
)
from robust_longitudinal import RobustLongitudinalController  # noqa: E402
from scenes.vla.vla_camera_projection import CropCollector  # noqa: E402
from scenes.vla.vla_perception import (  # noqa: E402
    AsyncOCRWorker,
    OCRStabilizer,
    ParsedInstruction,
    SignboardOCR,
    detect_signboard_crops,
    is_valid_navigation_instruction,
    match_building,
    normalize_vla_ocr_text,
    parse_navigation_instruction,
)
from scenes.vla.vla_planner import (  # noqa: E402
    NON_BLOCKING_OBS_TYPES,
    building_to_obb,
    compute_building_entrance_candidates,
    find_nearest_empty_vla_slot,
    obstacle_to_obb,
    plan_vla_grid_path,
    point_in_obb_margin,
    region_to_obb,
)

logger = logging.getLogger(__name__)


class VLANavState(Enum):
    """Execution phases for VLA Text Navigation & Normative Parking."""

    SCAN_SIGNBOARD = "SCAN_SIGNBOARD"
    PLAN_ROUTE = "PLAN_ROUTE"
    NAVIGATE = "NAVIGATE"
    RECOVER_REVERSE = "RECOVER_REVERSE"
    PARKING = "PARKING"
    HOLD_DONE = "HOLD_DONE"


_TIME_PREFIX_MODIFIERS: tuple[str, ...] = (
    "最迟",
    "最晚",
    "必须",
    "务必",
    "至多",
    "限制",
    "限时",
    "限定",
    "限",
)
_COMPASS_TOKENS: tuple[str, ...] = (
    "东北",
    "东南",
    "西北",
    "西南",
    "东入口",
    "西入口",
    "北入口",
    "南入口",
    "东门",
    "西门",
    "北门",
    "南门",
    "东侧",
    "西侧",
    "北侧",
    "南侧",
)


def _repair_leading_time_modifier(raw_text: str, parsed: ParsedInstruction) -> ParsedInstruction:
    """Ensure leading Chinese time modifiers like '最迟' in '最迟在100秒内' are never dropped."""
    tp = (parsed.time_phrase or "").strip()
    if not tp or not raw_text:
        return parsed
    idx = raw_text.find(tp)
    if idx <= 0:
        return parsed
    before = raw_text[:idx]
    before_stripped = before.rstrip()
    for mod in _TIME_PREFIX_MODIFIERS:
        if before_stripped.endswith(mod) and not tp.startswith(mod):
            mod_start = before_stripped.rfind(mod)
            repaired_tp = raw_text[mod_start : idx + len(tp)].strip()
            return replace(parsed, time_phrase=repaired_tp)
    return parsed


def _build_vla_config() -> CoreConfig:
    cfg = CoreConfig()
    # VLA universal rule: hard cap 30 km/h (8.33 m/s); crisp ~28.2 km/h cruise + smooth cornering for <30s bonus
    cfg.vehicle.max_speed_mps = 30.0 / 3.6
    cfg.vehicle.default_cruise_margin_mps = 0.25
    cfg.lateral.k_lookahead = 0.62
    cfg.lateral.min_lookahead = 3.2
    cfg.lateral.max_lookahead = 16.0
    cfg.lateral.pure_pursuit_weight = 0.65
    cfg.longitudinal.comfort_decel = 1.55
    cfg.longitudinal.max_lat_accel = 2.25
    cfg.longitudinal.precision_stop_enter_dist = 14.0
    cfg.longitudinal.precision_stop_tol = 0.25
    cfg.longitudinal.hold_duration_sec = 5.3
    cfg.parking.approach_speed = 2.6
    cfg.parking.reverse_speed = 1.4
    cfg.parking.fine_speed = 0.7
    cfg.parking.position_tol = 0.25
    cfg.parking.heading_tol_deg = 5.0
    cfg.parking.hold_duration_sec = 5.2
    return cfg


def _make_robust_parking(cfg: CoreConfig) -> ParkingController:
    pk = ParkingController(cfg)
    pk.lon = RobustLongitudinalController(pk.lon.vcfg, pk.lon.cfg)
    return pk


class VLATextNavigationController(BaseSceneController):
    """End-to-end controller for VLA Task 1: Text Navigation & Normative Parking."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        instruction_override: str | None = None,
        ocr_interval_frames: int = 2,
        collect_crops_dir: str | Path | None = None,
        doorway_probe_hold_s: float = 5.2,
        async_ocr: bool = True,
    ) -> None:
        super().__init__(config or _build_vla_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.parking = _make_robust_parking(self.config)
        self.ocr = ocr or SignboardOCR(min_score=0.45, enhance_contrast=True)
        self.stabilizer = OCRStabilizer(window_size=6, min_votes=2, fuzzy_threshold=0.86)
        self.collector = CropCollector(collect_crops_dir)
        self._instruction_override = instruction_override
        self._ocr_interval = max(1, ocr_interval_frames)
        self._doorway_probe_hold_s = max(2.0, float(doorway_probe_hold_s))
        use_sync_ocr = (not async_ocr) or (not isinstance(self.ocr, SignboardOCR))
        self._ocr_worker = AsyncOCRWorker(sync_mode=use_sync_ocr, name="VLA-T1-OCR")

        self.state: VLANavState = VLANavState.SCAN_SIGNBOARD
        self.parsed_instruction: ParsedInstruction | None = None
        self._last_locked_instruction: ParsedInstruction | None = None
        self.nav_path: ReferencePath | None = None
        self.goal_xy: tuple[float, float] | None = None
        self.target_slot: ParkingSlot | None = None
        self._slot_staging_xy: tuple[float, float] | None = None
        self._searching_empty_slot: bool = False
        self._slot_search_waypoints: list[tuple[float, float]] = []
        self._doorway_candidates: list[tuple[float, float]] = []
        self._reverse_to_goal: bool = False
        self._reverse_start_xy: tuple[float, float] | None = None
        self._swing_goal_xy: tuple[float, float] | None = None
        self._final_goal_xy: tuple[float, float] | None = None
        self._recover_start_xy: tuple[float, float] | None = None
        self._recover_steer: float = 0.0
        self._recover_elapsed: float = 0.0
        self._recover_stopping: bool = False
        self._impact_obstacles: list[ObstacleInfo] = []
        self._recover_attempts: int = 0
        self._near_goal_stall_timer: float = 0.0
        self._parking_settled_timer: float = 0.0
        self._last_cmd_throttle: float = 0.0
        self._frame_count: int = 0
        self._scan_elapsed: float = 0.0
        self._scan_attempts: int = 0
        self._was_restarted: bool = False
        self._hold_done_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._last_vla_output: VLAExtensionOutput | None = None
        self._logged_sensors: bool = False
        self._prev_ego_xy: tuple[float, float] | None = None
        self._prev_used_time: float | None = None
        self._prev_speed: float = 0.0

    def _reset_episode_state(self, keep_plant_id: bool = False) -> None:
        self._impact_obstacles.clear()
        old_lon = self.lon_ctrl
        self.lat_ctrl.reset(keep_calibration=keep_plant_id)
        if keep_plant_id:
            new_lon = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
            new_lon.copy_plant_identification_from(old_lon)
            self.lon_ctrl = new_lon
        else:
            self.lon_ctrl.reset()
        self.parking = _make_robust_parking(self.config)
        if keep_plant_id:
            self.parking.lon.copy_plant_identification_from(self.lon_ctrl)
        self.stabilizer.reset()
        self._ocr_worker.reset()

        self.state = VLANavState.SCAN_SIGNBOARD
        self.parsed_instruction = None
        self.nav_path = None
        self.goal_xy = None
        self.target_slot = None
        self._slot_staging_xy = None
        self._searching_empty_slot = False
        self._slot_search_waypoints = []
        self._doorway_candidates = []
        self._reverse_to_goal = False
        self._reverse_start_xy = None
        self._swing_goal_xy = None
        self._final_goal_xy = None
        self._recover_start_xy = None
        self._recover_steer = 0.0
        self._recover_elapsed = 0.0
        self._recover_stopping = False
        self._recover_attempts = 0
        self._near_goal_stall_timer = 0.0
        self._parking_settled_timer = 0.0
        self._last_cmd_throttle = 0.0
        self._frame_count = 0
        self._scan_elapsed = 0.0
        self._scan_attempts = 0
        self._hold_done_elapsed = 0.0
        self._blocked_timer = 0.0
        self._last_vla_output = None

        if self._instruction_override:
            self._lock_instruction(self._instruction_override)

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self._logged_sensors = False
        self._prev_ego_xy = None
        self._prev_used_time = None
        self._prev_speed = 0.0
        self._last_locked_instruction = None
        self._was_restarted = False
        self._reset_episode_state(keep_plant_id=False)

        # Pre-warm ONNX OCR engine BEFORE main_loop() starts the 100 s scene timer!
        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()
        self._ocr_worker.start()

        vla_ext = static_data.vla_extension if static_data else None
        if vla_ext is not None:
            logger.info(
                "VLA-T1 Static: %d buildings (%s), %d regions",
                len(vla_ext.buildings),
                ", ".join(b.name for b in vla_ext.buildings[:8]),
                len(vla_ext.regions),
            )

    def on_finish(self, telemetry) -> None:
        self._ocr_worker.stop()
        super().on_finish(telemetry)

    def _lock_instruction(self, raw_text: str) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        repaired_text = normalize_vla_ocr_text(raw_text, buildings=buildings)
        parsed = parse_navigation_instruction(repaired_text, default_speed_limit_kmh=30.0)
        parsed = _repair_leading_time_modifier(repaired_text, parsed)
        self.parsed_instruction = parsed
        self._last_locked_instruction = parsed
        self._was_restarted = False
        self._last_vla_output = VLAExtensionOutput(text_info=parsed.to_vla_text_output())
        self.state = VLANavState.PLAN_ROUTE
        logger.info(
            "VLA-T1 Instruction locked: ocr='%s' | time='%s' | loc='%s' | act='%s' | v_lim=%.1f km/h | empty_slot=%s",
            parsed.ocr_text,
            parsed.time_phrase,
            parsed.location_phrase,
            parsed.action_phrase,
            parsed.speed_limit_kmh,
            parsed.requires_empty_slot,
        )

    @staticmethod
    def _ordered_camera_frames(frames: list[CameraFrame]) -> list[tuple[str, np.ndarray]]:
        if not frames:
            return []
        front: list[tuple[str, np.ndarray]] = []
        other: list[tuple[str, np.ndarray]] = []
        for f in frames:
            img = getattr(f, "frame", None)
            if img is None or img.size == 0:
                continue
            fid = str(getattr(f, "id", "") or "")
            low = fid.lower()
            if "front" in low or "main" in low or "center" in low or fid == "0":
                front.append((fid, img))
            else:
                other.append((fid, img))
        return front + other

    def _ocr_signboard_job(
        self,
        ordered: list[tuple[str, np.ndarray]],
        buildings: list,
        attempt_idx: int,
    ) -> tuple[ParsedInstruction, float] | None:
        """Execute fast front-camera-first signboard OCR (runs in AsyncOCRWorker thread)."""
        cams_to_scan = ordered[:1] if attempt_idx < 2 else ordered[:2]
        for cam_idx, (cam_id, img) in enumerate(cams_to_scan):
            board_crops = detect_signboard_crops(img, max_crops=1) if cam_idx == 0 else []
            candidates: list[tuple[np.ndarray, tuple[float, float, float, float] | None]] = [
                (crop, None) for crop in board_crops
            ]
            candidates.append((img, (0.05, 0.04, 0.95, 0.82)))

            for cand_img, roi in candidates:
                try:
                    res = self.ocr.recognize(cand_img, input_format="bgr", roi=roi, pad_px=12)
                except TypeError:
                    res = self.ocr.recognize(cand_img, input_format="bgr", roi=roi)
                except Exception as exc:  # pragma: no cover
                    logger.warning("VLA-T1 OCR error on cam=%s: %s", cam_id, exc)
                    continue
                if not res.text:
                    continue
                repaired = normalize_vla_ocr_text(res.text, buildings=buildings)
                parsed = parse_navigation_instruction(repaired, default_speed_limit_kmh=30.0)
                parsed = _repair_leading_time_modifier(repaired, parsed)
                if is_valid_navigation_instruction(parsed):
                    if res.detections:
                        mean_score = sum(d.score for d in res.detections) / len(res.detections)
                    else:
                        mean_score = 0.85
                    if self.collector.enabled:
                        self.collector.save_crop("signboards", f"t1_{cam_id}", cand_img)
                    return parsed, mean_score
        return None

    def _consume_signboard_ocr_results(self) -> None:
        results = self._ocr_worker.poll()
        if not results:
            return
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []

        for best_parsed, best_mean_score in results:
            if self.state != VLANavState.SCAN_SIGNBOARD:
                break
            if self.parsed_instruction is None:
                self.parsed_instruction = best_parsed
                self._last_vla_output = VLAExtensionOutput(text_info=best_parsed.to_vla_text_output())

            # Fast-lock when single high-confidence read already cleanly matches a known building or empty slot!
            matched_clean = False
            if best_parsed.requires_empty_slot:
                matched_clean = True
            elif buildings and best_parsed.location_phrase:
                _, bsim = match_building(best_parsed.location_phrase, buildings, min_similarity=0.55)
                matched_clean = bsim >= 0.55

            if (
                best_mean_score >= 0.72
                and matched_clean
                and best_parsed.time_limit_s is not None
                and len(best_parsed.ocr_text) >= 12
            ):
                self._lock_instruction(best_parsed.ocr_text)
                return

            stable = self.stabilizer.update(best_parsed.ocr_text)
            if stable is not None:
                self._lock_instruction(stable)
                return

    def _run_signboard_ocr(self, frames: list[CameraFrame]) -> None:
        self._consume_signboard_ocr_results()
        if self.state != VLANavState.SCAN_SIGNBOARD:
            return
        ordered = self._ordered_camera_frames(frames)
        if not ordered:
            return
        if self._ocr_worker.is_busy:
            return
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        attempt = self._scan_attempts
        self._scan_attempts += 1
        self._ocr_worker.submit(lambda o=ordered, b=buildings, a=attempt: self._ocr_signboard_job(o, b, a))
        # In deterministic sync mode, immediately consume the inline result on this same tick
        if self._ocr_worker.sync_mode:
            self._consume_signboard_ocr_results()

    @staticmethod
    def _segment_clear_of_hazards(
        p0: tuple[float, float],
        p1: tuple[float, float],
        buildings: list,
        regions: list,
        obstacles: list,
        margin: float,
        step_m: float = 0.6,
        ignore_goal_obs_xy: tuple[float, float] | None = None,
    ) -> bool:
        bld_obbs = [building_to_obb(b) for b in buildings]
        res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
        obs_obbs = []
        for obs in obstacles:
            if obs.type in NON_BLOCKING_OBS_TYPES:
                continue
            if ignore_goal_obs_xy is not None and math.hypot(float(obs.pos_x) - ignore_goal_obs_xy[0], float(obs.pos_y) - ignore_goal_obs_xy[1]) < 1.3:
                continue
            obs_obbs.append(obstacle_to_obb(obs, min_size=0.6))

        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / max(step_m, 0.25))))
        for k in range(1, steps + 1):
            u = k / steps
            px = p0[0] + u * (p1[0] - p0[0])
            py = p0[1] + u * (p1[1] - p0[1])
            if any(point_in_obb_margin(px, py, b_obb, margin=margin) for b_obb in bld_obbs):
                return False
            if any(point_in_obb_margin(px, py, r_obb, margin=0.5) for r_obb in res_obbs):
                return False
            if any(point_in_obb_margin(px, py, o_obb, margin=max(0.45, margin - 0.10)) for o_obb in obs_obbs):
                return False
        return True

    @staticmethod
    def _segment_clear_of_buildings(
        p0: tuple[float, float],
        p1: tuple[float, float],
        buildings: list,
        margin: float = 0.5,
    ) -> bool:
        if not buildings:
            return True
        bld_obbs = [building_to_obb(b) for b in buildings]
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / 0.75)))
        for k in range(1, steps):
            u = k / steps
            px = p0[0] + u * (p1[0] - p0[0])
            py = p0[1] + u * (p1[1] - p0[1])
            if any(point_in_obb_margin(px, py, b_obb, margin=margin) for b_obb in bld_obbs):
                return False
        return True

    @staticmethod
    def _augment_doorway_candidates(
        building,
        base_cands: list[tuple[float, float]],
        all_buildings: list,
        regions: list,
        obstacles: list,
        location_phrase: str,
    ) -> list[tuple[float, float]]:
        """Augment elongated building doorway candidates with gap-free primary-facade backups.

        Preserves `base_cands[0]` verbatim, inserts any uncovered +/-0.355*L (exact Fig-1 unit
        doorway offset) and +/-0.18*L (intermediate gap-fill) points along the SAME primary
        courtyard facade BEFORE switching to the opposite facade!
        """
        if not base_cands:
            return []
        if any(tok in (location_phrase or "") for tok in _COMPASS_TOKENS):
            return list(base_cands)

        obb = building_to_obb(building)
        l_is_long = obb.length >= obb.width
        long_span = obb.length if l_is_long else obb.width
        short_span = obb.width if l_is_long else obb.length
        if long_span < 35.0:
            return list(base_cands)

        c = math.cos(obb.yaw)
        s = math.sin(obb.yaw)
        lx0, ly0 = world_to_ego(base_cands[0][0], base_cands[0][1], obb.cx, obb.cy, obb.yaw)
        perp0 = ly0 if l_is_long else lx0
        if abs(perp0) < 0.5 * short_span + 1.5:
            return list(base_cands)
        face_sign = 1.0 if perp0 >= 0.0 else -1.0
        face_perp = face_sign * max(0.5 * short_span + 3.8, abs(perp0))

        other_obbs = [building_to_obb(b) for b in all_buildings if b.id != building.id]
        restricted_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

        def _is_clear(wx: float, wy: float) -> bool:
            if any(point_in_obb_margin(wx, wy, b_obb, margin=1.6) for b_obb in other_obbs):
                return False
            if any(point_in_obb_margin(wx, wy, r_obb, margin=0.6) for r_obb in restricted_obbs):
                return False
            for obs in obstacles:
                if obs.type in NON_BLOCKING_OBS_TYPES:
                    continue
                if math.hypot(float(obs.pos_x) - wx, float(obs.pos_y) - wy) < 2.6:
                    return False
            return True

        def _to_world_face(u_long: float) -> tuple[float, float]:
            lx, ly = (u_long, face_perp) if l_is_long else (face_perp, u_long)
            return obb.cx + lx * c - ly * s, obb.cy + lx * s + ly * c

        # Split base_cands into same-primary-facade points vs other-facade backups
        primary_pts: list[tuple[float, float]] = []
        other_pts: list[tuple[float, float]] = []
        for pt in base_cands:
            plx, ply = world_to_ego(pt[0], pt[1], obb.cx, obb.cy, obb.yaw)
            p_perp = ply if l_is_long else plx
            if p_perp * face_sign > 0.5 * short_span + 1.0:
                primary_pts.append(pt)
            else:
                other_pts.append(pt)

        # Order gap-fill points closest to the last primary point so facade probing stays smooth
        last_u = 0.0
        if primary_pts:
            llx, lly = world_to_ego(primary_pts[-1][0], primary_pts[-1][1], obb.cx, obb.cy, obb.yaw)
            last_u = llx if l_is_long else lly

        off_fig1 = min(0.355 * long_span, max(0.28 * long_span, 0.5 * long_span - 5.0))
        off_mid = 0.18 * long_span
        extra_offsets = sorted((-off_fig1, off_fig1), key=lambda u: abs(u - last_u)) + sorted(
            (-off_mid, off_mid), key=lambda u: abs(u - last_u)
        )

        merged_primary = list(primary_pts)
        for u_off in extra_offsets:
            cand = _to_world_face(u_off)
            if not _is_clear(cand[0], cand[1]):
                continue
            if all(math.hypot(cand[0] - p[0], cand[1] - p[1]) >= 3.0 for p in merged_primary):
                merged_primary.append(cand)

        out: list[tuple[float, float]] = []
        for pt in merged_primary + other_pts:
            if all(math.hypot(pt[0] - u[0], pt[1] - u[1]) >= 3.0 for u in out):
                out.append(pt)
        return out

    def _can_reverse_straight_to_goal(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        buildings: list,
        regions: list,
        obstacles: list,
        ego_w: float,
    ) -> bool:
        ex, ey = world_to_ego(goal_xy[0], goal_xy[1], ego_x, ego_y, ego_yaw)
        dist = math.hypot(ex, ey)
        if ex > -2.5 or dist > 42.0 or abs(ey) > 2.4:
            return False
        if abs(math.atan2(abs(ey), -ex)) > math.radians(22.0):
            return False
        ux = (goal_xy[0] - ego_x) / max(dist, 1e-6)
        uy = (goal_xy[1] - ego_y) / max(dist, 1e-6)
        rear_check_end = (goal_xy[0] + 1.8 * ux, goal_xy[1] + 1.8 * uy)
        return self._segment_clear_of_hazards(
            (ego_x, ego_y),
            rear_check_end,
            buildings,
            regions,
            obstacles,
            margin=0.5 * ego_w + 0.55,
            step_m=0.6,
            ignore_goal_obs_xy=goal_xy,
        )

    def _compute_away_from_wall_swing(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        buildings: list,
        regions: list,
        obstacles: list,
        ego_rad: float,
    ) -> tuple[float, float] | None:
        """If ego must turn >95 deg while near a building facade, swing OUTWARD away from the wall first."""
        if not buildings:
            return None
        ang_to_goal = math.atan2(goal_xy[1] - ego_y, goal_xy[0] - ego_x)
        if abs(angle_diff(ang_to_goal, ego_yaw)) <= math.radians(95.0):
            return None

        ego_obb = OBB2D(ego_x, ego_y, ego_yaw, 4.8, 2.2)
        nearest_obb: OBB2D | None = None
        nearest_d = 9.0
        for bld in buildings:
            b_obb = building_to_obb(bld)
            if math.hypot(b_obb.cx - ego_x, b_obb.cy - ego_y) > 0.5 * math.hypot(b_obb.length, b_obb.width) + 12.0:
                continue
            d = obb_distance(ego_obb, b_obb)
            if d < nearest_d:
                nearest_d = d
                nearest_obb = b_obb
        if nearest_obb is None:
            return None

        lx, ly = world_to_ego(ego_x, ego_y, nearest_obb.cx, nearest_obb.cy, nearest_obb.yaw)
        dx_out = abs(lx) - 0.5 * nearest_obb.length
        dy_out = abs(ly) - 0.5 * nearest_obb.width
        if dy_out >= dx_out:
            nlx, nly = 0.0, (1.0 if ly >= 0.0 else -1.0)
        else:
            nlx, nly = (1.0 if lx >= 0.0 else -1.0), 0.0
        cb, sb = math.cos(nearest_obb.yaw), math.sin(nearest_obb.yaw)
        nx, ny = nlx * cb - nly * sb, nlx * sb + nly * cb
        fx, fy = math.cos(ego_yaw), math.sin(ego_yaw)

        for fwd, out in ((5.5, 6.8), (4.0, 6.5), (7.0, 5.5), (2.5, 6.0), (0.0, 6.5)):
            cand = (ego_x + fwd * fx + out * nx, ego_y + fwd * fy + out * ny)
            if self._segment_clear_of_hazards(
                (ego_x, ego_y),
                cand,
                buildings,
                regions,
                obstacles,
                margin=ego_rad + 0.55,
                step_m=0.6,
            ):
                return cand
        return None

    def _compute_slot_approach_point(
        self,
        slot: ParkingSlot,
        buildings: list,
        regions: list,
        obstacles: list,
        ego_x: float,
        ego_y: float,
        ego_rad: float,
    ) -> tuple[float, float]:
        """Compute an unobstructed open-aisle approach waypoint outside a target parking slot."""
        c = math.cos(slot.yaw_rad)
        s = math.sin(slot.yaw_rad)
        if slot.parking_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL):
            normals = [(-s, c), (s, -c)]
            dist_out = 0.5 * slot.width + 3.2
        else:
            normals = [(c, s), (-c, -s), (-s, c), (s, -c)]
            dist_out = 0.5 * slot.length + 4.5

        bld_obbs = [building_to_obb(b) for b in buildings]
        res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]
        best_pt: tuple[float, float] | None = None
        best_d = float("inf")
        for nx, ny in normals:
            wx = slot.center_x + dist_out * nx
            wy = slot.center_y + dist_out * ny
            if any(point_in_obb_margin(wx, wy, b_obb, margin=ego_rad + 0.4) for b_obb in bld_obbs):
                continue
            if any(point_in_obb_margin(wx, wy, r_obb, margin=0.5) for r_obb in res_obbs):
                continue
            d = math.hypot(wx - ego_x, wy - ego_y)
            if d < best_d:
                best_d = d
                best_pt = (wx, wy)
        return best_pt if best_pt is not None else (slot.center_x, slot.center_y)

    def _build_slot_search_waypoints(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        buildings: list,
        regions: list,
    ) -> list[tuple[float, float]]:
        """Generate unobstructed aisle patrol points when an empty slot is outside initial perception range."""
        bld_obbs = [building_to_obb(b) for b in buildings]
        res_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.RESTRICTED_PARKING]

        def _is_clear(px: float, py: float) -> bool:
            if any(point_in_obb_margin(px, py, b, margin=2.2) for b in bld_obbs):
                return False
            if any(point_in_obb_margin(px, py, r, margin=0.8) for r in res_obbs):
                return False
            return True

        raw_pts: list[tuple[float, float]] = []
        if buildings:
            xs = [float(b.pos_x) for b in buildings]
            ys = [float(b.pos_y) for b in buildings]
            mid_y = 0.5 * (min(ys) + max(ys))
            low_y = min(ys) - 16.0
            for cand in (
                (ego_x, low_y),
                (ego_x + 30.0, low_y),
                (ego_x - 30.0, low_y),
                (ego_x, mid_y),
                (max(xs), mid_y),
                (min(xs), mid_y),
            ):
                if _is_clear(cand[0], cand[1]):
                    raw_pts.append(cand)
        if not raw_pts:
            fx, fy = math.cos(ego_yaw), math.sin(ego_yaw)
            for d in (22.0, 45.0, 70.0):
                cand = (ego_x + d * fx, ego_y + d * fy)
                if _is_clear(cand[0], cand[1]):
                    raw_pts.append(cand)
        return raw_pts

    def _plan_route_to_goal(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        msg: SimCarMsg,
        use_trajectory_shortcut: bool = True,
        allow_reverse_probe: bool = False,
        allow_wall_swing: bool = True,
    ) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle and msg.main_vehicle.width > 0.5 else 2.18
        ego_rad = 0.5 * ego_w + 0.45

        self._reverse_to_goal = False
        self._reverse_start_xy = None
        self._swing_goal_xy = None
        self._final_goal_xy = None
        self._near_goal_stall_timer = 0.0
        self._blocked_timer = 0.0
        self.goal_xy = goal_xy

        # 1. Straight-line reverse probing along the same facade (ZERO U-turn, ZERO wall collision!)
        if (
            allow_reverse_probe
            and self.target_slot is None
            and not self._searching_empty_slot
            and self._can_reverse_straight_to_goal(
                ego_x, ego_y, ego_yaw, goal_xy, buildings, regions, msg.obstacles, ego_w
            )
        ):
            dx = goal_xy[0] - ego_x
            dy = goal_xy[1] - ego_y
            dist = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / dist, dy / dist
            ext_x = goal_xy[0] + 4.0 * ux
            ext_y = goal_xy[1] + 4.0 * uy
            pts = np.array([[ego_x, ego_y, 0.0], [goal_xy[0], goal_xy[1], 0.0], [ext_x, ext_y, 0.0]], dtype=np.float64)
            self.nav_path = build_reference_path(pts, spacing=0.5, smooth_window=3, smooth_passes=1)
            self._reverse_to_goal = True
            self._reverse_start_xy = (ego_x, ego_y)
            self.lat_ctrl.reset(keep_calibration=True)
            self._hold_done_elapsed = 0.0
            self.state = VLANavState.NAVIGATE
            logger.info(
                "VLA-T1 Straight-reverse probe from (%.2f, %.2f) -> (%.2f, %.2f) (d=%.1fm)",
                ego_x,
                ego_y,
                goal_xy[0],
                goal_xy[1],
                dist,
            )
            return

        # 2. If a >95 deg turnaround is needed near a building wall, insert an away-from-wall swing first!
        plan_target = goal_xy
        if allow_wall_swing:
            swing_pt = self._compute_away_from_wall_swing(
                ego_x, ego_y, ego_yaw, goal_xy, buildings, regions, msg.obstacles, ego_rad
            )
            if swing_pt is not None:
                self._swing_goal_xy = swing_pt
                self._final_goal_xy = goal_xy
                plan_target = swing_pt
                self.goal_xy = swing_pt
                logger.info(
                    "VLA-T1 Inserting away-from-wall swing (%.2f, %.2f) before (%.2f, %.2f)",
                    swing_pt[0],
                    swing_pt[1],
                    goal_xy[0],
                    goal_xy[1],
                )

        if (
            use_trajectory_shortcut
            and self._swing_goal_xy is None
            and msg.trajectory
            and len(msg.trajectory) >= 2
            and self.target_slot is None
            and not self._searching_empty_slot
        ):
            cand = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
            end_d = math.hypot(float(cand.points[-1, 0]) - plan_target[0], float(cand.points[-1, 1]) - plan_target[1])
            if end_d <= 8.0:
                self.nav_path = cand
            else:
                self.nav_path = plan_vla_grid_path(
                    (ego_x, ego_y), plan_target, buildings, regions, [*msg.obstacles, *self._impact_obstacles], ego_radius=ego_rad, ego_yaw=ego_yaw
                )
        else:
            self.nav_path = plan_vla_grid_path(
                (ego_x, ego_y), plan_target, buildings, regions, [*msg.obstacles, *self._impact_obstacles], ego_radius=ego_rad, ego_yaw=ego_yaw
            )

        if self.target_slot is None and not self._searching_empty_slot and self._swing_goal_xy is None:
            self._route_via_aisle(ego_x, ego_y, ego_yaw, goal_xy, buildings, regions, msg.obstacles)
        self.lat_ctrl.reset(keep_calibration=True)
        self._hold_done_elapsed = 0.0
        self.state = VLANavState.NAVIGATE

    def _route_via_aisle(self, x, y, yaw, goal, buildings, regions, obstacles):
        """Approach along the centre of a long residential aisle, away from the apron."""
        if not buildings or self.nav_path is None:
            return
        gx, gy = goal
        blocks = [building_to_obb(b) for b in buildings]
        # Find two opposing, axis-aligned rows at the destination.
        rows = [b for b in blocks if abs(b.yaw) < 0.05 and b.length > 2 * b.width
                and abs(b.cx - gx) <= b.length / 2]
        lower = max((b.cy + b.width / 2 for b in rows if b.cy < gy), default=-math.inf)
        upper = min((b.cy - b.width / 2 for b in rows if b.cy > gy), default=math.inf)
        if not 12 <= upper - lower <= 25 or not lower < gy < upper:
            return
        mid = (lower + upper) / 2
        direction = 1 if gx > x else -1
        span = abs(gx - x)
        if span < 35 or abs(mid - gy) < 2:
            return
        # Follow the centreline until the final gentle shift toward the doorway.
        if self._impact_obstacles:
            if abs(angle_diff(yaw, 0 if direction > 0 else math.pi)) > 0.25:
                return
            pts = [(x, y)]
            for j in range(1, 33):
                t = j / 32
                pts.append((x + direction * 13 * t, y + (mid - y) * t*t*(3 - 2*t)))
        else:
            # Only modify a long parallel approach, leaving the original entry turn intact.
            if span < 120:
                return
            join = (gx - direction * 52, mid)
            prefix = plan_vla_grid_path((x, y), join, buildings, regions, obstacles, ego_yaw=yaw)
            if math.dist(prefix.points[-1, :2], join) > 1:
                return
            pts = [tuple(p[:2]) for p in prefix.points]
        anchor = gx - direction * 22
        if (anchor - pts[-1][0]) * direction < 0:
            return
        pts.append((anchor, mid))
        for j in range(1, 45):
            t = j / 44
            pts.append((anchor + direction * 22 * t, mid + (gy - mid) * t*t*(3 - 2*t)))
        path = build_reference_path(np.array([(a,b,0.) for a,b in pts]), spacing=0.5, smooth_window=7)
        for obs in [*obstacles, *self._impact_obstacles]:
            if obs.type not in NON_BLOCKING_OBS_TYPES:
                box = obstacle_to_obb(obs)
                if any(point_in_obb_margin(px, py, box, margin=1.7) for px,py in path.points[:, :2]):
                    return
        if any(not self._segment_clear_of_hazards(tuple(p[:2]), tuple(q[:2]), buildings, regions, [], 2.0)
               for p, q in zip(path.points[::8], path.points[8::8])):
            return
        if not self._segment_clear_of_hazards((anchor, mid), goal, buildings, regions, obstacles, 2.0):
            return
        self.nav_path = path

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
        roads = list(self.static_data.roads) if (self.static_data and self.static_data.roads) else []
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle and msg.main_vehicle.width > 0.5 else 2.18
        ego_rad = 0.5 * ego_w + 0.45
        parsed = self.parsed_instruction

        self.target_slot = None
        self._slot_staging_xy = None
        self._searching_empty_slot = False
        self._slot_search_waypoints = []
        self._doorway_candidates = []
        self._recover_attempts = 0
        goal_xy: tuple[float, float] | None = None

        matched_bld = None
        bld_score = 0.0
        if parsed is not None and buildings:
            matched_bld, bld_score = match_building(parsed.location_phrase, buildings, min_similarity=0.22)
            if matched_bld is None and parsed.target_building_query:
                matched_bld, bld_score = match_building(parsed.target_building_query, buildings, min_similarity=0.22)

        # A named entrance may have a dedicated, marked bay. Only accept a
        # single small parking region along the requested face of this building.
        entrance_bay = None
        if parsed and matched_bld and not parsed.requires_empty_slot:
            face = next(((dx, dy) for name, dx, dy in (
                ("西入口", -1, 0), ("东入口", 1, 0), ("南入口", 0, -1), ("北入口", 0, 1),
            ) if name in parsed.location_phrase), None)
            if face:
                b = building_to_obb(matched_bld)
                bays = []
                for reg in regions:
                    if reg.type != RegionType.NORMAL_PARKING or max(reg.length, reg.width) > 8:
                        continue
                    x, y = float(reg.pos_x), float(reg.pos_y)
                    u, v = world_to_ego(x, y, b.cx, b.cy, b.yaw)
                    clearance = max(abs(u) - b.length / 2, abs(v) - b.width / 2)
                    axial = (x - b.cx) * face[0] + (y - b.cy) * face[1]
                    if 2.5 <= clearance <= 7 and axial > 0 and (
                        abs(u) <= b.length / 2 or abs(v) <= b.width / 2
                    ) and axial >= 0.7 * math.hypot(x - b.cx, y - b.cy):
                        bays.append(reg)
                if len(bays) == 1:
                    entrance_bay = bays[0]

        if parsed is not None and (parsed.requires_empty_slot or entrance_bay is not None):
            near_pt = (float(matched_bld.pos_x), float(matched_bld.pos_y)) if matched_bld is not None else None
            slot = find_nearest_empty_vla_slot(
                ego_x, ego_y, regions, msg.obstacles,
                near_point=(entrance_bay.pos_x, entrance_bay.pos_y) if entrance_bay else near_pt,
                ego_yaw=ego_yaw
            )
            if slot is not None and (entrance_bay is None or math.hypot(
                slot.center_x - entrance_bay.pos_x, slot.center_y - entrance_bay.pos_y
            ) <= 1.0):
                self.target_slot = slot
                self._slot_staging_xy = self._compute_slot_approach_point(
                    slot, buildings, regions, msg.obstacles, ego_x, ego_y, ego_rad
                )
                goal_xy = self._slot_staging_xy
                logger.info(
                    "VLA-T1 Target empty slot: (%.2f, %.2f) type=%s -> approach (%.2f, %.2f)",
                    slot.center_x,
                    slot.center_y,
                    slot.parking_type.name,
                    goal_xy[0],
                    goal_xy[1],
                )
            elif parsed.requires_empty_slot:
                search_wps = self._build_slot_search_waypoints(ego_x, ego_y, ego_yaw, buildings, regions)
                if search_wps:
                    self._searching_empty_slot = True
                    goal_xy = search_wps[0]
                    self._slot_search_waypoints = search_wps[1:]
                    logger.info(
                        "VLA-T1 No empty slot visible yet -> searching aisles via %s",
                        [(round(p[0], 1), round(p[1], 1)) for p in search_wps],
                    )

        if goal_xy is None and matched_bld is not None:
            base_cands = compute_building_entrance_candidates(
                matched_bld,
                ego_x,
                ego_y,
                all_buildings=buildings,
                regions=regions,
                obstacles=msg.obstacles,
                location_phrase=parsed.location_phrase if parsed is not None else "",
                roads=roads,
            )
            cands = self._augment_doorway_candidates(
                matched_bld,
                base_cands,
                all_buildings=buildings,
                regions=regions,
                obstacles=msg.obstacles,
                location_phrase=parsed.location_phrase if parsed is not None else "",
            )
            goal_xy = cands[0]
            self._doorway_candidates = cands[1:10]
            logger.info(
                "VLA-T1 Matched building '%s' (id=%s, pos=(%.1f,%.1f), L=%.1f, W=%.1f, oz=%.1f, sim=%.2f) -> doorway goal (%.2f, %.2f), backups=%s",
                matched_bld.name,
                matched_bld.id,
                float(matched_bld.pos_x),
                float(matched_bld.pos_y),
                float(matched_bld.length),
                float(matched_bld.width),
                float(matched_bld.ori_z),
                bld_score,
                goal_xy[0],
                goal_xy[1],
                [(round(p[0], 1), round(p[1], 1)) for p in self._doorway_candidates],
            )

        if goal_xy is None:
            if msg.scene_status and msg.scene_status.end_point is not None:
                ep = msg.scene_status.end_point
                goal_xy = (float(ep.x), float(ep.y))
            elif msg.trajectory and len(msg.trajectory) >= 2:
                self.nav_path = extract_reference_path(msg, self.static_data, spacing=0.5, smooth_window=5)
                last = self.nav_path.points[-1]
                goal_xy = (float(last[0]), float(last[1]))
            elif regions:
                slot = find_nearest_empty_vla_slot(ego_x, ego_y, regions, msg.obstacles, ego_yaw=ego_yaw)
                if slot is not None:
                    self.target_slot = slot
                    self._slot_staging_xy = self._compute_slot_approach_point(
                        slot, buildings, regions, msg.obstacles, ego_x, ego_y, ego_rad
                    )
                    goal_xy = self._slot_staging_xy

        if goal_xy is None:
            logger.warning("VLA-T1 Could not resolve target building or parking slot; holding.")
            self.state = VLANavState.HOLD_DONE
            return

        self._plan_route_to_goal(
            ego_x, ego_y, ego_yaw, goal_xy, msg, use_trajectory_shortcut=True, allow_reverse_probe=False
        )

    def _effective_speed_limit_mps(self) -> float:
        kmh = 30.0
        if self.parsed_instruction is not None:
            kmh = min(kmh, max(10.0, self.parsed_instruction.speed_limit_kmh))
        # Maintain 0.9 km/h hard margin (+ 0.25 m/s cruise margin -> ~28.2 km/h cruise, zero overspeed!)
        return max(10.0, kmh - 0.9) / 3.6

    @staticmethod
    def _has_close_hazard(
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_len: float,
        ego_w: float,
        obstacles: list,
        buildings: list = (),
        look_ahead: float = 1.0,
        clearance: float = 0.50,
    ) -> tuple[bool, tuple[float, float] | None]:
        """Check predicted ego OBB against BOTH dynamic/static obstacles AND static buildings."""
        ego_pred_obb = OBB2D(
            cx=ego_x + look_ahead * math.cos(ego_yaw),
            cy=ego_y + look_ahead * math.sin(ego_yaw),
            yaw=ego_yaw,
            length=ego_len,
            width=ego_w,
        )
        nearest_xy: tuple[float, float] | None = None
        nearest_d = clearance
        for obs in obstacles:
            if obs.type in NON_BLOCKING_OBS_TYPES:
                continue
            if math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) > 12.0:
                continue
            obs_obb = obstacle_to_obb(obs, min_size=0.6)
            d = obb_distance(ego_pred_obb, obs_obb)
            if d < nearest_d:
                nearest_d = d
                nearest_xy = (float(obs.pos_x), float(obs.pos_y))
        for bld in buildings:
            b_obb = building_to_obb(bld)
            max_r = 0.5 * math.hypot(b_obb.length, b_obb.width) + 8.0
            if math.hypot(b_obb.cx - ego_x, b_obb.cy - ego_y) > max_r:
                continue
            d = obb_distance(ego_pred_obb, b_obb)
            if d < nearest_d:
                nearest_d = d
                nearest_xy = (b_obb.cx, b_obb.cy)
        return (nearest_xy is not None), nearest_xy

    @staticmethod
    def _has_close_forward_obstacle(
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_len: float,
        ego_w: float,
        obstacles: list,
        look_ahead: float = 1.0,
        clearance: float = 0.50,
        buildings: list = (),
    ) -> bool:
        blocked, _ = VLATextNavigationController._has_close_hazard(
            ego_x, ego_y, ego_yaw, ego_len, ego_w, obstacles, buildings=buildings, look_ahead=look_ahead, clearance=clearance
        )
        return blocked

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        dt_eff = max(dt, 1e-3)
        pose = msg.pose_gnss
        ego_x, ego_y, ego_z = float(pose.pos_x), float(pose.pos_y), float(pose.pos_z)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else 2.18
        used_t = float(msg.scene_status.used_time) if msg.scene_status else 0.0

        # Auto-restart detection (robust against dt hiccups; handles 100 s timeout auto-reset cleanly!)
        restarted = False
        dt_sim_raw = (used_t - self._prev_used_time) if self._prev_used_time is not None else dt_eff
        if self._prev_used_time is not None and used_t + 1.0 < self._prev_used_time:
            restarted = True
        elif self._prev_ego_xy is not None:
            jump_dist = math.hypot(ego_x - self._prev_ego_xy[0], ego_y - self._prev_ego_xy[1])
            max_move = max(14.0, max(abs(speed), abs(self._prev_speed), 10.0) * max(dt_sim_raw, dt_eff, 0.25) + 12.0)
            if jump_dist > max_move:
                restarted = True
        if (not restarted and self.state == VLANavState.NAVIGATE and self.target_slot is None
                and 0 < dt_sim_raw < 0.2 and self._prev_speed > 3 and abs(speed) < 0.35
                and actual_brake < 0.05 and self.goal_xy and math.dist(self.goal_xy, (ego_x, ego_y)) > 5):
            # An abrupt uncommanded stop may indicate a barrier missing from observations.
            x, y = ego_x, ego_y
            if all(math.hypot(o.pos_x - x, o.pos_y - y) > 2 for o in self._impact_obstacles):
                self._impact_obstacles.append(ObstacleInfo(
                    id=-3000-len(self._impact_obstacles), type=ObstacleType.STATIC,
                    posX=x, posY=y, posZ=ego_z, velX=0, velY=0, velZ=0, oriX=0, oriY=0,
                    oriZ=float(pose.ori_z), length=ego_len, width=ego_w + 0.5, height=0.25, RedundantValue="",
                ))
                logger.warning("VLA-T1 unexpected stop, avoiding (%.2f, %.2f) on replan", x, y)
        self._prev_ego_xy = (ego_x, ego_y)
        self._prev_used_time = used_t
        self._prev_speed = speed
        if restarted:
            logger.info(
                "VLA-T1 Auto-restart detected (used_t=%.2f, v=%.2f) -> resetting navigation state (keeping TC/ABS plant-ID)",
                used_t,
                speed,
            )
            self._was_restarted = True
            self._reset_episode_state(keep_plant_id=True)

        self._frame_count += 1

        if not self._logged_sensors:
            self._logged_sensors = True
            ego_cams = list(msg.sensor.ego_rgb_cams or []) if msg.sensor else []
            cams = [c.id for c in ego_cams]
            logger.info("VLA-T1 Ego=(%.2fx%.2f) Cams=%s Frames=%d", ego_len, ego_w, cams, len(frames))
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
            # Log complete VLA static geometry inside step() after SingleVehicleRunner attaches diag FileHandler!
            vla_ext = self.static_data.vla_extension if self.static_data else None
            if vla_ext is not None:
                logger.info(
                    "VLA-T1 Map: %d buildings, %d regions",
                    len(vla_ext.buildings),
                    len(vla_ext.regions),
                )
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
                for r in vla_ext.regions[:16]:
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

        # Phase 1: Scan signboard OCR (non-blocking background worker!)
        if self.state == VLANavState.SCAN_SIGNBOARD:
            self._scan_elapsed += dt_eff
            self._consume_signboard_ocr_results()
            if self.state == VLANavState.SCAN_SIGNBOARD and (
                self._frame_count % self._ocr_interval == 1 or self._ocr_interval == 1
            ):
                self._run_signboard_ocr(frames)

            if self.state == VLANavState.SCAN_SIGNBOARD and self.parsed_instruction is not None and self._scan_elapsed >= 0.8:
                self._lock_instruction(self.parsed_instruction.ocr_text)

            # Fallback after auto-restart if signboard is no longer in front of respawned ego
            if (
                self.state == VLANavState.SCAN_SIGNBOARD
                and self._was_restarted
                and self._last_locked_instruction is not None
                and self._scan_elapsed >= 2.2
                and abs(speed) <= 0.25
            ):
                logger.info(
                    "VLA-T1 Post-restart fallback: reusing previously locked instruction '%s'",
                    self._last_locked_instruction.ocr_text,
                )
                self._lock_instruction(self._last_locked_instruction.ocr_text)

            if self.state == VLANavState.SCAN_SIGNBOARD:
                vla_ext = self.static_data.vla_extension if self.static_data else None
                buildings = list(vla_ext.buildings) if vla_ext else []
                blocked_front = self._has_close_forward_obstacle(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    ego_len,
                    ego_w,
                    msg.obstacles,
                    look_ahead=1.4,
                    clearance=0.8,
                    buildings=buildings,
                )
                # Hold cleanly at standstill during initial signboard OCR (prevents premature creep ->
                # brake-slam acceleration spike!). On post-restart, always brake residual speed first.
                must_hold = (
                    blocked_front
                    or self._scan_elapsed < 3.2
                    or (self._was_restarted and abs(speed) > 0.20)
                )
                if must_hold:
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
                        speed_limit_mps=1.4,
                        steering_cmd=0.0,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=lon_out.throttle, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                self._last_cmd_throttle = vc.throttle
                return vc, self._last_vla_output

        # Phase 2: Plan collision-free path to target building / empty parking bay
        if self.state == VLANavState.PLAN_ROUTE:
            self._plan_route_for_instruction(ego_x, ego_y, ego_yaw, msg)

        # Phase 3b: Controlled reverse recovery away from a building wall or static hazard
        if self.state == VLANavState.RECOVER_REVERSE:
            vla_ext = self.static_data.vla_extension if self.static_data else None
            buildings = list(vla_ext.buildings) if vla_ext else []
            self._recover_elapsed += dt_eff
            start_xy = self._recover_start_xy or (ego_x, ego_y)
            backed_dist = math.hypot(ego_x - start_xy[0], ego_y - start_xy[1])
            rear_blocked, _ = self._has_close_hazard(
                ego_x, ego_y, ego_yaw, ego_len, ego_w, msg.obstacles, buildings=buildings, look_ahead=-1.1, clearance=0.45
            )
            back_limit = 14.0 if self._impact_obstacles else 3.8
            if backed_dist >= back_limit or rear_blocked or self._recover_elapsed >= (20.0 if self._impact_obstacles else 4.5):
                self._recover_stopping = True

            if self._recover_stopping:
                if abs(speed) <= 0.14:
                    target_after = self._final_goal_xy or self.goal_xy
                    logger.info(
                        "VLA-T1 Recovery backup complete (d=%.2fm) -> replanning to %s",
                        backed_dist,
                        target_after,
                    )
                    if target_after is not None:
                        self._plan_route_to_goal(
                            ego_x,
                            ego_y,
                            ego_yaw,
                            target_after,
                            msg,
                            use_trajectory_shortcut=False,
                            allow_reverse_probe=True,
                            allow_wall_swing=True,
                        )
                    else:
                        self.state = VLANavState.HOLD_DONE
                lon_out = self.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                self._last_cmd_throttle = 0.0
                return (
                    VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                    self._last_vla_output,
                )

            rem_back = max(0.0, back_limit + 0.2 - backed_dist)
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=1.35,
                stop_distance=rem_back,
                reverse=True,
                steering_cmd=self._recover_steer,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            self._last_cmd_throttle = lon_out.throttle
            return (
                VehicleControl(
                    throttle=lon_out.throttle,
                    brake=lon_out.brake,
                    steering=self.lon_ctrl.launch_steering(self._recover_steer, speed),
                    gear=lon_out.gear,
                ),
                self._last_vla_output,
            )

        # Phase 3: Navigate to target area or parking bay staging zone
        if self.state == VLANavState.NAVIGATE and self.nav_path is not None and self.goal_xy is not None:
            vla_ext = self.static_data.vla_extension if self.static_data else None
            buildings = list(vla_ext.buildings) if vla_ext else []
            regions = list(vla_ext.regions) if vla_ext else []
            dist_goal = math.hypot(self.goal_xy[0] - ego_x, self.goal_xy[1] - ego_y)

            # Active empty-slot search when no slot was visible at spawn
            if self._searching_empty_slot:
                found_slot = find_nearest_empty_vla_slot(ego_x, ego_y, regions, msg.obstacles, ego_yaw=ego_yaw)
                if found_slot is not None:
                    self._searching_empty_slot = False
                    self._slot_search_waypoints = []
                    self.target_slot = found_slot
                    ego_rad = 0.5 * ego_w + 0.45
                    self._slot_staging_xy = self._compute_slot_approach_point(
                        found_slot, buildings, regions, msg.obstacles, ego_x, ego_y, ego_rad
                    )
                    logger.info(
                        "VLA-T1 Discovered empty slot during search: (%.2f, %.2f) -> approach (%.2f, %.2f)",
                        found_slot.center_x,
                        found_slot.center_y,
                        self._slot_staging_xy[0],
                        self._slot_staging_xy[1],
                    )
                    self._plan_route_to_goal(
                        ego_x, ego_y, ego_yaw, self._slot_staging_xy, msg, use_trajectory_shortcut=False
                    )
                    dist_goal = math.hypot(self.goal_xy[0] - ego_x, self.goal_xy[1] - ego_y)
                elif dist_goal <= 4.0:
                    if self._slot_search_waypoints:
                        nxt_wp = self._slot_search_waypoints.pop(0)
                        self._plan_route_to_goal(ego_x, ego_y, ego_yaw, nxt_wp, msg, use_trajectory_shortcut=False)
                        dist_goal = math.hypot(self.goal_xy[0] - ego_x, self.goal_xy[1] - ego_y)
                    else:
                        self._searching_empty_slot = False
                        self.state = VLANavState.HOLD_DONE

            # Transition cleanly from away-from-wall swing point to final destination!
            if self._swing_goal_xy is not None and self._final_goal_xy is not None and dist_goal <= 3.2:
                final_xy = self._final_goal_xy
                logger.info("VLA-T1 Cleared away-from-wall swing -> routing to (%.2f, %.2f)", final_xy[0], final_xy[1])
                self._plan_route_to_goal(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    final_xy,
                    msg,
                    use_trajectory_shortcut=False,
                    allow_reverse_probe=False,
                    allow_wall_swing=False,
                )
                dist_goal = math.hypot(self.goal_xy[0] - ego_x, self.goal_xy[1] - ego_y)

            # Empty parking slot handoff (only when within 14 m AND unobstructed line-of-sight to slot!)
            if self.target_slot is not None:
                dist_slot = math.hypot(self.target_slot.center_x - ego_x, self.target_slot.center_y - ego_y)
                los_clear = self._segment_clear_of_buildings(
                    (ego_x, ego_y), (self.target_slot.center_x, self.target_slot.center_y), buildings, margin=0.45
                )
                if dist_slot <= 14.0 and los_clear:
                    roads = self.static_data.roads if self.static_data else None
                    self.parking.start(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        self.target_slot,
                        ego_z=ego_z,
                        roads=roads,
                        obstacles=msg.obstacles,
                        approach_lon=self.lon_ctrl,
                    )
                    if isinstance(self.parking.lon, RobustLongitudinalController):
                        self.parking.lon.copy_full_state_from(self.lon_ctrl)
                    self.state = VLANavState.PARKING
                    logger.info(
                        "VLA-T1 Engaged ParkingController for slot (%.2f, %.2f) at v=%.2f m/s (d=%.2fm)",
                        self.target_slot.center_x,
                        self.target_slot.center_y,
                        speed,
                        dist_slot,
                    )
                    vc = self.parking.step(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        speed,
                        dt=dt_eff,
                        obstacles=msg.obstacles,
                        actual_gear=actual_gear,
                        ego_length=ego_len,
                        ego_width=ego_w,
                    )
                    self._last_cmd_throttle = vc.throttle
                    return vc, self._last_vla_output

            # Straight-line reverse doorway probing along the same facade
            if self._reverse_to_goal and self.target_slot is None:
                rev_start = self._reverse_start_xy or (ego_x, ego_y)
                rdx = self.goal_xy[0] - rev_start[0]
                rdy = self.goal_xy[1] - rev_start[1]
                rlen = max(math.hypot(rdx, rdy), 1e-6)
                rux, ruy = rdx / rlen, rdy / rlen
                rem_rev = (self.goal_xy[0] - ego_x) * rux + (self.goal_xy[1] - ego_y) * ruy

                rear_blocked, _ = self._has_close_hazard(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    ego_len,
                    ego_w,
                    msg.obstacles,
                    buildings=buildings,
                    look_ahead=-1.1,
                    clearance=0.45,
                )
                arrived_rev = (
                    (dist_goal <= 1.25 or (rem_rev <= 0.25 and dist_goal <= 2.2))
                    and abs(speed) <= 0.16
                )
                if arrived_rev:
                    self._reverse_to_goal = False
                    self.state = VLANavState.HOLD_DONE
                    self._hold_done_elapsed = 0.0
                    logger.info(
                        "VLA-T1 Arrived (reverse) at doorway goal (%.2f, %.2f) (dist=%.2f m) -> HOLD_DONE",
                        self.goal_xy[0],
                        self.goal_xy[1],
                        dist_goal,
                    )
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    self._last_cmd_throttle = 0.0
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._last_vla_output,
                    )

                if rear_blocked and abs(speed) <= 0.18:
                    logger.info("VLA-T1 Rear hazard during reverse probe -> switching to forward away-from-wall route")
                    self._plan_route_to_goal(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        self.goal_xy,
                        msg,
                        use_trajectory_shortcut=False,
                        allow_reverse_probe=False,
                        allow_wall_swing=True,
                    )
                else:
                    lat_out = self.lat_ctrl.compute(
                        ego_x=ego_x,
                        ego_y=ego_y,
                        ego_yaw_rad=ego_yaw,
                        speed=speed,
                        path=self.nav_path,
                        dt=dt_eff,
                        reverse=True,
                    )
                    rev_stop = 0.0 if (rear_blocked or rem_rev <= 0.35) else max(0.0, rem_rev - 0.35)
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        speed_limit_mps=2.2,
                        stop_distance=rev_stop,
                        reverse=True,
                        steering_cmd=lat_out.steering,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(
                        throttle=lon_out.throttle,
                        brake=lon_out.brake,
                        steering=lat_out.steering,
                        gear=lon_out.gear,
                    )
                    self._last_cmd_throttle = vc.throttle
                    return vc, self._last_vla_output

            # Arrived inside the 8m x 8m building doorway zone (tightened to <=1.25m, or <=1.8m if settled)
            if self.target_slot is None and self._swing_goal_xy is None and not self._searching_empty_slot:
                if dist_goal <= 1.8 and abs(speed) <= 0.16:
                    self._near_goal_stall_timer += dt_eff
                else:
                    self._near_goal_stall_timer = 0.0
                if (dist_goal <= 1.25 and abs(speed) <= 0.16) or (
                    dist_goal <= 1.8 and abs(speed) <= 0.15 and self._near_goal_stall_timer >= 0.8
                ):
                    self.state = VLANavState.HOLD_DONE
                    self._hold_done_elapsed = 0.0
                    self._near_goal_stall_timer = 0.0
                    logger.info(
                        "VLA-T1 Arrived at doorway goal (%.2f, %.2f) (dist=%.2f m) -> HOLD_DONE",
                        self.goal_xy[0],
                        self.goal_xy[1],
                        dist_goal,
                    )
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    self._last_cmd_throttle = 0.0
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

            # Overshoot / end-of-path safety net: never deadlock if vehicle stops slightly past path end
            if (
                self.target_slot is None
                and self._swing_goal_xy is None
                and not self._searching_empty_slot
                and rem_path <= 0.35
                and abs(speed) <= 0.14
            ):
                if dist_goal <= 2.6:
                    self.state = VLANavState.HOLD_DONE
                    self._hold_done_elapsed = 0.0
                    self._near_goal_stall_timer = 0.0
                    logger.info(
                        "VLA-T1 Stopped at path end near doorway goal (%.2f, %.2f) (dist=%.2f m) -> HOLD_DONE",
                        self.goal_xy[0],
                        self.goal_xy[1],
                        dist_goal,
                    )
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    self._last_cmd_throttle = 0.0
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._last_vla_output,
                    )
                self._plan_route_to_goal(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    self.goal_xy,
                    msg,
                    use_trajectory_shortcut=False,
                    allow_reverse_probe=True,
                    allow_wall_swing=True,
                )
            is_intermediate_wp = (
                self.target_slot is not None
                or self._swing_goal_xy is not None
                or self._searching_empty_slot
            )
            stop_dist = None if is_intermediate_wp else min(dist_goal, rem_path)

            projected = project_obstacles(msg.obstacles, self.nav_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

            if vrus:
                vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.8)
                stop_dist = min(stop_dist, vru_stop) if stop_dist is not None else vru_stop

            # Hard OBB collision guard against BOTH obstacles AND building walls!
            hard_obb_block, haz_xy = self._has_close_hazard(
                ego_x,
                ego_y,
                ego_yaw,
                ego_len,
                ego_w,
                msg.obstacles,
                buildings=buildings,
                look_ahead=0.85,
                clearance=0.45,
            )
            if not hard_obb_block and speed > 1.5:
                hard_obb_block, haz_xy = self._has_close_hazard(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    ego_len,
                    ego_w,
                    msg.obstacles,
                    buildings=buildings,
                    look_ahead=1.65,
                    clearance=0.45,
                )
            if hard_obb_block:
                stop_dist = 0.0

            stalled_by_hazard = (
                (lead is not None and lead.lead_speed < 0.3 and lead.gap < 6.5 and abs(speed) < 0.30)
                or (hard_obb_block and abs(speed) < 0.25)
            )
            stalled_unexplained = (
                dist_goal > 2.2
                and abs(speed) < 0.14
                and self._last_cmd_throttle >= 0.005
                and (stop_dist is None or stop_dist > 1.5)
            )
            on_impact = any(math.hypot(ego_x - obs.pos_x, ego_y - obs.pos_y) < 1.5
                            for obs in self._impact_obstacles)
            if on_impact:
                stop_dist = 0.0
            if (stalled_by_hazard or stalled_unexplained or (on_impact and abs(speed) < 0.15)) and dist_goal > 2.2:
                self._blocked_timer += dt_eff
                trigger_t = 0.75 if hard_obb_block else 1.8
                if self._blocked_timer >= trigger_t:
                    self._blocked_timer = 0.0
                    if (hard_obb_block or stalled_unexplained or self._impact_obstacles) and self._recover_attempts < 4:
                        self._recover_attempts += 1
                        self._recover_start_xy = (ego_x, ego_y)
                        self._recover_elapsed = 0.0
                        self._recover_stopping = False
                        ey_haz = 0.0
                        if haz_xy is not None:
                            _, ey_haz = world_to_ego(haz_xy[0], haz_xy[1], ego_x, ego_y, ego_yaw)
                        # Steer front nose AWAY from the building/hazard while reversing!
                        self._recover_steer = -0.55 if ey_haz >= 0.0 else 0.55
                        if self._impact_obstacles and not hard_obb_block:
                            self._recover_steer = 0.0
                        self.state = VLANavState.RECOVER_REVERSE
                        logger.info(
                            "VLA-T1 Forward hazard/stall (attempt %d) -> RECOVER_REVERSE (steer=%.2f)",
                            self._recover_attempts,
                            self._recover_steer,
                        )
                        lon_out = self.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            force_hold=True,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        self._last_cmd_throttle = 0.0
                        return (
                            VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                            self._last_vla_output,
                        )
                    logger.info("VLA-T1 Blocked by obstacle -> replanning path")
                    self._plan_route_to_goal(
                        ego_x,
                        ego_y,
                        ego_yaw,
                        self._final_goal_xy or self.goal_xy,
                        msg,
                        use_trajectory_shortcut=False,
                        allow_reverse_probe=False,
                        allow_wall_swing=True,
                    )
            else:
                self._blocked_timer = 0.0

            max_curv = self.nav_path.max_abs_curvature_ahead(ego_s, min(ego_s + 18.0, self.nav_path.total_length))
            _, _, _, _, _, slope_rad = self.nav_path.sample_at_s(ego_s)

            # Smooth speed moderation approaching empty parking slot so handoff to ParkingController has |a| < 3.5!
            eff_v_lim = self._effective_speed_limit_mps()
            if self._impact_obstacles:
                eff_v_lim = min(eff_v_lim, 3.2, 1.0 + 0.25 * dist_goal)
            if self.target_slot is not None:
                dist_slot = math.hypot(self.target_slot.center_x - ego_x, self.target_slot.center_y - ego_y)
                if dist_slot <= 24.0:
                    slot_approach_cap = 2.6 + 0.32 * max(0.0, dist_slot - 12.0)
                    eff_v_lim = min(eff_v_lim, slot_approach_cap)
            elif self._swing_goal_xy is not None:
                eff_v_lim = min(eff_v_lim, 3.2)

            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=eff_v_lim,
                max_abs_curvature=max_curv,
                lead_distance=lead.gap if lead is not None else None,
                lead_speed=lead.lead_speed if lead is not None else None,
                stop_distance=stop_dist,
                slope_rad=slope_rad,
                steering_cmd=lat_out.steering,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            vc = VehicleControl(
                throttle=lon_out.throttle,
                brake=lon_out.brake,
                steering=lat_out.steering,
                gear=lon_out.gear,
            )
            self._last_cmd_throttle = vc.throttle
            return vc, self._last_vla_output

        # Phase 4: Bay parking into empty slot
        if self.state == VLANavState.PARKING:
            vc = self.parking.step(
                ego_x,
                ego_y,
                ego_yaw,
                speed,
                dt=dt_eff,
                obstacles=msg.obstacles,
                actual_gear=actual_gear,
                ego_length=ego_len,
                ego_width=ego_w,
            )
            if self.parking.phase == ParkingPhase.DONE:
                self.state = VLANavState.HOLD_DONE
                self._hold_done_elapsed = 0.0
                self._parking_settled_timer = 0.0
            elif self.target_slot is not None and self.parking.phase == ParkingPhase.STRAIGHTEN:
                d_slot = math.hypot(self.target_slot.center_x - ego_x, self.target_slot.center_y - ego_y)
                h_err = min(
                    abs(angle_diff(ego_yaw, self.target_slot.yaw_rad)),
                    abs(angle_diff(ego_yaw, self.target_slot.yaw_rad + math.pi)),
                )
                if abs(speed) <= 0.05 and d_slot <= 0.90 and h_err <= math.radians(8.0):
                    self._parking_settled_timer += dt_eff
                    if self._parking_settled_timer >= 2.0:
                        logger.info(
                            "VLA-T1 Settled squarely inside parking slot (d=%.2fm, h_err=%.1f deg) -> HOLD_DONE",
                            d_slot,
                            math.degrees(h_err),
                        )
                        self.state = VLANavState.HOLD_DONE
                        self._hold_done_elapsed = 0.0
                        self._parking_settled_timer = 0.0
                else:
                    self._parking_settled_timer = 0.0
            else:
                self._parking_settled_timer = 0.0
            self._last_cmd_throttle = vc.throttle
            return vc, self._last_vla_output

        # Phase 5: Standstill hold at destination (+ self-healing doorway fallback if scene does not pass!)
        # Count standstill timer ONLY once vehicle is genuinely motionless (|v| <= 0.08 m/s)!
        if abs(speed) <= 0.08:
            self._hold_done_elapsed += dt_eff
        if (
            self.target_slot is None
            and self._doorway_candidates
            and self._hold_done_elapsed >= self._doorway_probe_hold_s
            and abs(speed) <= 0.15
        ):
            next_goal = self._doorway_candidates.pop(0)
            self._recover_attempts = 0
            logger.info(
                "VLA-T1 Doorway candidate did not trigger pass after %.1fs standstill -> probing next facade (%.2f, %.2f) (%d left)",
                self._hold_done_elapsed,
                next_goal[0],
                next_goal[1],
                len(self._doorway_candidates),
            )
            self._plan_route_to_goal(
                ego_x,
                ego_y,
                ego_yaw,
                next_goal,
                msg,
                use_trajectory_shortcut=False,
                allow_reverse_probe=True,
                allow_wall_swing=True,
            )

        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt_eff,
            force_hold=True,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )
        self._last_cmd_throttle = 0.0
        return (
            VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
            self._last_vla_output,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLA Task 1: Text Navigation & Normative Parking.")
    parser.add_argument("--instruction", type=str, default=None, help="Optional instruction text override.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(
        VLATextNavigationController(
            instruction_override=args.instruction,
            collect_crops_dir=args.collect_crops,
        )
    ).run()


if __name__ == "__main__":
    main()
