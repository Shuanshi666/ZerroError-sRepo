"""VLA Task 3: Function Zone Compliance Audit (功能区合规审查).

Pipeline:
1. Scans the entrance rule signboard with multi-camera perspective-rectified RapidOCR + voting
   to parse one or more `FunctionZoneRule` entries (`rule_code`, `mode`, `feature_type`, `target_value`).
2. Identifies all stationary task vehicles inside `FUNCTION_ZONE` regions (strictly excluding moving
   dynamic vehicles, which carry no sticker IDs).
3. Plans a minimum-time TSP patrol visiting vantage poses for each stationary vehicle inside the
   function zone(s) to finish well under 200 s (+200 time bonus).
4. At each vehicle, projects its 3D OBB into all ego RGB cameras, runs:
   - Sticker ID OCR + multi-frame weighted voting (`StickerIDTracker`, e.g., `C-02` / `A102`)
   - Compliance feature classification:
     * Color rules: trained `color_badge_model.xml` + HSV multi-subcrop fusion
     * Vehicle-type rules: trained `vehicle_type_model.xml` + `ObstacleInfo.type` + 3D `(L, W, H)` fusion
5. CRITICAL RULE: Submitting `FunctionZoneResult` ends the level immediately! Emits ONCE after all
   vehicles are audited, emitting an entry for every parsed `rule_code` (including empty lists when
   0 violations exist so boundary score A_r=0, B_r=0 -> 1.0 receives full points).
"""

from __future__ import annotations

import argparse
from collections import Counter
from enum import Enum
import logging
import math
from pathlib import Path
import sys

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    FunctionZoneResult,
    FunctionZoneViolation,
    ObstacleInfo,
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
    ReferencePath,
    SingleVehicleRunner,
    find_lead_vehicle,
    find_vulnerable_road_users,
    metacar_ori_z_to_yaw,
    obb_distance,
    obb_intersects,
    project_obstacles,
)
from robust_longitudinal import RobustLongitudinalController  # noqa: E402
from scenes.vla.vla_camera_projection import (  # noqa: E402
    CropCollector,
    extract_badge_subcrops,
    project_obstacle_crops,
)
from scenes.vla.vla_perception import (  # noqa: E402
    AsyncOCRWorker,
    FunctionZoneRule,
    LightweightVisionClassifier,
    OCRStabilizer,
    SignboardOCR,
    StickerIDTracker,
    detect_signboard_crops,
    extract_sticker_ids,
    fuse_vehicle_type,
    is_function_zone_violation,
    normalize_sticker_code,
    parse_function_zone_rules,
)
from scenes.vla.vla_planner import (  # noqa: E402
    InspectionWaypoint,
    NON_BLOCKING_OBS_TYPES,
    StaticVehicleTracker,
    compute_inspection_vantage,
    generate_region_coverage_waypoints,
    obstacle_to_obb,
    plan_vla_grid_path,
    point_in_obb_margin,
    region_to_obb,
    solve_patrol_tsp,
)

logger = logging.getLogger(__name__)


class VLAFunctionZoneState(Enum):
    SCAN_RULE = "SCAN_RULE"
    PATROL_DRIVE = "PATROL_DRIVE"
    INSPECT_HOLD = "INSPECT_HOLD"
    SUBMIT_DONE = "SUBMIT_DONE"


def _build_fz_config() -> CoreConfig:
    cfg = CoreConfig()
    cfg.vehicle.max_speed_mps = 30.0 / 3.6
    cfg.vehicle.default_cruise_margin_mps = 0.70
    cfg.lateral.k_lookahead = 0.60
    cfg.lateral.min_lookahead = 3.0
    cfg.lateral.max_lookahead = 14.0
    cfg.lateral.pure_pursuit_weight = 0.65
    cfg.longitudinal.comfort_decel = 1.65
    cfg.longitudinal.max_lat_accel = 1.75
    cfg.longitudinal.precision_stop_enter_dist = 8.5
    cfg.longitudinal.precision_stop_tol = 0.30
    return cfg


class VLAFunctionZoneController(BaseSceneController):
    """Autonomous rule-reading, patrol, visual classification & reporting controller for VLA Task 3."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        vision_clf: LightweightVisionClassifier | None = None,
        rule_override: str | None = None,
        ocr_interval_frames: int = 2,
        max_inspect_dwell_s: float = 2.8,
        safety_submit_time_s: float = 920.0,
        collect_crops_dir: str | Path | None = None,
        coverage_spacing_m: float = 14.0,
        coverage_radius_m: float = 8.5,
        async_ocr: bool = True,
    ) -> None:
        super().__init__(config or _build_fz_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.38, enhance_contrast=True)
        self.vision_clf = vision_clf or LightweightVisionClassifier()
        self.rule_stabilizer = OCRStabilizer(window_size=6, min_votes=2, fuzzy_threshold=0.84)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=3)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)
        use_sync_ocr = (not async_ocr) or (not isinstance(self.ocr, SignboardOCR))
        self._ocr_worker = AsyncOCRWorker(sync_mode=use_sync_ocr, name="VLA-T3-OCR")

        self._rule_override = rule_override
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s
        self.coverage_spacing_m = max(8.0, float(coverage_spacing_m))
        self.coverage_radius_m = max(4.5, float(coverage_radius_m))

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules: list[FunctionZoneRule] = []
        self._rules_locked: bool = False
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._scan_elapsed: float = 0.0
        self._scan_attempts: int = 0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._replan_attempts: int = 0
        self._logged_sensors: bool = False

        self._zone_target_ids: list[int] = []
        self._zone_obs_map: dict[int, ObstacleInfo] = {}
        self._logged_target_ids: set[int] = set()
        self._extra_info_stickers: dict[int, str] = {}
        self._color_votes: dict[int, Counter[str]] = {}
        self._vtype_votes: dict[int, Counter[str]] = {}
        self._coverage_wps: list[tuple[float, float]] = []
        self._visited_coverage: set[int] = set()
        self._active_mode: str = ""  # "vantage" | "coverage"
        self._active_wp: InspectionWaypoint | None = None
        self._active_cov_idx: int | None = None
        self._active_goal_xy: tuple[float, float] | None = None
        self._nav_path: ReferencePath | None = None
        self._visited_targets: set[int] = set()
        self._submitted_output: VLAExtensionOutput | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.rule_stabilizer.reset()
        self.static_tracker.reset()
        self.sticker_tracker.reset()
        self._ocr_worker.reset()

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules = []
        self._rules_locked = False
        self._frame_count = 0
        self._elapsed = 0.0
        self._scan_elapsed = 0.0
        self._scan_attempts = 0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._replan_attempts = 0
        self._logged_sensors = False
        self._zone_target_ids = []
        self._zone_obs_map = {}
        self._logged_target_ids = set()
        self._extra_info_stickers = {}
        self._color_votes = {}
        self._vtype_votes = {}
        self._coverage_wps = []
        self._visited_coverage = set()
        self._active_mode = ""
        self._active_wp = None
        self._active_cov_idx = None
        self._active_goal_xy = None
        self._nav_path = None
        self._visited_targets = set()
        self._submitted_output = None

        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()
        self._ocr_worker.start()

        if self._rule_override:
            self.rules = parse_function_zone_rules(self._rule_override)
            self._rules_locked = True
            logger.info("VLA-T3 Rule override locked: %s", self.rules)

    def on_finish(self, telemetry) -> None:
        self._ocr_worker.stop()
        super().on_finish(telemetry)

    def _log_frame1_diagnostics(
        self,
        ego_x: float,
        ego_y: float,
        ego_len: float,
        ego_w: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
    ) -> None:
        ego_cams = list(msg.sensor.ego_rgb_cams or []) if msg.sensor else []
        logger.info(
            "VLA-T3 Spawn=(%.2f,%.2f) Ego=(%.2fx%.2f) Cams=%s Frames=%d Obs=%d",
            ego_x,
            ego_y,
            ego_len,
            ego_w,
            [c.id for c in ego_cams],
            len(frames),
            len(msg.obstacles or []),
        )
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
        vla_ext = self.static_data.vla_extension if self.static_data else None
        if vla_ext is not None:
            logger.info("VLA-T3 Map: %d buildings, %d regions", len(vla_ext.buildings), len(vla_ext.regions))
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
            for r in vla_ext.regions[:48]:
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

    def _ocr_rule_board_job(
        self,
        ordered: list[tuple[str, np.ndarray]],
        attempt_idx: int,
    ) -> tuple[str, list[FunctionZoneRule], float] | None:
        """Execute fast front-camera-first rule-board OCR (runs in AsyncOCRWorker thread)."""
        cams_to_scan = ordered[:1] if attempt_idx < 2 else ordered[:2]
        for cam_idx, (cam_id, img) in enumerate(cams_to_scan):
            crops = detect_signboard_crops(img, max_crops=1) if cam_idx == 0 else []
            cands: list[tuple[np.ndarray, tuple[float, float, float, float] | None]] = [
                (c, None) for c in crops
            ]
            cands.append((img, (0.05, 0.04, 0.95, 0.82)))
            for cand_img, roi in cands:
                try:
                    res = self.ocr.recognize(cand_img, input_format="bgr", roi=roi, line_separator="\n")
                except TypeError:
                    res = self.ocr.recognize(cand_img, input_format="bgr", roi=roi)
                except Exception as exc:  # pragma: no cover
                    logger.warning("VLA-T3 Rule OCR error on cam=%s: %s", cam_id, exc)
                    continue
                if not res.text:
                    continue
                parsed = parse_function_zone_rules(res.text)
                if parsed:
                    if res.detections:
                        mean_score = sum(d.score for d in res.detections) / len(res.detections)
                    else:
                        mean_score = 0.85
                    if self.collector.enabled:
                        self.collector.save_crop("rule_boards", f"t3_{cam_id}", cand_img)
                    return res.text, parsed, mean_score
        return None

    def _consume_rule_ocr_results(self) -> None:
        results = self._ocr_worker.poll()
        for item in results:
            if not isinstance(item, tuple) or len(item) != 3 or item[0] != "rule":
                continue
            _, raw_text, parsed_rules, mean_score = (item[0], item[1][0], item[1][1], item[1][2])
            if not parsed_rules:
                continue
            if not self.rules or len(parsed_rules) >= len(self.rules):
                self.rules = parsed_rules
            stable = self.rule_stabilizer.update(raw_text)
            if stable is not None:
                stable_rules = parse_function_zone_rules(stable)
                if stable_rules:
                    self.rules = stable_rules
                self._rules_locked = True
                logger.info("VLA-T3 Rules locked (consensus): %s", self.rules)
                return
            # Fast-lock high-confidence signboard read containing explicit rule codes (e.g. R01 / R02)
            has_explicit_code = any(r.rule_code in raw_text.upper() for r in parsed_rules)
            if mean_score >= 0.80 and has_explicit_code:
                self._rules_locked = True
                logger.info("VLA-T3 Rules locked (high-conf=%.2f): %s", mean_score, self.rules)
                return

    def _scan_rule_board(self, frames: list[CameraFrame]) -> None:
        self._consume_rule_ocr_results()
        if self._rules_locked or not frames or self._ocr_worker.is_busy:
            return
        ordered = self._ordered_camera_frames(frames)
        if not ordered:
            return
        attempt = self._scan_attempts
        self._scan_attempts += 1

        def _job(o=ordered, a=attempt):
            res = self._ocr_rule_board_job(o, a)
            return ("rule", res, None) if res is not None else None

        self._ocr_worker.submit(_job)
        if self._ocr_worker.sync_mode:
            self._consume_rule_ocr_results()

    def _init_coverage_plan(self, ego_x: float, ego_y: float) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        buildings = list(vla_ext.buildings) if vla_ext else []
        fz_regions = [r for r in regions if r.type == RegionType.FUNCTION_ZONE]
        target_types = (
            (RegionType.FUNCTION_ZONE,)
            if fz_regions
            else (RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING, RegionType.FUNCTION_ZONE)
        )
        self._coverage_wps = generate_region_coverage_waypoints(
            regions=regions,
            target_types=target_types,
            buildings=buildings,
            start_xy=(ego_x, ego_y),
            spacing_m=self.coverage_spacing_m,
            standoff_m=4.2,
            avoid_restricted=True,
        )
        self._visited_coverage = set()
        logger.info(
            "VLA-T3 Coverage plan: %d waypoints covering %d function zones -> %s",
            len(self._coverage_wps),
            len(fz_regions) if fz_regions else len(regions),
            [(round(p[0], 1), round(p[1], 1)) for p in self._coverage_wps[:12]],
        )

    def _update_coverage_progress(self, ego_x: float, ego_y: float, obstacles: list[ObstacleInfo]) -> None:
        if not self._coverage_wps or self.state == VLAFunctionZoneState.SCAN_RULE:
            return
        static_obbs = [
            obstacle_to_obb(o, min_size=0.8)
            for o in obstacles
            if o.type not in NON_BLOCKING_OBS_TYPES
        ]
        for idx, (wx, wy) in enumerate(self._coverage_wps):
            if idx in self._visited_coverage:
                continue
            d = math.hypot(wx - ego_x, wy - ego_y)
            if d <= self.coverage_radius_m:
                self._visited_coverage.add(idx)
            elif d <= 14.0 and any(point_in_obb_margin(wx, wy, obb, margin=1.6) for obb in static_obbs):
                self._visited_coverage.add(idx)

    def _refresh_zone_targets(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.FUNCTION_ZONE]

        selected: list[int] = []
        for obs in static_vehicles:
            oid = int(obs.id)
            if self.static_tracker.is_dynamic(oid):
                continue
            obs_obb = obstacle_to_obb(obs, min_size=0.8)
            in_zone = (not fz_obbs) or any(obb_intersects(obs_obb, fz) for fz in fz_obbs)
            if in_zone:
                selected.append(oid)
                self._zone_obs_map[oid] = obs
                if oid not in self._logged_target_ids:
                    self._logged_target_ids.add(oid)
                    logger.info(
                        "VLA-T3 Discovered zone veh#%d type=%s pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1fx%.1f) info='%s'",
                        oid,
                        obs.type.name if hasattr(obs.type, "name") else str(obs.type),
                        float(obs.pos_x),
                        float(obs.pos_y),
                        float(obs.ori_z),
                        float(obs.length),
                        float(obs.width),
                        float(obs.height),
                        obs.extra_info or "",
                    )
                if obs.extra_info:
                    norm = normalize_sticker_code(str(obs.extra_info), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[oid] = norm
        self._zone_target_ids = sorted(set(selected))

    def _needs_color_and_vtype(self) -> tuple[bool, bool]:
        needs_color = any(r.feature_type == "color" for r in self.rules)
        needs_vtype = any(
            (r.feature_type == "vehicle_type") or (r.secondary_vehicle_type is not None)
            for r in self.rules
        )
        return needs_color, needs_vtype

    def _is_vehicle_audited(self, vid: int) -> bool:
        has_sticker = self.sticker_tracker.is_confirmed(vid)
        needs_color, needs_vtype = self._needs_color_and_vtype()
        has_color = (not needs_color) or (sum(self._color_votes.get(vid, Counter()).values()) >= 20)
        has_vtype = (not needs_vtype) or (sum(self._vtype_votes.get(vid, Counter()).values()) >= 20)
        return has_sticker and has_color and has_vtype

    def _ocr_sticker_batch_job(
        self,
        tasks: list[tuple[int, str, float, float, np.ndarray]],
    ) -> tuple[str, list[tuple[int, str, float, float, list[str]]], None]:
        out: list[tuple[int, str, float, float, list[str]]] = []
        for vid, cam_id, dist_m, quality, crop_bgr in tasks:
            found_ids: list[str] = []
            for sub in extract_badge_subcrops(crop_bgr)[:3]:
                found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                if found_ids:
                    break
            if found_ids:
                out.append((vid, cam_id, dist_m, quality, found_ids))
        return ("stickers", out, None)

    def _consume_sticker_ocr_results(self) -> None:
        results = self._ocr_worker.poll()
        for item in results:
            if not isinstance(item, tuple) or len(item) != 3 or item[0] != "stickers":
                continue
            for vid, cam_id, dist_m, quality, found_ids in item[1]:
                confirmed = self.sticker_tracker.update(vid, found_ids, weight=max(0.5, quality))
                if confirmed:
                    logger.info(
                        "VLA-T3 Sticker confirmed: veh_id=%d -> sticker='%s' (cam=%s dist=%.1fm)",
                        vid,
                        confirmed,
                        cam_id,
                        dist_m,
                    )

    def _inspect_visible_targets(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
    ) -> None:
        self._consume_sticker_ocr_results()
        if not frames or not self._zone_target_ids:
            return
        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        color_targets = [r.target_value for r in self.rules if r.feature_type == "color"]
        needs_color, needs_vtype = self._needs_color_and_vtype()
        target_color_hint = color_targets[0] if len(color_targets) == 1 else None
        if target_color_hint is None:
            for c_t in color_targets:
                if c_t in ("black", "orange", "purple"):
                    target_color_hint = c_t
                    break

        ordered_vids = list(self._zone_target_ids)
        if self._active_wp is not None and self._active_wp.target_id in ordered_vids:
            ordered_vids.remove(self._active_wp.target_id)
            ordered_vids.insert(0, self._active_wp.target_id)

        ocr_tasks: list[tuple[int, str, float, float, np.ndarray]] = []
        can_submit_ocr = not self._ocr_worker.is_busy

        for vid in ordered_vids:
            if self._is_vehicle_audited(vid):
                continue
            obs = self._zone_obs_map.get(vid)
            if obs is None:
                continue
            crops = project_obstacle_crops(
                obs,
                ego_x,
                ego_y,
                ego_z,
                ego_yaw,
                cam_infos=cam_infos,
                frames=frames,
                other_obstacles=msg.obstacles,
                min_dist_m=1.4,
                max_dist_m=22.0,
            )
            if not crops:
                continue
            best = crops[0]
            subcrops = extract_badge_subcrops(best.crop_bgr)
            if self.collector.enabled:
                self.collector.save_crop("t3_vehicles", vid, best.crop_bgr, tag=best.camera_id)

            # 1. Queue Sticker ID OCR off-thread (NEVER blocks control loop!)
            if can_submit_ocr and not self.sticker_tracker.is_confirmed(vid) and len(ocr_tasks) < 3:
                max_views = 2 if (self.state == VLAFunctionZoneState.INSPECT_HOLD and self._active_wp and vid == self._active_wp.target_id) else 1
                for view in crops[:max_views]:
                    ocr_tasks.append((vid, view.camera_id, view.distance_m, view.quality_score, view.crop_bgr))
                    if len(ocr_tasks) >= 3:
                        break

            # 2. Fast (<0.5 ms) Color badge/body classification (inline on main thread)
            if needs_color:
                c_pred, c_conf = self.vision_clf.predict_color_badge_for_rule(
                    subcrops, target_color=target_color_hint
                )
                w_int = max(1, int(round(10 * max(0.3, c_conf) * max(0.4, best.quality_score))))
                self._color_votes.setdefault(vid, Counter())[c_pred] += w_int

            # 3. Fast (<0.5 ms) Vehicle type classification + 3D/ObstacleType Bayesian fusion
            if needs_vtype:
                v_pred, v_conf = self.vision_clf.predict_vehicle_type(best.crop_bgr)
                fused_type, fused_conf = fuse_vehicle_type(
                    visual_pred=v_pred,
                    visual_conf=v_conf,
                    obstacle_type=obs.type,
                    length_m=float(obs.length),
                    width_m=float(obs.width),
                    height_m=float(obs.height),
                )
                w_int = max(1, int(round(10 * max(0.4, fused_conf) * max(0.4, best.quality_score))))
                self._vtype_votes.setdefault(vid, Counter())[fused_type] += w_int

        if ocr_tasks and can_submit_ocr:
            self._ocr_worker.submit(lambda t=ocr_tasks: self._ocr_sticker_batch_job(t))
            if self._ocr_worker.sync_mode:
                self._consume_sticker_ocr_results()

    def _plan_path_to(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        goal_xy: tuple[float, float],
        msg: SimCarMsg,
    ) -> ReferencePath:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle and msg.main_vehicle.width > 0.5 else 2.18
        return plan_vla_grid_path(
            (ego_x, ego_y),
            goal_xy,
            buildings=buildings,
            regions=regions,
            obstacles=msg.obstacles,
            ego_radius=0.5 * ego_w + 0.45,
            ego_yaw=ego_yaw,
        )

    def _select_next_waypoint(self, ego_x: float, ego_y: float, ego_yaw: float, msg: SimCarMsg) -> bool:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []

        # Priority 1: Visit discovered un-audited static vehicles inside FUNCTION_ZONE (TSP-ordered)
        pending_wps: list[InspectionWaypoint] = []
        for vid in self._zone_target_ids:
            if self._is_vehicle_audited(vid) or vid in self._visited_targets:
                continue
            obs = self._zone_obs_map.get(vid)
            if obs is None:
                continue
            pending_wps.append(
                compute_inspection_vantage(
                    obs,
                    buildings=buildings,
                    regions=regions,
                    obstacles=msg.obstacles,
                    ego_xy=(ego_x, ego_y),
                )
            )
        if pending_wps:
            ordered = solve_patrol_tsp((ego_x, ego_y), pending_wps)
            wp = ordered[0]
            self._active_mode = "vantage"
            self._active_wp = wp
            self._active_cov_idx = None
            self._active_goal_xy = wp.vantage_xy
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, wp.vantage_xy, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.state = VLAFunctionZoneState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T3 Patrol [VANTAGE] -> veh_id=%d vantage=(%.2f, %.2f) (%d targets pending, %d/%d cov done)",
                wp.target_id,
                wp.vantage_xy[0],
                wp.vantage_xy[1],
                len(ordered),
                len(self._visited_coverage),
                len(self._coverage_wps),
            )
            return True

        # Priority 2: Continue mandatory full FUNCTION_ZONE coverage sweep!
        remaining_cov = [
            (idx, pt) for idx, pt in enumerate(self._coverage_wps) if idx not in self._visited_coverage
        ]
        if remaining_cov:
            best_idx, best_pt = min(
                remaining_cov,
                key=lambda item: math.hypot(item[1][0] - ego_x, item[1][1] - ego_y),
            )
            self._active_mode = "coverage"
            self._active_wp = None
            self._active_cov_idx = best_idx
            self._active_goal_xy = best_pt
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, best_pt, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.state = VLAFunctionZoneState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T3 Patrol [COVERAGE %d/%d] -> (%.2f, %.2f)",
                len(self._visited_coverage) + 1,
                len(self._coverage_wps),
                best_pt[0],
                best_pt[1],
            )
            return True

        self._active_mode = ""
        self._active_wp = None
        self._active_cov_idx = None
        self._active_goal_xy = None
        return False

    def _finalize_submission(self) -> VLAExtensionOutput:
        self._consume_sticker_ocr_results()
        rules_to_eval = self.rules if self.rules else [FunctionZoneRule("allow_only", "unknown", "unknown", "", "R01")]
        violation_entries: list[FunctionZoneViolation] = []

        # Resolve per-vehicle final audit profile once for clean logging & consistent rule checks
        audit_profiles: dict[int, tuple[str, str, str | None]] = {}
        for vid in self._zone_target_ids:
            if self.static_tracker.is_dynamic(vid):
                continue
            obs = self._zone_obs_map.get(vid)
            c_bucket = self._color_votes.get(vid)
            veh_color = c_bucket.most_common(1)[0][0] if c_bucket else "unknown"

            v_bucket = self._vtype_votes.get(vid)
            if v_bucket:
                veh_type = v_bucket.most_common(1)[0][0]
            elif obs is not None:
                veh_type, _ = fuse_vehicle_type(
                    None, 0.0, obs.type, float(obs.length), float(obs.width), float(obs.height)
                )
            else:
                veh_type = "unknown"

            sid = (
                self.sticker_tracker.get_best(vid, require_consensus=True)
                or self.sticker_tracker.get_best(vid, require_consensus=False)
                or self._extra_info_stickers.get(vid)
            )
            audit_profiles[vid] = (veh_color, veh_type, sid)
            logger.info(
                "VLA-T3 Audit veh#%d -> sticker=%s color=%s vtype=%s",
                vid,
                sid,
                veh_color,
                veh_type,
            )

        for rule in rules_to_eval:
            bad_stickers: list[str] = []
            seen: set[str] = set()
            for vid, (veh_color, veh_type, sid) in audit_profiles.items():
                if is_function_zone_violation(rule, vehicle_color=veh_color, vehicle_type=veh_type):
                    if sid and sid not in seen:
                        seen.add(sid)
                        bad_stickers.append(sid)

            bad_stickers.sort()
            violation_entries.append(FunctionZoneViolation(rule_code=rule.rule_code, sticker_ids=bad_stickers))

        out = VLAExtensionOutput(function_zone_result=FunctionZoneResult(violations=violation_entries))
        logger.info(
            "VLA-T3 FINAL SUBMIT: %s (targets=%d, cov=%d/%d, t=%.1fs)",
            violation_entries,
            len(audit_profiles),
            len(self._visited_coverage),
            len(self._coverage_wps),
            self._elapsed,
        )
        return out

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        self._frame_count += 1
        dt_eff = max(dt, 1e-3)
        self._elapsed += dt_eff

        pose = msg.pose_gnss
        ego_x, ego_y, ego_z = float(pose.pos_x), float(pose.pos_y), float(pose.pos_z)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)
        actual_gear = msg.main_vehicle.gear if msg.main_vehicle else None
        actual_throttle = float(msg.main_vehicle.throttle) if msg.main_vehicle else None
        actual_brake = float(msg.main_vehicle.brake) if msg.main_vehicle else None
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else 2.18

        if not self._logged_sensors:
            self._logged_sensors = True
            self._log_frame1_diagnostics(ego_x, ego_y, ego_len, ego_w, msg, frames)

        static_vehicles = self.static_tracker.update(msg.obstacles)
        self._refresh_zone_targets(static_vehicles)
        self._update_coverage_progress(ego_x, ego_y, msg.obstacles)

        if self.state != VLAFunctionZoneState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAFunctionZoneState.SUBMIT_DONE

        # Phase 1: Read entrance rule signboard (non-blocking background worker!)
        if self.state == VLAFunctionZoneState.SCAN_RULE:
            self._scan_elapsed += dt_eff
            self._consume_rule_ocr_results()
            if not self._rules_locked and (
                self._frame_count % self._ocr_interval == 1 or self._ocr_interval == 1
            ):
                self._scan_rule_board(frames)

            ready = (
                (self._rule_override is not None and self._scan_elapsed >= 0.35)
                or (self._rules_locked and self._scan_elapsed >= 0.35)
                or (bool(self.rules) and self._scan_elapsed >= 1.4)
            )

            if ready:
                if not self._rules_locked and self.rules:
                    self._rules_locked = True
                    logger.info("VLA-T3 Rules locked (timeout fallback): %s", self.rules)
                self._ocr_worker.reset()
                self._init_coverage_plan(ego_x, ego_y)
                self._update_coverage_progress(ego_x, ego_y, msg.obstacles)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )
            else:
                ego_pred_scan = OBB2D(
                    cx=ego_x + 1.4 * math.cos(ego_yaw),
                    cy=ego_y + 1.4 * math.sin(ego_yaw),
                    yaw=ego_yaw,
                    length=ego_len,
                    width=ego_w,
                )
                blocked_front = any(
                    obs.type not in NON_BLOCKING_OBS_TYPES
                    and math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) <= 10.0
                    and obb_distance(ego_pred_scan, obstacle_to_obb(obs, min_size=0.6)) < 0.8
                    for obs in msg.obstacles
                )
                if abs(speed) > 0.20 or self._scan_elapsed < 1.4 or blocked_front:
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
                        speed_limit_mps=2.0,
                        steering_cmd=0.0,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    vc = VehicleControl(throttle=lon_out.throttle, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                return vc, None

        # Opportunistically inspect visible zone targets while driving or holding
        if self.state in (VLAFunctionZoneState.PATROL_DRIVE, VLAFunctionZoneState.INSPECT_HOLD):
            self._consume_sticker_ocr_results()
            if self._frame_count % self._ocr_interval == 0 or self.state == VLAFunctionZoneState.INSPECT_HOLD:
                self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)

        # Phase 2: Drive along optimal coverage + inspection route
        if self.state == VLAFunctionZoneState.PATROL_DRIVE and self._active_goal_xy is not None and self._nav_path is not None:
            if self._active_mode == "vantage" and self._active_wp is not None and (
                self._is_vehicle_audited(self._active_wp.target_id)
                or self.static_tracker.is_dynamic(self._active_wp.target_id)
            ):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed,
                        dt=dt_eff,
                        force_hold=True,
                        actual_gear=actual_gear,
                        actual_throttle=actual_throttle,
                        actual_brake=actual_brake,
                    )
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )

            if self._active_mode == "coverage" and self._active_cov_idx is not None:
                gx_c, gy_c = self._active_goal_xy
                if self._active_cov_idx in self._visited_coverage or math.hypot(gx_c - ego_x, gy_c - ego_y) <= 4.2:
                    self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
                        lon_out = self.lon_ctrl.compute(
                            ego_speed=speed,
                            dt=dt_eff,
                            force_hold=True,
                            actual_gear=actual_gear,
                            actual_throttle=actual_throttle,
                            actual_brake=actual_brake,
                        )
                        return (
                            VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                            self._submitted_output,
                        )

            assert self._active_goal_xy is not None and self._nav_path is not None
            gx, gy = self._active_goal_xy
            dist_goal = math.hypot(gx - ego_x, gy - ego_y)
            if self._active_mode == "vantage" and dist_goal <= 1.8 and abs(speed) <= 0.35:
                self.state = VLAFunctionZoneState.INSPECT_HOLD
                self._dwell_elapsed = 0.0
                lon_out = self.lon_ctrl.compute(
                    ego_speed=speed,
                    dt=dt_eff,
                    force_hold=True,
                    actual_gear=actual_gear,
                    actual_throttle=actual_throttle,
                    actual_brake=actual_brake,
                )
                return VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear), None

            lat_out = self.lat_ctrl.compute(
                ego_x=ego_x,
                ego_y=ego_y,
                ego_yaw_rad=ego_yaw,
                speed=speed,
                path=self._nav_path,
                dt=dt_eff,
                lane_match=None,
            )
            ego_s = lat_out.path_s
            rem_path = max(0.0, self._nav_path.total_length - ego_s)

            remaining_cov_after = sum(
                1 for idx in range(len(self._coverage_wps)) if idx not in self._visited_coverage and idx != self._active_cov_idx
            )
            is_intermediate_coverage = (self._active_mode == "coverage") and (remaining_cov_after > 0)
            stop_dist: float | None = None if is_intermediate_coverage else min(dist_goal, rem_path)

            projected = project_obstacles(msg.obstacles, self._nav_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)
            if vrus:
                vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.8)
                stop_dist = min(stop_dist, vru_stop) if stop_dist is not None else vru_stop

            ego_pred_obb = OBB2D(
                cx=ego_x + 0.85 * math.cos(ego_yaw),
                cy=ego_y + 0.85 * math.sin(ego_yaw),
                yaw=ego_yaw,
                length=ego_len,
                width=ego_w,
            )
            hard_block = False
            for obs in msg.obstacles:
                if obs.type in NON_BLOCKING_OBS_TYPES:
                    continue
                if math.hypot(float(obs.pos_x) - ego_x, float(obs.pos_y) - ego_y) > 10.0:
                    continue
                if obb_distance(ego_pred_obb, obstacle_to_obb(obs, min_size=0.6)) < 0.45:
                    hard_block = True
                    stop_dist = 0.0
                    break

            dynamic_yield = lead is not None and lead.lead_speed >= 0.35 and not hard_block
            stationary_block = (hard_block or (lead is not None and lead.gap < 5.5 and lead.lead_speed < 0.35)) and abs(speed) < 0.30
            if stationary_block and not dynamic_yield:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 1.5 and self._replan_attempts < 2:
                    self._blocked_timer = 0.0
                    self._replan_attempts += 1
                    logger.info("VLA-T3 Blocked by stationary obstacle -> replanning (attempt %d)", self._replan_attempts)
                    self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, self._active_goal_xy, msg)
                    self.lat_ctrl.reset(keep_calibration=True)
                elif self._blocked_timer >= 2.5:
                    self._blocked_timer = 0.0
                    if self._active_mode == "vantage" and self._active_wp is not None:
                        self._visited_targets.add(self._active_wp.target_id)
                    elif self._active_mode == "coverage" and self._active_cov_idx is not None:
                        self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
            else:
                self._blocked_timer = 0.0

            max_curv = self._nav_path.max_abs_curvature_ahead(ego_s, min(ego_s + 16.0, self._nav_path.total_length))
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=27.5 / 3.6,
                max_abs_curvature=max_curv,
                lead_distance=lead.gap if lead is not None else None,
                lead_speed=lead.lead_speed if lead is not None else None,
                stop_distance=stop_dist,
                steering_cmd=lat_out.steering,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            return (
                VehicleControl(
                    throttle=lon_out.throttle,
                    brake=lon_out.brake,
                    steering=lat_out.steering,
                    gear=lon_out.gear,
                ),
                None,
            )

        # Phase 3: Hold steadily at vantage point to finish OCR + visual classification
        if self.state == VLAFunctionZoneState.INSPECT_HOLD and self._active_wp is not None:
            self._dwell_elapsed += dt_eff
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )

            if self._is_vehicle_audited(self._active_wp.target_id) or self._dwell_elapsed >= self.max_inspect_dwell_s:
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )
            return VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear), None

        # Phase 4: Final stop & emit FunctionZoneResult
        lon_out = self.lon_ctrl.compute(
            ego_speed=speed,
            dt=dt_eff,
            force_hold=True,
            actual_gear=actual_gear,
            actual_throttle=actual_throttle,
            actual_brake=actual_brake,
        )
        return (
            VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
            self._submitted_output,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLA Task 3: Function Zone Compliance Audit.")
    parser.add_argument("--rule", type=str, default=None, help="Optional entrance rule text override.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(
        VLAFunctionZoneController(
            rule_override=args.rule,
            collect_crops_dir=args.collect_crops,
        )
    ).run()


if __name__ == "__main__":
    main()
