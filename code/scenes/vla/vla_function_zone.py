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
    obstacle_to_obb,
    plan_vla_grid_path,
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
        max_inspect_dwell_s: float = 3.2,
        safety_submit_time_s: float = 920.0,
        collect_crops_dir: str | Path | None = None,
    ) -> None:
        super().__init__(config or _build_fz_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.38, enhance_contrast=True)
        self.vision_clf = vision_clf or LightweightVisionClassifier()
        self.rule_stabilizer = OCRStabilizer(window_size=6, min_votes=2, fuzzy_threshold=0.84)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=2)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)

        self._rule_override = rule_override
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules: list[FunctionZoneRule] = []
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._scan_elapsed: float = 0.0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0

        self._zone_target_ids: list[int] = []
        self._zone_obs_map: dict[int, ObstacleInfo] = {}
        self._extra_info_stickers: dict[int, str] = {}
        self._color_votes: dict[int, Counter[str]] = {}
        self._vtype_votes: dict[int, Counter[str]] = {}
        self._patrol_queue: list[InspectionWaypoint] = []
        self._active_wp: InspectionWaypoint | None = None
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

        self.state = VLAFunctionZoneState.SCAN_RULE
        self.rules = []
        self._frame_count = 0
        self._elapsed = 0.0
        self._scan_elapsed = 0.0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._zone_target_ids = []
        self._zone_obs_map = {}
        self._extra_info_stickers = {}
        self._color_votes = {}
        self._vtype_votes = {}
        self._patrol_queue = []
        self._active_wp = None
        self._nav_path = None
        self._visited_targets = set()
        self._submitted_output = None

        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()

        if self._rule_override:
            self.rules = parse_function_zone_rules(self._rule_override)
            logger.info("VLA-T3 Rule override locked: %s", self.rules)

    def _scan_rule_board(self, frames: list[CameraFrame]) -> None:
        if not frames:
            return
        best_rules: list[FunctionZoneRule] = []
        best_text = ""

        for f in frames[:2]:
            img = getattr(f, "frame", None)
            if img is None or img.size == 0:
                continue
            crops = detect_signboard_crops(img, max_crops=2)
            cands = [(c, None) for c in crops] + [(img, (0.06, 0.04, 0.94, 0.80)), (img, None)]
            for cand_img, roi in cands:
                try:
                    res = self.ocr.recognize(cand_img, input_format="bgr", roi=roi, line_separator="\n")
                except Exception as exc:  # pragma: no cover
                    logger.warning("VLA-T3 Rule OCR error: %s", exc)
                    continue
                if not res.text:
                    continue
                parsed = parse_function_zone_rules(res.text)
                if parsed:
                    best_rules = parsed
                    best_text = res.text
                    if self.collector.enabled:
                        self.collector.save_crop("rule_boards", "t3", cand_img)
                    break
            if best_rules:
                break

        if not best_rules:
            return

        if not self.rules:
            self.rules = best_rules
        stable = self.rule_stabilizer.update(best_text)
        if stable is not None:
            stable_rules = parse_function_zone_rules(stable)
            if stable_rules:
                self.rules = stable_rules
            logger.info("VLA-T3 Rules locked: %s", self.rules)

    def _refresh_zone_targets(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        fz_obbs = [region_to_obb(r) for r in regions if r.type == RegionType.FUNCTION_ZONE]

        selected: list[int] = []
        for obs in static_vehicles:
            oid = int(obs.id)
            obs_obb = obstacle_to_obb(obs, min_size=0.8)
            in_zone = (not fz_obbs) or any(obb_intersects(obs_obb, fz) for fz in fz_obbs)
            if in_zone:
                selected.append(oid)
                self._zone_obs_map[oid] = obs
                if obs.extra_info:
                    norm = normalize_sticker_code(str(obs.extra_info), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[oid] = norm
        self._zone_target_ids = sorted(set(selected))

    def _is_vehicle_audited(self, vid: int) -> bool:
        has_sticker = self.sticker_tracker.is_confirmed(vid)
        needs_color = any(r.feature_type == "color" for r in self.rules)
        needs_vtype = any(r.feature_type == "vehicle_type" for r in self.rules)
        has_color = (not needs_color) or (sum(self._color_votes.get(vid, Counter()).values()) >= 20)
        has_vtype = (not needs_vtype) or (sum(self._vtype_votes.get(vid, Counter()).values()) >= 20)
        return has_sticker and has_color and has_vtype

    def _inspect_visible_targets(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
    ) -> None:
        if not frames or not self._zone_target_ids:
            return
        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        color_targets = [r.target_value for r in self.rules if r.feature_type == "color"]
        needs_color = bool(color_targets)
        needs_vtype = any(r.feature_type == "vehicle_type" for r in self.rules)

        for vid in self._zone_target_ids:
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

            # 1. Sticker ID OCR
            if not self.sticker_tracker.is_confirmed(vid):
                found_ids: list[str] = []
                for sub in subcrops[:3]:
                    found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                    if found_ids:
                        break
                if found_ids:
                    self.sticker_tracker.update(vid, found_ids, weight=max(0.5, best.quality_score))

            # 2. Color badge classification (when color rule active)
            if needs_color:
                c_pred, c_conf = self.vision_clf.predict_color_badge_for_rule(
                    subcrops, target_color=color_targets[0]
                )
                w_int = max(1, int(round(10 * max(0.3, c_conf) * max(0.4, best.quality_score))))
                self._color_votes.setdefault(vid, Counter())[c_pred] += w_int

            # 3. Vehicle type classification + 3D/ObstacleType Bayesian fusion (when vehicle-type rule active)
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

    def _build_patrol_queue(self, ego_x: float, ego_y: float, msg: SimCarMsg) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []

        wps: list[InspectionWaypoint] = []
        for vid in self._zone_target_ids:
            if self._is_vehicle_audited(vid) or vid in self._visited_targets:
                continue
            obs = self._zone_obs_map.get(vid)
            if obs is None:
                continue
            wps.append(
                compute_inspection_vantage(obs, buildings=buildings, regions=regions, obstacles=msg.obstacles)
            )
        self._patrol_queue = solve_patrol_tsp((ego_x, ego_y), wps)

    def _select_next_waypoint(self, ego_x: float, ego_y: float, ego_yaw: float, msg: SimCarMsg) -> bool:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle and msg.main_vehicle.width > 0.5 else 2.18

        while self._patrol_queue:
            wp = self._patrol_queue.pop(0)
            if self._is_vehicle_audited(wp.target_id) or wp.target_id in self._visited_targets:
                continue
            self._active_wp = wp
            self._nav_path = plan_vla_grid_path(
                (ego_x, ego_y),
                wp.vantage_xy,
                buildings=buildings,
                regions=regions,
                obstacles=msg.obstacles,
                ego_radius=0.5 * ego_w + 0.45,
                ego_yaw=ego_yaw,
            )
            self.lat_ctrl.reset(keep_calibration=True)
            self.state = VLAFunctionZoneState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            return True
        return False

    def _finalize_submission(self) -> VLAExtensionOutput:
        rules_to_eval = self.rules if self.rules else [FunctionZoneRule("allow_only", "unknown", "unknown", "", "R01")]
        violation_entries: list[FunctionZoneViolation] = []

        for rule in rules_to_eval:
            bad_stickers: list[str] = []
            seen: set[str] = set()
            for vid in self._zone_target_ids:
                obs = self._zone_obs_map.get(vid)
                # Resolve color and vehicle type (falling back to 3D/ObstacleType prior if camera never saw it)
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

                if is_function_zone_violation(rule, vehicle_color=veh_color, vehicle_type=veh_type):
                    sid = (
                        self.sticker_tracker.get_best(vid, require_consensus=True)
                        or self.sticker_tracker.get_best(vid, require_consensus=False)
                        or self._extra_info_stickers.get(vid)
                    )
                    if sid and sid not in seen:
                        seen.add(sid)
                        bad_stickers.append(sid)

            bad_stickers.sort()
            violation_entries.append(FunctionZoneViolation(rule_code=rule.rule_code, sticker_ids=bad_stickers))

        out = VLAExtensionOutput(function_zone_result=FunctionZoneResult(violations=violation_entries))
        logger.info("VLA-T3 FINAL SUBMIT: %s (t=%.1fs)", violation_entries, self._elapsed)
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
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else 2.18

        static_vehicles = self.static_tracker.update(msg.obstacles)
        self._refresh_zone_targets(static_vehicles)

        if self.state != VLAFunctionZoneState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAFunctionZoneState.SUBMIT_DONE

        # Phase 1: Read entrance rule signboard
        if self.state == VLAFunctionZoneState.SCAN_RULE:
            self._scan_elapsed += dt_eff
            if not self._rule_override and self._frame_count % self._ocr_interval == 1:
                self._scan_rule_board(frames)

            ready = (self._rule_override is not None and self._scan_elapsed >= 0.35) or (
                self.rule_stabilizer.is_stable and self._scan_elapsed >= 0.35
            ) or (bool(self.rules) and self._scan_elapsed >= 1.8)

            if ready:
                self._build_patrol_queue(ego_x, ego_y, msg)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )
            else:
                if self._scan_elapsed < 1.2:
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
                    vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                else:
                    lon_out = self.lon_ctrl.compute(
                        ego_speed=speed, dt=dt_eff, speed_limit_mps=2.0, steering_cmd=0.0, actual_gear=actual_gear
                    )
                    vc = VehicleControl(throttle=lon_out.throttle, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
                return vc, None

        # Opportunistically inspect visible zone targets while driving or holding
        if self.state in (VLAFunctionZoneState.PATROL_DRIVE, VLAFunctionZoneState.INSPECT_HOLD):
            if self._frame_count % self._ocr_interval == 0:
                self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)

        # Phase 2: Drive along optimal patrol route
        if self.state == VLAFunctionZoneState.PATROL_DRIVE and self._active_wp is not None and self._nav_path is not None:
            if self._is_vehicle_audited(self._active_wp.target_id):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAFunctionZoneState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )

            gx, gy = self._active_wp.vantage_xy
            dist_goal = math.hypot(gx - ego_x, gy - ego_y)
            if dist_goal <= 1.8 and abs(speed) <= 0.35:
                self.state = VLAFunctionZoneState.INSPECT_HOLD
                self._dwell_elapsed = 0.0
                lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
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
            stop_dist: float | None = min(dist_goal, rem_path)

            projected = project_obstacles(msg.obstacles, self._nav_path, ego_s, speed, ego_length=ego_len)
            lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
            vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)
            if vrus:
                vru_stop = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 2.8)
                stop_dist = min(stop_dist, vru_stop)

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

            if (hard_block or (lead is not None and lead.gap < 5.5)) and abs(speed) < 0.30:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 2.5:
                    self._blocked_timer = 0.0
                    self._visited_targets.add(self._active_wp.target_id)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAFunctionZoneState.SUBMIT_DONE
            else:
                self._blocked_timer = 0.0

            max_curv = self._nav_path.max_abs_curvature_ahead(ego_s, min(ego_s + 16.0, self._nav_path.total_length))
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                speed_limit_mps=28.0 / 3.6,
                max_abs_curvature=max_curv,
                lead_distance=lead.gap if lead is not None else None,
                lead_speed=lead.lead_speed if lead is not None else None,
                stop_distance=stop_dist,
                steering_cmd=lat_out.steering,
                actual_gear=actual_gear,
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
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)
            lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)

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
        lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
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
