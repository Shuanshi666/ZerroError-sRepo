"""VLA Task 2: Parking Area Violation Detection (停车区违规检测).

Pipeline:
1. Tracks all non-ego vehicles to strictly exclude moving dynamic traffic (dynamic cars have no
   stickers and must only be yielded/avoided).
2. Runs exact 2D OBB geometry compliance checks against `NORMAL_PARKING` and `RESTRICTED_PARKING`
   regions from `static_data.vla_extension.regions` to identify all violating static vehicles.
3. Plans a minimum-time TSP inspection route visiting vantage poses for violating vehicles whose
   sticker IDs are not yet confirmed, maximizing the <200 s time bonus (+200 pts).
4. Projects each target vehicle's 3D OBB into all ego RGB cameras (`vla_camera_projection`),
   runs RapidOCR sticker extraction + multi-frame voting (`StickerIDTracker`), preserving formats
   like `C-02` or `A102`.
5. CRITICAL RULE: Submitting `ParkingResult` ends the level immediately! Therefore `parking_result`
   is emitted ONLY ONCE after all violating static vehicles are confirmed (or safety-timeout fallback).
"""

from __future__ import annotations

import argparse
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
    ObstacleInfo,
    ParkingResult,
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
    SignboardOCR,
    StickerIDTracker,
    check_parking_violations,
    extract_sticker_ids,
    normalize_sticker_code,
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
    solve_patrol_tsp,
)

logger = logging.getLogger(__name__)


class VLAParkingPatrolState(Enum):
    INIT_OBSERVE = "INIT_OBSERVE"
    PATROL_DRIVE = "PATROL_DRIVE"
    INSPECT_HOLD = "INSPECT_HOLD"
    SUBMIT_DONE = "SUBMIT_DONE"


def _build_vla_patrol_config() -> CoreConfig:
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


class VLAParkingViolationController(BaseSceneController):
    """Autonomous patrol & visual sticker-ID violation reporting controller for VLA Task 2."""

    def __init__(
        self,
        config: CoreConfig | None = None,
        ocr: SignboardOCR | None = None,
        normal_tolerance_m: float = 0.08,
        restricted_margin_m: float = -0.02,
        ocr_interval_frames: int = 2,
        max_inspect_dwell_s: float = 2.8,
        safety_submit_time_s: float = 920.0,
        collect_crops_dir: str | Path | None = None,
        coverage_spacing_m: float = 14.0,
        coverage_radius_m: float = 8.5,
        async_ocr: bool = True,
    ) -> None:
        super().__init__(config or _build_vla_patrol_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.35, enhance_contrast=False)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=3)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)
        use_sync_ocr = (not async_ocr) or (not isinstance(self.ocr, SignboardOCR))
        self._ocr_worker = AsyncOCRWorker(sync_mode=use_sync_ocr, name="VLA-T2-OCR")

        self.normal_tolerance_m = normal_tolerance_m
        self.restricted_margin_m = restricted_margin_m
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s
        self.coverage_spacing_m = max(8.0, float(coverage_spacing_m))
        self.coverage_radius_m = max(4.5, float(coverage_radius_m))

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._init_elapsed: float = 0.0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0
        self._replan_attempts: int = 0
        self._logged_sensors: bool = False

        self._violating_ids: list[int] = []
        self._violating_obs_map: dict[int, ObstacleInfo] = {}
        self._logged_static_ids: set[int] = set()
        self._logged_viol_ids: set[int] = set()
        self._extra_info_stickers: dict[int, str] = {}
        self._coverage_wps: list[tuple[float, float]] = []
        self._visited_coverage: set[int] = set()
        self._active_mode: str = ""  # "vantage" | "coverage"
        self._active_wp: InspectionWaypoint | None = None
        self._active_cov_idx: int | None = None
        self._active_goal_xy: tuple[float, float] | None = None
        self._nav_path: ReferencePath | None = None
        self._submitted_output: VLAExtensionOutput | None = None
        self._visited_targets: set[int] = set()

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.static_tracker.reset()
        self.sticker_tracker.reset()
        self._ocr_worker.reset()

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count = 0
        self._elapsed = 0.0
        self._init_elapsed = 0.0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._replan_attempts = 0
        self._logged_sensors = False
        self._violating_ids = []
        self._violating_obs_map = {}
        self._logged_static_ids = set()
        self._logged_viol_ids = set()
        self._extra_info_stickers = {}
        self._coverage_wps = []
        self._visited_coverage = set()
        self._active_mode = ""
        self._active_wp = None
        self._active_cov_idx = None
        self._active_goal_xy = None
        self._nav_path = None
        self._submitted_output = None
        self._visited_targets = set()

        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()
        self._ocr_worker.start()

        vla_ext = static_data.vla_extension if static_data else None
        if vla_ext is not None:
            logger.info(
                "VLA-T2 Static: %d buildings, %d regions",
                len(vla_ext.buildings),
                len(vla_ext.regions),
            )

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
            "VLA-T2 Spawn=(%.2f,%.2f) Ego=(%.2fx%.2f) Cams=%s Frames=%d Obs=%d",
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
            logger.info("VLA-T2 Map: %d buildings, %d regions", len(vla_ext.buildings), len(vla_ext.regions))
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

    def _init_coverage_plan(self, ego_x: float, ego_y: float) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        buildings = list(vla_ext.buildings) if vla_ext else []
        self._coverage_wps = generate_region_coverage_waypoints(
            regions=regions,
            target_types=(RegionType.NORMAL_PARKING, RegionType.RESTRICTED_PARKING),
            buildings=buildings,
            start_xy=(ego_x, ego_y),
            spacing_m=self.coverage_spacing_m,
            standoff_m=4.2,
            avoid_restricted=True,
        )
        self._visited_coverage = set()
        logger.info(
            "VLA-T2 Coverage plan: %d waypoints covering %d regions -> %s",
            len(self._coverage_wps),
            len(regions),
            [(round(p[0], 1), round(p[1], 1)) for p in self._coverage_wps[:12]],
        )

    def _update_coverage_progress(self, ego_x: float, ego_y: float, obstacles: list[ObstacleInfo]) -> None:
        if not self._coverage_wps or self._elapsed < 0.35:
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
                # Coverage point occupied by a parked vehicle already inside sensor range -> covered!
                self._visited_coverage.add(idx)

    def _refresh_violations(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
        for obs in static_vehicles:
            oid = int(obs.id)
            if oid not in self._logged_static_ids:
                self._logged_static_ids.add(oid)
                logger.info(
                    "VLA-T2 Discovered static veh#%d type=%s pos=(%.2f,%.2f) oz=%.1f size=(%.1fx%.1fx%.1f) info='%s'",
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
        if not regions or not static_vehicles:
            return

        violations = check_parking_violations(
            static_vehicles,
            regions,
            normal_tolerance=self.normal_tolerance_m,
            restricted_margin=self.restricted_margin_m,
        )
        obs_by_id = {int(o.id): o for o in static_vehicles}
        new_ids: list[int] = []
        for viol in violations:
            vid = int(viol.vehicle_id)
            if vid in obs_by_id and not self.static_tracker.is_dynamic(vid):
                new_ids.append(vid)
                self._violating_obs_map[vid] = obs_by_id[vid]
                if vid not in self._logged_viol_ids:
                    self._logged_viol_ids.add(vid)
                    vo = obs_by_id[vid]
                    logger.info(
                        "VLA-T2 Flagged VIOLATION veh#%d reason=%s region=%s pos=(%.2f,%.2f)",
                        vid,
                        viol.reason,
                        viol.region_id,
                        float(vo.pos_x),
                        float(vo.pos_y),
                    )
                if viol.sticker_id:
                    norm = normalize_sticker_code(str(viol.sticker_id), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[vid] = norm
        self._violating_ids = sorted(set(new_ids))

    def _ocr_sticker_batch_job(
        self,
        tasks: list[tuple[int, str, float, float, np.ndarray]],
    ) -> list[tuple[int, str, float, float, list[str]]]:
        """Run sticker OCR on projected vehicle crops (executes in AsyncOCRWorker thread)."""
        out: list[tuple[int, str, float, float, list[str]]] = []
        for vid, cam_id, dist_m, quality, crop_bgr in tasks:
            found_ids: list[str] = []
            for sub in extract_badge_subcrops(crop_bgr)[:3]:
                found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                if found_ids:
                    break
            if found_ids:
                out.append((vid, cam_id, dist_m, quality, found_ids))
        return out

    def _consume_ocr_results(self) -> None:
        batches = self._ocr_worker.poll()
        for batch in batches:
            for vid, cam_id, dist_m, quality, found_ids in batch:
                confirmed = self.sticker_tracker.update(vid, found_ids, weight=max(0.5, quality))
                if confirmed:
                    logger.info(
                        "VLA-T2 Sticker confirmed: veh_id=%d -> sticker='%s' (cam=%s dist=%.1fm)",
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
        self._consume_ocr_results()
        if not frames or not self._violating_ids or self._ocr_worker.is_busy:
            return
        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        tasks: list[tuple[int, str, float, float, np.ndarray]] = []

        # Prioritize active vantage target first, then any other unconfirmed violating vehicles in view
        ordered_vids = list(self._violating_ids)
        if self._active_wp is not None and self._active_wp.target_id in ordered_vids:
            ordered_vids.remove(self._active_wp.target_id)
            ordered_vids.insert(0, self._active_wp.target_id)

        for vid in ordered_vids:
            if len(tasks) >= 3:
                break
            if self.sticker_tracker.is_confirmed(vid):
                continue
            target_obs = self._violating_obs_map.get(vid)
            if target_obs is None:
                continue
            crops = project_obstacle_crops(
                target_obs,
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
            max_views = 2 if (self.state == VLAParkingPatrolState.INSPECT_HOLD and self._active_wp and vid == self._active_wp.target_id) else 1
            for view in crops[:max_views]:
                if self.collector.enabled:
                    self.collector.save_crop("t2_violators", vid, view.crop_bgr, tag=view.camera_id)
                tasks.append((vid, view.camera_id, view.distance_m, view.quality_score, view.crop_bgr))
                if len(tasks) >= 3:
                    break

        if tasks:
            self._ocr_worker.submit(lambda t=tasks: self._ocr_sticker_batch_job(t))
            if self._ocr_worker.sync_mode:
                self._consume_ocr_results()

    def _has_remaining_work(self) -> bool:
        if any(
            not self.sticker_tracker.is_confirmed(vid) and vid not in self._visited_targets
            for vid in self._violating_ids
        ):
            return True
        if any(idx not in self._visited_coverage for idx in range(len(self._coverage_wps))):
            return True
        return False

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

        # Priority 1: Inspect discovered unconfirmed violating vehicles (TSP-ordered from ego!)
        unconfirmed_wps: list[InspectionWaypoint] = []
        for vid in self._violating_ids:
            if self.sticker_tracker.is_confirmed(vid) or vid in self._visited_targets:
                continue
            obs = self._violating_obs_map.get(vid)
            if obs is None:
                continue
            unconfirmed_wps.append(
                compute_inspection_vantage(
                    obs,
                    buildings=buildings,
                    regions=regions,
                    obstacles=msg.obstacles,
                    ego_xy=(ego_x, ego_y),
                )
            )
        if unconfirmed_wps:
            ordered = solve_patrol_tsp((ego_x, ego_y), unconfirmed_wps)
            wp = ordered[0]
            self._active_mode = "vantage"
            self._active_wp = wp
            self._active_cov_idx = None
            self._active_goal_xy = wp.vantage_xy
            self._nav_path = self._plan_path_to(ego_x, ego_y, ego_yaw, wp.vantage_xy, msg)
            self.lat_ctrl.reset(keep_calibration=True)
            self.state = VLAParkingPatrolState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T2 Patrol [VANTAGE] -> veh_id=%d vantage=(%.2f, %.2f) (%d violators pending, %d/%d cov done)",
                wp.target_id,
                wp.vantage_xy[0],
                wp.vantage_xy[1],
                len(ordered),
                len(self._visited_coverage),
                len(self._coverage_wps),
            )
            return True

        # Priority 2: Continue mandatory full-region coverage sweep so ZERO parking bays are missed!
        remaining_cov = [
            (idx, pt) for idx, pt in enumerate(self._coverage_wps) if idx not in self._visited_coverage
        ]
        if remaining_cov:
            # Pick next nearest unvisited coverage waypoint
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
            self.state = VLAParkingPatrolState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            self._replan_attempts = 0
            logger.info(
                "VLA-T2 Patrol [COVERAGE %d/%d] -> (%.2f, %.2f)",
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
        self._consume_ocr_results()
        sticker_ids: list[str] = []
        seen: set[str] = set()
        for vid in self._violating_ids:
            if self.static_tracker.is_dynamic(vid):
                continue
            # Prefer visual OCR consensus; fallback to unconfirmed visual vote, then extra_info metadata
            sid = (
                self.sticker_tracker.get_best(vid, require_consensus=True)
                or self.sticker_tracker.get_best(vid, require_consensus=False)
                or self._extra_info_stickers.get(vid)
            )
            if sid and sid not in seen:
                seen.add(sid)
                sticker_ids.append(sid)
        sticker_ids.sort()
        out = VLAExtensionOutput(parking_result=ParkingResult(violating_sticker_ids=sticker_ids))
        logger.info(
            "VLA-T2 FINAL SUBMIT: %d violating vehicles -> sticker_ids=%s (cov=%d/%d, t=%.1fs)",
            len(self._violating_ids),
            sticker_ids,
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
        self._refresh_violations(static_vehicles)
        self._update_coverage_progress(ego_x, ego_y, msg.obstacles)
        self._consume_ocr_results()

        # Opportunistically inspect any violating vehicle currently in view of ANY camera (non-blocking)!
        if self._frame_count % self._ocr_interval == 0:
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)

        # Safety timeout fallback before 1000s total limit
        if self.state != VLAParkingPatrolState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAParkingPatrolState.SUBMIT_DONE

        # Phase 1: Brief standstill observation (0.35s) + initialize mandatory region coverage plan
        if self.state == VLAParkingPatrolState.INIT_OBSERVE:
            self._init_elapsed += dt_eff
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )
            if self._init_elapsed >= 0.35:
                self._init_coverage_plan(ego_x, ego_y)
                self._update_coverage_progress(ego_x, ego_y, msg.obstacles)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAParkingPatrolState.SUBMIT_DONE
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            return vc, self._submitted_output

        # Phase 2: Drive to next violating vehicle vantage OR region coverage waypoint
        if self.state == VLAParkingPatrolState.PATROL_DRIVE and self._active_goal_xy is not None and self._nav_path is not None:
            # Check if active vantage target was ALREADY confirmed opportunistically while driving!
            if self._active_mode == "vantage" and self._active_wp is not None and (
                self.sticker_tracker.is_confirmed(self._active_wp.target_id)
                or self.static_tracker.is_dynamic(self._active_wp.target_id)
            ):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAParkingPatrolState.SUBMIT_DONE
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

            # Check if active coverage waypoint is already reached/covered -> chain smoothly without stopping!
            if self._active_mode == "coverage" and self._active_cov_idx is not None:
                gx_c, gy_c = self._active_goal_xy
                if self._active_cov_idx in self._visited_coverage or math.hypot(gx_c - ego_x, gy_c - ego_y) <= 4.2:
                    self._visited_coverage.add(self._active_cov_idx)
                    if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                        self._submitted_output = self._finalize_submission()
                        self.state = VLAParkingPatrolState.SUBMIT_DONE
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
                self.state = VLAParkingPatrolState.INSPECT_HOLD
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

            # Cruise continuously through intermediate coverage waypoints; stop cleanly at vantage or final wp!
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

            # Distinguish dynamic moving traffic (yield patiently) vs stationary blocker (replan A* first!)
            dynamic_yield = lead is not None and lead.lead_speed >= 0.35 and not hard_block
            stationary_block = (hard_block or (lead is not None and lead.gap < 5.5 and lead.lead_speed < 0.35)) and abs(speed) < 0.30
            if stationary_block and not dynamic_yield:
                self._blocked_timer += dt_eff
                if self._blocked_timer >= 1.5 and self._replan_attempts < 2:
                    self._blocked_timer = 0.0
                    self._replan_attempts += 1
                    logger.info("VLA-T2 Blocked by stationary obstacle -> replanning (attempt %d)", self._replan_attempts)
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
                        self.state = VLAParkingPatrolState.SUBMIT_DONE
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

        # Phase 3: Brief steady hold at vantage point for crisp sticker OCR
        if self.state == VLAParkingPatrolState.INSPECT_HOLD and self._active_wp is not None:
            self._dwell_elapsed += dt_eff
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)
            lon_out = self.lon_ctrl.compute(
                ego_speed=speed,
                dt=dt_eff,
                force_hold=True,
                actual_gear=actual_gear,
                actual_throttle=actual_throttle,
                actual_brake=actual_brake,
            )

            if self.sticker_tracker.is_confirmed(self._active_wp.target_id) or self._dwell_elapsed >= self.max_inspect_dwell_s:
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAParkingPatrolState.SUBMIT_DONE
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )
            return VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear), None

        # Phase 4: Final stop & emit ParkingResult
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
    parser = argparse.ArgumentParser(description="Run VLA Task 2: Parking Area Violation Detection.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(VLAParkingViolationController(collect_crops_dir=args.collect_crops)).run()


if __name__ == "__main__":
    main()
