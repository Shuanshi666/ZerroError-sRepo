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

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    ObstacleInfo,
    ParkingResult,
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
    obstacle_to_obb,
    plan_vla_grid_path,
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
        restricted_margin_m: float = 0.02,
        ocr_interval_frames: int = 2,
        max_inspect_dwell_s: float = 3.2,
        safety_submit_time_s: float = 920.0,
        collect_crops_dir: str | Path | None = None,
    ) -> None:
        super().__init__(config or _build_vla_patrol_config())
        self.lat_ctrl = LateralController(self.config.vehicle, self.config.lateral)
        self.lon_ctrl = RobustLongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.ocr = ocr or SignboardOCR(min_score=0.35, enhance_contrast=False)
        self.static_tracker = StaticVehicleTracker(speed_thresh_mps=0.25, disp_thresh_m=0.65, min_confirm_frames=2)
        self.sticker_tracker = StickerIDTracker(min_votes=2)
        self.collector = CropCollector(collect_crops_dir)

        self.normal_tolerance_m = normal_tolerance_m
        self.restricted_margin_m = restricted_margin_m
        self._ocr_interval = max(1, int(ocr_interval_frames))
        self.max_inspect_dwell_s = max_inspect_dwell_s
        self.safety_submit_time_s = safety_submit_time_s

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count: int = 0
        self._elapsed: float = 0.0
        self._init_elapsed: float = 0.0
        self._dwell_elapsed: float = 0.0
        self._blocked_timer: float = 0.0

        self._violating_ids: list[int] = []
        self._violating_obs_map: dict[int, ObstacleInfo] = {}
        self._extra_info_stickers: dict[int, str] = {}
        self._patrol_queue: list[InspectionWaypoint] = []
        self._active_wp: InspectionWaypoint | None = None
        self._nav_path: ReferencePath | None = None
        self._submitted_output: VLAExtensionOutput | None = None
        self._visited_targets: set[int] = set()

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.lat_ctrl.reset()
        self.lon_ctrl.reset()
        self.static_tracker.reset()
        self.sticker_tracker.reset()

        self.state = VLAParkingPatrolState.INIT_OBSERVE
        self._frame_count = 0
        self._elapsed = 0.0
        self._init_elapsed = 0.0
        self._dwell_elapsed = 0.0
        self._blocked_timer = 0.0
        self._violating_ids = []
        self._violating_obs_map = {}
        self._extra_info_stickers = {}
        self._patrol_queue = []
        self._active_wp = None
        self._nav_path = None
        self._submitted_output = None
        self._visited_targets = set()

        if isinstance(self.ocr, SignboardOCR):
            self.ocr.warm_up()

        vla_ext = static_data.vla_extension if static_data else None
        if vla_ext is not None:
            logger.info(
                "VLA-T2 Static: %d buildings, %d regions",
                len(vla_ext.buildings),
                len(vla_ext.regions),
            )

    def _refresh_violations(self, static_vehicles: list[ObstacleInfo]) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        regions = list(vla_ext.regions) if vla_ext else []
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
            if vid in obs_by_id:
                new_ids.append(vid)
                self._violating_obs_map[vid] = obs_by_id[vid]
                if viol.sticker_id:
                    norm = normalize_sticker_code(str(viol.sticker_id), preserve_hyphen=True)
                    if norm:
                        self._extra_info_stickers[vid] = norm
        self._violating_ids = sorted(set(new_ids))

    def _inspect_visible_targets(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw: float,
        msg: SimCarMsg,
        frames: list[CameraFrame],
    ) -> None:
        if not frames or not self._violating_ids:
            return
        cam_infos = list(msg.sensor.ego_rgb_cams) if (msg.sensor and msg.sensor.ego_rgb_cams) else []
        for vid in self._violating_ids:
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
            best = crops[0]
            if self.collector.enabled:
                self.collector.save_crop("t2_violators", vid, best.crop_bgr, tag=best.camera_id)

            found_ids: list[str] = []
            for sub in extract_badge_subcrops(best.crop_bgr)[:3]:
                found_ids.extend(extract_sticker_ids(sub, ocr=self.ocr, min_score=0.35, preserve_hyphen=True))
                if found_ids:
                    break
            if found_ids:
                confirmed = self.sticker_tracker.update(vid, found_ids, weight=max(0.5, best.quality_score))
                if confirmed:
                    logger.info(
                        "VLA-T2 Sticker confirmed: veh_id=%d -> sticker='%s' (cam=%s dist=%.1fm)",
                        vid,
                        confirmed,
                        best.camera_id,
                        best.distance_m,
                    )

    def _build_patrol_queue(self, ego_x: float, ego_y: float, msg: SimCarMsg) -> None:
        vla_ext = self.static_data.vla_extension if self.static_data else None
        buildings = list(vla_ext.buildings) if vla_ext else []
        regions = list(vla_ext.regions) if vla_ext else []

        wps: list[InspectionWaypoint] = []
        for vid in self._violating_ids:
            if self.sticker_tracker.is_confirmed(vid) or vid in self._visited_targets:
                continue
            obs = self._violating_obs_map.get(vid)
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
            if self.sticker_tracker.is_confirmed(wp.target_id) or wp.target_id in self._visited_targets:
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
            self.state = VLAParkingPatrolState.PATROL_DRIVE
            self._dwell_elapsed = 0.0
            self._blocked_timer = 0.0
            logger.info(
                "VLA-T2 Patrol -> veh_id=%d vantage=(%.2f, %.2f)",
                wp.target_id,
                wp.vantage_xy[0],
                wp.vantage_xy[1],
            )
            return True
        return False

    def _finalize_submission(self) -> VLAExtensionOutput:
        sticker_ids: list[str] = []
        seen: set[str] = set()
        for vid in self._violating_ids:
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
            "VLA-T2 FINAL SUBMIT: %d violating vehicles -> sticker_ids=%s (t=%.1fs)",
            len(self._violating_ids),
            sticker_ids,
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
        ego_len = float(msg.main_vehicle.length) if msg.main_vehicle.length > 0.5 else self.config.vehicle.length
        ego_w = float(msg.main_vehicle.width) if msg.main_vehicle.width > 0.5 else 2.18

        static_vehicles = self.static_tracker.update(msg.obstacles)
        self._refresh_violations(static_vehicles)

        # Opportunistically inspect any violating vehicle currently in view of ANY camera!
        if self._frame_count % self._ocr_interval == 0:
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)

        # Safety timeout fallback before 1000s total limit
        if self.state != VLAParkingPatrolState.SUBMIT_DONE and self._elapsed >= self.safety_submit_time_s:
            self._submitted_output = self._finalize_submission()
            self.state = VLAParkingPatrolState.SUBMIT_DONE

        # Phase 1: Brief standstill observation (0.35s) to reliably filter moving dynamic traffic
        if self.state == VLAParkingPatrolState.INIT_OBSERVE:
            self._init_elapsed += dt_eff
            lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
            if self._init_elapsed >= 0.35:
                self._build_patrol_queue(ego_x, ego_y, msg)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    # Zero violations or all already confirmed from initial cameras -> submit immediately!
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAParkingPatrolState.SUBMIT_DONE
            vc = VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear)
            return vc, self._submitted_output

        # Phase 2: Drive to next violating vehicle's camera vantage point
        if self.state == VLAParkingPatrolState.PATROL_DRIVE and self._active_wp is not None and self._nav_path is not None:
            if self.sticker_tracker.is_confirmed(self._active_wp.target_id):
                self._visited_targets.add(self._active_wp.target_id)
                if not self._select_next_waypoint(ego_x, ego_y, ego_yaw, msg):
                    self._submitted_output = self._finalize_submission()
                    self.state = VLAParkingPatrolState.SUBMIT_DONE
                    lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
                    return (
                        VehicleControl(throttle=0.0, brake=lon_out.brake, steering=0.0, gear=lon_out.gear),
                        self._submitted_output,
                    )

            gx, gy = self._active_wp.vantage_xy
            dist_goal = math.hypot(gx - ego_x, gy - ego_y)
            if dist_goal <= 1.8 and abs(speed) <= 0.35:
                self.state = VLAParkingPatrolState.INSPECT_HOLD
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
                        self.state = VLAParkingPatrolState.SUBMIT_DONE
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

        # Phase 3: Brief steady hold at vantage point for crisp sticker OCR
        if self.state == VLAParkingPatrolState.INSPECT_HOLD and self._active_wp is not None:
            self._dwell_elapsed += dt_eff
            self._inspect_visible_targets(ego_x, ego_y, ego_z, ego_yaw, msg, frames)
            lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)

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
        lon_out = self.lon_ctrl.compute(ego_speed=speed, dt=dt_eff, force_hold=True, actual_gear=actual_gear)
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
