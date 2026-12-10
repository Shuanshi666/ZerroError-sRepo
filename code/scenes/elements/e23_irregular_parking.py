"""Scene 23: Irregular / Angled Bay Parking (异形车道泊车).

Approach the parking zone, identify an unoccupied angled/irregular parking slot,
and execute a smooth reverse parking maneuver with a 5 s standstill hold
using `core.parking.ParkingController` (`ParkingType.IRREGULAR`).
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    GearMode,
    ObstacleInfo,
    ObstacleType,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
)

from core import (  # noqa: E402
    BaseSceneController,
    CoreConfig,
    LateralController,
    LongitudinalController,
    OBB2D,
    ParkingController,
    ParkingSlot,
    ParkingType,
    ReferencePath,
    SingleVehicleRunner,
    build_reference_path,
    deg_to_rad,
    metacar_ori_z_to_yaw,
    extract_reference_path,
    find_lead_vehicle,
    find_vulnerable_road_users,
    infer_parking_slot_from_endpoint,
    match_ego_to_lane,
    obb_intersects,
    project_obstacles,
    world_to_ego,
)

logger = logging.getLogger(__name__)

_OCCUPIED_TOKENS = ("occupied", "restricted", "unavailable", "disabled", "no_parking", "false")
_NON_BLOCKING_TYPES = frozenset(
    {
        ObstacleType.PARKING_SLOT,
        ObstacleType.ROAD_MARK,
        ObstacleType.TRAFFIC_SIGN,
        ObstacleType.TRAFFIC_LIGHT,
        ObstacleType.SPEED_LIMIT_SIGN,
    }
)


def _select_available_slot(
    obstacles: list[ObstacleInfo],
    ego_x: float,
    ego_y: float,
    parking_type: ParkingType,
    max_search_dist: float = 30.0,
    end_point: object | None = None,
) -> ParkingSlot | None:
    """Find the target unoccupied PARKING_SLOT obstacle within range (preferring end_point if provided)."""
    candidates: list[tuple[float, ObstacleInfo]] = []
    ref_x = float(end_point.x) if end_point is not None else ego_x
    ref_y = float(end_point.y) if end_point is not None else ego_y
    for obs in obstacles:
        if obs.type != ObstacleType.PARKING_SLOT:
            continue
        info = (obs.extra_info or "").lower()
        if any(tok in info for tok in _OCCUPIED_TOKENS):
            continue
        dist_ego = math.hypot(obs.pos_x - ego_x, obs.pos_y - ego_y)
        if dist_ego <= max_search_dist:
            dist_ref = math.hypot(obs.pos_x - ref_x, obs.pos_y - ref_y)
            candidates.append((dist_ref, obs))

    candidates.sort(key=lambda item: item[0])
    for _, slot_obs in candidates:
        slot_yaw = metacar_ori_z_to_yaw(float(slot_obs.ori_z))
        slot_len = max(float(slot_obs.length), 5.2)
        slot_w = max(float(slot_obs.width), 2.5)
        slot_obb = OBB2D(slot_obs.pos_x, slot_obs.pos_y, slot_yaw, slot_len * 0.85, slot_w * 0.85)

        occupied = False
        for other in obstacles:
            if other.id == slot_obs.id or other.type in _NON_BLOCKING_TYPES:
                continue
            other_obb = OBB2D(
                other.pos_x,
                other.pos_y,
                metacar_ori_z_to_yaw(float(other.ori_z)),
                max(float(other.length), 0.6),
                max(float(other.width), 0.6),
            )
            if obb_intersects(slot_obb, other_obb):
                occupied = True
                break

        if not occupied:
            _, ey = world_to_ego(ego_x, ego_y, slot_obs.pos_x, slot_obs.pos_y, slot_yaw)
            entry_side = 1 if ey >= 0.0 else -1
            return ParkingSlot(
                center_x=float(slot_obs.pos_x),
                center_y=float(slot_obs.pos_y),
                center_z=float(slot_obs.pos_z),
                yaw_rad=slot_yaw,
                length=slot_len,
                width=slot_w,
                parking_type=parking_type,
                slope_rad=0.0,
                entry_side=entry_side,
            )

    return None


class IrregularParkingController(BaseSceneController):
    """Controller for Scene 23: angled/irregular bay parking with 5 s standstill hold."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        cfg.parking.approach_speed = 2.8
        cfg.parking.reverse_speed = 1.4
        cfg.parking.position_tol = 0.16
        cfg.parking.heading_tol_deg = 4.5
        cfg.parking.hold_duration_sec = 5.2
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.parking = ParkingController(self.config)
        self.ref_path: ReferencePath | None = None
        self._approach_lane_path: ReferencePath | None = None
        self._parking_active: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.lat.reset()
        self.lon.reset()
        self.parking = ParkingController(self.config)
        self._approach_lane_path = None
        self._parking_active = False

    def _refresh_path_if_needed(self, msg: SimCarMsg) -> None:
        if self.ref_path is not None and len(self.ref_path) >= 2:
            return
        candidate = extract_reference_path(msg, self.static_data)
        if len(candidate) >= 2:
            self.ref_path = candidate

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl:
        self._refresh_path_if_needed(msg)
        pose = msg.pose_gnss
        ego_x, ego_y, ego_z = float(pose.pos_x), float(pose.pos_y), float(pose.pos_z)
        ego_yaw = metacar_ori_z_to_yaw(float(pose.ori_z))
        speed = float(msg.main_vehicle.speed)

        if not self._parking_active:
            ep = msg.scene_status.end_point if msg.scene_status else None
            slot = _select_available_slot(
                msg.obstacles, ego_x, ego_y, ParkingType.IRREGULAR, max_search_dist=28.0, end_point=ep
            )
            if slot is None:
                slot = infer_parking_slot_from_endpoint(
                    ep, ego_x, ego_y, ego_yaw, msg.obstacles, ParkingType.IRREGULAR, max_trigger_dist=22.0
                )
            if slot is not None:
                roads = self.static_data.roads if self.static_data else None
                self.parking.start(ego_x, ego_y, ego_yaw, slot, ego_z=ego_z, roads=roads, obstacles=msg.obstacles)
                self._parking_active = True
                logger.info(
                    "Engaged IRREGULAR parking for slot (%.2f, %.2f), yaw=%.1f deg",
                    slot.center_x,
                    slot.center_y,
                    math.degrees(slot.yaw_rad),
                )

        if self._parking_active:
            return self.parking.step(ego_x, ego_y, ego_yaw, speed, dt=dt, obstacles=msg.obstacles)

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        # During pre-parking approach, prefer the matched driving lane centerline over static_data.route
        # (MetaCar's route can bend straight toward the off-road slot center, pulling ego toward the curb!)
        if self._approach_lane_path is None and lane_match is not None and len(lane_match.lane.path_points) >= 2:
            cand_lane = build_reference_path(lane_match.lane.path_points, spacing=0.5, smooth_passes=0)
            if len(cand_lane) >= 2 and cand_lane.total_length >= 10.0:
                self._approach_lane_path = cand_lane

        active_path = self._approach_lane_path if self._approach_lane_path is not None else self.ref_path
        if active_path is None or len(active_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.4, steering=0.0, gear=GearMode.DRIVE)

        ego_len = float(msg.main_vehicle.length) or self.config.vehicle.length
        proj = active_path.project(ego_x, ego_y, hint_index=self.lat._last_index)
        ego_s = proj.s
        _, _, _, _, _, slope_rad = active_path.sample_at_s(ego_s)

        projected = project_obstacles(msg.obstacles, active_path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        stop_dist = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.5) if vrus else None
        max_curv = active_path.max_abs_curvature_ahead(ego_s, ego_s + 16.0)

        lat_out = self.lat.compute(ego_x, ego_y, ego_yaw, speed, active_path, dt=dt, lane_match=lane_match)
        lon_out = self.lon.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=7.0,
            max_abs_curvature=max_curv,
            lead_distance=lead.gap if lead else None,
            lead_speed=lead.lead_speed if lead else None,
            stop_distance=stop_dist,
            slope_rad=slope_rad,
        )
        return VehicleControl(
            throttle=lon_out.throttle,
            brake=lon_out.brake,
            steering=lat_out.steering,
            gear=lon_out.gear,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    SingleVehicleRunner(IrregularParkingController()).run()


if __name__ == "__main__":
    main()
