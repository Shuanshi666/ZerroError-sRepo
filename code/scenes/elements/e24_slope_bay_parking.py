"""Scene 24: Slope Bay Parking (斜坡泊车).

15-degree slope parallel bay parking:
- Estimates road grade along the slot heading and enables gravity feedforward
  plus reinforced anti-rollback standstill braking during the 5 s hold.
- Reuses `core.parking.ParkingController` (`ParkingType.SLOPE_PARALLEL`).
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
    angle_diff,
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
    wrap_angle,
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


def _estimate_slot_slope_rad(
    slot_x: float,
    slot_y: float,
    slot_z: float,
    slot_yaw: float,
    ref_path: ReferencePath | None,
    ego_pitch_deg: float,
    ego_yaw_rad: float = 0.0,
    obstacles: list[ObstacleInfo] | None = None,
) -> float:
    """Estimate local longitudinal grade along slot heading (positive = uphill).

    Priority 1: 3D z-coordinates of parked vehicles flanking the exact bay (MetaCar's
    `static_data.route` often dilutes a 10 deg ramp into ~2.3 deg across flat+ramp points!).
    Priority 2: Live ego pitch `ori_y` (Unity wraps [0,360) with uphill negative).
    Priority 3: Reference path slope near the slot.
    """
    # 1) Direct local 3D grade from parked cars flanking the slot (exact +10.2 deg on 斜坡泊车!)
    if obstacles:
        ux, uy = math.cos(slot_yaw), math.sin(slot_yaw)
        num, den = 0.0, 0.0
        for obs in obstacles:
            if obs.type in _NON_BLOCKING_TYPES:
                continue
            dx = float(obs.pos_x) - slot_x
            dy = float(obs.pos_y) - slot_y
            dist = math.hypot(dx, dy)
            if 2.0 <= dist <= 16.0:
                ds = dx * ux + dy * uy
                if abs(ds) >= 2.0:
                    dz = float(obs.pos_z) - slot_z
                    num += ds * dz
                    den += ds * ds
        if den > 1.0:
            obs_slope = math.atan(num / den)
            if math.radians(3.5) < abs(obs_slope) <= math.radians(30.0):
                return obs_slope

    # 2) Live ego GNSS pitch (Unity ori_y: 349.8 deg = -10.2 deg -> +10.2 deg uphill)
    pitch_rad = -wrap_angle(deg_to_rad(ego_pitch_deg))
    if math.radians(3.5) < abs(pitch_rad) <= math.radians(30.0):
        align_ego = 1.0 if abs(angle_diff(slot_yaw, ego_yaw_rad)) <= math.pi * 0.5 else -1.0
        return align_ego * pitch_rad

    # 3) Reference path slope fallback (only when steep enough to reflect actual hill, not diluted flat+ramp)
    if ref_path is not None and len(ref_path) >= 2:
        proj = ref_path.project(slot_x, slot_y)
        _, _, _, path_heading, _, path_slope = ref_path.sample_at_s(proj.s)
        if abs(path_slope) > math.radians(3.5):
            align = 1.0 if abs(angle_diff(slot_yaw, path_heading)) <= math.pi * 0.5 else -1.0
            return align * path_slope

    # Default nominal 15-degree uphill grade for Scene 24
    return math.radians(15.0)


def _select_available_slope_slot(
    obstacles: list[ObstacleInfo],
    ego_x: float,
    ego_y: float,
    ego_pitch_deg: float,
    ego_yaw_rad: float,
    ref_path: ReferencePath | None,
    max_search_dist: float = 30.0,
    end_point: object | None = None,
) -> ParkingSlot | None:
    """Find the target unoccupied PARKING_SLOT obstacle and populate its slope grade."""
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
        slot_len = max(float(slot_obs.length), 5.8)
        slot_w = max(float(slot_obs.width), 2.4)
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
            slope_rad = _estimate_slot_slope_rad(
                float(slot_obs.pos_x),
                float(slot_obs.pos_y),
                float(slot_obs.pos_z),
                slot_yaw,
                ref_path,
                ego_pitch_deg,
                ego_yaw_rad=ego_yaw_rad,
                obstacles=obstacles,
            )
            return ParkingSlot(
                center_x=float(slot_obs.pos_x),
                center_y=float(slot_obs.pos_y),
                center_z=float(slot_obs.pos_z),
                yaw_rad=slot_yaw,
                length=slot_len,
                width=slot_w,
                parking_type=ParkingType.SLOPE_PARALLEL,
                slope_rad=slope_rad,
                entry_side=entry_side,
            )

    return None


class SlopeBayParkingController(BaseSceneController):
    """Controller for Scene 24: 15-degree slope parallel bay parking with anti-rollback."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        cfg = config or CoreConfig()
        # Strengthen gravity feedforward and standstill hold brake for 15-degree slope
        cfg.longitudinal.slope_throttle_gain = 0.15
        cfg.longitudinal.slope_brake_gain = 0.15
        cfg.longitudinal.hold_brake_flat = 0.52
        cfg.longitudinal.hold_brake_slope_extra = 0.40
        cfg.longitudinal.reverse_throttle_max = 0.55
        cfg.parking.approach_speed = 2.8
        cfg.parking.reverse_speed = 1.4
        cfg.parking.position_tol = 0.15
        cfg.parking.heading_tol_deg = 4.0
        cfg.parking.hold_duration_sec = 5.3
        super().__init__(cfg)

        self.lat = LateralController(self.config.vehicle, self.config.lateral)
        self.lon = LongitudinalController(self.config.vehicle, self.config.longitudinal)
        self.parking = ParkingController(self.config)
        self.ref_path: ReferencePath | None = None
        self._parking_active: bool = False

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        self.ref_path = extract_reference_path(None, static_data)
        self.lat.reset()
        self.lon.reset()
        self.parking = ParkingController(self.config)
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
        ego_pitch_deg = float(pose.ori_y)
        speed = float(msg.main_vehicle.speed)

        if not self._parking_active:
            ep = msg.scene_status.end_point if msg.scene_status else None
            slot = _select_available_slope_slot(
                msg.obstacles,
                ego_x,
                ego_y,
                ego_pitch_deg,
                ego_yaw,
                self.ref_path,
                max_search_dist=28.0,
                end_point=ep,
            )
            if slot is None and ep is not None:
                est_slope = _estimate_slot_slope_rad(
                    float(ep.x),
                    float(ep.y),
                    float(getattr(ep, "z", ego_z)),
                    ego_yaw,
                    self.ref_path,
                    ego_pitch_deg,
                    ego_yaw_rad=ego_yaw,
                    obstacles=msg.obstacles,
                )
                slot = infer_parking_slot_from_endpoint(
                    ep,
                    ego_x,
                    ego_y,
                    ego_yaw,
                    msg.obstacles,
                    ParkingType.SLOPE_PARALLEL,
                    slope_rad=est_slope,
                    max_trigger_dist=22.0,
                )
            if slot is not None:
                roads = self.static_data.roads if self.static_data else None
                self.parking.start(
                    ego_x,
                    ego_y,
                    ego_yaw,
                    slot,
                    ego_z=ego_z,
                    roads=roads,
                    obstacles=msg.obstacles,
                    approach_lon=self.lon,
                )
                self._parking_active = True
                ego_l_log = float(msg.main_vehicle.length) if (msg.main_vehicle and msg.main_vehicle.length) else self.config.vehicle.length
                ego_w_log = float(msg.main_vehicle.width) if (msg.main_vehicle and msg.main_vehicle.width) else self.config.vehicle.width
                logger.info(
                    "Engaged SLOPE_PARALLEL parking for slot (%.2f, %.2f), slope=%.1f deg, ego=(%.2fx%.2f)",
                    slot.center_x,
                    slot.center_y,
                    math.degrees(slot.slope_rad),
                    ego_l_log,
                    ego_w_log,
                )

        if self._parking_active:
            act_gear = msg.main_vehicle.gear if msg.main_vehicle else None
            ego_l_now = float(msg.main_vehicle.length) if (msg.main_vehicle and msg.main_vehicle.length) else None
            ego_w_now = float(msg.main_vehicle.width) if (msg.main_vehicle and msg.main_vehicle.width) else None
            return self.parking.step(
                ego_x,
                ego_y,
                ego_yaw,
                speed,
                dt=dt,
                obstacles=msg.obstacles,
                actual_gear=act_gear,
                ego_length=ego_l_now,
                ego_width=ego_w_now,
            )

        if self.ref_path is None or len(self.ref_path) < 2:
            return VehicleControl(throttle=0.0, brake=0.6, steering=0.0, gear=GearMode.DRIVE)

        ego_len = float(msg.main_vehicle.length) or self.config.vehicle.length
        proj = self.ref_path.project(ego_x, ego_y, hint_index=self.lat._last_index)
        ego_s = proj.s
        _, _, _, _, _, slope_rad = self.ref_path.sample_at_s(ego_s)
        if abs(slope_rad) < math.radians(1.0):
            pitch_w = -wrap_angle(deg_to_rad(ego_pitch_deg))
            if math.radians(2.0) < abs(pitch_w) <= math.radians(30.0):
                slope_rad = pitch_w

        roads = self.static_data.roads if self.static_data else []
        lane_match = match_ego_to_lane(ego_x, ego_y, roads, ego_yaw_rad=ego_yaw) if roads else None
        projected = project_obstacles(msg.obstacles, self.ref_path, ego_s, speed, ego_length=ego_len)
        lead = find_lead_vehicle(projected, speed, ego_length=ego_len, cfg=self.config.perception)
        vrus = find_vulnerable_road_users(projected, cfg=self.config.perception)

        stop_dist = max(0.0, vrus[0].rel_s - 0.5 * ego_len - 3.5) if vrus else None
        max_curv = self.ref_path.max_abs_curvature_ahead(ego_s, ego_s + 16.0)

        lat_out = self.lat.compute(ego_x, ego_y, ego_yaw, speed, self.ref_path, dt=dt, lane_match=lane_match)
        lon_out = self.lon.compute(
            ego_speed=speed,
            dt=dt,
            speed_limit_mps=6.5,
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
    SingleVehicleRunner(SlopeBayParkingController()).run()


if __name__ == "__main__":
    main()
