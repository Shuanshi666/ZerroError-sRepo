"""Perception utilities: obstacle Frenet projection, lead/gap checks, signs, and traffic lights."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Sequence

from metacar import (
    ObstacleInfo,
    ObstacleType,
    RoadInfo,
    SimCarMsg,
    TrafficLightGroupInfo,
    TrafficLightInfo,
    TrafficLightState,
)

from .config import CoreConfig, PerceptionConfig
from .geometry import angle_diff, metacar_ori_z_to_yaw, points_to_array
from .path_utils import ReferencePath

VEHICLE_OBSTACLE_TYPES = frozenset(
    {
        ObstacleType.CAR,
        ObstacleType.TRUCK,
        ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE,
        ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC,
    }
)

VULNERABLE_OBSTACLE_TYPES = frozenset(
    {
        ObstacleType.PEDESTRIAN,
        ObstacleType.BICYCLE,
        ObstacleType.RIDER,
        ObstacleType.BICYCLE_STATIC,
    }
)

STATIC_HAZARD_TYPES = frozenset(
    {
        ObstacleType.STATIC,
        ObstacleType.ROAD_OBSTACLE,
    }
)

_SPEED_LIMIT_RE = re.compile(r"(?:SpeedLimit\s*\|\s*|speed[_ ]?limit\D*)(\d+(?:\.\d+)?)", re.IGNORECASE)
logger = logging.getLogger(__name__)


@dataclass
class ProjectedObstacle:
    """Obstacle projected into the Frenet frame of the reference path."""

    obstacle: ObstacleInfo
    s: float  # arc length along path
    d: float  # signed lateral offset (positive = left)
    rel_s: float  # s - ego_s (positive = ahead)
    speed: float  # obstacle speed magnitude (m/s)
    lon_speed: float  # obstacle velocity projected onto path tangent (m/s)
    ttc: float  # time to collision (inf if not closing)
    is_vehicle: bool
    is_vulnerable: bool
    is_static_hazard: bool


@dataclass
class LeadVehicleInfo:
    """Nearest blocking vehicle or static obstacle ahead in the current lane."""

    obstacle: ObstacleInfo
    gap: float  # bumper-to-bumper longitudinal gap (meters)
    lead_speed: float  # m/s along path
    rel_speed: float  # ego_speed - lead_speed (positive = closing)
    ttc: float  # seconds (inf if not closing)


@dataclass
class LaneGapStatus:
    """Safety evaluation of an adjacent lane for lane change or overtake."""

    is_safe: bool
    front_gap: float  # meters to nearest vehicle ahead in target lane
    rear_gap: float  # meters to nearest vehicle behind in target lane
    min_ttc: float  # minimum TTC with adjacent-lane vehicles


@dataclass
class TrafficLightDecision:
    """Decision output from traffic light and intersection blockage evaluation."""

    should_stop: bool
    stop_distance: float | None  # distance to target stop point (0~3 m before stop line)
    light_state: TrafficLightState | None
    remaining_time: float | None
    reason: str
    light_id: str | None = None
    stop_line_s: float | None = None


def obstacle_world_velocity(
    obs: ObstacleInfo,
    ref_heading: float | None = None,
) -> tuple[float, float]:
    """Return obstacle (vx_world, vy_world), handling MetaCar vehicle-local velocity reporting.

    In MetaCar, moving vehicles often report body-local velocity (vel_x = forward speed, vel_y ~= 0)
    even when driving along -y or +y. If `vel_x` dominates and aligns poorly with `obs_yaw`,
    rotate `(vel_x, vel_y)` from vehicle frame into world xOy using `metacar_ori_z_to_yaw(obs.ori_z)`.
    """
    vx = float(obs.vel_x)
    vy = float(obs.vel_y)
    speed = math.hypot(vx, vy)
    if speed <= 0.15:
        return vx, vy

    obs_yaw = metacar_ori_z_to_yaw(float(obs.ori_z))
    # If world velocity already agrees closely with obs_yaw, keep it as-is (world-frame simulator / unit tests).
    vel_angle = math.atan2(vy, vx)
    if abs(angle_diff(vel_angle, obs_yaw)) <= math.radians(35.0):
        return vx, vy

    # Body-local heuristic: vel_x is forward speed (|vel_x| >> |vel_y|), while obs_yaw is not near 0/pi
    if abs(vx) > 0.7 * speed and abs(vy) < 0.45 * speed:
        # Also verify against ref_heading if provided
        vx_w = vx * math.cos(obs_yaw) - vy * math.sin(obs_yaw)
        vy_w = vx * math.sin(obs_yaw) + vy * math.cos(obs_yaw)
        if ref_heading is None:
            return vx_w, vy_w
        lon_raw = vx * math.cos(ref_heading) + vy * math.sin(ref_heading)
        lon_rot = vx_w * math.cos(ref_heading) + vy_w * math.sin(ref_heading)
        if abs(lon_rot) >= abs(lon_raw):
            return vx_w, vy_w
    return vx, vy


def is_overhead_gantry_obstacle(
    obs: ObstacleInfo,
    traffic_light_groups: Sequence[TrafficLightGroupInfo] | None = None,
) -> bool:
    """Return True if a STATIC obstacle is an overhead traffic-light gantry / cantilever pole.

    In MetaCar crossroad scenes, traffic-light gantries are also emitted inside `msg.obstacles`
    as `ObstacleType.STATIC` (`id=-1`) at the exact `(x, y)` of `TrafficLightInfo.position` with
    thin overhead bar dimensions such as `L=0.4, W=10.6` or `L=10.6, W=0.4`.
    """
    if obs.type != ObstacleType.STATIC:
        return False
    pos_z = float(getattr(obs, "pos_z", 0.0))
    if pos_z >= 2.3:
        return True
    obs_l = abs(float(getattr(obs, "length", 0.0)))
    obs_w = abs(float(getattr(obs, "width", 0.0)))
    if traffic_light_groups:
        ox, oy = float(obs.pos_x), float(obs.pos_y)
        for grp in traffic_light_groups:
            for lt in grp.traffic_lights or []:
                if math.hypot(ox - float(lt.position.x), oy - float(lt.position.y)) <= 2.5:
                    if int(obs.id) < 0 or max(obs_l, obs_w) >= 5.0 or min(obs_l, obs_w) <= 1.0:
                        return True
    return False


def project_obstacles(
    obstacles: Sequence[ObstacleInfo],
    path: ReferencePath,
    ego_s: float,
    ego_speed: float,
    ego_length: float = 4.8,
    traffic_light_groups: Sequence[TrafficLightGroupInfo] | None = None,
) -> list[ProjectedObstacle]:
    """Project obstacles onto the reference path Frenet frame."""
    if len(path) < 2:
        return []

    results: list[ProjectedObstacle] = []
    for obs in obstacles:
        proj = path.project(obs.pos_x, obs.pos_y)
        obs_s = proj.s
        # If obstacle lies beyond the end of the reference path, extrapolate longitudinal arc length
        # along the final path tangent instead of clamping it onto the endpoint (prevents false
        # near-zero bumper gaps to vehicles parked past the stop line).
        if proj.s >= path.total_length - 1e-3:
            extra_s = (
                (obs.pos_x - proj.proj_x) * math.cos(proj.heading)
                + (obs.pos_y - proj.proj_y) * math.sin(proj.heading)
            )
            if extra_s > 0.0:
                obs_s = proj.s + extra_s
        elif proj.s <= 1e-3:
            extra_s = (
                (obs.pos_x - proj.proj_x) * math.cos(proj.heading)
                + (obs.pos_y - proj.proj_y) * math.sin(proj.heading)
            )
            if extra_s < 0.0:
                obs_s = proj.s + extra_s

        rel_s = obs_s - ego_s
        speed = math.hypot(obs.vel_x, obs.vel_y)
        vx_w, vy_w = obstacle_world_velocity(obs, ref_heading=proj.heading)
        lon_speed = vx_w * math.cos(proj.heading) + vy_w * math.sin(proj.heading)

        bumper_gap = rel_s - 0.5 * (ego_length + max(obs.length, 0.5))
        closing_speed = ego_speed - lon_speed
        if bumper_gap > 0.0 and closing_speed > 0.1:
            ttc = bumper_gap / closing_speed
        elif bumper_gap <= 0.0 and rel_s > -0.5 * (ego_length + obs.length):
            ttc = 0.0
        else:
            ttc = float("inf")

        results.append(
            ProjectedObstacle(
                obstacle=obs,
                s=obs_s,
                d=proj.d,
                rel_s=rel_s,
                speed=speed,
                lon_speed=lon_speed,
                ttc=ttc,
                is_vehicle=obs.type in VEHICLE_OBSTACLE_TYPES,
                is_vulnerable=obs.type in VULNERABLE_OBSTACLE_TYPES,
                is_static_hazard=(
                    obs.type in STATIC_HAZARD_TYPES
                    and not is_overhead_gantry_obstacle(obs, traffic_light_groups)
                ),
            )
        )
    return results


def find_lead_vehicle(
    projected: Sequence[ProjectedObstacle],
    ego_speed: float,
    ego_length: float = 4.8,
    cfg: PerceptionConfig | None = None,
    lateral_margin: float | None = None,
) -> LeadVehicleInfo | None:
    """Find the closest blocking obstacle ahead in the same lane."""
    pcfg = cfg or CoreConfig().perception
    lat_lim = lateral_margin if lateral_margin is not None else pcfg.same_lane_lateral_margin

    best: LeadVehicleInfo | None = None
    for po in projected:
        if not (po.is_vehicle or po.is_static_hazard):
            continue
        if po.rel_s <= 0.0 or po.rel_s > pcfg.lead_vehicle_lookahead:
            continue
        obs = po.obstacle
        if (
            obs.type == ObstacleType.STATIC
            and int(obs.id) < 0
            and min(abs(float(obs.length)), abs(float(obs.width))) <= 0.85
            and max(abs(float(obs.length)), abs(float(obs.width))) >= 8.0
            and abs(po.d) > 2.2
        ):
            continue
        # Cap half-width contribution so wide roadside structures / overhead gantries
        # centered outside the lane cannot spill across into the ego driving corridor.
        half_obs_w = min(0.5 * max(obs.width, 0.5), 1.6)
        if abs(po.d) > lat_lim + half_obs_w * 0.5:
            continue
        gap = max(0.0, po.rel_s - 0.5 * (ego_length + max(obs.length, 0.5)))
        rel_speed = ego_speed - po.lon_speed
        ttc = gap / rel_speed if rel_speed > 0.1 else float("inf")
        if best is None or gap < best.gap:
            best = LeadVehicleInfo(
                obstacle=po.obstacle,
                gap=gap,
                lead_speed=max(0.0, po.lon_speed),
                rel_speed=rel_speed,
                ttc=ttc,
            )
    return best


def find_vulnerable_road_users(
    projected: Sequence[ProjectedObstacle],
    cfg: PerceptionConfig | None = None,
) -> list[ProjectedObstacle]:
    """Return pedestrians/cyclists/riders ahead within the safety corridor, sorted by rel_s."""
    pcfg = cfg or CoreConfig().perception
    vrus = [
        po
        for po in projected
        if po.is_vulnerable
        and -1.0 <= po.rel_s <= pcfg.pedestrian_lookahead
        and abs(po.d) <= pcfg.pedestrian_lateral_margin
    ]
    vrus.sort(key=lambda x: x.rel_s)
    return vrus


def check_adjacent_lane_gap(
    projected: Sequence[ProjectedObstacle],
    direction: int,
    ego_speed: float,
    lane_width: float = 3.5,
    ego_length: float = 4.8,
    cfg: PerceptionConfig | None = None,
) -> LaneGapStatus:
    """Check whether adjacent lane (+1 = left, -1 = right) has a safe gap for lane change."""
    pcfg = cfg or CoreConfig().perception
    sign = 1.0 if direction >= 0 else -1.0
    target_d_center = sign * lane_width
    half_band = 0.55 * lane_width

    front_gap = float("inf")
    rear_gap = float("inf")
    min_ttc = float("inf")

    for po in projected:
        if not (po.is_vehicle or po.is_vulnerable or po.is_static_hazard):
            continue
        if abs(po.d - target_d_center) > half_band:
            continue

        half_sum = 0.5 * (ego_length + max(po.obstacle.length, 1.0))
        if po.rel_s >= 0.0:
            gap = po.rel_s - half_sum
            front_gap = min(front_gap, gap)
            closing = ego_speed - po.lon_speed
            if gap <= 0.0:
                min_ttc = 0.0
            elif closing > 0.1:
                min_ttc = min(min_ttc, gap / closing)
        else:
            gap = (-po.rel_s) - half_sum
            rear_gap = min(rear_gap, gap)
            closing = po.lon_speed - ego_speed
            if gap <= 0.0:
                min_ttc = 0.0
            elif closing > 0.1:
                min_ttc = min(min_ttc, gap / closing)

    is_safe = (
        front_gap >= pcfg.lane_change_front_gap
        and rear_gap >= pcfg.lane_change_rear_gap
        and min_ttc >= pcfg.lane_change_ttc_min
    )
    return LaneGapStatus(
        is_safe=is_safe,
        front_gap=front_gap,
        rear_gap=rear_gap,
        min_ttc=min_ttc,
    )


def parse_speed_limit_text(extra_info: str | None) -> float | None:
    """Parse speed limit in km/h from an obstacle's `extra_info` string (e.g. 'SpeedLimit|30')."""
    if not extra_info:
        return None
    m = _SPEED_LIMIT_RE.search(extra_info)
    if m:
        val = float(m.group(1))
        if 5.0 <= val <= 150.0:
            return val
    # Fallback: plain integer string if extra_info is just e.g. "30"
    stripped = extra_info.strip()
    if stripped.isdigit():
        val = float(stripped)
        if 5.0 <= val <= 150.0:
            return val
    return None


def parse_speed_limit_signs(
    obstacles: Sequence[ObstacleInfo],
    path: ReferencePath | None = None,
    ego_s: float = 0.0,
    lookahead: float = 80.0,
    lookbehind: float = 20.0,
) -> float | None:
    """Extract the most relevant upcoming/active speed limit in m/s from scene obstacles."""
    best_kmh: float | None = None
    best_score = float("inf")

    for obs in obstacles:
        if obs.type not in (ObstacleType.SPEED_LIMIT_SIGN, ObstacleType.TRAFFIC_SIGN):
            continue
        kmh = parse_speed_limit_text(obs.extra_info)
        if kmh is None:
            continue

        if path is not None and len(path) >= 2:
            proj = path.project(obs.pos_x, obs.pos_y)
            rel_s = proj.s - ego_s
            if rel_s < -lookbehind or rel_s > lookahead:
                continue
            score = abs(rel_s)
        else:
            score = 0.0

        if score < best_score:
            best_score = score
            best_kmh = kmh

    return (best_kmh / 3.6) if best_kmh is not None else None


def _get_light_state_for_intent(
    light: TrafficLightInfo,
    turn_intent: str,
    circular_fallback: bool = False,
) -> tuple[TrafficLightState, float]:
    """Extract effective (state, remaining_time) for the requested turn intent.

    MetaCar's `TrafficLightState` only defines RED(1)/GREEN(2)/YELLOW(3) with no OFF/UNKNOWN
    value. On intersections with full-disc (circular) signals, `straight_state` drives the main
    signal while unused `left_state` / `right_state` often remain RED with `remaining_time <= 0`
    while `straight_remaining_time` is actively positive (`> 0.8 s`). Dedicated arrow lights
    count down to `0` together with the straight phase and MUST NOT be mistaken for circular lights.
    """
    intent = turn_intent.lower()
    str_rem = float(light.straight_remaining_time)
    if intent == "left":
        dir_rem = float(light.left_remaining_time)
        if light.left_state == TrafficLightState.GREEN:
            return light.left_state, dir_rem
        inactive_arrow = dir_rem < 0.0 or (dir_rem <= 0.0 and str_rem > 0.8)
        if inactive_arrow or circular_fallback:
            return light.straight_state, str_rem
        return light.left_state, dir_rem
    if intent == "right":
        dir_rem = float(light.right_remaining_time)
        if light.right_state == TrafficLightState.GREEN:
            return light.right_state, dir_rem
        inactive_arrow = dir_rem < 0.0 or (dir_rem <= 0.0 and str_rem > 0.8)
        if inactive_arrow or circular_fallback:
            return light.straight_state, str_rem
        return light.right_state, dir_rem
    return light.straight_state, str_rem


def _normalize_road_id(road_id: str | None) -> str:
    if not road_id:
        return ""
    s = str(road_id).strip().lower()
    if s.startswith("road_"):
        return s[5:]
    return s


def _road_id_matches(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return str(a) == str(b) or _normalize_road_id(a) == _normalize_road_id(b)


def _road_heading(road: RoadInfo, ref_heading: float | None = None) -> float | None:
    """Estimate travel direction (rad, CCW from +x) of a RoadInfo.

    When `ref_heading` is provided and the road has multiple lanes, prefers the lane whose
    heading best aligns with `ref_heading` (avoids opposite-lane mismatch on bidirectional roads).
    """
    lane_headings: list[float] = []
    if road.lanes:
        for lane in road.lanes:
            if len(lane.path_points) >= 2:
                p0 = lane.path_points[0]
                p1 = lane.path_points[-1]
                if math.hypot(p1.x - p0.x, p1.y - p0.y) > 0.5:
                    lane_headings.append(math.atan2(p1.y - p0.y, p1.x - p0.x))
    if lane_headings:
        if ref_heading is not None:
            return max(lane_headings, key=lambda h: math.cos(h - ref_heading))
        return lane_headings[0]
    dx = float(road.end_pos.x - road.begin_pos.x)
    dy = float(road.end_pos.y - road.begin_pos.y)
    if math.hypot(dx, dy) > 0.5:
        return math.atan2(dy, dx)
    return None


def _road_exit_point(road: RoadInfo, ref_heading: float | None = None) -> tuple[float, float] | None:
    """Return the intersection-entry (downstream) endpoint of a RoadInfo."""
    best_pt: tuple[float, float] | None = None
    best_cos = -2.0
    if road.lanes:
        for lane in road.lanes:
            if len(lane.path_points) >= 2:
                p0 = lane.path_points[0]
                p1 = lane.path_points[-1]
                if math.hypot(p1.x - p0.x, p1.y - p0.y) > 0.5:
                    h = math.atan2(p1.y - p0.y, p1.x - p0.x)
                    c = math.cos(h - ref_heading) if ref_heading is not None else 1.0
                    if c > best_cos:
                        best_cos = c
                        best_pt = (float(p1.x), float(p1.y))
    if best_pt is not None and (ref_heading is None or best_cos > 0.35):
        return best_pt
    dx = float(road.end_pos.x - road.begin_pos.x)
    dy = float(road.end_pos.y - road.begin_pos.y)
    if math.hypot(dx, dy) > 0.5:
        h = math.atan2(dy, dx)
        if ref_heading is None or math.cos(h - ref_heading) > 0.35:
            return (float(road.end_pos.x), float(road.end_pos.y))
    return None


def _build_light_clusters(
    traffic_light_groups: Sequence[TrafficLightGroupInfo],
    cluster_dist_m: float = 65.0,
) -> list[tuple[str, tuple[float, float], float, list[TrafficLightInfo]]]:
    """Cluster all traffic lights across all groups within `cluster_dist_m` into intersections.

    Handles both MetaCar schemas:
    - 1 `TrafficLightGroupInfo` containing 4 corner lights, OR
    - 4 separate `TrafficLightGroupInfo` objects with 1 light each (where per-group radius would be 0).
    Returns `[(cluster_key, centroid_xy, max_radius_m, lights), ...]`.
    """
    all_lights: list[tuple[str, TrafficLightInfo]] = []
    for grp in traffic_light_groups:
        gid = str(getattr(grp, "id", "") or "")
        for lt in (grp.traffic_lights or []):
            all_lights.append((gid, lt))
    if not all_lights:
        return []

    raw_clusters: list[list[tuple[str, TrafficLightInfo]]] = []
    for item in all_lights:
        _, lt = item
        lx, ly = float(lt.position.x), float(lt.position.y)
        placed = False
        for cl in raw_clusters:
            # Check distance to existing cluster members
            if any(math.hypot(lx - float(o.position.x), ly - float(o.position.y)) <= cluster_dist_m for _, o in cl):
                cl.append(item)
                placed = True
                break
        if not placed:
            raw_clusters.append([item])

    result: list[tuple[str, tuple[float, float], float, list[TrafficLightInfo]]] = []
    for cl in raw_clusters:
        lights = [lt for _, lt in cl]
        cx = sum(float(lt.position.x) for lt in lights) / len(lights)
        cy = sum(float(lt.position.y) for lt in lights) / len(lights)
        radius = max(math.hypot(float(lt.position.x) - cx, float(lt.position.y) - cy) for lt in lights)
        gids = sorted({gid for gid, _ in cl if gid})
        if len(gids) == 1:
            key = f"id:{gids[0]}"
        else:
            key = f"xy:{int(round(cx / 30.0))}:{int(round(cy / 30.0))}"
        result.append((key, (cx, cy), radius, lights))
    return result


def _approach_heading_before_point(path: ReferencePath, px: float, py: float, ego_s: float | None = None) -> tuple[float, float]:
    """Estimate approach heading entering an intersection centered near `(px, py)`.

    Samples ~20 m upstream of the intersection center along `path` so left/right turning paths
    still yield the straight approach vector before the turn begins.
    """
    c_proj = path.project(px, py)
    s_pre = max(0.0, c_proj.s - 20.0)
    if ego_s is not None and ego_s < c_proj.s - 3.0:
        s_pre = max(s_pre, min(ego_s, c_proj.s - 10.0))
    _, _, _, h_app, _, _ = path.sample_at_s(s_pre)
    return h_app, c_proj.s


def _mirror_if_far_side(
    px: float,
    py: float,
    path: ReferencePath,
    group_centroid: tuple[float, float] | None,
    group_radius: float,
    ego_s: float | None,
) -> tuple[float, float]:
    """If `(px, py)` lies on the FAR side of an intersection cluster (`along > 5 m`), mirror to near side."""
    if group_centroid is None or group_radius < 10.0:
        return px, py
    gx, gy = group_centroid
    h_app, _ = _approach_heading_before_point(path, gx, gy, ego_s=ego_s)
    ux, uy = math.cos(h_app), math.sin(h_app)
    along = (px - gx) * ux + (py - gy) * uy
    if along > 5.0:
        return gx - along * ux, gy - along * uy
    return px, py


def _estimate_stop_line_info(
    light: TrafficLightInfo,
    path: ReferencePath,
    roads: Sequence[RoadInfo] | None,
    group_centroid: tuple[float, float] | None = None,
    group_radius: float = 0.0,
    ego_s: float | None = None,
) -> tuple[float, float, float | None, bool]:
    """Return `(stop_line_s, lateral_distance_to_path, road_heading_rad | None, cross_or_opposite_pole)`.

    Handles MetaCar crossroads where traffic light poles sit on the FAR-RIGHT corner of a ~40 m
    intersection box (whether grouped in 1 group or 4 separate groups) and `road.stop_line` may be
    empty or placed on the far side:
    1. Use `road.stop_line` if non-empty (mirroring to near side if placed past intersection center).
    2. Else if matched `road` aligns with `path` and terminates at/before the pole, use road exit point.
    3. Else if part of a multi-corner intersection cluster (`group_radius >= 10 m`), mirror far-side
       poles across the intersection centroid to recover the true NEAR-SIDE stop line and reject
       opposite-direction or cross-street corner poles.
    4. Fallback: project `light.position` directly onto `path`.
    """
    light_proj = path.project(light.position.x, light.position.y)
    ref_h = light_proj.heading
    if group_centroid is not None and group_radius >= 10.0:
        ref_h, _ = _approach_heading_before_point(path, group_centroid[0], group_centroid[1], ego_s=ego_s)

    road_hdg: float | None = None
    matched_road: RoadInfo | None = None
    if roads:
        for road in roads:
            if _road_id_matches(road.id, light.road_id):
                matched_road = road
                road_hdg = _road_heading(road, ref_heading=ref_h)
                if road.stop_line and len(road.stop_line) >= 1:
                    pts = points_to_array(road.stop_line)
                    cx = float(pts[:, 0].mean())
                    cy = float(pts[:, 1].mean())
                    # Reject cross/opposite road's stop_line if road_hdg clearly disagrees with approach
                    is_wrong_dir = (
                        group_centroid is not None
                        and group_radius >= 10.0
                        and road_hdg is not None
                        and math.cos(road_hdg - ref_h) <= 0.45
                    )
                    if not is_wrong_dir:
                        cx, cy = _mirror_if_far_side(cx, cy, path, group_centroid, group_radius, ego_s)
                    proj = path.project(cx, cy)
                    return proj.s, proj.distance, road_hdg, is_wrong_dir
                break

    # Case 2: Matched road exists with empty stop_line; use its intersection-entry endpoint
    # when that endpoint aligns with our approach and lies at/before the traffic light pole.
    if matched_road is not None:
        exit_pt = _road_exit_point(matched_road, ref_heading=ref_h)
        if exit_pt is not None:
            ex_x, ex_y = _mirror_if_far_side(exit_pt[0], exit_pt[1], path, group_centroid, group_radius, ego_s)
            end_proj = path.project(ex_x, ex_y)
            _, _, _, path_h_end, _, _ = path.sample_at_s(end_proj.s)
            end_aligned = road_hdg is None or math.cos(road_hdg - path_h_end) > 0.45
            if end_aligned and end_proj.distance <= 8.5 and end_proj.s <= light_proj.s + 3.0:
                return end_proj.s, end_proj.distance, road_hdg, False

    # Case 3: Multi-corner intersection cluster (e.g. 4 far-side poles around a ~40 m crossroad)
    if group_centroid is not None and group_radius >= 10.0:
        gx, gy = group_centroid
        h_app, _ = _approach_heading_before_point(path, gx, gy, ego_s=ego_s)
        ux, uy = math.cos(h_app), math.sin(h_app)
        # Right-hand unit vector relative to approach heading
        rx, ry = math.sin(h_app), -math.cos(h_app)
        dx = float(light.position.x) - gx
        dy = float(light.position.y) - gy
        along = dx * ux + dy * uy
        lat_right = dx * rx + dy * ry

        # If road_hdg explicitly confirms this road aligns with our approach and the pole
        # sits on the near-right corner (along <= -5 m, |lat_right| small), use the pole directly.
        if road_hdg is not None and math.cos(road_hdg - h_app) > 0.45 and along <= -5.0:
            if abs(lat_right) <= max(12.0, 0.85 * abs(along)):
                return light_proj.s, light_proj.distance, road_hdg, False
        # Opposite-direction far pole (along < 5 m) or cross-street pole (|lat_right| > 0.85 * along)
        if along < 5.0 or abs(lat_right) > max(12.0, 0.85 * along) or lat_right < -4.0:
            return light_proj.s, light_proj.distance, road_hdg, True

        # Far-side pole governing our approach: mirror across intersection centroid to near-side stop line
        near_x = gx - along * ux
        near_y = gy - along * uy
        near_proj = path.project(near_x, near_y)
        return near_proj.s, near_proj.distance, road_hdg, False

    # Case 4: Fallback — project traffic light position directly onto path
    return light_proj.s, light_proj.distance, road_hdg, False


def _estimate_stop_line_s(
    light: TrafficLightInfo,
    path: ReferencePath,
    roads: Sequence[RoadInfo] | None,
) -> float:
    """Compute arc-length s of the stop line associated with a traffic light."""
    sl_s, _, _, _ = _estimate_stop_line_info(light, path, roads)
    return sl_s


def check_green_light_intersection_blockage(
    projected_obstacles: Sequence[ProjectedObstacle],
    stop_line_s: float,
    cfg: PerceptionConfig | None = None,
    path: ReferencePath | None = None,
) -> bool:
    """Detect whether stationary/queued vehicles block the intersection beyond a green light.

    Per competition rule ("绿灯禁入" / green-light-no-entry), if traffic ahead inside the
    intersection is stopped and there is not enough space to clear the intersection,
    the ego vehicle must wait behind the stop line even on GREEN.
    """
    pcfg = cfg or CoreConfig().perception
    for po in projected_obstacles:
        if not (po.is_vehicle or po.is_static_hazard):
            continue
        if abs(po.d) > pcfg.same_lane_lateral_margin + 0.5:
            continue
        # Ignore oncoming or perpendicular vehicles when path heading is available (only same-direction queue blocks exit)
        if path is not None and po.is_vehicle and not po.is_static_hazard:
            _, _, _, path_h, _, _ = path.sample_at_s(min(max(po.s, 0.0), path.total_length))
            obs_yaw = metacar_ori_z_to_yaw(float(po.obstacle.ori_z))
            if abs(angle_diff(obs_yaw, path_h)) > math.radians(65.0):
                continue
        # Vehicle inside intersection zone beyond stop line
        dist_beyond_line = po.s - stop_line_s - 0.5 * max(po.obstacle.length, 4.0)
        if 0.0 <= dist_beyond_line <= pcfg.green_blockage_check_dist:
            if po.speed <= pcfg.green_blockage_speed_thresh and dist_beyond_line < pcfg.green_blockage_min_gap:
                return True
    return False


def _select_relevant_lights(
    traffic_light_groups: Sequence[TrafficLightGroupInfo],
    path: ReferencePath,
    ego_s: float,
    roads: Sequence[RoadInfo] | None,
    current_road_id: str | None,
    ignored_group_keys: set[str] | None = None,
    ignored_centroids: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[TrafficLightInfo], float, str | None, tuple[float, float] | None]:
    """Select the upcoming traffic light(s) governing ego's approach road.

    Strictly prioritizes lights whose `road_id` matches `current_road_id`. When no exact road_id
    match exists (e.g. ego is on a predecessor road or `roads` is absent), filters candidates by
    intersection-box geometry, lateral proximity, and forward road-direction alignment so
    cross-street, opposite-direction, or exit-side red lights are never mistakenly chosen.
    """
    exact_matches: list[tuple[float, TrafficLightInfo, str, tuple[float, float] | None]] = []
    aligned_matches: list[tuple[float, TrafficLightInfo, str, tuple[float, float] | None]] = []
    fallback_matches: list[tuple[float, TrafficLightInfo, str, tuple[float, float] | None]] = []

    for gkey, gcentroid, gradius, cluster_lights in _build_light_clusters(traffic_light_groups):
        if ignored_group_keys and gkey in ignored_group_keys:
            continue
        if ignored_centroids and gcentroid is not None:
            if any(math.hypot(gcentroid[0] - cx, gcentroid[1] - cy) <= 45.0 for cx, cy in ignored_centroids):
                continue

        for light in cluster_lights:
            sl_s, lat_d, road_hdg, is_cross_or_opp = _estimate_stop_line_info(
                light,
                path,
                roads,
                group_centroid=gcentroid,
                group_radius=gradius,
                ego_s=ego_s,
            )
            if sl_s < ego_s - 0.5 or sl_s > ego_s + 80.0:
                continue

            if _road_id_matches(current_road_id, light.road_id) and not is_cross_or_opp:
                exact_matches.append((sl_s, light, gkey, gcentroid))
                continue

            if is_cross_or_opp or sl_s > ego_s + 70.0:
                continue

            _, _, _, path_h, _, _ = path.sample_at_s(sl_s)
            heading_ok = road_hdg is None or math.cos(road_hdg - path_h) > 0.45
            if heading_ok and lat_d <= 8.5:
                aligned_matches.append((sl_s, light, gkey, gcentroid))
            elif road_hdg is None and lat_d <= 12.0:
                fallback_matches.append((sl_s, light, gkey, gcentroid))

    chosen_pool = exact_matches or aligned_matches or fallback_matches
    if not chosen_pool:
        return [], float("inf"), None, None

    chosen_pool.sort(key=lambda item: item[0])
    best_s, _, best_gkey, best_gcentroid = chosen_pool[0]
    # Keep all lights belonging to the same stop line / road (e.g. separate left/straight/right heads)
    same_line_lights = [lt for s_val, lt, _, _ in chosen_pool if abs(s_val - best_s) <= 2.5]
    return same_line_lights, best_s, best_gkey, best_gcentroid


def evaluate_traffic_light(
    traffic_light_groups: Sequence[TrafficLightGroupInfo],
    path: ReferencePath,
    ego_s: float,
    ego_speed: float,
    projected_obstacles: Sequence[ProjectedObstacle] | None = None,
    roads: Sequence[RoadInfo] | None = None,
    current_road_id: str | None = None,
    turn_intent: str = "straight",
    ego_length: float = 4.8,
    cfg: PerceptionConfig | None = None,
    circular_fallback: bool = False,
    ignored_group_keys: set[str] | None = None,
    ignored_centroids: Sequence[tuple[float, float]] | None = None,
) -> TrafficLightDecision:
    """Match the relevant upcoming traffic light and determine stop distance & reason."""
    pcfg = cfg or CoreConfig().perception
    if len(path) < 2 or not traffic_light_groups:
        return TrafficLightDecision(
            should_stop=False,
            stop_distance=None,
            light_state=None,
            remaining_time=None,
            reason="no_traffic_light",
        )

    matched_lights, best_stop_line_s, _, _ = _select_relevant_lights(
        traffic_light_groups,
        path,
        ego_s,
        roads,
        current_road_id,
        ignored_group_keys=ignored_group_keys,
        ignored_centroids=ignored_centroids,
    )
    if not matched_lights:
        return TrafficLightDecision(
            should_stop=False,
            stop_distance=None,
            light_state=None,
            remaining_time=None,
            reason="no_upcoming_light",
        )

    # If multiple signal heads share this stop line, prefer any head showing GREEN for our turn_intent
    best_light = matched_lights[0]
    state, rem_time = _get_light_state_for_intent(best_light, turn_intent, circular_fallback=circular_fallback)
    for cand in matched_lights[1:]:
        cand_state, cand_rem = _get_light_state_for_intent(cand, turn_intent, circular_fallback=circular_fallback)
        if cand_state == TrafficLightState.GREEN and state != TrafficLightState.GREEN:
            best_light = cand
            state, rem_time = cand_state, cand_rem
            break

    # Front bumper distance to stop line
    front_bumper_s = ego_s + 0.5 * ego_length
    dist_to_line = best_stop_line_s - front_bumper_s
    # Target stopping point strictly inside [0, 3 m] before stop line
    target_stop_dist = max(0.0, dist_to_line - pcfg.red_light_stop_target_dist)

    if state == TrafficLightState.RED:
        return TrafficLightDecision(
            should_stop=True,
            stop_distance=target_stop_dist,
            light_state=state,
            remaining_time=rem_time,
            reason="red_light",
            light_id=best_light.id,
            stop_line_s=best_stop_line_s,
        )

    if state == TrafficLightState.YELLOW:
        # Stop for yellow if we can comfortably stop before the line
        min_stop_dist = (ego_speed * ego_speed) / (2.0 * 3.0)
        if dist_to_line >= min_stop_dist or rem_time <= pcfg.yellow_stop_time_threshold:
            return TrafficLightDecision(
                should_stop=True,
                stop_distance=target_stop_dist,
                light_state=state,
                remaining_time=rem_time,
                reason="yellow_light",
                light_id=best_light.id,
                stop_line_s=best_stop_line_s,
            )

    if state == TrafficLightState.GREEN and projected_obstacles is not None:
        if check_green_light_intersection_blockage(projected_obstacles, best_stop_line_s, pcfg, path=path):
            return TrafficLightDecision(
                should_stop=True,
                stop_distance=target_stop_dist,
                light_state=state,
                remaining_time=rem_time,
                reason="green_intersection_blocked",
                light_id=best_light.id,
                stop_line_s=best_stop_line_s,
            )

    return TrafficLightDecision(
        should_stop=False,
        stop_distance=None,
        light_state=state,
        remaining_time=rem_time,
        reason="green_clear",
        light_id=best_light.id,
        stop_line_s=best_stop_line_s,
    )


class TrafficLightMonitor:
    """Stateful wrapper over `evaluate_traffic_light` with circular-light detection & intersection clearing.

    Key guarantees:
    1. Strictly obeys dedicated left/right arrow lights (actively ticking countdowns are NEVER
       bypassed as circular green, even when `dir_rem == straight_rem` right before phase switch!).
    2. Still supports full-disc circular signals where unused `left_state` / `right_state` stay
       inactive (`remaining_time <= 0` while `straight_remaining_time > 0.8`, or completely frozen
       while `straight_remaining_time` ticks down).
    3. Tracks each approached intersection's entry stop line in world coordinates: once the ego
       vehicle's front bumper crosses that stop line into the intersection, that intersection group
       is marked cleared so the car NEVER stops under a far-side or exit-side (2nd) traffic light.
       With `only_first_light=True` (for single-intersection scenes), all subsequent lights are
       permanently ignored after clearing the first entry stop line.
    """

    def __init__(self, allow_synced_circular: bool = False, only_first_light: bool = False) -> None:
        self.allow_synced_circular = allow_synced_circular
        self.only_first_light = only_first_light
        self._history: dict[tuple[str, str], dict[str, float | TrafficLightState | bool]] = {}
        self._cleared_groups: set[str] = set()
        self._cleared_centroids: list[tuple[float, float]] = []
        self._first_light_cleared: bool = False
        # World-frame latch for the currently approached entry stop line:
        # (group_key, centroid_xy | None, sl_x, sl_y, approach_ux, approach_uy)
        self._locked_entry: tuple[str, tuple[float, float] | None, float, float, float, float] | None = None

    def reset(self) -> None:
        self._history.clear()
        self._cleared_groups.clear()
        self._cleared_centroids.clear()
        self._first_light_cleared = False
        self._locked_entry = None

    def _detect_circular(
        self,
        light: TrafficLightInfo,
        turn_intent: str,
        dt: float,
    ) -> bool:
        intent = turn_intent.lower()
        if intent not in ("left", "right"):
            return False

        dir_state = light.left_state if intent == "left" else light.right_state
        dir_rem = float(light.left_remaining_time if intent == "left" else light.right_remaining_time)
        str_state = light.straight_state
        str_rem = float(light.straight_remaining_time)

        if dir_state == TrafficLightState.GREEN:
            return False
        if dir_rem < 0.0 or (dir_rem <= 0.0 and str_rem > 0.8):
            return True

        key = (str(light.id), intent)
        rec = self._history.get(key)
        if rec is None:
            self._history[key] = {
                "init_dir_rem": dir_rem,
                "init_str_rem": str_rem,
                "elapsed": 0.0,
                "ever_non_red": dir_state != TrafficLightState.RED,
                "dir_ticked": False,
                "str_ticked": False,
            }
            return False

        rec["elapsed"] = float(rec["elapsed"]) + max(dt, 1e-3)
        if dir_state != TrafficLightState.RED:
            rec["ever_non_red"] = True
        if abs(dir_rem - float(rec["init_dir_rem"])) >= 0.05:
            rec["dir_ticked"] = True
        if abs(str_rem - float(rec["init_str_rem"])) >= 0.05:
            rec["str_ticked"] = True

        # Only treat as circular if directional timer is completely frozen for >= 0.8 s
        # while the straight timer is actively ticking down on GREEN.
        # Actively ticking directional arrows (even with dir_rem == str_rem) are ALWAYS obeyed!
        if (
            float(rec["elapsed"]) >= 0.8
            and not bool(rec["dir_ticked"])
            and bool(rec["str_ticked"])
            and not bool(rec["ever_non_red"])
            and str_state == TrafficLightState.GREEN
        ):
            return True

        return False

    def _check_entry_cleared(
        self,
        path: ReferencePath,
        ego_s: float,
        ego_length: float,
    ) -> None:
        """Check whether ego's front bumper has crossed the latched entry stop line (or begun turning inside intersection)."""
        if self._locked_entry is None or len(path) < 2:
            return
        gkey, gcentroid, sl_x, sl_y, ux, uy = self._locked_entry
        ex, ey, _, eh, _, _ = path.sample_at_s(min(max(ego_s, 0.0), path.total_length))
        # Signed distance of ego front bumper past the locked stop line along approach axis
        front_past = (ex - sl_x) * ux + (ey - sl_y) * uy + 0.5 * ego_length
        # Also detect when ego has already entered the intersection and turned >= 22 deg from approach heading
        sl_h = math.atan2(uy, ux)
        turned_inside = (
            self.only_first_light
            and gcentroid is not None
            and math.hypot(ex - gcentroid[0], ey - gcentroid[1]) <= 28.0
            and abs(angle_diff(eh, sl_h)) >= math.radians(22.0)
        )
        if front_past > 0.35 or turned_inside:
            logger.info(
                "TrafficLightMonitor cleared entry %s (front_past=%.2fm turned=%s ego=(%.2f,%.2f) sl=(%.2f,%.2f))",
                gkey,
                front_past,
                turned_inside,
                ex,
                ey,
                sl_x,
                sl_y,
            )
            self._cleared_groups.add(gkey)
            if gcentroid is not None:
                self._cleared_centroids.append(gcentroid)
            self._first_light_cleared = True
            self._locked_entry = None

    def evaluate(
        self,
        traffic_light_groups: Sequence[TrafficLightGroupInfo],
        path: ReferencePath,
        ego_s: float,
        ego_speed: float,
        dt: float = 0.05,
        projected_obstacles: Sequence[ProjectedObstacle] | None = None,
        roads: Sequence[RoadInfo] | None = None,
        current_road_id: str | None = None,
        turn_intent: str = "straight",
        ego_length: float = 4.8,
        cfg: PerceptionConfig | None = None,
    ) -> TrafficLightDecision:
        self._check_entry_cleared(path, ego_s, ego_length)

        if self.only_first_light and self._first_light_cleared:
            return TrafficLightDecision(
                should_stop=False,
                stop_distance=None,
                light_state=None,
                remaining_time=None,
                reason="first_light_cleared",
            )

        matched_lights, best_s, gkey, gcentroid = _select_relevant_lights(
            traffic_light_groups,
            path,
            ego_s,
            roads,
            current_road_id,
            ignored_group_keys=self._cleared_groups,
            ignored_centroids=self._cleared_centroids,
        )

        # Latch the FIRST entry stop line in world coordinates while approaching within 60 m.
        # CRITICAL: Never overwrite an existing _locked_entry with a different group before it clears!
        if self._locked_entry is None and matched_lights and gkey is not None and math.isfinite(best_s):
            dist_ahead = best_s - (ego_s + 0.5 * ego_length)
            if -0.5 <= dist_ahead <= 60.0:
                sl_x, sl_y, _, sl_h, _, _ = path.sample_at_s(min(max(best_s, 0.0), path.total_length))
                self._locked_entry = (gkey, gcentroid, sl_x, sl_y, math.cos(sl_h), math.sin(sl_h))
                logger.info(
                    "TrafficLightMonitor latched entry %s lights=%s sl=(%.2f,%.2f) sl_s=%.1f ego_s=%.1f",
                    gkey,
                    [f"{lt.id}(r={lt.road_id})" for lt in matched_lights],
                    sl_x,
                    sl_y,
                    best_s,
                    ego_s,
                )

        circular = False
        if matched_lights:
            has_dir_green = any(
                (lt.left_state if turn_intent == "left" else lt.right_state) == TrafficLightState.GREEN
                for lt in matched_lights
            ) if turn_intent in ("left", "right") else False
            if not has_dir_green:
                circular = any(self._detect_circular(lt, turn_intent, dt) for lt in matched_lights)

        return evaluate_traffic_light(
            traffic_light_groups=traffic_light_groups,
            path=path,
            ego_s=ego_s,
            ego_speed=ego_speed,
            projected_obstacles=projected_obstacles,
            roads=roads,
            current_road_id=current_road_id,
            turn_intent=turn_intent,
            ego_length=ego_length,
            cfg=cfg,
            circular_fallback=circular,
            ignored_group_keys=self._cleared_groups,
            ignored_centroids=self._cleared_centroids,
        )
