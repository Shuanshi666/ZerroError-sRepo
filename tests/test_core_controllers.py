"""Offline physics simulation tests for the core autonomous driving framework."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure `code/` directory is on sys.path (avoids shadowing Python's stdlib `code` module)
CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metacar import (
    BorderInfo,
    DrivingType,
    GearMode,
    LaneInfo,
    LineType,
    ObstacleInfo,
    ObstacleType,
    RoadInfo,
    TrafficLightGroupInfo,
    TrafficLightInfo,
    TrafficLightState,
    TrafficSignType,
    Vector2,
    Vector3,
)

from core import (
    CoreConfig,
    LateralController,
    LongitudinalController,
    LongitudinalState,
    OBB2D,
    ParkingController,
    ParkingPhase,
    ParkingPlanner,
    ParkingSlot,
    ParkingType,
    build_reference_path,
    check_adjacent_lane_gap,
    ego_to_world,
    evaluate_traffic_light,
    find_lead_vehicle,
    generate_lateral_offset_path,
    match_ego_to_lane,
    obb_distance,
    obb_intersects,
    parse_speed_limit_signs,
    parse_speed_limit_text,
    project_obstacles,
    world_to_ego,
)


class SimpleVehiclePlant:
    """Offline 2D bicycle + longitudinal dynamics simulator with slope gravity.

    Uses strong engine/brake capabilities (6.5 / 8.5 m/s^2) so that an unguarded
    controller would violate the 5.0 m/s^2 limit.
    """

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        v: float = 0.0,
        wheelbase: float = 2.85,
        max_steer_deg: float = 35.0,
        slope_rad: float = 0.0,
    ) -> None:
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v  # signed speed along heading (positive forward, negative reverse)
        self.wheelbase = wheelbase
        self.max_steer_rad = math.radians(max_steer_deg)
        self.slope_rad = slope_rad
        self.a_lon = 0.0
        self.a_lat = 0.0
        self._eff_throttle = 0.0
        self._eff_brake = 0.0

    def step(
        self,
        throttle: float,
        brake: float,
        steering: float,
        gear: GearMode = GearMode.DRIVE,
        dt: float = 0.05,
    ) -> tuple[float, float]:
        """Advance vehicle state by dt; return (a_lon, a_lat)."""
        # First-order powertrain/brake lag
        tau = 0.08
        alpha = min(1.0, dt / (tau + dt))
        self._eff_throttle += alpha * (throttle - self._eff_throttle)
        self._eff_brake += alpha * (brake - self._eff_brake)

        g_comp = 9.81 * math.sin(self.slope_rad)  # positive uphill opposes +v
        drive_max = 6.5
        brake_max = 8.5
        drag = 0.002 * self.v * abs(self.v)

        if gear == GearMode.REVERSE:
            # Reverse drive acts in -heading direction
            a_drive = -drive_max * self._eff_throttle
            a_brake_mag = brake_max * self._eff_brake
            if abs(self.v) < 0.05 and a_brake_mag > abs(a_drive - g_comp):
                self.v = 0.0
                self.a_lon = 0.0
            else:
                brake_dir = -math.copysign(a_brake_mag, self.v) if abs(self.v) > 1e-3 else 0.0
                roll = -0.15 * math.copysign(1.0, self.v) if abs(self.v) > 1e-3 else 0.0
                a_lon = a_drive + brake_dir - g_comp - drag + roll
                v_next = self.v + a_lon * dt
                if self.v < 0.0 and v_next > 0.0 and self._eff_brake > 0.05:
                    v_next = 0.0
                self.a_lon = (v_next - self.v) / dt
                self.v = v_next
        else:
            a_drive = drive_max * self._eff_throttle
            a_brake_mag = brake_max * self._eff_brake
            # Static friction hold when nearly stationary with brake applied
            if abs(self.v) < 0.05 and a_brake_mag + 0.25 >= abs(a_drive - g_comp):
                self.v = 0.0
                self.a_lon = 0.0
            else:
                if abs(self.v) > 1e-3:
                    brake_force = -math.copysign(a_brake_mag, self.v)
                    roll = -0.15 * math.copysign(1.0, self.v)
                else:
                    # Starting from standstill: brake opposes net force
                    net = a_drive - g_comp
                    brake_force = -math.copysign(min(a_brake_mag, abs(net)), net) if abs(net) > 1e-6 else 0.0
                    roll = 0.0
                a_lon = a_drive + brake_force - g_comp - drag + roll
                v_next = self.v + a_lon * dt
                # Brake cannot reverse vehicle from forward motion
                if self.v > 0.0 and v_next < 0.0 and self._eff_brake > 0.05 and a_brake_mag > abs(g_comp):
                    v_next = 0.0
                self.a_lon = (v_next - self.v) / dt
                self.v = v_next

        delta = -steering * self.max_steer_rad
        yaw_rate = (self.v / self.wheelbase) * math.tan(delta)
        self.a_lat = self.v * yaw_rate
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += yaw_rate * dt
        return self.a_lon, self.a_lat


def _make_obstacle(
    obs_id: int,
    obs_type: ObstacleType,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    length: float = 4.6,
    width: float = 1.9,
    extra_info: str | None = None,
) -> ObstacleInfo:
    return ObstacleInfo.model_construct(
        id=obs_id,
        type=obs_type,
        pos_x=x,
        pos_y=y,
        pos_z=0.0,
        vel_x=vx,
        vel_y=vy,
        vel_z=0.0,
        ori_x=0.0,
        ori_y=0.0,
        ori_z=0.0,
        length=length,
        width=width,
        height=1.5,
        extra_info=extra_info,
    )


class TestCoreControllers(unittest.TestCase):
    """Comprehensive offline verification of core modules."""

    def test_straight_acceleration_0_to_57kmh(self) -> None:
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        plant = SimpleVehiclePlant(v=0.0)
        dt = 0.05
        max_abs_a = 0.0
        saw_accel = False
        saw_cruise = False

        for _ in range(200):  # 10 seconds
            out = lon.compute(ego_speed=plant.v, dt=dt, speed_limit_mps=60.0 / 3.6)
            if out.state == LongitudinalState.ACCEL:
                saw_accel = True
            if out.state == LongitudinalState.CRUISE:
                saw_cruise = True
            a_lon, _ = plant.step(out.throttle, out.brake, 0.0, out.gear, dt=dt)
            max_abs_a = max(max_abs_a, abs(a_lon))

        final_kmh = plant.v * 3.6
        self.assertTrue(saw_accel)
        self.assertTrue(saw_cruise)
        self.assertGreaterEqual(final_kmh, 55.0, f"Expected cruise >= 55 km/h, got {final_kmh:.2f} km/h")
        self.assertLessEqual(final_kmh, 59.8, f"Exceeded 60 km/h speed limit: {final_kmh:.2f} km/h")
        self.assertLess(max_abs_a, 4.8, f"Peak |a| {max_abs_a:.2f} m/s^2 exceeded 4.8 m/s^2 target")

    def test_precision_stop_flat_and_hold_5s(self) -> None:
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        plant = SimpleVehiclePlant(x=0.0, v=12.0)
        target_x = 60.0
        dt = 0.05
        max_abs_a = 0.0
        hold_done = False

        for _ in range(400):  # up to 20s
            rem = target_x - plant.x
            out = lon.compute(ego_speed=plant.v, dt=dt, stop_distance=rem)
            a_lon, _ = plant.step(out.throttle, out.brake, 0.0, out.gear, dt=dt)
            max_abs_a = max(max_abs_a, abs(a_lon))
            if out.hold_complete:
                hold_done = True
                break

        pos_err = abs(target_x - plant.x)
        self.assertTrue(hold_done, "Failed to complete 5s hold at stop point")
        self.assertLess(pos_err, 0.15, f"Stop error {pos_err:.3f} m exceeded 0.15 m tolerance")
        self.assertLess(max_abs_a, 4.8, f"Peak |a| {max_abs_a:.2f} m/s^2 exceeded 4.8 m/s^2")

    def test_uphill_15deg_precision_stop_and_hold(self) -> None:
        slope_rad = math.radians(15.0)
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        plant = SimpleVehiclePlant(x=0.0, v=8.0, slope_rad=slope_rad)
        target_x = 45.0
        dt = 0.05
        max_abs_a = 0.0
        min_v_during_hold = 0.0
        hold_done = False
        hold_start_x: float | None = None
        max_rollback = 0.0

        for _ in range(500):  # 25s
            rem = target_x - plant.x
            out = lon.compute(ego_speed=plant.v, dt=dt, stop_distance=rem, slope_rad=slope_rad)
            a_lon, _ = plant.step(out.throttle, out.brake, 0.0, out.gear, dt=dt)
            max_abs_a = max(max_abs_a, abs(a_lon))
            if out.state == LongitudinalState.HOLD:
                if hold_start_x is None:
                    hold_start_x = plant.x
                max_rollback = max(max_rollback, hold_start_x - plant.x)
                min_v_during_hold = min(min_v_during_hold, plant.v)
            if out.hold_complete:
                hold_done = True
                break

        pos_err = abs(target_x - plant.x)
        self.assertTrue(hold_done, "Failed to complete 5s hold on 15 deg uphill")
        self.assertLess(pos_err, 0.15, f"Uphill stop error {pos_err:.3f} m >= 0.15 m")
        self.assertLess(max_rollback, 0.03, f"Uphill rollback detected: {max_rollback:.3f} m")
        self.assertGreaterEqual(min_v_during_hold, -0.05)
        self.assertLess(max_abs_a, 4.8, f"Uphill peak |a| {max_abs_a:.2f} m/s^2 >= 4.8")

    def test_downhill_15deg_precision_stop_and_hold(self) -> None:
        slope_rad = -math.radians(15.0)
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        plant = SimpleVehiclePlant(x=0.0, v=8.0, slope_rad=slope_rad)
        target_x = 50.0
        dt = 0.05
        max_abs_a = 0.0
        hold_done = False
        hold_start_x: float | None = None
        max_creep = 0.0

        for _ in range(500):  # 25s
            rem = target_x - plant.x
            out = lon.compute(ego_speed=plant.v, dt=dt, stop_distance=rem, slope_rad=slope_rad)
            a_lon, _ = plant.step(out.throttle, out.brake, 0.0, out.gear, dt=dt)
            max_abs_a = max(max_abs_a, abs(a_lon))
            if out.state == LongitudinalState.HOLD:
                if hold_start_x is None:
                    hold_start_x = plant.x
                max_creep = max(max_creep, plant.x - hold_start_x)
            if out.hold_complete:
                hold_done = True
                break

        pos_err = abs(target_x - plant.x)
        self.assertTrue(hold_done, "Failed to complete 5s hold on 15 deg downhill")
        self.assertLess(pos_err, 0.15, f"Downhill stop error {pos_err:.3f} m >= 0.15 m")
        self.assertLess(max_creep, 0.03, f"Downhill creep during hold: {max_creep:.3f} m")
        self.assertLess(max_abs_a, 4.8, f"Downhill peak |a| {max_abs_a:.2f} m/s^2 >= 4.8")

    def test_tight_curve_tracking_and_combined_accel(self) -> None:
        # Build straight (30m) + 90 deg left arc (R=18m) + straight (30m)
        r = 18.0
        s1 = np.column_stack([np.linspace(0.0, 30.0, 61), np.zeros(61), np.zeros(61)])
        angles = np.linspace(-math.pi / 2.0, 0.0, 60)[1:]
        arc = np.column_stack([30.0 + r * np.cos(angles), r + r * np.sin(angles), np.zeros_like(angles)])
        s2 = np.column_stack([np.full(60, 30.0 + r), np.linspace(r, r + 30.0, 61)[1:], np.zeros(60)])
        path = build_reference_path(np.vstack([s1, arc, s2]), spacing=0.5, smooth_window=5, smooth_passes=1)

        cfg = CoreConfig()
        lat = LateralController(cfg.vehicle, cfg.lateral)
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        plant = SimpleVehiclePlant(x=0.0, y=0.0, yaw=0.0, v=8.0)

        dt = 0.05
        max_cte = 0.0
        max_comb_a = 0.0

        for _ in range(300):
            lat_out = lat.compute(plant.x, plant.y, plant.yaw, plant.v, path, dt=dt)
            max_cte = max(max_cte, abs(lat_out.crosstrack_error))
            lookahead_curv = path.max_abs_curvature_ahead(lat_out.path_s, lat_out.path_s + 22.0)
            lon_out = lon.compute(
                ego_speed=plant.v,
                dt=dt,
                speed_limit_mps=60.0 / 3.6,
                max_abs_curvature=lookahead_curv,
            )
            a_lon, a_lat = plant.step(lon_out.throttle, lon_out.brake, lat_out.steering, lon_out.gear, dt=dt)
            max_comb_a = max(max_comb_a, math.hypot(a_lon, a_lat))
            if lat_out.path_s >= path.total_length - 2.0:
                break

        self.assertGreater(lat_out.path_s, path.total_length - 5.0, "Did not complete curve track")
        self.assertLess(max_cte, 0.45, f"Max crosstrack error {max_cte:.3f} m too large")
        self.assertLess(max_comb_a, 4.8, f"Peak combined |a| {max_comb_a:.2f} m/s^2 exceeded 4.8")

    def test_traffic_light_red_stop_and_green_blockage(self) -> None:
        pts = np.column_stack([np.linspace(0.0, 100.0, 201), np.zeros(201), np.zeros(201)])
        path = build_reference_path(pts, spacing=0.5, smooth_passes=0)

        road = RoadInfo.model_construct(
            id="road_1",
            begin_pos=Vector3(0.0, 0.0, 0.0),
            end_pos=Vector3(100.0, 0.0, 0.0),
            driving_type=DrivingType.MOTOR_VEHICLE_ALLOWED,
            traffic_sign_type=TrafficSignType.NO_SIGN,
            stop_line=[Vector2(50.0, -2.0), Vector2(50.0, 2.0)],
            predecessor_ids=[],
            successor_ids=[],
            lanes=[],
        )

        # 1. Red light -> must stop inside 0~3 m before stop line (target 1.5 m)
        red_light = TrafficLightInfo.model_construct(
            id="tl_1",
            road_id="road_1",
            position=Vector3(52.0, 3.0, 4.0),
            left_state=TrafficLightState.RED,
            left_remaining_time=12.0,
            right_state=TrafficLightState.GREEN,
            right_remaining_time=12.0,
            straight_state=TrafficLightState.RED,
            straight_remaining_time=12.0,
        )
        groups = [TrafficLightGroupInfo.model_construct(id="g1", traffic_lights=[red_light])]
        dec_red = evaluate_traffic_light(groups, path, ego_s=20.0, ego_speed=10.0, roads=[road])
        self.assertTrue(dec_red.should_stop)
        self.assertEqual(dec_red.reason, "red_light")
        # Front bumper at 20 + 2.4 = 22.4; stop line at 50.0 -> dist_to_line = 27.6; target stop = 26.1
        self.assertIsNotNone(dec_red.stop_distance)
        assert dec_red.stop_distance is not None
        stop_bumper_gap = (50.0 - (20.0 + 2.4)) - dec_red.stop_distance
        self.assertGreaterEqual(stop_bumper_gap, 0.3)
        self.assertLessEqual(stop_bumper_gap, 3.0)

        # 2. Green light clear -> proceed
        green_light = TrafficLightInfo.model_construct(
            id="tl_1",
            road_id="road_1",
            position=Vector3(52.0, 3.0, 4.0),
            left_state=TrafficLightState.GREEN,
            left_remaining_time=20.0,
            right_state=TrafficLightState.GREEN,
            right_remaining_time=20.0,
            straight_state=TrafficLightState.GREEN,
            straight_remaining_time=20.0,
        )
        groups_green = [TrafficLightGroupInfo.model_construct(id="g1", traffic_lights=[green_light])]
        dec_clear = evaluate_traffic_light(
            groups_green, path, ego_s=20.0, ego_speed=10.0, projected_obstacles=[], roads=[road]
        )
        self.assertFalse(dec_clear.should_stop)
        self.assertEqual(dec_clear.reason, "green_clear")

        # 3. Green light with stopped queue right past stop line -> green-light-no-entry!
        blocked_car = _make_obstacle(101, ObstacleType.CAR, x=55.0, y=0.0, vx=0.0, vy=0.0, length=4.6)
        proj_obs = project_obstacles([blocked_car], path, ego_s=20.0, ego_speed=10.0)
        dec_blocked = evaluate_traffic_light(
            groups_green, path, ego_s=20.0, ego_speed=10.0, projected_obstacles=proj_obs, roads=[road]
        )
        self.assertTrue(dec_blocked.should_stop)
        self.assertEqual(dec_blocked.reason, "green_intersection_blocked")

    def test_speed_limit_sign_parser(self) -> None:
        self.assertAlmostEqual(parse_speed_limit_text("SpeedLimit|30") or 0.0, 30.0)
        self.assertAlmostEqual(parse_speed_limit_text("SpeedLimit|40") or 0.0, 40.0)
        self.assertAlmostEqual(parse_speed_limit_text("50") or 0.0, 50.0)
        self.assertIsNone(parse_speed_limit_text("NoParking"))

        pts = np.column_stack([np.linspace(0.0, 100.0, 201), np.zeros(201), np.zeros(201)])
        path = build_reference_path(pts, spacing=0.5, smooth_passes=0)
        sign = _make_obstacle(1, ObstacleType.SPEED_LIMIT_SIGN, x=35.0, y=3.0, extra_info="SpeedLimit|30")
        car = _make_obstacle(2, ObstacleType.CAR, x=25.0, y=0.0, extra_info="SpeedLimit|10")
        lim = parse_speed_limit_signs([car, sign], path=path, ego_s=10.0)
        self.assertIsNotNone(lim)
        assert lim is not None
        self.assertAlmostEqual(lim, 30.0 / 3.6, places=4)

    def test_lane_border_clamping_and_lead_gap_checks(self) -> None:
        center = [Vector2(float(x), 0.0) for x in range(0, 61, 2)]
        left_b = BorderInfo.model_construct(
            type=LineType.SOLID_LINE, path_points=[Vector2(float(x), 1.75) for x in range(0, 61, 2)]
        )
        right_b = BorderInfo.model_construct(
            type=LineType.DASH_LINE, path_points=[Vector2(float(x), -1.75) for x in range(0, 61, 2)]
        )
        lane = LaneInfo.model_construct(
            id="lane_1",
            left_border=left_b,
            right_border=right_b,
            left_lane_id="",
            right_lane_id="lane_2",
            width=3.5,
            path_points=center,
        )
        road = RoadInfo.model_construct(
            id="road_1",
            begin_pos=Vector3(0.0, 0.0, 0.0),
            end_pos=Vector3(60.0, 0.0, 0.0),
            driving_type=DrivingType.MOTOR_VEHICLE_ALLOWED,
            traffic_sign_type=TrafficSignType.NO_SIGN,
            stop_line=[],
            predecessor_ids=[],
            successor_ids=[],
            lanes=[lane],
        )
        lm = match_ego_to_lane(10.0, 0.0, [road], ego_yaw_rad=0.0)
        self.assertIsNotNone(lm)
        assert lm is not None
        self.assertFalse(lm.left_crossable)
        self.assertTrue(lm.right_crossable)

        base_path = build_reference_path(center, spacing=0.5, smooth_passes=0)
        # Attempting to shift left across SOLID_LINE must be clamped inside lane
        clamped_path = generate_lateral_offset_path(
            base_path, s_start=10.0, s_transition=15.0, target_d=3.5, lane_match=lm
        )
        self.assertLess(float(np.max(clamped_path.points[:, 1])), 1.0)

        # Lead vehicle & adjacent lane gap check
        lead_car = _make_obstacle(10, ObstacleType.CAR, x=30.0, y=0.0, vx=5.0)
        adj_car = _make_obstacle(11, ObstacleType.CAR, x=14.0, y=-3.5, vx=10.0)
        proj = project_obstacles([lead_car, adj_car], base_path, ego_s=10.0, ego_speed=10.0)
        lead = find_lead_vehicle(proj, ego_speed=10.0)
        self.assertIsNotNone(lead)
        assert lead is not None
        self.assertAlmostEqual(lead.gap, 20.0 - 4.7, places=1)

        right_gap = check_adjacent_lane_gap(proj, direction=-1, ego_speed=10.0)
        self.assertFalse(right_gap.is_safe)
        left_gap = check_adjacent_lane_gap(proj, direction=1, ego_speed=10.0)
        self.assertTrue(left_gap.is_safe)

        # Obstacle parked beyond the end of reference path must NOT be clamped onto endpoint
        beyond_car = _make_obstacle(12, ObstacleType.CAR, x=66.0, y=0.0, vx=0.0, length=4.8)
        proj_beyond = project_obstacles([beyond_car], base_path, ego_s=55.0, ego_speed=2.0, ego_length=4.8)
        self.assertAlmostEqual(proj_beyond[0].s, 66.0, places=2)
        lead_beyond = find_lead_vehicle(proj_beyond, ego_speed=2.0, ego_length=4.8)
        self.assertIsNotNone(lead_beyond)
        assert lead_beyond is not None
        self.assertAlmostEqual(lead_beyond.gap, 66.0 - 55.0 - 4.8, places=2)

    def test_parking_planner_all_types(self) -> None:
        planner = ParkingPlanner()
        for ptype, slope in [
            (ParkingType.VERTICAL, 0.0),
            (ParkingType.PARALLEL, 0.0),
            (ParkingType.IRREGULAR, 0.0),
            (ParkingType.SLOPE_PARALLEL, math.radians(15.0)),
        ]:
            slot = ParkingSlot(
                center_x=20.0,
                center_y=0.0,
                yaw_rad=0.0,
                parking_type=ptype,
                slope_rad=slope,
            )
            plan = planner.plan(ego_x=5.0, ego_y=5.0, ego_yaw_rad=0.0, slot=slot)
            self.assertGreaterEqual(len(plan.approach_path), 5)
            self.assertGreaterEqual(len(plan.reverse_path), 5)
            self.assertGreaterEqual(len(plan.straighten_path), 3)
            # Straighten path terminates at slot center
            end_pt = plan.straighten_path.points[-1]
            self.assertAlmostEqual(float(end_pt[0]), slot.center_x, places=2)
            self.assertAlmostEqual(float(end_pt[1]), slot.center_y, places=2)

        # Verify ParkingController transitions cleanly into HOLD -> DONE when at goal
        pctrl = ParkingController()
        slot = ParkingSlot(center_x=10.0, center_y=0.0, yaw_rad=0.0, parking_type=ParkingType.PARALLEL)
        pctrl.start(ego_x=0.0, ego_y=4.0, ego_yaw_rad=0.0, slot=slot)
        pctrl.phase = ParkingPhase.STRAIGHTEN
        for _ in range(130):
            vc = pctrl.step(ego_x=10.0, ego_y=0.0, ego_yaw_rad=0.0, speed=0.0, dt=0.05)
            if pctrl.phase == ParkingPhase.DONE:
                break
        self.assertEqual(pctrl.phase, ParkingPhase.DONE)
        self.assertEqual(vc.gear, GearMode.PARKING)

    def test_geometry_transforms_and_obb(self) -> None:
        ex, ey = world_to_ego(10.0, 5.0, 2.0, 1.0, math.pi / 4.0)
        wx, wy = ego_to_world(ex, ey, 2.0, 1.0, math.pi / 4.0)
        self.assertAlmostEqual(wx, 10.0, places=6)
        self.assertAlmostEqual(wy, 5.0, places=6)

        a = OBB2D(cx=0.0, cy=0.0, yaw=0.0, length=4.0, width=2.0)
        b = OBB2D(cx=5.0, cy=0.0, yaw=0.0, length=4.0, width=2.0)
        c = OBB2D(cx=3.0, cy=0.0, yaw=0.0, length=4.0, width=2.0)
        self.assertFalse(obb_intersects(a, b))
        self.assertAlmostEqual(obb_distance(a, b), 1.0, places=5)
        self.assertTrue(obb_intersects(a, c))
        self.assertAlmostEqual(obb_distance(a, c), 0.0, places=5)

    def test_lateral_stability_with_lag_and_yaw_conventions(self) -> None:
        pts = np.column_stack([np.linspace(0.0, 200.0, 401), np.zeros(401), np.zeros(401)])
        path = build_reference_path(pts, spacing=0.5, smooth_passes=0)

        # 1. High-speed straight line with 3-frame comm delay, 0.25s steering lag, 50 deg lock
        cfg = CoreConfig()
        lat = LateralController(cfg.vehicle, cfg.lateral)
        x, y, yaw, v = 0.0, 0.30, 0.02, 14.0
        eff_steer = 0.0
        q = [0.0, 0.0, 0.0]
        max_y = 0.0
        for _ in range(160):
            out = lat.compute(x, y, yaw, v, path, dt=0.05)
            q.append(out.steering)
            st = q.pop(0)
            eff_steer += (0.05 / (0.25 + 0.05)) * (st - eff_steer)
            delta = -eff_steer * math.radians(50.0)
            yaw_rate = (v / 2.85) * math.tan(delta)
            x += v * math.cos(yaw) * 0.05
            y += v * math.sin(yaw) * 0.05
            yaw += yaw_rate * 0.05
            max_y = max(max_y, abs(y))
        self.assertLess(max_y, 0.50, f"High-speed lagged straight tracking drifted too far: {max_y:.2f} m")
        self.assertLess(abs(y), 0.08, f"Did not settle onto straight centerline: y={y:.3f} m")

        # 2. Compass / CW ori_z auto-calibration
        for label, yaw_fn in [
            ("CW", lambda r: -r),
            ("Compass", lambda r: math.pi / 2.0 - r),
        ]:
            lat = LateralController(cfg.vehicle, cfg.lateral)
            x, y, yaw, v = 0.0, 0.25, 0.02, 10.0
            eff_steer = 0.0
            for _ in range(160):
                out = lat.compute(x, y, yaw_fn(yaw), v, path, dt=0.05)
                eff_steer += (0.05 / (0.12 + 0.05)) * (out.steering - eff_steer)
                delta = -eff_steer * math.radians(35.0)
                yaw_rate = (v / 2.85) * math.tan(delta)
                x += v * math.cos(yaw) * 0.05
                y += v * math.sin(yaw) * 0.05
                yaw += yaw_rate * 0.05
            self.assertLess(abs(y), 0.20, f"{label} ori_z failed to converge straight: y={y:.3f} m")

    def test_strong_plant_accel_limit_and_mutual_exclusion(self) -> None:
        cfg = CoreConfig()
        lon = LongitudinalController(cfg.vehicle, cfg.longitudinal)
        x, v, eff_th, eff_br = 0.0, 0.0, 0.0, 0.0
        cmd_q = [(0.0, 0.0), (0.0, 0.0)]
        target_x = 90.0
        max_abs_a = 0.0
        both_pedals = 0
        hold_done = False

        for _ in range(500):
            rem = max(0.0, target_x - x)
            out = lon.compute(ego_speed=v, dt=0.05, speed_limit_mps=60.0 / 3.6, stop_distance=rem)
            if out.throttle > 0.0 and out.brake > 0.0:
                both_pedals += 1
            cmd_q.append((out.throttle, out.brake))
            th, br = cmd_q.pop(0)
            eff_th += (0.05 / 0.13) * (th - eff_th)
            eff_br += (0.05 / 0.13) * (br - eff_br)
            # Strong 10 m/s^2 engine and 12 m/s^2 brake plant
            a_lon = 10.0 * eff_th - (12.0 * eff_br if v > 0.0 else 0.0) - 0.002 * v * v
            v_next = max(0.0, v + a_lon * 0.05)
            max_abs_a = max(max_abs_a, abs((v_next - v) / 0.05))
            v = v_next
            x += v * 0.05
            if out.hold_complete:
                hold_done = True
                break

        self.assertEqual(both_pedals, 0, "Throttle and brake were applied simultaneously!")
        self.assertTrue(hold_done, "Failed to complete 5s hold on strong plant")
        self.assertLess(abs(target_x - x), 0.18, f"Stop error {abs(target_x - x):.3f} m too large")
        self.assertLess(max_abs_a, 4.8, f"Strong-plant peak |a| {max_abs_a:.2f} m/s^2 exceeded 4.8")

    def test_parking_slot_yaw_disambiguation_and_obstacle_guard(self) -> None:
        # Vertical slot with yaw pointing AWAY from ego (+x into wall instead of aisle)
        slot = ParkingSlot(
            center_x=20.0,
            center_y=0.0,
            yaw_rad=-math.pi / 2.0,  # pointing -y while ego is at +y (aisle)
            parking_type=ParkingType.VERTICAL,
        )
        planner = ParkingPlanner()
        plan = planner.plan(ego_x=12.0, ego_y=6.0, ego_yaw_rad=0.0, slot=slot)
        # Staging point must be on the +y aisle side, NOT -y wall side
        self.assertGreater(plan.staging_point[1], 2.0)

        # Obstacle directly behind ego during STRAIGHTEN must cut throttle and brake
        pctrl = ParkingController()
        pctrl.start(ego_x=12.0, ego_y=6.0, ego_yaw_rad=0.0, slot=slot)
        pctrl.phase = ParkingPhase.STRAIGHTEN
        # Ego center at y=0.4 (rear bumper at y=-2.0); rear car at y=-3.2 (top edge at y=-2.25 -> 0.25m gap)
        rear_car = _make_obstacle(99, ObstacleType.CAR, x=20.0, y=-3.2, length=4.6, width=1.9)
        vc = pctrl.step(ego_x=20.0, ego_y=0.4, ego_yaw_rad=math.pi / 2.0, speed=0.6, dt=0.05, obstacles=[rear_car])
        self.assertEqual(vc.throttle, 0.0)
        self.assertGreater(vc.brake, 0.0)


if __name__ == "__main__":
    unittest.main()
