"""Centralized configuration dataclasses for the autonomous driving core framework."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VehicleConfig:
    """Physical and dynamic parameters of the ego vehicle."""

    wheelbase: float = 2.85  # meters (typical sedan)
    length: float = 4.80  # meters
    width: float = 1.90  # meters
    height: float = 1.50  # meters
    max_steer_deg: float = 35.0  # maximum front-wheel steering angle (deg)
    max_speed_mps: float = 60.0 / 3.6  # default competition road speed limit (60 km/h)
    default_cruise_margin_mps: float = 0.8  # stay safely below speed limit (57.1 km/h)
    min_turning_radius: float = 4.8  # meters


@dataclass
class LateralConfig:
    """Parameters for Pure Pursuit + Stanley hybrid lateral control."""

    # Pure Pursuit adaptive lookahead: Ld = clamp(k_ld * v + ld_min, ld_min, ld_max)
    k_lookahead: float = 0.75
    min_lookahead: float = 4.0
    max_lookahead: float = 24.0

    # Stanley heading + crosstrack gains (well-damped for high-speed stability)
    k_stanley: float = 0.45
    k_heading: float = 0.55
    stanley_softening: float = 2.5  # m/s added to denominator for low-speed stability
    kd_crosstrack: float = 0.18  # derivative damping on lateral error rate

    # Blending weight: alpha * pure_pursuit + (1 - alpha) * stanley
    pure_pursuit_weight: float = 0.70
    curvature_ff_gain: float = 0.85

    # Steering rate limiting & filtering (normalized steering units per second, range [-1, 1])
    max_steer_rate: float = 2.4  # low-speed slew rate
    high_speed_steer_rate: float = 1.6  # high-speed (>=12 m/s) slew rate (avoids phase lag)
    steer_filter_alpha: float = 0.80  # light EMA smoothing without introducing oscillation lag
    max_steer_cmd: float = 1.0

    # Lane border safety clamping (avoid solid/side/middle line violations)
    lane_border_margin: float = 0.22  # meters from vehicle edge to non-crossable border
    border_repulsion_gain: float = 0.25

    # Reverse Pure Pursuit parameters
    reverse_lookahead: float = 2.4
    reverse_heading_gain: float = 0.65
    reverse_max_steer_rate: float = 2.8


@dataclass
class LongitudinalConfig:
    """Parameters for State Machine + Linear Continuous Mapping longitudinal control."""

    # Acceleration envelope (competition bonus requires |a| <= 5.0 m/s^2)
    hard_accel_limit: float = 5.0  # competition hard bonus threshold (m/s^2)
    max_accel_target: float = 3.0  # conservative design ceiling well below 5.0 m/s^2
    accel_guard_start: float = 2.2  # begin linear derating when |a_est| > 2.2 m/s^2
    accel_guard_hard: float = 3.2  # strong derating ceiling (scales to 0)
    accel_window_size: int = 3  # sliding window frames for responsive acceleration estimation
    comfort_decel: float = 1.8  # nominal deceleration for stop profiles (m/s^2)
    max_lat_accel: float = 2.0  # curve speed envelope a_lat = v^2 * |kappa| (m/s^2)

    # Linear continuous mapping gains inside each state
    # ACCEL state: closed-loop acceleration tracking (handles MetaCar high-torque 1st gear + higher gears)
    kp_accel: float = 0.09
    accel_throttle_base: float = 0.12
    accel_throttle_max: float = 1.0
    low_speed_gear_mps: float = 4.6  # MetaCar 1st-gear high-torque band
    low_speed_throttle_cap: float = 0.045  # gentle launch cap in 1st gear to keep |a| < 5 m/s^2
    low_speed_slew_up: float = 0.22  # gentle 1st-gear ramp rate (/s)

    # CRUISE state: smooth proportional + integral trim around cruise speed
    cruise_band_mps: float = 1.2  # |v_err| <= band enters CRUISE
    kp_cruise_throttle: float = 0.09
    kp_cruise_brake: float = 0.10
    ki_cruise: float = 0.025
    cruise_integral_limit: float = 0.16
    cruise_throttle_ff: float = 0.08  # aerodynamic/rolling drag feedforward at cruise

    # DECEL state: linear brake mapping based on overspeed and required decel
    kp_decel_speed: float = 0.09
    kp_decel_req: float = 0.10
    decel_brake_max: float = 0.34  # base flat limit; downhill feedforward adds on top

    # PRECISION_STOP state: smooth creep + distance-error linear braking
    precision_stop_enter_dist: float = 10.0  # meters from target stop line
    precision_stop_tol: float = 0.10  # meters (< 0.15 m for 0.2 m rule)
    precision_stop_speed_tol: float = 0.06  # m/s
    precision_creep_speed: float = 0.9  # m/s minimum approach speed before final stop
    kp_stop_brake: float = 0.18
    stop_brake_min: float = 0.06
    stop_brake_max: float = 0.36  # base flat limit; downhill feedforward adds on top

    # HOLD state: firm standstill hold (e.g. 5s parking/stop-point requirement)
    hold_duration_sec: float = 5.2  # slightly above 5.0 s rule
    hold_brake_flat: float = 0.45
    hold_brake_slope_extra: float = 0.35  # added on steep slopes (up to 15 deg)

    # REVERSE state: low-speed precision reversing
    reverse_max_speed: float = 2.0  # m/s (~7.2 km/h)
    kp_reverse_throttle: float = 0.14
    kp_reverse_brake: float = 0.20
    reverse_throttle_max: float = 0.35

    # Gravity feedforward for slopes (g * sin(theta))
    gravity: float = 9.81
    slope_throttle_gain: float = 0.13  # throttle per m/s^2 of gravity component
    slope_brake_gain: float = 0.13  # brake per m/s^2 of gravity component

    # Slew-rate limits (normalized command units per second)
    throttle_slew_up: float = 0.85
    throttle_slew_down: float = 6.0
    brake_slew_up: float = 1.1
    brake_slew_down: float = 6.0

    # Following / safety distance parameters (IDM-like envelope)
    min_follow_gap: float = 5.5  # meters standstill bumper-to-bumper gap
    follow_time_headway: float = 1.4  # seconds
    ttc_emergency: float = 1.8  # seconds


@dataclass
class PerceptionConfig:
    """Parameters for obstacle projection, traffic lights, and lane gap checks."""

    lane_half_width_default: float = 1.75  # meters
    same_lane_lateral_margin: float = 1.65  # meters from path center
    pedestrian_lateral_margin: float = 2.4  # wider corridor for pedestrians/cyclists
    pedestrian_lookahead: float = 25.0  # meters
    lead_vehicle_lookahead: float = 65.0  # meters

    # Adjacent lane gap check for lane change / overtake
    lane_change_front_gap: float = 12.0  # meters
    lane_change_rear_gap: float = 14.0  # meters
    lane_change_ttc_min: float = 3.5  # seconds

    # Traffic light & intersection rules
    red_light_stop_min_dist: float = 0.4  # stay inside 0~3 m stop zone
    red_light_stop_target_dist: float = 1.5  # target 1.5 m before stop line
    red_light_stop_max_dist: float = 3.0  # rule upper bound
    yellow_stop_time_threshold: float = 2.5  # seconds
    green_blockage_check_dist: float = 25.0  # meters beyond stop line
    green_blockage_speed_thresh: float = 1.0  # m/s (stopped queue inside intersection)
    green_blockage_min_gap: float = 6.5  # meters needed to clear intersection


@dataclass
class ParkingConfig:
    """Parameters for vertical, parallel, irregular, and slope parking."""

    approach_speed: float = 3.0  # m/s
    reverse_speed: float = 1.6  # m/s
    fine_speed: float = 0.8  # m/s
    position_tol: float = 0.15  # meters
    heading_tol_deg: float = 4.0  # degrees
    hold_duration_sec: float = 5.2  # seconds
    waypoint_spacing: float = 0.4  # meters


@dataclass
class CoreConfig:
    """Top-level aggregate configuration."""

    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    lateral: LateralConfig = field(default_factory=LateralConfig)
    longitudinal: LongitudinalConfig = field(default_factory=LongitudinalConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    parking: ParkingConfig = field(default_factory=ParkingConfig)
    default_dt: float = 0.05  # 20 Hz nominal control period
