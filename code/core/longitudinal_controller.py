"""State Machine + Linear Continuous Mapping longitudinal controller with dual accel guardrail."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from metacar import GearMode

from .config import CoreConfig, LongitudinalConfig, VehicleConfig
from .geometry import clamp


class LongitudinalState(Enum):
    """6-state longitudinal control state machine."""

    ACCEL = "ACCEL"
    CRUISE = "CRUISE"
    DECEL = "DECEL"
    PRECISION_STOP = "PRECISION_STOP"
    HOLD = "HOLD"
    REVERSE = "REVERSE"


@dataclass
class LongitudinalOutput:
    """Output of the longitudinal controller for a single control step."""

    throttle: float  # [0, 1]
    brake: float  # [0, 1]
    gear: GearMode
    state: LongitudinalState
    target_speed: float  # m/s
    estimated_accel: float  # m/s^2 (sliding-window longitudinal acceleration)
    hold_elapsed: float  # seconds spent in HOLD state
    hold_complete: bool  # True once hold_elapsed >= configured hold_duration_sec


class LongitudinalController:
    """Longitudinal controller using State Machine + Linear Continuous Mapping.

    Key design properties:
    1. High-efficiency speed envelope:
       v_target = min(v_limit - margin, v_curve, v_follow, v_stop_profile)
    2. Continuous linear throttle/brake mapping inside each state + slope gravity feedforward.
    3. Dual acceleration guardrail keeping |a| <= 4.2 m/s^2 (strictly below 5.0 m/s^2 bonus limit):
       (a) sliding-window acceleration feedback derating when |a_est| > 3.5 m/s^2
       (b) per-step slew-rate limiting on throttle and brake
    """

    def __init__(
        self,
        vehicle_cfg: VehicleConfig | None = None,
        long_cfg: LongitudinalConfig | None = None,
    ) -> None:
        defaults = CoreConfig()
        self.vcfg = vehicle_cfg or defaults.vehicle
        self.cfg = long_cfg or defaults.longitudinal

        # Enforce conservative effective guard thresholds so scene overrides cannot exceed 5.0 m/s^2
        self._guard_start: float = min(self.cfg.accel_guard_start, 2.6)
        self._guard_hard: float = min(self.cfg.accel_guard_hard, 3.8)
        if self._guard_hard <= self._guard_start + 0.3:
            self._guard_hard = self._guard_start + 0.8

        self.state: LongitudinalState = LongitudinalState.ACCEL
        self._prev_throttle: float = 0.0
        self._prev_brake: float = 0.0
        self._cruise_integral: float = 0.0
        self._hold_elapsed: float = 0.0
        self._speed_history: deque[tuple[float, float]] = deque(maxlen=max(self.cfg.accel_window_size, 2))
        self._sim_time: float = 0.0
        self._prev_speed: float | None = None
        self._inst_accel: float = 0.0
        self._estimated_accel: float = 0.0
        self._accel_throttle_cmd: float = 0.0
        self._reverse_throttle_cmd: float = 0.0
        self._dyn_brake_scale: float = 1.0
        self._high_torque_1st_gear: bool = False
        self._high_gain_brake: bool = False
        self._standstill_accel_time: float = 0.0
        self._low_speed_stall_time: float = 0.0
        self._recent_throttles: deque[float] = deque(maxlen=5)
        self._recent_brakes: deque[float] = deque(maxlen=5)

    def reset(self) -> None:
        """Reset controller internal state."""
        self.state = LongitudinalState.ACCEL
        self._prev_throttle = 0.0
        self._prev_brake = 0.0
        self._cruise_integral = 0.0
        self._hold_elapsed = 0.0
        self._speed_history.clear()
        self._sim_time = 0.0
        self._prev_speed = None
        self._inst_accel = 0.0
        self._estimated_accel = 0.0
        self._accel_throttle_cmd = 0.0
        self._reverse_throttle_cmd = 0.0
        self._dyn_brake_scale = 1.0
        self._high_torque_1st_gear = False
        self._high_gain_brake = False
        self._standstill_accel_time = 0.0
        self._low_speed_stall_time = 0.0
        self._recent_throttles.clear()
        self._recent_brakes.clear()

    def compute_target_speed_envelope(
        self,
        speed_limit_mps: float | None = None,
        max_abs_curvature: float = 0.0,
        lead_distance: float | None = None,
        lead_speed: float | None = None,
        stop_distance: float | None = None,
        ego_speed: float = 0.0,
    ) -> float:
        """Compute high-efficiency target speed envelope without sacrificing cruise speed."""
        v_limit = (
            speed_limit_mps if speed_limit_mps is not None else self.vcfg.max_speed_mps
        ) - self.vcfg.default_cruise_margin_mps
        v_limit = max(0.0, v_limit)

        # Curve speed limit from lateral acceleration budget: v <= sqrt(a_lat_max / |kappa|)
        if max_abs_curvature > 1e-4:
            v_curve = math.sqrt(self.cfg.max_lat_accel / max_abs_curvature)
        else:
            v_curve = v_limit

        # Lead vehicle following envelope
        v_follow = v_limit
        if lead_distance is not None:
            v_lead = max(0.0, lead_speed) if lead_speed is not None else 0.0
            gap = lead_distance - self.cfg.min_follow_gap
            if gap <= 0.0:
                v_follow = 0.0
            else:
                # Smooth time-headway speed + kinematic braking safety bound
                g_des = self.cfg.min_follow_gap + self.cfg.follow_time_headway * max(ego_speed, 0.0)
                v_headway = max(0.0, v_lead + (lead_distance - g_des) / max(self.cfg.follow_time_headway, 0.5))
                v_kinematic = math.sqrt(max(0.0, v_lead * v_lead + 2.0 * self.cfg.comfort_decel * gap))
                v_follow = min(v_headway, v_kinematic)

        # Precision stop profile: v_stop = sqrt(2 * a_eff * d) with smooth, non-overshooting final flare
        v_stop = v_limit
        if stop_distance is not None:
            if stop_distance <= self.cfg.precision_stop_tol:
                v_stop = 0.0
            else:
                d_eff = max(0.0, stop_distance - 0.5 * self.cfg.precision_stop_tol)
                eff_decel = 0.58 * self.cfg.comfort_decel
                v_sqrt = math.sqrt(max(0.0, 2.0 * eff_decel * d_eff))
                v_linear = 0.85 * d_eff
                v_stop = min(v_sqrt, v_linear) if stop_distance <= self.cfg.precision_stop_enter_dist else v_sqrt

        return max(0.0, min(v_limit, v_curve, v_follow, v_stop))

    def _update_accel_estimate(self, speed: float, dt: float) -> float:
        """Estimate both instantaneous and sliding-window longitudinal acceleration."""
        dt_eff = max(dt, 1e-3)
        if self._prev_speed is not None:
            self._inst_accel = clamp((speed - self._prev_speed) / dt_eff, -15.0, 15.0)
        else:
            self._inst_accel = 0.0
        self._prev_speed = speed

        self._sim_time += dt_eff
        self._speed_history.append((self._sim_time, speed))
        if len(self._speed_history) < 2:
            self._estimated_accel = 0.0
            return 0.0
        t0, v0 = self._speed_history[0]
        t1, v1 = self._speed_history[-1]
        span = t1 - t0
        if span <= 1e-4:
            return self._estimated_accel
        self._estimated_accel = (v1 - v0) / span
        return self._estimated_accel

    def _slope_feedforward(self, slope_rad: float) -> tuple[float, float]:
        """Compute (throttle_ff, brake_ff) for road grade (positive = uphill along travel direction)."""
        a_grav = self.cfg.gravity * math.sin(slope_rad)
        if a_grav >= 0.0:
            return self.cfg.slope_throttle_gain * a_grav, 0.0
        return 0.0, self.cfg.slope_brake_gain * (-a_grav)

    def _select_state(
        self,
        travel_speed: float,
        abs_speed: float,
        v_target: float,
        stop_distance: float | None,
        reverse: bool,
        force_hold: bool,
        hold_duration: float,
        slope_rad: float = 0.0,
    ) -> LongitudinalState:
        """Determine active longitudinal state with clean hysteresis and slope safety."""
        if force_hold:
            return LongitudinalState.HOLD

        steep_slope = abs(slope_rad) > math.radians(5.0)
        stop_speed_tol = max(self.cfg.precision_stop_speed_tol, 0.25 if steep_slope else 0.10)

        if reverse:
            if stop_distance is not None and stop_distance <= self.cfg.precision_stop_tol and abs_speed <= stop_speed_tol:
                return LongitudinalState.HOLD
            return LongitudinalState.REVERSE

        # Stay in HOLD once entered for a stop point until hold_duration completes or stop_distance clears
        if self.state == LongitudinalState.HOLD:
            if stop_distance is None or (stop_distance > self.cfg.precision_stop_enter_dist and v_target > 0.5):
                self._hold_elapsed = 0.0
            elif self._hold_elapsed < hold_duration or v_target <= 0.05:
                return LongitudinalState.HOLD

        # Enter HOLD when stopped within precision stop tolerance
        if stop_distance is not None:
            if stop_distance <= self.cfg.precision_stop_tol and abs_speed <= stop_speed_tol:
                return LongitudinalState.HOLD
            if stop_distance <= self.cfg.precision_stop_enter_dist:
                return LongitudinalState.PRECISION_STOP

        # Speed-based transitions among ACCEL / CRUISE / DECEL (using signed travel_speed so rollback triggers ACCEL!)
        v_err = v_target - travel_speed
        if v_target <= 0.05 and abs_speed <= self.cfg.precision_stop_speed_tol:
            return LongitudinalState.HOLD
        if v_err > self.cfg.cruise_band_mps or travel_speed < -0.05:
            return LongitudinalState.ACCEL
        if v_err < -self.cfg.cruise_band_mps:
            return LongitudinalState.DECEL
        return LongitudinalState.CRUISE

    def compute(
        self,
        ego_speed: float,
        dt: float = 0.05,
        speed_limit_mps: float | None = None,
        max_abs_curvature: float = 0.0,
        lead_distance: float | None = None,
        lead_speed: float | None = None,
        stop_distance: float | None = None,
        slope_rad: float = 0.0,
        reverse: bool = False,
        force_hold: bool = False,
        hold_duration_sec: float | None = None,
    ) -> LongitudinalOutput:
        """Compute smooth throttle, brake, and gear commands for this control cycle."""
        dt_eff = max(dt, 1e-3)
        signed_speed = float(ego_speed)
        # Positive along intended travel direction; NEGATIVE means unintended rollback on a slope!
        travel_speed = -signed_speed if reverse else signed_speed
        abs_speed = abs(signed_speed)
        speed_pos = max(travel_speed, 0.0)
        a_est = self._update_accel_estimate(travel_speed, dt_eff)
        hold_dur = hold_duration_sec if hold_duration_sec is not None else self.cfg.hold_duration_sec

        if reverse:
            v_target = self.cfg.reverse_max_speed
            if speed_limit_mps is not None:
                v_target = min(v_target, max(0.3, speed_limit_mps))
            if stop_distance is not None:
                if stop_distance <= self.cfg.precision_stop_tol:
                    v_target = 0.0
                else:
                    v_target = min(
                        v_target,
                        math.sqrt(max(0.0, 2.0 * 0.5 * self.cfg.comfort_decel * max(0.0, stop_distance - 0.05))),
                    )
        else:
            v_target = self.compute_target_speed_envelope(
                speed_limit_mps=speed_limit_mps,
                max_abs_curvature=max_abs_curvature,
                lead_distance=lead_distance,
                lead_speed=lead_speed,
                stop_distance=stop_distance,
                ego_speed=speed_pos,
            )

        self.state = self._select_state(
            travel_speed=travel_speed,
            abs_speed=abs_speed,
            v_target=v_target,
            stop_distance=stop_distance,
            reverse=reverse,
            force_hold=force_hold,
            hold_duration=hold_dur,
            slope_rad=slope_rad,
        )

        # Effective slope along current travel direction (+ = uphill)
        eff_slope = -slope_rad if reverse else slope_rad
        th_ff, br_ff = self._slope_feedforward(eff_slope)
        slope_scale = min(1.0, abs(math.sin(slope_rad)) / math.sin(math.radians(15.0)))

        # Online plant-gain identification using 5-frame peak command history (immune to
        # actuator/comm delay spikes after a guard cut; distinguishes MetaCar's ultra-high-torque
        # 1st gear and ~35 m/s^2 hydraulic brakes from nominal sedan plants without affecting slopes).
        peak_recent_th = max(self._recent_throttles) if self._recent_throttles else self._prev_throttle
        peak_recent_br = max(self._recent_brakes) if self._recent_brakes else self._prev_brake
        if (
            speed_pos < self.cfg.low_speed_gear_mps
            and th_ff < 0.05
            and 0.002 < peak_recent_th < 0.055
            and self._inst_accel > 2.0
            and (self._inst_accel / peak_recent_th) > 45.0
        ):
            self._high_torque_1st_gear = True
        if (
            speed_pos > 0.45
            and br_ff < 0.05
            and th_ff < 0.05
            and 0.015 < peak_recent_br < 0.16
            and (-self._inst_accel) > 2.2
            and (-self._inst_accel) / peak_recent_br > 18.0
        ):
            self._high_gain_brake = True

        # Smooth 1st-gear throttle ceiling for high-torque plants (with slow anti-stall escape).
        # Stay in smooth 1st-gear mode up to 4.72 m/s (just below MetaCar's 4.78 m/s redline stall)
        # so throttle never jumps early while still in 1st gear.
        ht_1st_upper = 4.72 if self._high_torque_1st_gear else self.cfg.low_speed_gear_mps
        ht_1st_flat = self._high_torque_1st_gear and speed_pos < ht_1st_upper and th_ff < 0.05
        if ht_1st_flat and (v_target - travel_speed) > 0.5 and a_est < 0.35 and self._prev_throttle > 0.004:
            self._low_speed_stall_time += dt_eff
        else:
            self._low_speed_stall_time = max(0.0, self._low_speed_stall_time - 2.0 * dt_eff)
        if speed_pos < 1.3:
            base_1st_cap = 0.0075
        elif speed_pos < 2.6:
            base_1st_cap = 0.0125
        else:
            base_1st_cap = 0.022
        cap_1st_ht = min(0.060, base_1st_cap + 0.025 * max(0.0, self._low_speed_stall_time - 0.50))

        # Adaptive flat-ground standstill soft-launch timer (prevents MetaCar spawn-delay windup
        # from 0.01 -> 0.084 while still breaking static friction smoothly on nominal sedan plants).
        if self.state == LongitudinalState.ACCEL and th_ff < 0.05 and 0.0 <= travel_speed < 0.05 and v_target > 0.15:
            self._standstill_accel_time += dt_eff
        else:
            self._standstill_accel_time = 0.0

        # Preemptive 1st->2nd gear upshift snap: when MetaCar finally shifts at v ~ 4.8 m/s
        # after pushing throttle >= 0.45, immediately drop integrator so 2nd gear doesn't surge.
        upshift_caught = (
            self._high_torque_1st_gear
            and th_ff < 0.05
            and 4.60 <= speed_pos <= 6.2
            and peak_recent_th >= 0.45
            and (self._inst_accel > 1.8 or (speed_pos > 5.05 and self._inst_accel > 1.0))
        )
        if upshift_caught:
            self._accel_throttle_cmd = min(self._accel_throttle_cmd, 0.05)

        raw_throttle = 0.0
        raw_brake = 0.0
        gear = GearMode.REVERSE if reverse else GearMode.DRIVE

        if self.state == LongitudinalState.ACCEL:
            self._cruise_integral = 0.0
            self._hold_elapsed = 0.0
            self._reverse_throttle_cmd = 0.0
            v_err = v_target - travel_speed
            # Closed-loop acceleration tracking: adapts smoothly across MetaCar's high-torque
            # 1st gear (< 4.6 m/s) and higher gears (>= 4.6 m/s) without getting stuck at low speed.
            a_des = clamp(0.65 * v_err, 0.5, min(2.4, self._guard_start))
            a_meas = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
            a_err = a_des - a_meas

            if travel_speed < 0.0:
                # Active rollback recovery on uphill slope: immediately arrest rollback with sufficient throttle
                ki_a = 0.25
                th_cap = self.cfg.accel_throttle_max
                self._accel_throttle_cmd = max(self._accel_throttle_cmd, 0.06)
            elif th_ff < 0.05 and speed_pos < 0.05:
                # Two-stage flat standstill soft-launch:
                # - 0.00..0.28 s: hold <= 0.0085
                # - 0.28..0.60 s: ultra-gentle +0.015/s creep (0.0085 -> 0.0133) so MetaCar breaks
                #   static friction at ~0.011-0.013 (< 4.8 m/s^2) instead of overshooting to 0.023
                # - > 0.60 s: +0.28/s ramp for nominal sedan plants with higher static friction
                ki_a = 0.09
                t_st = self._standstill_accel_time
                if t_st <= 0.28:
                    th_cap = 0.0085
                elif t_st <= 0.60:
                    th_cap = 0.0085 + 0.015 * (t_st - 0.28)
                else:
                    th_cap = min(self.cfg.accel_throttle_max, 0.0133 + 0.28 * (t_st - 0.60))
            elif ht_1st_flat:
                ki_a = 0.05 if a_err >= 0.0 else 0.24
                th_cap = cap_1st_ht
            elif speed_pos < self.cfg.low_speed_gear_mps:
                # Closed-loop 1st-gear integration adapts cleanly to both MetaCar's high-torque
                # 1st gear and nominal sedan plants without hard-stalling acceleration.
                ki_a = 0.14 if a_err >= 0.0 else 0.22
                th_cap = self.cfg.accel_throttle_max
            else:
                # Above 1st-gear band (>= 4.6 m/s): ramp decisively up to 1.0 if accel stalls near gear shift
                ki_a = 0.38 if (a_err >= 0.0 and a_est < 0.8) else (0.28 if a_err >= 0.0 else 0.28)
                th_cap = self.cfg.accel_throttle_max

            self._accel_throttle_cmd = clamp(
                self._accel_throttle_cmd + ki_a * a_err * dt_eff,
                0.0,
                th_cap,
            )
            # Cap uphill feedforward in ACCEL to 15-deg nominal gravity compensation (0.36) so
            # standstill uphill starts never roll back while avoiding extreme > 5 m/s^2 launches.
            eff_th_ff = min(th_ff, 0.36)
            net = self._accel_throttle_cmd + eff_th_ff - br_ff
            if net >= 0.0:
                raw_throttle = clamp(net, 0.0, th_cap if th_ff < 0.05 else self.cfg.accel_throttle_max)
            else:
                raw_brake = clamp(-net, 0.0, self.cfg.decel_brake_max)

        elif self.state == LongitudinalState.CRUISE:
            self._hold_elapsed = 0.0
            self._reverse_throttle_cmd = 0.0
            self._accel_throttle_cmd = self._prev_throttle
            v_err = v_target - travel_speed
            self._cruise_integral = clamp(
                self._cruise_integral + v_err * dt_eff,
                -self.cfg.cruise_integral_limit / max(self.cfg.ki_cruise, 1e-4),
                self.cfg.cruise_integral_limit / max(self.cfg.ki_cruise, 1e-4),
            )
            if ht_1st_flat:
                # In MetaCar's high-torque 1st gear (< 4.6 m/s), nominal cruise_throttle_ff=0.08
                # causes +6..+11 m/s^2 sawtooth surges! Use gentle 1st-gear cruise trim instead.
                u = (
                    0.22 * self.cfg.kp_cruise_throttle * v_err
                    + 0.22 * self.cfg.ki_cruise * self._cruise_integral
                    + 0.008
                    + th_ff
                    - br_ff
                )
                cruise_th_max = cap_1st_ht
            else:
                u = (
                    self.cfg.kp_cruise_throttle * v_err
                    + self.cfg.ki_cruise * self._cruise_integral
                    + self.cfg.cruise_throttle_ff
                    + th_ff
                    - br_ff
                )
                cruise_th_max = self.cfg.accel_throttle_max
            if u >= 0.0:
                raw_throttle = clamp(u, 0.0, cruise_th_max)
            else:
                ratio = self.cfg.kp_cruise_brake / max(self.cfg.kp_cruise_throttle, 1e-4)
                raw_brake = clamp(-u * ratio, 0.0, self.cfg.decel_brake_max)

        elif self.state == LongitudinalState.DECEL:
            self._cruise_integral = 0.0
            self._hold_elapsed = 0.0
            self._accel_throttle_cmd = 0.0
            self._reverse_throttle_cmd = 0.0
            overspeed = max(0.0, travel_speed - v_target)
            a_req = 0.0
            if stop_distance is not None and stop_distance > 0.1:
                a_req = max(0.0, (speed_pos * speed_pos - v_target * v_target) / (2.0 * max(stop_distance, 0.5)))
            net_brake = (
                self.cfg.kp_decel_speed * overspeed
                + self.cfg.kp_decel_req * a_req
                + br_ff
                - 0.75 * th_ff
            )
            brake_cap = clamp(self.cfg.decel_brake_max + br_ff - 0.4 * th_ff, 0.25, 0.85)
            raw_brake = clamp(net_brake, 0.0, brake_cap)
            raw_throttle = 0.0

        elif self.state == LongitudinalState.PRECISION_STOP:
            self._cruise_integral = 0.0
            self._hold_elapsed = 0.0
            self._reverse_throttle_cmd = 0.0
            d_rem = max(0.0, stop_distance if stop_distance is not None else 0.0)
            if d_rem <= self.cfg.precision_stop_tol:
                v_des = 0.0
            else:
                d_eff = max(0.0, d_rem - 0.5 * self.cfg.precision_stop_tol)
                v_des = min(v_target, 0.85 * d_eff, math.sqrt(2.0 * 0.50 * self.cfg.comfort_decel * d_eff))

            # Anti-rollback handling: if vehicle rolls backwards on an uphill slope while approaching stop point
            if travel_speed < -0.02:
                if d_rem <= self.cfg.precision_stop_tol + 0.08 or v_des <= 0.02:
                    # Already at or near target (or blocked): arrest rollback immediately with firm brake
                    self._accel_throttle_cmd = 0.0
                    raw_throttle = 0.0
                    raw_brake = clamp(0.60 + 0.40 * slope_scale, 0.60, 1.0)
                    if abs_speed <= 0.15:
                        gear = GearMode.PARKING
                        raw_brake = 1.0
                else:
                    # Still short of target: closed-loop anti-rollback climb without 1-frame high-torque lunge
                    creep_cap = clamp(0.22 + th_ff, 0.22, 0.68)
                    a_des_rb = clamp(1.8 + 1.5 * (v_des - travel_speed), 1.0, 2.4)
                    a_meas_rb = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
                    ki_rb = 0.75 if a_meas_rb < -0.20 else 0.25
                    self._accel_throttle_cmd = clamp(
                        max(self._accel_throttle_cmd, 0.05) + ki_rb * (a_des_rb - a_meas_rb) * dt_eff,
                        0.04,
                        creep_cap,
                    )
                    raw_throttle = clamp(self._accel_throttle_cmd, 0.04, creep_cap)
                    raw_brake = 0.0
            elif d_rem <= self.cfg.precision_stop_tol or (
                travel_speed > v_des + (0.45 if th_ff >= 0.05 else 0.02)
            ):
                self._accel_throttle_cmd = 0.0
                if d_rem <= self.cfg.precision_stop_tol and abs_speed <= 0.15:
                    # Arrived within tolerance at standstill -> lock PARKING immediately
                    gear = GearMode.PARKING
                    raw_brake = 1.0
                    raw_throttle = 0.0
                else:
                    a_req = (speed_pos * speed_pos) / (2.0 * max(d_rem, 0.25))
                    # While still approaching on an uphill slope (d_rem > 0.18 m), let gravity assist
                    # deceleration so the car doesn't stop short; right at the line (<= 0.18 m), apply full brake.
                    uphill_relief = 0.90 * th_ff if (d_rem > 0.18 and speed_pos > 0.15) else 0.0
                    net_brake = (
                        self.cfg.stop_brake_min
                        + self.cfg.kp_stop_brake * max(0.0, travel_speed - v_des)
                        + 0.08 * min(a_req, self.cfg.max_accel_target)
                        + br_ff
                        - uphill_relief
                    )
                    min_slope_br = (0.35 * slope_scale) if (d_rem <= 0.18 and speed_pos <= 0.25 and th_ff > 0.05) else 0.0
                    brake_cap = clamp(self.cfg.stop_brake_max + br_ff - (0.4 * th_ff if d_rem > 0.18 else 0.0), 0.24, 0.85)
                    raw_brake = clamp(max(net_brake, min_slope_br), 0.0, brake_cap)
                    raw_throttle = 0.0
            else:
                # Moving forward near/below v_des:
                # 1) On flat/downhill roads within 0.75 m while still rolling (>= 0.20 m/s), coast smoothly.
                # 2) On flat roads, keep a small coasting deadband [v_des - 0.16, v_des + 0.02] while rolling
                #    so the controller does not chatter brake -> throttle -> brake during stop flare.
                if (
                    (th_ff < 0.05 and d_rem < 0.75 and travel_speed >= 0.20)
                    or (th_ff < 0.05 and br_ff < 0.05 and travel_speed >= max(0.25, v_des - 0.16))
                ):
                    self._accel_throttle_cmd = 0.0
                    raw_throttle = 0.0
                    raw_brake = 0.0
                elif th_ff < 0.05:
                    # Closed-loop gentle creep: naturally stays ~0.01-0.02 on high-torque MetaCar 1st gear
                    # and ~0.08-0.14 on standard sedan plants without causing >5 m/s^2 lunges.
                    creep_max = cap_1st_ht if ht_1st_flat else 0.16
                    ki_crp = 0.05 if ht_1st_flat else 0.10
                    a_des_creep = clamp(1.2 * (v_des - travel_speed), 0.25, 1.2)
                    a_meas_creep = max(a_est, self._inst_accel) if self._inst_accel > 0.0 else a_est
                    self._accel_throttle_cmd = clamp(
                        self._accel_throttle_cmd + ki_crp * (a_des_creep - a_meas_creep) * dt_eff,
                        0.0,
                        creep_max,
                    )
                    raw_throttle = clamp(self._accel_throttle_cmd - 0.5 * br_ff, 0.0, creep_max)
                    raw_brake = 0.0
                else:
                    # Continuous uphill closed-loop velocity/acceleration tracker:
                    # modulates throttle smoothly around gravity equilibrium (both positive and mild
                    # negative a_des) without bang-bang throttle drops that cause rollback oscillation
                    # or +13 m/s^2 high-torque lunges on MetaCar!
                    creep_cap = clamp(0.22 + th_ff, 0.22, 0.68)
                    a_des_up = clamp(1.8 * (v_des - travel_speed), -1.2, 1.3)
                    a_meas_up = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
                    a_err_up = a_des_up - a_meas_up
                    if a_meas_up < -0.20 and a_err_up > 0.0:
                        ki_up = 0.75
                    elif a_err_up >= 0.0:
                        ki_up = 0.22
                    else:
                        ki_up = 0.35
                    if self._accel_throttle_cmd < 0.04 and a_des_up > 0.0:
                        self._accel_throttle_cmd = min(0.05, 0.25 * th_ff)
                    self._accel_throttle_cmd = clamp(
                        self._accel_throttle_cmd + ki_up * a_err_up * dt_eff,
                        0.0,
                        creep_cap,
                    )
                    if self._accel_throttle_cmd <= 1e-4 and travel_speed > v_des + 0.05:
                        raw_throttle = 0.0
                        raw_brake = clamp(self.cfg.kp_stop_brake * (travel_speed - v_des), 0.0, 0.30)
                    else:
                        raw_throttle = clamp(self._accel_throttle_cmd, 0.0, creep_cap)
                        raw_brake = 0.0

        elif self.state == LongitudinalState.HOLD:
            self._cruise_integral = 0.0
            self._accel_throttle_cmd = 0.0
            self._reverse_throttle_cmd = 0.0
            if abs_speed <= 0.15:
                self._hold_elapsed += dt_eff
            raw_throttle = 0.0
            lock_speed_thresh = 0.22 if abs(slope_rad) > math.radians(5.0) else 0.10
            should_park_gear = force_hold or (stop_distance is not None)
            if abs_speed <= lock_speed_thresh and should_park_gear:
                # Engage PARKING gear once stopped at an actual stop/parking target (prevents Unity
                # WheelCollider jitter & slope rollback); for temporary traffic stops behind a moving
                # vehicle (stop_distance=None), stay in DRIVE with firm brake for instant resumption.
                gear = GearMode.PARKING
                raw_brake = 1.0
            else:
                raw_brake = clamp(
                    0.35 + self.cfg.hold_brake_slope_extra * slope_scale,
                    0.35,
                    0.95,
                )

        elif self.state == LongitudinalState.REVERSE:
            self._cruise_integral = 0.0
            self._hold_elapsed = 0.0
            self._accel_throttle_cmd = 0.0
            v_err = v_target - travel_speed
            if travel_speed < -0.05 and v_target <= 0.05:
                # Rolling forward downslope while trying to stop in reverse -> firm brake
                raw_throttle = 0.0
                raw_brake = clamp(0.55 + 0.40 * slope_scale, 0.55, 1.0)
            elif v_err >= -0.05:
                # Closed-loop gentle reverse acceleration to avoid MetaCar reverse-gear launch spikes
                a_des_rev = clamp(0.75 * max(0.0, v_err), 0.35, 1.6)
                a_meas_rev = max(a_est, self._inst_accel) if self._inst_accel > 0.0 else a_est
                a_err_rev = a_des_rev - a_meas_rev
                ht_rev_flat = self._high_torque_1st_gear and th_ff < 0.05
                rev_cap = min(self.cfg.reverse_throttle_max, 0.024 + 0.025 * max(0.0, self._low_speed_stall_time - 0.50)) if ht_rev_flat else self.cfg.reverse_throttle_max
                ki_rev = (0.05 if a_err_rev >= 0.0 else 0.24) if ht_rev_flat else (0.10 if a_err_rev >= 0.0 else 0.22)
                self._reverse_throttle_cmd = clamp(
                    self._reverse_throttle_cmd + ki_rev * a_err_rev * dt_eff,
                    0.0,
                    rev_cap,
                )
                net_rev = self._reverse_throttle_cmd + th_ff - br_ff
                if net_rev >= 0.0:
                    raw_throttle = clamp(net_rev, 0.0, rev_cap if ht_rev_flat else self.cfg.reverse_throttle_max)
                    raw_brake = 0.0
                else:
                    raw_throttle = 0.0
                    raw_brake = clamp(-net_rev, 0.0, self.cfg.stop_brake_max)
            else:
                self._reverse_throttle_cmd = 0.0
                raw_throttle = 0.0
                raw_brake = clamp(
                    self.cfg.kp_reverse_brake * (-v_err) + br_ff - 0.35 * th_ff,
                    0.0,
                    self.cfg.stop_brake_max,
                )

        # Ensure raw commands are mutually exclusive before guardrails
        if raw_brake > 0.0:
            raw_throttle = 0.0

        # Smooth moving brake cap on MetaCar's ultra-sensitive (~35-40 m/s^2) hydraulic brake system
        # (never applied on steep downhill br_ff >= 0.05, HOLD/PARKING, or near-standstill <= 0.30 m/s).
        metacar_brake_mode = (
            (self._high_gain_brake or self._high_torque_1st_gear)
            and abs_speed > 0.30
            and br_ff < 0.05
            and self.state != LongitudinalState.HOLD
            and gear != GearMode.PARKING
        )
        if metacar_brake_mode and raw_brake > 0.0:
            urgent_stop = stop_distance is not None and stop_distance < 0.35 and speed_pos > 0.55
            hg_brake_cap = 0.15 if urgent_stop else 0.105
            raw_brake = min(raw_brake, hg_brake_cap)

        # Guardrail (a): Instantaneous + sliding-window acceleration feedback derating + adaptive cap
        # Skip brake derating when actively locking standstill in HOLD/PARKING (especially on steep slopes!)
        if gear == GearMode.PARKING:
            throttle_guarded, brake_guarded, th_cut, br_cut = 0.0, raw_brake, False, False
        elif upshift_caught:
            # 1st->2nd gear upshift just bit: cut throttle to 0 immediately on this frame!
            throttle_guarded, brake_guarded, th_cut, br_cut = 0.0, raw_brake, True, False
        else:
            throttle_guarded, brake_guarded, th_cut, br_cut = self._apply_accel_guard(
                raw_throttle, raw_brake, a_est, self._inst_accel, abs_speed, dt_eff
            )

        # Guardrail (b): Per-step slew-rate limiter with strict throttle/brake mutual exclusion
        if gear == GearMode.PARKING or (self.state == LongitudinalState.HOLD and abs_speed <= 0.12):
            # Firm standstill hold in PARKING gear once stopped
            throttle = 0.0
            brake = max(brake_guarded, self._prev_brake)
        elif brake_guarded > 0.0 or br_cut:
            # Braking (including instant zero-cut when br_cut reduced brake_guarded to 0.0!)
            throttle = 0.0
            eff_br_slew_up = 0.45 if metacar_brake_mode else self.cfg.brake_slew_up
            if br_cut:
                # Allow immediate brake reduction (all the way to 0.0) when deceleration exceeds guard
                brake = min(brake_guarded, self._prev_brake + eff_br_slew_up * dt_eff)
            else:
                brake = clamp(
                    brake_guarded,
                    self._prev_brake - self.cfg.brake_slew_down * dt_eff,
                    self._prev_brake + eff_br_slew_up * dt_eff,
                )
        elif throttle_guarded > 0.0 or th_cut:
            # Accelerating (including instant zero-cut when th_cut reduced throttle_guarded to 0.0!)
            brake = 0.0
            if self.state == LongitudinalState.PRECISION_STOP:
                if th_ff >= 0.05:
                    eff_slew_up = 1.15 if (a_est < -0.20 or travel_speed < 0.0) else 0.45
                else:
                    eff_slew_up = 0.07 if ht_1st_flat else 0.25
            elif (
                speed_pos < self.cfg.low_speed_gear_mps
                and th_ff < 0.05
                and self.state in (LongitudinalState.ACCEL, LongitudinalState.CRUISE, LongitudinalState.REVERSE)
            ):
                eff_slew_up = 0.06 if self._high_torque_1st_gear else self.cfg.low_speed_slew_up
            else:
                eff_slew_up = self.cfg.throttle_slew_up

            if th_cut:
                # Allow immediate throttle cut (all the way to 0.0) when acceleration exceeds guard
                throttle = min(throttle_guarded, self._prev_throttle + eff_slew_up * dt_eff)
            else:
                # Never jump straight to full th_ff during PRECISION_STOP (prevents uphill creep lunge);
                # allow gravity-matching base floor only when launching uphill from standstill in ACCEL.
                slew_base = (
                    max(self._prev_throttle, min(th_ff, 0.36))
                    if (th_ff > 0.05 and self.state == LongitudinalState.ACCEL and travel_speed < 0.25)
                    else self._prev_throttle
                )
                throttle = clamp(
                    throttle_guarded,
                    self._prev_throttle - self.cfg.throttle_slew_down * dt_eff,
                    slew_base + eff_slew_up * dt_eff,
                )
        else:
            # Coasting: cleanly zero both or smoothly release whichever was previously pressed
            if self._prev_brake > 0.0:
                throttle = 0.0
                brake = max(0.0, self._prev_brake - self.cfg.brake_slew_down * dt_eff)
            else:
                brake = 0.0
                throttle = max(0.0, self._prev_throttle - self.cfg.throttle_slew_down * dt_eff)

        throttle = clamp(throttle, 0.0, 1.0)
        brake = clamp(brake, 0.0, 1.0)

        # Hard invariant: strictly never press throttle and brake at the same time
        if throttle > 0.0 and brake > 0.0:
            if raw_brake > 0.0 or brake >= throttle:
                throttle = 0.0
            else:
                brake = 0.0

        self._prev_throttle = throttle
        self._prev_brake = brake
        self._recent_throttles.append(throttle)
        self._recent_brakes.append(brake)

        return LongitudinalOutput(
            throttle=throttle,
            brake=brake,
            gear=gear,
            state=self.state,
            target_speed=v_target,
            estimated_accel=a_est,
            hold_elapsed=self._hold_elapsed,
            hold_complete=self._hold_elapsed >= hold_dur,
        )

    def _apply_accel_guard(
        self,
        throttle: float,
        brake: float,
        a_est: float,
        a_inst: float,
        speed: float,
        dt: float,
    ) -> tuple[float, float, bool, bool]:
        """Derate throttle/brake using both instantaneous and windowed accel + brake adaptive cap."""
        span = max(self._guard_hard - self._guard_start, 0.3)
        # Weight windowed accel fully and damp single-frame instantaneous jitter slightly so
        # transient 1-frame velocity noise near 4.8-5.2 m/s does not needlessly zero throttle,
        # while genuine > 4.2 m/s^2 acceleration spikes are still aggressively cut below 5.0 m/s^2.
        a_pos = max(a_est, 0.85 * a_inst)
        a_neg = max(-a_est, -a_inst)

        if a_neg > self._guard_hard and self._prev_brake > 0.05 and speed > 0.35:
            self._dyn_brake_scale = max(0.35, self._dyn_brake_scale * 0.85)
        elif a_neg < self._guard_start * 0.65:
            self._dyn_brake_scale = min(1.0, self._dyn_brake_scale + 0.05 * dt)

        if speed > 0.25:
            brake *= self._dyn_brake_scale

        th_cut = False
        br_cut = False

        if a_pos > self._guard_start and throttle > 0.0:
            scale = clamp(1.0 - (a_pos - self._guard_start) / span, 0.0, 1.0)
            throttle = min(throttle * scale, self._prev_throttle * scale)
            self._accel_throttle_cmd = min(self._accel_throttle_cmd, throttle)
            self._reverse_throttle_cmd = min(self._reverse_throttle_cmd, throttle)
            th_cut = True

        if a_neg > self._guard_start and brake > 0.0 and speed > 0.25:
            scale = clamp(1.0 - (a_neg - self._guard_start) / span, 0.0, 1.0)
            brake = min(brake * scale, self._prev_brake * scale)
            br_cut = True

        return throttle, brake, th_cut, br_cut
