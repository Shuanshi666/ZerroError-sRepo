"""State Machine + Linear Continuous Mapping longitudinal controller with TC & ABS supervision.

Architecture:
1. 6-state longitudinal state machine (ACCEL / CRUISE / DECEL / PRECISION_STOP / HOLD / REVERSE)
   with continuous linear throttle/brake mapping and slope gravity feedforward.
2. Automotive-inspired Traction Control (TC) supervisory layer:
   - Standstill Launch Control (LC) & anti-jitter deadband
   - Anti-clutch-slam spool-up torque envelope for high-torque 1st gear & reverse
   - Jerk-predictive torque feathering (compensating MetaCar's 2-3 frame actuator lag)
   - Shift Torque Management (STM): pulsed 1st->2nd kickdown + immediate pre-engagement torque cut
3. Automotive-inspired Anti-lock Braking System (ABS) supervisory layer:
   - Online hydraulic brake gain / effective ceiling estimation
   - Bosch-style 3-phase hydraulic modulation (APPLY / HOLD / RELEASE) with jerk prediction
   - Standstill HOLD hysteresis & gentle PARKING lockup to eliminate WheelCollider bounce
"""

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


class ABSPhase(Enum):
    """Bosch-style 3-phase ABS hydraulic pressure modulation state."""

    OFF = "OFF"
    APPLY = "APPLY"
    HOLD = "HOLD"
    RELEASE = "RELEASE"


class ShiftStage(Enum):
    """TC Shift Torque Management (STM) stages for smooth 1st->2nd upshift."""

    IDLE = "IDLE"
    PROBE = "PROBE"
    KICK = "KICK"
    TORQUE_CUT = "TORQUE_CUT"
    VERIFY = "VERIFY"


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
    tc_active: bool = False  # True when Traction Control actively limited/feathered throttle
    abs_phase: ABSPhase = ABSPhase.OFF  # Active ABS hydraulic modulation phase
    shift_stage: ShiftStage = ShiftStage.IDLE  # Active TC Shift Torque Management stage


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
        self._prev_inst_accel: float = 0.0
        self._inst_accel: float = 0.0
        self._raw_jerk: float = 0.0
        self._jerk_ema: float = 0.0
        self._estimated_accel: float = 0.0
        self._accel_throttle_cmd: float = 0.0
        self._reverse_throttle_cmd: float = 0.0
        self._dyn_brake_scale: float = 1.0
        # Online powertrain & hydraulic brake gain observers
        self._high_torque_1st_gear: bool = False
        self._high_gain_brake: bool = False
        self._in_high_gear: bool = False
        self._ever_in_high_gear: bool = False
        self._standstill_accel_time: float = 0.0
        self._saw_standstill_jitter: bool = False
        self._launch_cut_used: bool = False
        self._launch_cut_prev: bool = False
        self._post_hold_relaunch: bool = False
        self._gear_shift_hold_time: float = 0.0
        self._low_speed_stall_time: float = 0.0
        self._slope_rollback_unresponsive_time: float = 0.0
        self._slope_stiff_dz_detected: bool = False
        self._slope_deadzone_boost: float = 0.0
        self._recent_throttles: deque[float] = deque(maxlen=5)
        self._recent_brakes: deque[float] = deque(maxlen=5)
        # TC adaptive torque scale & Shift Torque Management (STM) state
        self._tc_1st_gain_scale: float = 1.0
        self._shift_stage: ShiftStage = ShiftStage.IDLE
        self._shift_stage_frames: int = 0
        self._shift_attempt: int = 0
        self._shift_plateau_time: float = 0.0
        self._shift_stm_exhausted: bool = False
        # ABS 3-phase hydraulic modulator & adaptive brake limit
        self._abs_brake_ceiling: float = 0.088
        self._abs_phase: ABSPhase = ABSPhase.OFF
        self._abs_low_decel_time: float = 0.0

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
        self._prev_inst_accel = 0.0
        self._inst_accel = 0.0
        self._raw_jerk = 0.0
        self._jerk_ema = 0.0
        self._estimated_accel = 0.0
        self._accel_throttle_cmd = 0.0
        self._reverse_throttle_cmd = 0.0
        self._dyn_brake_scale = 1.0
        self._high_torque_1st_gear = False
        self._high_gain_brake = False
        self._in_high_gear = False
        self._ever_in_high_gear = False
        self._standstill_accel_time = 0.0
        self._saw_standstill_jitter = False
        self._launch_cut_used = False
        self._launch_cut_prev = False
        self._post_hold_relaunch = False
        self._gear_shift_hold_time = 0.0
        self._low_speed_stall_time = 0.0
        self._slope_rollback_unresponsive_time = 0.0
        self._slope_stiff_dz_detected = False
        self._slope_deadzone_boost = 0.0
        self._recent_throttles.clear()
        self._recent_brakes.clear()
        self._tc_1st_gain_scale = 1.0
        self._shift_stage = ShiftStage.IDLE
        self._shift_stage_frames = 0
        self._shift_attempt = 0
        self._shift_plateau_time = 0.0
        self._shift_stm_exhausted = False
        self._abs_brake_ceiling = 0.088
        self._abs_phase = ABSPhase.OFF
        self._abs_low_decel_time = 0.0

    def copy_plant_identification_from(self, other: LongitudinalController) -> None:
        """Inherit online powertrain / hydraulic brake plant identification across controller handoffs."""
        self._high_torque_1st_gear = self._high_torque_1st_gear or other._high_torque_1st_gear
        self._high_gain_brake = self._high_gain_brake or other._high_gain_brake
        self._tc_1st_gain_scale = min(self._tc_1st_gain_scale, other._tc_1st_gain_scale)
        self._abs_brake_ceiling = min(self._abs_brake_ceiling, other._abs_brake_ceiling)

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
        """Estimate instantaneous acceleration, longitudinal jerk (EMA), and sliding-window accel."""
        dt_eff = max(dt, 1e-3)
        self._prev_inst_accel = self._inst_accel
        if self._prev_speed is not None:
            self._inst_accel = clamp((speed - self._prev_speed) / dt_eff, -20.0, 20.0)
            raw_jerk = clamp((self._inst_accel - self._prev_inst_accel) / dt_eff, -120.0, 120.0)
            self._raw_jerk = raw_jerk
            self._jerk_ema = 0.55 * raw_jerk + 0.45 * self._jerk_ema
        else:
            self._inst_accel = 0.0
            self._raw_jerk = 0.0
            self._jerk_ema = 0.0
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
            # Keep HOLD latched in reverse once stopped within slot tolerance so Unity
            # WheelCollider micro-bounces cannot chatter between HOLD and REVERSE.
            if self.state == LongitudinalState.HOLD:
                if force_hold or (
                    stop_distance is not None
                    and stop_distance <= self.cfg.precision_stop_tol + 0.06
                    and v_target <= 0.05
                    and abs_speed <= 0.40
                ):
                    return LongitudinalState.HOLD
            if stop_distance is not None and stop_distance <= self.cfg.precision_stop_tol and abs_speed <= stop_speed_tol:
                return LongitudinalState.HOLD
            return LongitudinalState.REVERSE

        # Stay in HOLD once entered until hold_duration completes or target clears.
        # For traffic stops behind a lead vehicle (stop_distance is None, v_target <= 0.25),
        # keep HOLD latched so minor WheelCollider micro-bounces (-0.06 m/s) cannot chatter
        # between HOLD (brake=0.35) and ACCEL (throttle>0).
        if self.state == LongitudinalState.HOLD:
            if stop_distance is None:
                if v_target > 0.25:
                    self._hold_elapsed = 0.0
                else:
                    return LongitudinalState.HOLD
            elif stop_distance > self.cfg.precision_stop_enter_dist and v_target > 0.5:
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
        if v_err > self.cfg.cruise_band_mps or (travel_speed < -0.05 and v_target > 0.15):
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
        steering_cmd: float = 0.0,
        actual_gear: GearMode | None = None,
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

        prev_state = self.state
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
        a_grav_eff = self.cfg.gravity * math.sin(eff_slope)
        th_ff, br_ff = self._slope_feedforward(eff_slope)
        slope_scale = min(1.0, abs(math.sin(slope_rad)) / math.sin(math.radians(15.0)))

        # Online powertrain & hydraulic brake gain observers using 5-frame peak history
        # (immune to 2-3 frame actuator lag; compensates gravity so detection also works on slopes!).
        peak_recent_th = max(self._recent_throttles) if self._recent_throttles else self._prev_throttle
        peak_recent_br = max(self._recent_brakes) if self._recent_brakes else self._prev_brake
        a_drive_est = self._inst_accel + max(a_grav_eff, 0.0)
        a_brake_est = (-self._inst_accel) - max(-a_grav_eff, 0.0)
        if (
            speed_pos < self.cfg.low_speed_gear_mps
            and 0.002 < peak_recent_th < 0.055
            and a_drive_est > (1.1 if th_ff < 0.05 else 1.8)
            and (a_drive_est / peak_recent_th) > 45.0
        ):
            self._high_torque_1st_gear = True
        if (
            abs_speed > 0.35
            and th_ff < 0.05
            and 0.015 < peak_recent_br < 0.20
            and a_brake_est > 1.6
            and (a_brake_est / peak_recent_br) > 18.0
        ):
            self._high_gain_brake = True

        # Effective gravity feedforward on MetaCar high-torque 1st gear / high-gain hydraulic brake:
        # - In 2nd+ gear (e.g. e16 after upshift, _ever_in_high_gear=True) or standard sedan plants,
        #   retain full nominal th_ff (~0.35 at 15 deg).
        # - In MetaCar 1st gear on a slope (e.g. e24/e23 slope bay parking, never upshifted),
        #   1st-gear gain is ~150-380 m/s^2 per 1.0 throttle, so ~0.0085 * a_grav balances gravity!
        # - On MetaCar downhill (~38 m/s^2 per 1.0 brake), ~0.028 * (-a_grav) balances downhill gravity!
        metacar_plant = self._high_torque_1st_gear or self._high_gain_brake
        ht_1st_slope = self._high_torque_1st_gear and (not self._ever_in_high_gear) and (th_ff >= 0.05)
        # Smooth speed-scheduled 1st-gear uphill feedforward:
        # Starts gentle (0.0054 -> ~0.0094 on 10.2 deg) so linear 540-gain hills stay < 4.3 m/s^2,
        # while adaptive stall ramp (delay=0.40s) lifts nonlinear MetaCar hills (deadzone ~0.0093) to 0.0125-0.0140!
        v_blend = clamp((speed_pos - 0.8) / 1.8, 0.0, 1.0)
        slope_th_gain_1st = 0.0054 + (0.0082 - 0.0054) * v_blend
        eff_th_ff = min(th_ff, slope_th_gain_1st * max(a_grav_eff, 0.0)) if ht_1st_slope else min(th_ff, 0.36)
        eff_br_ff = min(br_ff, 0.028 * max(-a_grav_eff, 0.0)) if (metacar_plant and br_ff >= 0.05) else br_ff

        # Detect flat-ground re-launch from a completed stop (e.g. red light HOLD -> green ACCEL)
        # while high-torque 1st gear is already identified (never active on initial launch!).
        if (
            prev_state in (LongitudinalState.HOLD, LongitudinalState.PRECISION_STOP)
            and self.state == LongitudinalState.ACCEL
            and self._high_torque_1st_gear
            and th_ff < 0.05
            and speed_pos < 0.15
        ):
            self._post_hold_relaunch = True
        elif self.state != LongitudinalState.ACCEL or speed_pos >= 5.05 or th_ff >= 0.05:
            self._post_hold_relaunch = False

        # Gear-state observer for MetaCar (1st gear vs 2nd+ gear)
        if reverse or self.state == LongitudinalState.HOLD or speed_pos < 3.0:
            self._in_high_gear = False
            self._shift_stm_exhausted = False
            self._reset_shift_stm()
        elif (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and speed_pos > 5.25
            and (a_est > 0.25 or self._inst_accel > 0.35 or speed_pos > 5.50)
        ):
            # 1st gear physically rev-limits at ~5.05-5.13 m/s, so accelerating past 5.25 m/s
            # (or reaching > 5.50 m/s) unconditionally proves 2nd+ gear (breaks peak_th < 0.03 Catch-22!).
            self._in_high_gear = True
            self._ever_in_high_gear = True
            self._reset_shift_stm()

        # MetaCar often stays in 2nd gear when slowing to 0.5-3.0 m/s without a full stop (e.g. Roundabout):
        # if previously in 2nd gear and sustained >= 0.032 throttle produces < 0.50 m/s^2 (impossible in 1st gear!),
        # confirm 2nd gear so the vehicle does not crawl at 0.6 m/s under the 1st-gear 0.045 ceiling.
        if (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and self._ever_in_high_gear
            and not reverse
            and self.state != LongitudinalState.HOLD
            and th_ff < 0.05
            and speed_pos >= 0.45
            and self._low_speed_stall_time >= 1.2
            and self._prev_throttle >= 0.032
            and -0.15 <= a_est < 0.50
            and self._inst_accel < 0.65
        ):
            self._in_high_gear = True
            self._reset_shift_stm()

        # Adaptive TC 1st-gear torque scale (uses 5-frame peak_recent_th so learning still triggers
        # even after TC already cut _prev_throttle to 0.000 before the 2-frame lagged peak arrives!).
        if self._high_torque_1st_gear and not self._in_high_gear and th_ff < 0.05:
            if self._inst_accel > 3.7 and peak_recent_th > 0.003:
                decay = 0.90 if self._inst_accel > 4.2 else 0.95
                self._tc_1st_gain_scale = max(0.70, self._tc_1st_gain_scale * decay)
            elif 0.25 <= self._inst_accel <= 1.8:
                self._tc_1st_gain_scale = min(1.0, self._tc_1st_gain_scale + 0.035 * dt_eff)

        # TC Shift Torque Management (STM) eligibility: wait until 1st gear actually reaches
        # its ~4.80-5.13 m/s rev-limiter plateau before initiating pulsed 1st->2nd upshift.
        # Strict upper speed bound (<= 5.40 m/s) prevents STM from EVER firing 1.0 kickdown in 2nd+ gear!
        in_post_kick = self._shift_stage in (ShiftStage.TORQUE_CUT, ShiftStage.VERIFY)
        min_stm_v = 4.45 if in_post_kick else 4.78
        stm_want_upshift = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and not self._shift_stm_exhausted
            and not reverse
            and th_ff < 0.05
            and self.state == LongitudinalState.ACCEL
            and v_target > 5.10
            and min_stm_v <= speed_pos <= 5.40
        )
        if (
            stm_want_upshift
            and self._shift_stage == ShiftStage.IDLE
            and 4.82 <= speed_pos <= 5.30
            and a_est < 0.25
            and self._inst_accel < 0.35
        ):
            self._shift_plateau_time += dt_eff
            if self._shift_plateau_time >= 0.06:
                self._shift_stage = ShiftStage.PROBE
                self._shift_stage_frames = 0
                # Real MetaCar logs (11/11 scenes) confirm 2-frame 1.0 kickdown triggers 1->2 upshift
                # cleanly (1-frame never triggers); starting at 2 saves 0.33 s of coasting loss.
                self._shift_attempt = max(2, self._shift_attempt)
        elif self._shift_stage == ShiftStage.IDLE:
            self._shift_plateau_time = max(0.0, self._shift_plateau_time - 2.0 * dt_eff)

        if not stm_want_upshift and self._shift_stage != ShiftStage.IDLE:
            # Hard safety abort: never fire a 1.0 kickdown below 4.78 m/s where 1st gear could bite!
            keep_attempt = self.state == LongitudinalState.ACCEL and v_target > 5.10 and not reverse and speed_pos <= 5.40
            saved_attempt = self._shift_attempt if keep_attempt else 0
            self._reset_shift_stm()
            self._shift_attempt = saved_attempt

        # Stay in smooth TC 1st-gear mode all the way through 1st-gear pull (up to 5.35 m/s)
        # until STM or high-gear takes over -> prevents premature 0.022->0.079 jump while in 1st gear,
        # while speed_pos <= 5.35 guarantees 2nd+ gear can never stay trapped in 1st-gear cap!
        ht_1st_flat = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and th_ff < 0.05
            and speed_pos <= 5.35
            and (
                speed_pos < 4.72
                or (self._shift_stage == ShiftStage.IDLE and not self._shift_stm_exhausted)
            )
        )

        # TC Anti-Clutch-Slam Spool-Up Torque Ceiling (1st gear):
        # Require STEADY low-jerk acceleration before declaring clutch_coupled=True so the torque
        # ceiling NEVER steps up +50% right during a high-jerk clutch bite (fixes f=57..58 +5.2..+6.1 spikes!).
        clutch_coupled = (
            (a_est >= 0.35)
            and (self._inst_accel >= 0.25)
            and (self._jerk_ema < 8.0)
            and (self._raw_jerk < 10.0)
        )
        th_stall_min = 0.0035 if self._post_hold_relaunch else 0.004
        if (
            (ht_1st_flat or ht_1st_slope)
            and speed_pos < 5.05
            and (v_target - travel_speed) > (0.12 if ht_1st_slope else 0.35)
            and (a_est < 0.30 or travel_speed < (-0.001 if ht_1st_slope else -0.03))
            and self._prev_throttle > th_stall_min
        ):
            self._low_speed_stall_time += dt_eff
        else:
            self._low_speed_stall_time = max(0.0, self._low_speed_stall_time - 2.0 * dt_eff)
        if not clutch_coupled:
            if speed_pos < 0.70:
                base_1st_cap = 0.0040
            elif speed_pos < 1.35:
                base_1st_cap = 0.0056
            elif speed_pos < 2.35:
                base_1st_cap = 0.0070
            elif speed_pos < 3.40:
                base_1st_cap = 0.0108
            else:
                base_1st_cap = 0.0175
        else:
            if speed_pos < 0.70:
                base_1st_cap = 0.0044
            elif speed_pos < 1.35:
                base_1st_cap = 0.0064
            elif speed_pos < 2.35:
                base_1st_cap = 0.0085
            elif speed_pos < 3.40:
                base_1st_cap = 0.0128
            else:
                base_1st_cap = 0.0220
        base_1st_cap *= self._tc_1st_gain_scale
        if self._post_hold_relaunch:
            # Post-stop flat re-launch (e.g. red light -> green): use real-log-calibrated smooth 1st-gear
            # caps (calibrated at tc_scale=1.0 against real 18:04 GreenNoEntry f=420..560 telemetry) so
            # the vehicle clears the entire 40 m intersection within the 10 s green phase while staying < 4.2 m/s^2!
            if speed_pos < 0.70:
                relaunch_cap = 0.0055 if not clutch_coupled else 0.0060
            elif speed_pos < 1.35:
                relaunch_cap = 0.0076 if not clutch_coupled else 0.0084
            elif speed_pos < 2.35:
                relaunch_cap = 0.0094 if not clutch_coupled else 0.0104
            elif speed_pos < 3.40:
                relaunch_cap = 0.0148 if not clutch_coupled else 0.0165
            else:
                relaunch_cap = 0.0220 if not clutch_coupled else 0.0250
            relaunch_cap *= self._tc_1st_gain_scale
            cap_1st_ht = min(0.045, max(base_1st_cap, relaunch_cap) + 0.010 * max(0.0, self._low_speed_stall_time - 0.35))
        else:
            cap_1st_ht = min(0.045, base_1st_cap + 0.018 * max(0.0, self._low_speed_stall_time - 0.85))
        if not clutch_coupled:
            slope_margin = 0.0010 if speed_pos < 1.2 else (0.0018 if speed_pos < 1.8 else 0.0038)
        else:
            slope_margin = 0.0024 if speed_pos < 1.2 else (0.0044 if speed_pos < 1.8 else 0.0105)
        # Adaptive Hill-Deadzone Observer (ht_1st_slope only):
        # Never scale gravity-balance eff_th_ff down by _tc_1st_gain_scale (otherwise a prior flat-ground
        # transient reduces uphill throttle below g*sin(theta) and causes unstoppable rollback on 10 deg hills!).
        # Bounded at 0.0040 so 10.2 deg nonlinear MetaCar hills climb steadily around 0.0135..0.0144 without spiking!
        active_hill_rollback = ht_1st_slope and travel_speed < -0.05 and a_est < -0.40 and self._prev_throttle >= 0.008
        slope_stall_delay = 0.34 if active_hill_rollback else (0.40 if (ht_1st_slope and travel_speed < 0.15) else 0.85)
        if not ht_1st_slope:
            self._slope_deadzone_boost = 0.0 if th_ff < 0.02 else max(0.0, self._slope_deadzone_boost - 0.015 * dt_eff)
        elif self.state == LongitudinalState.HOLD and abs_speed <= 0.12:
            self._slope_deadzone_boost = 0.0
        elif self._inst_accel > 4.0 or a_est > 3.4:
            self._slope_deadzone_boost = max(0.0, self._slope_deadzone_boost - 0.025 * dt_eff)
        elif self._inst_accel > 3.5 or a_est > 2.9:
            self._slope_deadzone_boost = max(0.0, self._slope_deadzone_boost - 0.006 * dt_eff)
        elif travel_speed > 0.60:
            # Standstill/crawl clutch deadzone fades out once rolling uphill cleanly above 0.6 m/s
            self._slope_deadzone_boost = max(0.0, self._slope_deadzone_boost - 0.012 * dt_eff)
        elif (
            travel_speed < 0.20
            and self._low_speed_stall_time >= slope_stall_delay
            and (a_est < 0.25 or travel_speed < -0.02)
            and self._raw_jerk < 20.0
        ):
            dz_rate = 0.025 if active_hill_rollback else 0.012
            self._slope_deadzone_boost = min(0.0038, self._slope_deadzone_boost + dz_rate * dt_eff)

        cap_1st_slope = min(
            0.048,
            eff_th_ff
            + slope_margin * self._tc_1st_gain_scale
            + self._slope_deadzone_boost
            + 0.010 * max(0.0, self._low_speed_stall_time - 1.45),
        )
        if not ht_1st_slope or self.state == LongitudinalState.HOLD:
            self._slope_rollback_unresponsive_time = 0.0
            self._slope_stiff_dz_detected = False
        elif (
            travel_speed < 0.05
            and self._inst_accel <= -0.35
            and self._raw_jerk <= 8.0
            and self._prev_throttle >= 0.0102
        ):
            self._slope_rollback_unresponsive_time += dt_eff
            if self._slope_rollback_unresponsive_time >= 0.36:
                self._slope_stiff_dz_detected = True
        elif travel_speed > 0.05 or self._inst_accel > -0.35 or self._raw_jerk > 8.0:
            self._slope_rollback_unresponsive_time = 0.0

        if ht_1st_slope and speed_pos < 0.70:
            # Real 2026-12-16 18:03 10.4 deg MetaCar log proves:
            # - aTh <= 0.013 climbs cleanly on EVERY wave with peak |a| <= 3.84 m/s^2 (even from v=-0.50 m/s!)
            # - aTh == 0.014 during/near rollback triggers torque-converter slip slam -> +4.65..+5.94 m/s^2!
            # Hold low-speed uphill pull-up strictly <= 0.0126 (rounds <= 0.013) unless the hill proves
            # genuinely unresponsive (a_inst <= -0.35 continuously for >= 0.36s despite th >= 0.0102, e.g. a
            # stiff >= 0.0135 deadzone), preventing stale _low_speed_stall_time from prematurely emitting 0.014.
            base_ceil = 0.0136 if self._slope_stiff_dz_detected else 0.0126
            slope_low_v_ceil = min(0.0140, base_ceil, eff_th_ff + 0.0046)
            cap_1st_slope = min(cap_1st_slope, slope_low_v_ceil)

        # Flat-ground transmission shift torque interlock (PARKING/NEUTRAL -> DRIVE):
        # Prevent free-revving the engine or advancing the standstill LC ramp during MetaCar's
        # 9-frame NEUTRAL transmission transition (active only when actual_gear is supplied).
        flat_gear_shift_wait = (
            self._high_torque_1st_gear
            and th_ff < 0.05
            and not reverse
            and self.state in (LongitudinalState.ACCEL, LongitudinalState.PRECISION_STOP)
            and actual_gear is not None
            and actual_gear != GearMode.DRIVE
        )
        if flat_gear_shift_wait:
            self._post_hold_relaunch = True

        # TC Standstill Launch Control timer (ignores tiny -0.002 m/s WheelCollider micro-jitter!).
        if (
            self.state == LongitudinalState.ACCEL
            and th_ff < 0.05
            and not flat_gear_shift_wait
            and -0.04 <= travel_speed < 0.05
            and v_target > 0.15
        ):
            self._standstill_accel_time += dt_eff
            if travel_speed < -0.0005:
                self._saw_standstill_jitter = True
        else:
            self._standstill_accel_time = 0.0
            if speed_pos >= 0.20:
                self._saw_standstill_jitter = False

        # Preemptive 1st->2nd gear upshift snap (fallback protection if STM is exhausted):
        upshift_caught = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and self._shift_stage == ShiftStage.IDLE
            and th_ff < 0.05
            and 4.60 <= speed_pos <= 6.2
            and peak_recent_th >= 0.45
            and (self._inst_accel > 0.45 or (speed_pos > 5.05 and self._inst_accel > 0.35))
        )
        if upshift_caught:
            self._accel_throttle_cmd = min(self._accel_throttle_cmd, 0.05)

        if self.state != LongitudinalState.ACCEL or speed_pos >= 0.65 or self._standstill_accel_time >= 0.45:
            self._launch_cut_used = False
            self._launch_cut_prev = False

        raw_throttle = 0.0
        raw_brake = 0.0
        gear = GearMode.REVERSE if reverse else GearMode.DRIVE
        stm_direct_throttle: float | None = None
        launch_cut_active = False

        if self.state == LongitudinalState.ACCEL:
            self._cruise_integral = 0.0
            self._hold_elapsed = 0.0
            self._reverse_throttle_cmd = 0.0
            v_err = v_target - travel_speed

            if self._shift_stage != ShiftStage.IDLE:
                stm_direct_throttle = self._step_shift_stm(speed_pos, a_est)
                raw_throttle = stm_direct_throttle
            else:
                # Closed-loop acceleration tracking across 1st gear and higher gears
                a_des = clamp(0.65 * v_err, 0.5, min(2.45, self._guard_start + 0.25))
                a_meas = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
                a_err = a_des - a_meas

                rollback_active = (travel_speed < -0.04) or (th_ff >= 0.05 and travel_speed < -0.015)
                # TC Launch Breakaway Pre-Bite Cut (MetaCar flat launch only):
                # MetaCar's 1st-gear flywheel/clutch has a 2-3 frame surge tail once static friction breaks.
                # Cutting throttle to 0.0 ONCE per standstill launch removes excess breakaway torque while
                # preventing repeated cuts at 0.02..0.15 m/s (fixes BOTH GreenNoEntry f=395..397 +5.61 spike
                # and the older post-red-light stall!).
                low_v_cut_thresh = 0.25 if self._post_hold_relaunch else 0.30
                mid_v_cut_thresh = 0.90
                launch_breakaway_cut = (
                    th_ff < 0.05
                    and (self._high_torque_1st_gear or self._saw_standstill_jitter)
                    and 0.014 <= speed_pos < 0.55
                    and peak_recent_th < 0.035
                    and (
                        (not self._launch_cut_used and speed_pos < 0.18 and self._inst_accel >= low_v_cut_thresh)
                        or (not self._launch_cut_used and speed_pos < 0.38 and self._inst_accel >= mid_v_cut_thresh)
                        or (speed_pos < 0.55 and self._inst_accel >= 1.80)
                    )
                )
                # Detect brisk launch on tiny throttle BEFORE _high_torque_1st_gear latches so
                # throttle never jumps to 0.040+ right as v crosses 0.05 m/s!
                soft_launch_followthrough = (
                    th_ff < 0.05
                    and not self._high_torque_1st_gear
                    and 0.05 <= speed_pos < 0.85
                    and peak_recent_th < 0.035
                    and self._inst_accel > 0.25
                )

                if launch_breakaway_cut:
                    self._accel_throttle_cmd = 0.0
                    raw_throttle = 0.0
                    raw_brake = 0.0
                    launch_cut_active = True
                elif rollback_active:
                    if ht_1st_slope or ht_1st_flat:
                        # High-torque 1st gear rollback recovery: respect cap_1st_slope / cap_1st_ht
                        # so clutch re-engagement at v~0 (gain ~500 m/s^2/th) never slams > 4.5 m/s^2!
                        ki_a = 0.055 if a_err >= 0.0 else 0.24
                        th_cap = cap_1st_slope if ht_1st_slope else cap_1st_ht
                        rb_seed = min(th_cap, max(eff_th_ff, 0.0110)) if ht_1st_slope else min(th_cap, 0.0062)
                        self._accel_throttle_cmd = max(self._accel_throttle_cmd, rb_seed)
                    else:
                        # Active rollback recovery on 2nd-gear / nominal sedan uphill slope
                        ki_a = 0.25
                        th_cap = self.cfg.accel_throttle_max
                        self._accel_throttle_cmd = max(self._accel_throttle_cmd, 0.06)
                elif th_ff < 0.05 and speed_pos < 0.05:
                    # TC Launch Control (LC):
                    # - On MetaCar (detected via standstill micro-jitter by f=2..6 or _high_torque_1st_gear):
                    #   probe at 0.0046 -> hold 0.0052 (Group-1 breakaway) -> smoothly ramp +0.0060/s
                    #   up through 0.0095..0.0118 (Group-2 breakaway around t=1.45s). NEVER jump +0.30/s
                    #   at t=1.55s (which previously revved throttle to 0.034 and spiked +8..+10.5 m/s^2!).
                    # - On nominal sedan plants (no jitter, monotonic launch), release smoothly after 0.25..0.55 s.
                    ki_a = 0.08
                    t_st = self._standstill_accel_time
                    metacar_launch = self._high_torque_1st_gear or self._saw_standstill_jitter
                    if self._post_hold_relaunch:
                        if t_st <= 0.15:
                            th_cap = 0.0050
                        elif t_st <= 0.35:
                            th_cap = 0.0058
                        elif t_st <= 1.25:
                            th_cap = 0.0058 + 0.0085 * (t_st - 0.35)
                        else:
                            th_cap = min(self.cfg.accel_throttle_max, 0.01345 + 0.018 * (t_st - 1.25))
                    elif metacar_launch:
                        if t_st <= 0.25:
                            th_cap = 0.0038
                        elif t_st <= 0.65:
                            th_cap = 0.0052
                        elif t_st <= 2.45:
                            th_cap = 0.0052 + 0.0060 * (t_st - 0.65)
                        elif t_st <= 3.15:
                            th_cap = 0.0160 + 0.012 * (t_st - 2.45)
                        else:
                            th_cap = min(self.cfg.accel_throttle_max, 0.0244 + 0.12 * (t_st - 3.15))
                    else:
                        if t_st <= 0.30:
                            th_cap = 0.0038
                        elif t_st <= 0.60:
                            th_cap = 0.0038 + 0.020 * (t_st - 0.30)
                        else:
                            th_cap = min(self.cfg.accel_throttle_max, 0.0098 + 0.38 * (t_st - 0.60))
                elif soft_launch_followthrough:
                    ki_a = 0.05 if a_err >= 0.0 else 0.22
                    th_cap = 0.0042
                elif ht_1st_slope:
                    ki_a = 0.045 if a_err >= 0.0 else 0.22
                    th_cap = cap_1st_slope
                elif ht_1st_flat:
                    ki_a = (0.075 if self._post_hold_relaunch else 0.045) if a_err >= 0.0 else 0.24
                    th_cap = cap_1st_ht
                elif speed_pos < self.cfg.low_speed_gear_mps and not self._in_high_gear:
                    ki_a = 0.14 if a_err >= 0.0 else 0.22
                    th_cap = self.cfg.accel_throttle_max
                else:
                    # 2nd+ gear or nominal high-speed acceleration
                    ki_a = 0.38 if (a_err >= 0.0 and a_est < 0.8 and not self._in_high_gear) else 0.26
                    th_cap = self.cfg.accel_throttle_max

                if not launch_breakaway_cut:
                    self._accel_throttle_cmd = clamp(
                        self._accel_throttle_cmd + ki_a * a_err * dt_eff,
                        0.0,
                        th_cap,
                    )
                    net = self._accel_throttle_cmd + eff_th_ff - eff_br_ff
                    if net >= 0.0:
                        raw_throttle = clamp(net, 0.0, th_cap if (th_ff < 0.05 or ht_1st_slope) else self.cfg.accel_throttle_max)
                    else:
                        raw_brake = clamp(-net, 0.0, self.cfg.decel_brake_max)

            if self._launch_cut_prev and not launch_cut_active:
                self._launch_cut_used = True
            self._launch_cut_prev = launch_cut_active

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
            if ht_1st_flat or ht_1st_slope:
                # In MetaCar's high-torque 1st gear, nominal cruise_throttle_ff=0.08
                # causes +6..+11 m/s^2 sawtooth surges! Use gentle 1st-gear cruise trim instead.
                u = (
                    0.22 * self.cfg.kp_cruise_throttle * v_err
                    + 0.22 * self.cfg.ki_cruise * self._cruise_integral
                    + (0.0018 if ht_1st_slope else 0.008)
                    + eff_th_ff
                    - eff_br_ff
                )
                cruise_th_max = cap_1st_slope if ht_1st_slope else cap_1st_ht
            elif self._high_torque_1st_gear and th_ff < 0.05:
                # MetaCar 2nd/3rd gear: use bumpless transfer from ACCEL->CRUISE so entering CRUISE
                # never causes a 0.015->0.10 step jump (+5.4..+5.8 m/s^2 on high-gain gears) while
                # also preserving steady-state trim on lower-gain 2nd gear (~15 m/s^2/th at 15 m/s)!
                kp_c = 0.50 * self.cfg.kp_cruise_throttle
                ki_c = 0.65 * self.cfg.ki_cruise
                ff_c = 0.020
                if prev_state == LongitudinalState.ACCEL and ki_c > 1e-4:
                    u_bumpless = clamp(self._prev_throttle, 0.014, 0.085)
                    max_int = self.cfg.cruise_integral_limit / max(self.cfg.ki_cruise, 1e-4)
                    self._cruise_integral = clamp((u_bumpless - ff_c - kp_c * v_err) / ki_c, -max_int, max_int)
                u = (
                    kp_c * v_err
                    + ki_c * self._cruise_integral
                    + ff_c
                    + eff_th_ff
                    - eff_br_ff
                )
                cruise_th_max = self.cfg.accel_throttle_max
            else:
                u = (
                    self.cfg.kp_cruise_throttle * v_err
                    + self.cfg.ki_cruise * self._cruise_integral
                    + self.cfg.cruise_throttle_ff
                    + th_ff
                    - eff_br_ff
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
                + eff_br_ff
                - 0.75 * th_ff
            )
            brake_cap = clamp(self.cfg.decel_brake_max + eff_br_ff - 0.4 * th_ff, 0.25, 0.85)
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
                if d_rem <= self.cfg.precision_stop_tol + 0.02 or v_des <= 0.02:
                    # Already at or near target (or blocked): arrest rollback immediately with firm brake
                    self._accel_throttle_cmd = 0.0
                    raw_throttle = 0.0
                    if metacar_plant and ht_1st_slope:
                        if abs_speed <= 0.10:
                            gear = GearMode.PARKING
                            raw_brake = 1.0
                        else:
                            raw_brake = clamp(0.055 + 0.028 * abs(a_grav_eff), 0.06, 0.115)
                    else:
                        raw_brake = clamp(0.60 + 0.40 * slope_scale, 0.60, 1.0)
                        if abs_speed <= 0.15:
                            gear = GearMode.PARKING
                            raw_brake = 1.0
                elif ht_1st_slope or ht_1st_flat:
                    # MetaCar 1st-gear anti-rollback climb: strictly respect cap_1st_slope / cap_1st_ht
                    # during clutch spool-up at v~0 so forward pull-up on a 10 deg slope climbs smoothly
                    # without rolling backwards OR spiking +14 m/s^2!
                    creep_cap = cap_1st_slope if ht_1st_slope else cap_1st_ht
                    a_des_rb = clamp(1.0 + 1.0 * (v_des - travel_speed), 0.6, 1.5)
                    a_meas_rb = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
                    ki_rb = 0.048 if a_meas_rb < 0.0 else 0.028
                    rb_floor = (
                        min(creep_cap, eff_th_ff * 0.92 + 0.75 * self._slope_deadzone_boost)
                        if ht_1st_slope
                        else min(creep_cap, 0.0055)
                    )
                    self._accel_throttle_cmd = clamp(
                        max(self._accel_throttle_cmd, rb_floor) + ki_rb * (a_des_rb - a_meas_rb) * dt_eff,
                        rb_floor,
                        creep_cap,
                    )
                    raw_throttle = clamp(self._accel_throttle_cmd, rb_floor, creep_cap)
                    raw_brake = 0.0
                else:
                    # Still short of target (2nd gear / nominal sedan): closed-loop anti-rollback climb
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
                if d_rem <= self.cfg.precision_stop_tol and abs_speed <= (
                    0.11 if metacar_plant else (0.15 if abs(slope_rad) > math.radians(5.0) else 0.10)
                ):
                    # Arrived within tolerance at standstill -> lock PARKING immediately
                    # (flat-ground threshold 0.10 m/s keeps 1-frame lockup <= 3.0 m/s^2)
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
                        + eff_br_ff
                        - uphill_relief
                    )
                    min_slope_br = (0.35 * slope_scale) if (d_rem <= 0.18 and speed_pos <= 0.25 and th_ff > 0.05) else 0.0
                    brake_cap = clamp(self.cfg.stop_brake_max + eff_br_ff - (0.4 * th_ff if d_rem > 0.18 else 0.0), 0.24, 0.85)
                    if metacar_plant and ht_1st_slope and d_rem <= 0.18 and travel_speed > 0.05:
                        # Uphill gravity (~1.8 m/s^2) alone stops v=0.12..0.35 m/s in ~2-4 frames without
                        # risking a 38 m/s^2/br hydraulic spike below ABS threshold (v <= 0.28 m/s)!
                        raw_brake = 0.0
                    else:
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
                    raw_throttle = clamp(self._accel_throttle_cmd - 0.5 * eff_br_ff, 0.0, creep_max)
                    raw_brake = 0.0
                elif ht_1st_slope:
                    # MetaCar 1st-gear continuous uphill creep tracker (e.g. e24/e23 slope bay approach/pull-up):
                    # maintains firm positive climb authority when speed < 0.22 m/s so nonlinear hill clutch
                    # deadzone never causes hovering/oscillating 0.4 m short of target!
                    creep_cap = cap_1st_slope
                    min_climb_a = (
                        0.45
                        if (d_rem > self.cfg.precision_stop_tol + 0.02 and travel_speed < max(0.22, v_des))
                        else -0.6
                    )
                    a_des_up = clamp(max(min_climb_a, 1.5 * (v_des - travel_speed)), -0.6, 1.1)
                    a_meas_up = max(a_est, 0.85 * self._inst_accel) if self._inst_accel > 0.0 else a_est
                    a_err_up = a_des_up - a_meas_up
                    ki_up = 0.048 if (a_meas_up < -0.20 and a_err_up > 0.0) else (0.036 if a_err_up >= 0.0 else 0.032)
                    if d_rem > self.cfg.precision_stop_tol + 0.02 and travel_speed < v_des + 0.04:
                        if a_meas_up < 2.2:
                            up_floor = min(creep_cap, 0.96 * eff_th_ff + 0.65 * self._slope_deadzone_boost)
                        elif a_meas_up < 3.4 and self._slope_deadzone_boost > 0.001:
                            # On nonlinear hills, feather gently onto gravity-balance floor instead of
                            # collapsing to 0.001 (prevents clutch disengagement and rollback oscillation!).
                            up_floor = min(creep_cap, 0.90 * eff_th_ff + 0.50 * self._slope_deadzone_boost)
                        else:
                            up_floor = 0.0
                    elif d_rem > self.cfg.precision_stop_tol + 0.06 and travel_speed < v_des + 0.25 and a_meas_up < 2.5:
                        # Keep clutch engaged at gentle gravity-balance floor when gliding slightly above
                        # v_des on a steep uphill (prevents cTh=0.000 stall/rollback bounce at d_rem=0.40m!).
                        up_floor = min(creep_cap, 0.88 * eff_th_ff + 0.35 * self._slope_deadzone_boost)
                    else:
                        up_floor = 0.0
                    if self._accel_throttle_cmd < up_floor:
                        self._accel_throttle_cmd = up_floor
                    self._accel_throttle_cmd = clamp(
                        self._accel_throttle_cmd + ki_up * a_err_up * dt_eff,
                        up_floor,
                        creep_cap,
                    )
                    raw_throttle = clamp(self._accel_throttle_cmd, up_floor, creep_cap)
                    raw_brake = 0.0
                else:
                    # Continuous uphill closed-loop velocity/acceleration tracker (2nd gear / nominal sedan)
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
                self._low_speed_stall_time = 0.0
                self._slope_deadzone_boost = 0.0
            raw_throttle = 0.0
            lock_speed_thresh = (
                0.11
                if metacar_plant
                else (0.22 if abs(slope_rad) > math.radians(5.0) else 0.10)
            )
            should_park_gear = force_hold or (stop_distance is not None)
            if abs_speed <= lock_speed_thresh and should_park_gear:
                # Engage PARKING gear once stopped at an actual stop/parking target (prevents Unity
                # WheelCollider jitter & slope rollback); for temporary traffic stops behind a moving
                # vehicle (stop_distance=None), stay in DRIVE with gentle brake for instant resumption.
                gear = GearMode.PARKING
                raw_brake = 1.0
            elif metacar_plant:
                # On high-gain MetaCar (flat OR slope):
                # - If still rolling (> 0.11 m/s when HOLD entered), decelerate smoothly under ABS
                #   before locking PARKING (prevents 1-frame PARKING lockup at 0.20 m/s = 6.0 m/s^2
                #   on slopes and prevents unguarded 0.35 brake slamming -10..-13 m/s^2 on flat!).
                # - For temporary traffic stops in DRIVE at standstill, use gentle holding brake
                #   (prevents Unity WheelCollider velocity sign-flip bounce!).
                if abs_speed > lock_speed_thresh:
                    if travel_speed > 0.0 and th_ff >= 0.05:
                        # Rolling uphill: gravity already decelerates strongly; add only tiny trim
                        raw_brake = 0.020
                    else:
                        # Rolling flat, downhill, or unintended rollback: gentle ABS-supervised stop + gravity hold
                        slope_hold_ff = eff_br_ff if eff_br_ff > 0.0 else (0.028 * abs(a_grav_eff) if th_ff >= 0.05 else 0.0)
                        raw_brake = clamp(
                            0.045 + 0.08 * abs_speed + slope_hold_ff,
                            0.045,
                            0.095 + slope_hold_ff,
                        )
                elif abs(slope_rad) <= math.radians(5.0):
                    raw_brake = 0.12
                else:
                    raw_brake = clamp(0.18 + 0.35 * slope_scale, 0.18, 0.55)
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
                if metacar_plant and abs(slope_rad) <= math.radians(5.0):
                    raw_brake = clamp(0.05 + 0.10 * abs_speed, 0.05, 0.10)
                else:
                    raw_brake = clamp(0.55 + 0.40 * slope_scale, 0.55, 1.0)
            elif v_err >= -0.05:
                # Closed-loop gentle reverse acceleration to avoid MetaCar reverse-gear launch spikes
                a_des_rev = clamp(0.75 * max(0.0, v_err), 0.35, 1.6)
                a_meas_rev = max(a_est, self._inst_accel) if self._inst_accel > 0.0 else a_est
                a_err_rev = a_des_rev - a_meas_rev
                ht_rev_flat = self._high_torque_1st_gear and th_ff < 0.05
                # Anti-clutch-slam spool-up ceiling in REVERSE (prevents -4.65/-5.18 m/s^2 reverse bite)
                rev_base = (0.012 if not clutch_coupled else 0.0165) * self._tc_1st_gain_scale
                rev_cap = (
                    min(self.cfg.reverse_throttle_max, rev_base + 0.018 * max(0.0, self._low_speed_stall_time - 0.85))
                    if ht_rev_flat
                    else (cap_1st_slope if ht_1st_slope else self.cfg.reverse_throttle_max)
                )
                ki_rev = (
                    (0.045 if a_err_rev >= 0.0 else 0.24)
                    if (ht_rev_flat or ht_1st_slope)
                    else (0.10 if a_err_rev >= 0.0 else 0.22)
                )
                self._reverse_throttle_cmd = clamp(
                    self._reverse_throttle_cmd + ki_rev * a_err_rev * dt_eff,
                    0.0,
                    rev_cap,
                )
                # When reversing downhill on MetaCar, let gravity accelerate smoothly up to v_target
                # instead of holding full eff_br_ff while travel_speed << v_target!
                if metacar_plant and eff_br_ff > 0.0 and v_err > 0.15 and a_meas_rev < a_des_rev:
                    rev_br_ff = max(0.0, eff_br_ff - 0.032 * (a_des_rev - a_meas_rev))
                else:
                    rev_br_ff = eff_br_ff
                net_rev = self._reverse_throttle_cmd + eff_th_ff - rev_br_ff
                if net_rev >= 0.0:
                    raw_throttle = clamp(net_rev, 0.0, rev_cap if (ht_rev_flat or ht_1st_slope) else self.cfg.reverse_throttle_max)
                    raw_brake = 0.0
                else:
                    raw_throttle = 0.0
                    raw_brake = clamp(-net_rev, 0.0, self.cfg.stop_brake_max)
            else:
                self._reverse_throttle_cmd = 0.0
                raw_throttle = 0.0
                raw_brake = clamp(
                    self.cfg.kp_reverse_brake * (-v_err) + eff_br_ff - 0.35 * th_ff,
                    0.0,
                    self.cfg.stop_brake_max,
                )

        # Hill-hold assist during MetaCar's REVERSE/PARKING -> NEUTRAL -> DRIVE transmission shift
        # on steep uphill slopes (prevents 10-frame NEUTRAL free-fall to -0.54 m/s and +6.2 m/s^2 slam!).
        gear_shift_hill_hold = (
            ht_1st_slope
            and gear == GearMode.DRIVE
            and actual_gear is not None
            and actual_gear != GearMode.DRIVE
            and self._gear_shift_hold_time < 0.45
        )
        if gear_shift_hill_hold:
            self._gear_shift_hold_time += dt_eff
            raw_throttle = 0.0
            self._accel_throttle_cmd = 0.0
            raw_brake = clamp(0.028 * max(a_grav_eff, 0.0) + 0.008, 0.045, 0.075)
        elif actual_gear is None or actual_gear == GearMode.DRIVE or gear != GearMode.DRIVE:
            self._gear_shift_hold_time = 0.0

        if flat_gear_shift_wait:
            raw_throttle = 0.0
            self._accel_throttle_cmd = 0.0
            raw_brake = 0.0

        # Ensure raw commands are mutually exclusive before TC/ABS supervision
        if raw_brake > 0.0:
            raw_throttle = 0.0

        # Identify whether high-gain MetaCar ABS modulation applies:
        # - Active whenever rolling (> 0.28 m/s, or rolling > 0.11 m/s in HOLD before PARKING lock)
        # - Also supervises MetaCar downhill braking (eff_br_ff added to ABS ceiling) while never restricting
        #   nominal sedan downhill tests (where metacar_plant is False).
        rolling_metacar_hold = (
            self.state == LongitudinalState.HOLD
            and gear != GearMode.PARKING
            and abs_speed > 0.11
        )
        metacar_brake_mode = (
            metacar_plant
            and gear != GearMode.PARKING
            and (
                (abs_speed > 0.28 and self.state != LongitudinalState.HOLD)
                or rolling_metacar_hold
            )
        )
        urgent_stop = stop_distance is not None and stop_distance < 0.30 and speed_pos > 0.55

        # Supervisory Layer (a): TC (Traction Control) + ABS (3-Phase Hydraulic Modulation)
        tc_active = False
        abs_phase = ABSPhase.OFF
        stm_bypass_slew = False
        if gear == GearMode.PARKING:
            throttle_guarded, brake_guarded, th_cut, br_cut = 0.0, raw_brake, False, False
        elif stm_direct_throttle is not None and self._shift_stage in (
            ShiftStage.KICK,
            ShiftStage.TORQUE_CUT,
            ShiftStage.VERIFY,
        ):
            # STM directly shapes kickdown trigger, immediate pre-engagement torque cut,
            # and crisp rev-matched 2nd-gear probe (with TC still guarding VERIFY).
            if self._shift_stage == ShiftStage.VERIFY:
                throttle_guarded, th_cut, tc_active = self._apply_tc_supervision(
                    stm_direct_throttle,
                    a_est,
                    self._inst_accel,
                    speed_pos,
                    ht_1st_flat=(speed_pos < 4.85),
                    is_flat=True,
                )
                brake_guarded, br_cut = 0.0, False
                stm_bypass_slew = not th_cut
            else:
                throttle_guarded = stm_direct_throttle
                brake_guarded = 0.0
                th_cut = self._shift_stage == ShiftStage.TORQUE_CUT
                br_cut = False
                tc_active = True
                stm_bypass_slew = True
        elif upshift_caught or launch_cut_active:
            # Fallback upshift snap or TC launch breakaway cut: cut throttle to 0 immediately!
            throttle_guarded, brake_guarded, th_cut, br_cut = 0.0, raw_brake, True, False
            tc_active = True
        else:
            throttle_guarded, th_cut, tc_active = self._apply_tc_supervision(
                raw_throttle,
                a_est,
                self._inst_accel,
                speed_pos,
                ht_1st_flat=(ht_1st_flat or ht_1st_slope),
                is_flat=(th_ff < 0.05),
                keep_alive_floor=(
                    0.95 * eff_th_ff + 0.65 * self._slope_deadzone_boost
                    if ht_1st_slope
                    else (0.0042 if (self._post_hold_relaunch and speed_pos >= 0.40) else 0.0028)
                ),
            )
            brake_guarded, br_cut, abs_phase = self._apply_abs_supervision(
                raw_brake,
                a_est,
                self._inst_accel,
                abs_speed,
                dt_eff,
                metacar_brake_mode=metacar_brake_mode,
                urgent_stop=urgent_stop,
                slope_brake_ff=eff_br_ff if metacar_brake_mode else 0.0,
                abs_steer=abs(steering_cmd),
            )
        self._abs_phase = abs_phase

        # Supervisory Layer (b): Per-step slew-rate limiter with strict throttle/brake mutual exclusion
        if gear == GearMode.PARKING or (self.state == LongitudinalState.HOLD and abs_speed <= 0.10):
            # Firm standstill hold in PARKING / HOLD once stopped
            throttle = 0.0
            brake = max(brake_guarded, self._prev_brake) if (gear == GearMode.PARKING or not metacar_plant) else brake_guarded
        elif stm_bypass_slew:
            throttle = throttle_guarded
            brake = 0.0
        elif brake_guarded > 0.0 or br_cut:
            # Braking (including instant zero-cut when ABS enters RELEASE phase!)
            throttle = 0.0
            cbc_slew_scale = (
                clamp(1.0 - 0.75 * max(0.0, abs(steering_cmd) - 0.25), 0.35, 1.0)
                if (metacar_brake_mode and abs_speed > 3.5)
                else 1.0
            )
            eff_br_slew_up = (
                (0.36 * cbc_slew_scale)
                if metacar_brake_mode
                else self.cfg.brake_slew_up
            )
            if gear_shift_hill_hold:
                brake = brake_guarded
            elif br_cut or abs_phase == ABSPhase.HOLD:
                # ABS RELEASE drops instantly; ABS HOLD freezes pressure against hydraulic lag
                max_br = self._prev_brake if abs_phase == ABSPhase.HOLD else (self._prev_brake + eff_br_slew_up * dt_eff)
                brake = min(brake_guarded, max_br)
            elif metacar_brake_mode and self._prev_brake > 0.40 and brake_guarded < self._prev_brake:
                # Instant release from PARKING (brake=1.0) down to ABS-safe rolling brake avoids
                # slew-down holding 0.80 brake on moving MetaCar wheels (e.g. PedestrianRight f=51).
                brake = brake_guarded
            else:
                brake = clamp(
                    brake_guarded,
                    self._prev_brake - self.cfg.brake_slew_down * dt_eff,
                    self._prev_brake + eff_br_slew_up * dt_eff,
                )
        elif throttle_guarded > 0.0 or th_cut:
            # Accelerating (including instant cut/feather when TC intervenes!)
            brake = 0.0
            if self.state == LongitudinalState.PRECISION_STOP:
                if ht_1st_slope:
                    eff_slew_up = 0.08
                elif th_ff >= 0.05:
                    eff_slew_up = 1.15 if (a_est < -0.20 or travel_speed < 0.0) else 0.45
                else:
                    eff_slew_up = 0.06 if ht_1st_flat else 0.25
            elif ht_1st_slope:
                eff_slew_up = 0.075
            elif (
                (ht_1st_flat or (speed_pos < self.cfg.low_speed_gear_mps and not self._in_high_gear))
                and th_ff < 0.05
                and self.state in (LongitudinalState.ACCEL, LongitudinalState.CRUISE, LongitudinalState.REVERSE)
            ):
                if self._high_torque_1st_gear:
                    if self._post_hold_relaunch:
                        eff_slew_up = 0.044 if speed_pos < 2.35 else 0.068
                    else:
                        eff_slew_up = 0.032 if speed_pos < 2.35 else 0.052
                else:
                    eff_slew_up = self.cfg.low_speed_slew_up
            elif self._high_torque_1st_gear and th_ff < 0.05 and self.state == LongitudinalState.CRUISE:
                eff_slew_up = 0.22
            else:
                eff_slew_up = self.cfg.throttle_slew_up

            if th_cut:
                # Allow immediate TC throttle cut/feather down to target (including 0.0)
                throttle = min(throttle_guarded, self._prev_throttle + eff_slew_up * dt_eff)
            else:
                # Allow gravity-matching base floor when launching uphill from standstill in ACCEL
                # or resuming 1st-gear uphill climb in PRECISION_STOP (avoids 4-frame slew-up rollback).
                slew_base = (
                    max(self._prev_throttle, eff_th_ff)
                    if (
                        (th_ff > 0.05 and self.state == LongitudinalState.ACCEL and travel_speed < 0.25)
                        or (ht_1st_slope and self.state == LongitudinalState.PRECISION_STOP and travel_speed < 0.05 and throttle_guarded >= eff_th_ff)
                    )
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
                if metacar_brake_mode and self._prev_brake > 0.40:
                    brake = 0.0
                else:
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
            tc_active=tc_active,
            abs_phase=abs_phase,
            shift_stage=self._shift_stage,
        )

    def _reset_shift_stm(self, keep_attempt: bool = False) -> None:
        """Reset Shift Torque Management (STM) state machine."""
        self._shift_stage = ShiftStage.IDLE
        self._shift_stage_frames = 0
        if not keep_attempt:
            self._shift_attempt = 0
        self._shift_plateau_time = 0.0

    def _step_shift_stm(self, speed_pos: float, a_est: float) -> float:
        """Advance TC Shift Torque Management (STM) for low-shock 1st->2nd upshift.

        MetaCar logs prove that 1st->2nd upshift initiates when `act_throttle >= 0.985` on
        the 1st-gear rev-limiter plateau (~4.78-5.13 m/s), followed by a 3-frame (~0.10 s)
        engagement delay. Sending a brief kickdown pulse (1 -> 2 -> 3 frames) and cutting
        throttle to 0.0 BEFORE 2nd gear locks in eliminates the +11..+15 m/s^2 clutch-drop shock.
        """
        self._shift_stage_frames += 1

        if self._shift_stage == ShiftStage.PROBE:
            # Adaptive rev-limiter & gear verification:
            # - On first upshift from standstill (not _ever_in_high_gear): 100% guaranteed in 1st gear,
            #   so a crisp 2-frame 0.024 probe costs only ~0.02 m/s of coasting (prevents UTurn/CircularTurn
            #   from coasting below 4.80 m/s and aborting KICK!).
            # - After a prior 2nd-gear engagement (_ever_in_high_gear=True, e.g. Roundabout slowing down):
            #   run full 2-stage 8-frame probe (0.024x4 + 0.075x4) to detect already-engaged 2nd gear cleanly!
            if not self._ever_in_high_gear:
                if self._inst_accel >= 0.40 or a_est >= 0.35:
                    self._reset_shift_stm(keep_attempt=True)
                    return 0.020
                if self._shift_stage_frames >= 2:
                    if speed_pos < 4.79:
                        self._reset_shift_stm(keep_attempt=True)
                        return 0.020
                    self._shift_stage = ShiftStage.KICK
                    self._shift_stage_frames = 0
                return 0.024

            if self._shift_stage_frames <= 4:
                if self._inst_accel >= 0.40 or a_est >= 0.35:
                    self._reset_shift_stm(keep_attempt=True)
                    return 0.020
                return 0.024
            if self._inst_accel >= 0.25 or a_est >= 0.22:
                if self._shift_stage_frames >= 6:
                    # Responded positively to 0.075 probe after zero response to 0.024 -> already in 2nd gear!
                    self._in_high_gear = True
                    self._ever_in_high_gear = True
                    self._accel_throttle_cmd = 0.075
                    self._reset_shift_stm()
                    return 0.075
                self._reset_shift_stm(keep_attempt=True)
                return 0.020
            if self._shift_stage_frames >= 10:
                if speed_pos < 4.79:
                    self._reset_shift_stm(keep_attempt=True)
                    return 0.020
                self._shift_stage = ShiftStage.KICK
                self._shift_stage_frames = 0
            return 0.075

        if self._shift_stage == ShiftStage.KICK:
            # Hard safety abort if speed fell too close to 1st-gear re-engagement OR 2nd gear bit early
            kick_min_v = 4.79 if self._shift_stage_frames <= 1 else 4.76
            if speed_pos < kick_min_v or self._inst_accel > 0.40:
                if self._shift_stage_frames <= 1:
                    # Aborted BEFORE sending any 1.000 kick -> return to IDLE (never enter VERIFY!)
                    self._reset_shift_stm(keep_attempt=True)
                    return 0.020
                self._shift_stage = ShiftStage.TORQUE_CUT
                self._shift_stage_frames = 0
                self._accel_throttle_cmd = 0.05
                return 0.0
            # Escalate pulse width cleanly across attempts (1 -> 2 -> 3 frames) while v >= 4.76 m/s
            pulse_len = min(self._shift_attempt, 3)
            if self._shift_stage_frames >= pulse_len:
                self._shift_stage = ShiftStage.TORQUE_CUT
                self._shift_stage_frames = 0
                self._accel_throttle_cmd = 0.05
            return 1.0

        if self._shift_stage == ShiftStage.TORQUE_CUT:
            # Cut torque to 0.0 across the full 4-frame shift engagement + pipeline window
            self._accel_throttle_cmd = 0.05
            if self._shift_stage_frames >= 4 and self._inst_accel < 2.2:
                if speed_pos > 5.20 and self._inst_accel > 0.35:
                    self._in_high_gear = True
                    self._ever_in_high_gear = True
                    self._accel_throttle_cmd = 0.075
                    self._reset_shift_stm()
                    return 0.075
                self._shift_stage = ShiftStage.VERIFY
                self._shift_stage_frames = 0
            return 0.0

        if self._shift_stage == ShiftStage.VERIFY:
            # Crisp rev-matched 2nd-gear probe (0.055 when v >= 4.80 else 0.036: produces +0.55..+2.5 m/s^2
            # in 2nd gear while staying < 4.2 m/s^2 even if 1st gear unexpectedly re-engaged!).
            # Real MetaCar logs (5/5 scenes) prove 2nd gear engages ~14-15 frames after KICK.
            verify_th = 0.055 if speed_pos >= 4.80 else 0.036
            if self._inst_accel >= 3.2 and speed_pos < 4.85:
                # 0.036..0.055 in 2nd gear cannot exceed 3.2 m/s^2 -> 1st gear re-engaged!
                # Abort cleanly to IDLE without falsely latching _in_high_gear=True.
                self._accel_throttle_cmd = 0.015
                self._reset_shift_stm()
                return 0.0
            if (self._inst_accel > 0.45 and speed_pos > 4.60) or (speed_pos > 5.18 and a_est > 0.30):
                self._in_high_gear = True
                self._ever_in_high_gear = True
                self._accel_throttle_cmd = max(0.065, verify_th)
                self._reset_shift_stm()
                return verify_th
            if self._shift_stage_frames >= 15 and self._inst_accel < 0.05:
                if self._shift_attempt < 3 and speed_pos >= 4.79:
                    self._shift_attempt += 1
                    self._shift_stage = ShiftStage.KICK
                    self._shift_stage_frames = 0
                elif self._shift_attempt < 3:
                    # Coasted below 4.79 m/s without shifting -> return to IDLE so 1st gear recovers speed first
                    saved_attempt = self._shift_attempt + 1
                    self._reset_shift_stm()
                    self._shift_attempt = saved_attempt
                    return 0.020
                else:
                    # Escalate to standard ramp fallback so vehicle can never deadlock at 4.78 m/s
                    self._shift_stm_exhausted = True
                    self._reset_shift_stm()
                return verify_th
            return verify_th

        return 0.0

    def _apply_tc_supervision(
        self,
        throttle: float,
        a_est: float,
        a_inst: float,
        speed: float,
        ht_1st_flat: bool = False,
        is_flat: bool = True,
        keep_alive_floor: float = 0.0025,
    ) -> tuple[float, bool, bool]:
        """Traction Control (TC): jerk-predictive torque limiting and smooth clutch-safe feathering."""
        if throttle <= 0.0:
            return 0.0, False, False

        if ht_1st_flat and is_flat:
            if self._post_hold_relaunch and speed >= 1.50:
                tc_start = min(self._guard_start, 2.55)
                tc_hard = 3.55
            else:
                tc_start = min(self._guard_start, 1.95)
                tc_hard = 3.10
        else:
            tc_start = self._guard_start
            tc_hard = self._guard_hard
        span = max(tc_hard - tc_start, 0.4)

        # Jerk-predictive lead compensates MetaCar's 2-3 frame actuator-to-accel delay when
        # acceleration is actively surging (ignored during steady-state cruise/accel).
        a_pos_inst = max(0.0, a_inst)
        if ht_1st_flat and not is_flat:
            # On MetaCar 1st-gear uphill (e.g. 10.4 deg slope bay), rollback-rebound surges ramp at
            # raw_jerk = 25..44 m/s^3 (real 18:03 log f=1293..1296 & f=1315..1317). Trigger predictive
            # raw-jerk anticipation at > 24 m/s^3 so TC feathers/cuts 2 frames BEFORE the surge hits 5.0!
            if a_inst > self._prev_inst_accel and self._raw_jerk > 24.0 and a_pos_inst > 0.8:
                eff_jerk_up = max(self._jerk_ema, 0.80 * self._raw_jerk)
                jerk_lead = clamp(0.050 * eff_jerk_up, 0.0, 2.4)
                a_pos_pred = a_pos_inst + jerk_lead
                a_pos_eff = max(a_est, a_pos_inst, 0.94 * a_pos_pred)
            else:
                jerk_lead = (
                    clamp(0.025 * self._jerk_ema, 0.0, 0.8)
                    if (a_inst > self._prev_inst_accel and self._jerk_ema > 12.0 and a_pos_inst > 1.2)
                    else 0.0
                )
                a_pos_pred = a_pos_inst + jerk_lead
                a_pos_eff = max(a_est, 0.90 * a_pos_inst, 0.85 * a_pos_pred)
        elif ht_1st_flat and is_flat:
            # MetaCar flat 1st gear: include single-frame raw jerk (no EMA lag!) so sudden clutch bites
            # (f=55..56, f=74..76) feather 1-2 frames BEFORE 2-frame actuator lag slams > 5.0 m/s^2!
            eff_jerk = max(self._jerk_ema, 0.80 * self._raw_jerk)
            jerk_lead = (
                clamp(0.070 * eff_jerk, 0.0, 2.3)
                if (a_inst > self._prev_inst_accel and eff_jerk > 4.0 and a_pos_inst > 0.35)
                else 0.0
            )
            a_pos_pred = a_pos_inst + jerk_lead
            a_pos_eff = max(a_est, a_pos_inst, 0.94 * a_pos_pred)
        else:
            jerk_lead = (
                clamp(0.052 * self._jerk_ema, 0.0, 2.0)
                if (a_inst > self._prev_inst_accel and self._jerk_ema > 8.0 and a_pos_inst > 0.55)
                else 0.0
            )
            a_pos_pred = a_pos_inst + jerk_lead
            a_pos_eff = max(a_est, 0.85 * a_pos_inst, 0.80 * a_pos_pred)

        if a_pos_eff <= tc_start:
            return throttle, False, False

        scale = clamp(1.0 - (a_pos_eff - tc_start) / span, 0.0, 1.0)
        feathered = min(throttle * scale, self._prev_throttle * scale if self._prev_throttle > 0.0 else throttle * scale)

        # Anti-clutch-slam smooth feathering: in 1st gear during moderate overshoot, preserve a
        # keep-alive floor so the clutch doesn't disengage and cause a secondary spool-up slam
        # (or uphill rollback!); hard-cut to 0.0 on genuine high-accel overshoot.
        if ht_1st_flat and not is_flat:
            hard_cut = (a_pos_inst >= 3.2) or (a_pos_pred >= 3.8) or (a_est >= 3.0)
        elif ht_1st_flat and is_flat:
            if self._post_hold_relaunch:
                # During post-stop intersection departure, feather moderate spool-up surges onto
                # keep_alive_floor instead of hard-cutting to 0.0 (keeps clutch engaged while still
                # hard-cutting genuine high-gain / high-jerk spikes!).
                hard_cut = (a_pos_inst >= 3.0) or (a_pos_pred >= 3.8) or (a_est >= 2.8)
            else:
                hard_cut = (a_pos_inst >= 2.8) or (a_pos_pred >= 3.4) or (a_est >= 2.8) or (scale <= 0.0)
        else:
            hard_cut = (a_pos_inst >= 2.9) or (a_pos_pred >= 3.5) or (a_est >= 2.8) or (scale <= 0.0)
        if ht_1st_flat and (speed > 0.35 or not is_flat) and not hard_cut:
            feathered = max(feathered, min(throttle, keep_alive_floor))
        elif ht_1st_flat and not is_flat and hard_cut:
            # On 10+ deg hills, dropping to 0.0 while still rolling backwards (speed <= 0.05) disengages the
            # clutch and causes hill-long rollback! Cut to 0.0 on emergency spikes once moving forward (> 0.05),
            # and feather to 0.78 (nonlinear) / 0.45 (linear) otherwise to arrest overshoot without rollback.
            if a_pos_inst >= 4.0 and speed > 0.15:
                feathered = 0.0
            else:
                slope_cut_frac = (0.72 if a_pos_inst >= 3.3 else 0.78) if self._slope_deadzone_boost > 0.001 else 0.45
                feathered = max(feathered, min(throttle, slope_cut_frac * keep_alive_floor))
        elif hard_cut and scale <= 0.05:
            feathered = 0.0

        self._accel_throttle_cmd = min(self._accel_throttle_cmd, feathered)
        self._reverse_throttle_cmd = min(self._reverse_throttle_cmd, feathered)
        return feathered, True, True

    def _apply_abs_supervision(
        self,
        brake: float,
        a_est: float,
        a_inst: float,
        speed: float,
        dt: float,
        metacar_brake_mode: bool = False,
        urgent_stop: bool = False,
        slope_brake_ff: float = 0.0,
        abs_steer: float = 0.0,
    ) -> tuple[float, bool, ABSPhase]:
        """Anti-lock Braking System (ABS): adaptive brake limit, Cornering Brake Control (CBC),
        and Bosch 3-phase APPLY/HOLD/RELEASE modulation."""
        if brake <= 0.0:
            self._abs_low_decel_time = 0.0
            return 0.0, False, ABSPhase.OFF

        if speed <= (0.10 if metacar_brake_mode else 0.25):
            return brake, False, ABSPhase.APPLY

        d_inst = max(0.0, -a_inst)
        d_est = max(0.0, -a_est)
        cbc_active = metacar_brake_mode and speed > 3.5 and abs_steer > 0.25
        eff_dj = max(-self._jerk_ema, 0.75 * (-self._raw_jerk)) if cbc_active else (-self._jerk_ema)
        decel_jerk_lead = (
            clamp((0.055 if cbc_active else 0.052) * eff_dj, 0.0, 2.0)
            if (a_inst < self._prev_inst_accel and eff_dj > 4.0 and d_inst > (0.5 if cbc_active else 0.6))
            else 0.0
        )
        d_pred = d_inst + decel_jerk_lead
        d_eff = max(d_est, d_inst, 0.90 * d_pred)

        # Adaptive brake pressure ceiling + Cornering Brake Control (CBC)
        if metacar_brake_mode:
            if d_inst > 3.1 and self._prev_brake > 0.03:
                self._abs_brake_ceiling = max(0.058, self._abs_brake_ceiling * 0.90)
                self._abs_low_decel_time = 0.0
            elif d_inst < 1.6 and self._prev_brake >= self._abs_brake_ceiling * 0.92:
                self._abs_low_decel_time += dt
                if self._abs_low_decel_time >= 0.15:
                    self._abs_brake_ceiling = min(0.105, self._abs_brake_ceiling + 0.03 * dt)
            else:
                self._abs_low_decel_time = 0.0

            cbc_scale = (
                clamp(1.0 - 0.75 * max(0.0, abs_steer - 0.25), 0.30, 1.0)
                if cbc_active
                else 1.0
            )
            base_ceil = self._abs_brake_ceiling * cbc_scale + slope_brake_ff
            eff_ceiling = min(0.115 + slope_brake_ff, base_ceil * 1.25) if urgent_stop else base_ceil
            brake = min(brake, eff_ceiling)

        if d_inst > self._guard_hard and self._prev_brake > 0.05 and speed > 0.35:
            self._dyn_brake_scale = max(0.35, self._dyn_brake_scale * 0.85)
        elif d_eff < self._guard_start * 0.65:
            self._dyn_brake_scale = min(1.0, self._dyn_brake_scale + 0.05 * dt)

        brake *= self._dyn_brake_scale

        # Bosch 3-phase hydraulic modulation: RELEASE -> HOLD -> APPLY
        # Straight braking retains git HEAD's proven 2.45/3.35 & 1.45/2.15 thresholds for crisp stop distance;
        # high-speed cornering (CBC) tightens thresholds to leave headroom for lateral tire scrub!
        if cbc_active:
            rel_start, rel_hard = 2.15, 3.05
            hold_inst, hold_pred = 1.05, 1.75
        else:
            rel_start = 2.45 if metacar_brake_mode else self._guard_start
            rel_hard = 3.35 if metacar_brake_mode else self._guard_hard
            hold_inst, hold_pred = 1.45, 2.15
        span = max(rel_hard - rel_start, 0.35)

        if d_eff > rel_start:
            # RELEASE phase: immediately dump hydraulic pressure to arrest deceleration overshoot
            scale = clamp(1.0 - (d_eff - rel_start) / span, 0.0, 1.0)
            brake = min(brake * scale, self._prev_brake * scale if self._prev_brake > 0.0 else brake * scale)
            return brake, True, ABSPhase.RELEASE

        if (metacar_brake_mode or d_pred >= 2.2) and (d_inst >= hold_inst or d_pred >= hold_pred) and self._prev_brake > 0.01:
            # HOLD phase: freeze pressure so 3-frame hydraulic line lag settles without overshooting
            return min(brake, self._prev_brake), False, ABSPhase.HOLD

        return brake, False, ABSPhase.APPLY

    def _apply_accel_guard(
        self,
        throttle: float,
        brake: float,
        a_est: float,
        a_inst: float,
        speed: float,
        dt: float,
    ) -> tuple[float, float, bool, bool]:
        """Backward-compatible wrapper combining TC and ABS supervisory guards."""
        th_out, th_cut, _ = self._apply_tc_supervision(throttle, a_est, a_inst, speed)
        br_out, br_cut, _ = self._apply_abs_supervision(brake, a_est, a_inst, speed, dt)
        return th_out, br_out, th_cut, br_cut
