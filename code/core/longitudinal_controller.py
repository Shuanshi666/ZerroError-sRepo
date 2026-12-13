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
        self._jerk_ema: float = 0.0
        self._estimated_accel: float = 0.0
        self._accel_throttle_cmd: float = 0.0
        self._reverse_throttle_cmd: float = 0.0
        self._dyn_brake_scale: float = 1.0
        # Online powertrain & hydraulic brake gain observers
        self._high_torque_1st_gear: bool = False
        self._high_gain_brake: bool = False
        self._in_high_gear: bool = False
        self._standstill_accel_time: float = 0.0
        self._saw_standstill_jitter: bool = False
        self._low_speed_stall_time: float = 0.0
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
        self._jerk_ema = 0.0
        self._estimated_accel = 0.0
        self._accel_throttle_cmd = 0.0
        self._reverse_throttle_cmd = 0.0
        self._dyn_brake_scale = 1.0
        self._high_torque_1st_gear = False
        self._high_gain_brake = False
        self._in_high_gear = False
        self._standstill_accel_time = 0.0
        self._saw_standstill_jitter = False
        self._low_speed_stall_time = 0.0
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
            self._jerk_ema = 0.55 * raw_jerk + 0.45 * self._jerk_ema
        else:
            self._inst_accel = 0.0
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

        # Online powertrain & hydraulic brake gain observers using 5-frame peak history
        # (immune to 2-3 frame actuator lag; distinguishes MetaCar's ultra-high-torque 1st gear
        # and ~35-40 m/s^2 hydraulic brakes from nominal sedan plants without affecting 15-deg slopes).
        peak_recent_th = max(self._recent_throttles) if self._recent_throttles else self._prev_throttle
        peak_recent_br = max(self._recent_brakes) if self._recent_brakes else self._prev_brake
        if (
            speed_pos < self.cfg.low_speed_gear_mps
            and th_ff < 0.05
            and 0.002 < peak_recent_th < 0.055
            and self._inst_accel > 1.1
            and (self._inst_accel / peak_recent_th) > 45.0
        ):
            self._high_torque_1st_gear = True
        if (
            abs_speed > 0.35
            and br_ff < 0.05
            and th_ff < 0.05
            and 0.015 < peak_recent_br < 0.16
            and (-self._inst_accel) > 1.6
            and (-self._inst_accel) / peak_recent_br > 18.0
        ):
            self._high_gain_brake = True

        # Gear-state observer for MetaCar (1st gear vs 2nd+ gear)
        if reverse or self.state == LongitudinalState.HOLD or speed_pos < 3.0:
            self._in_high_gear = False
            self._shift_stm_exhausted = False
            self._reset_shift_stm()
        elif (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and speed_pos > 5.35
            and a_est > 0.40
            and 0.03 <= peak_recent_th <= 0.35
        ):
            self._in_high_gear = True
            self._reset_shift_stm()

        # Adaptive TC 1st-gear torque scale (learns down if 1st gear ever spikes > 3.6 m/s^2)
        if self._high_torque_1st_gear and not self._in_high_gear and th_ff < 0.05:
            if self._inst_accel > 3.6 and peak_recent_th > 0.003:
                self._tc_1st_gain_scale = max(0.55, self._tc_1st_gain_scale * 0.88)
            elif 0.3 <= self._inst_accel <= 1.8:
                self._tc_1st_gain_scale = min(1.0, self._tc_1st_gain_scale + 0.03 * dt_eff)

        # TC Shift Torque Management (STM) eligibility: wait until 1st gear actually reaches
        # its ~4.80-5.13 m/s rev-limiter plateau before initiating pulsed 1st->2nd upshift.
        # Allow TORQUE_CUT/VERIFY to finish cleanly down to 4.55 m/s; only require >= 4.79 m/s
        # before/during KICK so 1st gear can never re-engage at 1.0 throttle!
        in_post_kick = self._shift_stage in (ShiftStage.TORQUE_CUT, ShiftStage.VERIFY)
        min_stm_v = 4.55 if in_post_kick else 4.79
        stm_want_upshift = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and not self._shift_stm_exhausted
            and not reverse
            and th_ff < 0.05
            and self.state == LongitudinalState.ACCEL
            and v_target > 5.10
            and speed_pos >= min_stm_v
        )
        if (
            stm_want_upshift
            and self._shift_stage == ShiftStage.IDLE
            and speed_pos >= 4.82
            and a_est < 0.25
            and self._inst_accel < 0.35
        ):
            self._shift_plateau_time += dt_eff
            if self._shift_plateau_time >= 0.08:
                self._shift_stage = ShiftStage.PROBE
                self._shift_stage_frames = 0
                self._shift_attempt = max(1, self._shift_attempt)
        elif self._shift_stage == ShiftStage.IDLE:
            self._shift_plateau_time = max(0.0, self._shift_plateau_time - 2.0 * dt_eff)

        if not stm_want_upshift and self._shift_stage != ShiftStage.IDLE:
            # Hard safety abort: never fire a 1.0 kickdown below 4.79 m/s where 1st gear could bite!
            keep_attempt = self.state == LongitudinalState.ACCEL and v_target > 5.10 and not reverse
            saved_attempt = self._shift_attempt if keep_attempt else 0
            self._reset_shift_stm()
            self._shift_attempt = saved_attempt

        # Stay in smooth TC 1st-gear mode all the way through 1st-gear pull (even 4.72..5.15 m/s)
        # until STM or high-gear takes over -> prevents premature 0.022->0.079 jump while in 1st gear!
        ht_1st_flat = (
            self._high_torque_1st_gear
            and not self._in_high_gear
            and th_ff < 0.05
            and (
                speed_pos < 4.72
                or (self._shift_stage == ShiftStage.IDLE and not self._shift_stm_exhausted)
            )
        )

        # TC Anti-Clutch-Slam Spool-Up Torque Ceiling (1st gear):
        # When clutch is spooling up from idle (a < 0.28), hold a low ceiling so clutch engagement
        # never slams > 4.0 m/s^2; once coupled (a >= 0.28), schedule torque smoothly by speed.
        clutch_coupled = (self._inst_accel >= 0.28) or (a_est >= 0.28)
        if ht_1st_flat and speed_pos < 4.65 and (v_target - travel_speed) > 0.5 and a_est < 0.30 and self._prev_throttle > 0.004:
            self._low_speed_stall_time += dt_eff
        else:
            self._low_speed_stall_time = max(0.0, self._low_speed_stall_time - 2.0 * dt_eff)
        if not clutch_coupled:
            if speed_pos < 1.2:
                base_1st_cap = 0.0068
            elif speed_pos < 2.4:
                base_1st_cap = 0.0082
            else:
                base_1st_cap = 0.0135
        else:
            if speed_pos < 1.2:
                base_1st_cap = 0.0082
            elif speed_pos < 2.4:
                base_1st_cap = 0.0115
            else:
                base_1st_cap = 0.0220
        base_1st_cap *= self._tc_1st_gain_scale
        cap_1st_ht = min(0.045, base_1st_cap + 0.018 * max(0.0, self._low_speed_stall_time - 0.85))

        # TC Standstill Launch Control timer (ignores tiny -0.002 m/s WheelCollider micro-jitter!).
        if (
            self.state == LongitudinalState.ACCEL
            and th_ff < 0.05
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

        raw_throttle = 0.0
        raw_brake = 0.0
        gear = GearMode.REVERSE if reverse else GearMode.DRIVE
        stm_direct_throttle: float | None = None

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
                # Detect brisk launch on tiny throttle BEFORE _high_torque_1st_gear latches so
                # frame 27-28 never jumps from 0.0068 -> 0.017 right as v crosses 0.05 m/s!
                soft_launch_followthrough = (
                    th_ff < 0.05
                    and not self._high_torque_1st_gear
                    and 0.05 <= speed_pos < 0.85
                    and peak_recent_th < 0.018
                    and self._inst_accel > 0.25
                )

                if rollback_active:
                    # Active rollback recovery on uphill slope: arrest rollback promptly
                    ki_a = 0.25
                    th_cap = self.cfg.accel_throttle_max
                    self._accel_throttle_cmd = max(self._accel_throttle_cmd, 0.06)
                elif th_ff < 0.05 and speed_pos < 0.05:
                    # TC Launch Control (LC):
                    # - On MetaCar (detected via signed standstill jitter or _high_torque_1st_gear),
                    #   hold <= 0.0068 across the full ~0.83 s spawn hold + ~0.35 s clutch spool-up.
                    # - On nominal sedan plants (no jitter, monotonic launch), release smoothly after
                    #   0.55 s so 0-57 km/h and overtaking keep full responsiveness.
                    ki_a = 0.08
                    t_st = self._standstill_accel_time
                    metacar_launch = self._high_torque_1st_gear or self._saw_standstill_jitter
                    if metacar_launch:
                        if t_st <= 1.25:
                            th_cap = 0.0068
                        elif t_st <= 1.55:
                            th_cap = 0.0068 + 0.012 * (t_st - 1.25)
                        else:
                            th_cap = min(self.cfg.accel_throttle_max, 0.0104 + 0.30 * (t_st - 1.55))
                    else:
                        if t_st <= 0.28:
                            th_cap = 0.0068
                        elif t_st <= 0.55:
                            th_cap = 0.0068 + 0.015 * (t_st - 0.28)
                        else:
                            th_cap = min(self.cfg.accel_throttle_max, 0.0109 + 0.35 * (t_st - 0.55))
                elif soft_launch_followthrough:
                    ki_a = 0.05 if a_err >= 0.0 else 0.22
                    th_cap = 0.0068
                elif ht_1st_flat:
                    ki_a = 0.045 if a_err >= 0.0 else 0.24
                    th_cap = cap_1st_ht
                elif speed_pos < self.cfg.low_speed_gear_mps and not self._in_high_gear:
                    ki_a = 0.14 if a_err >= 0.0 else 0.22
                    th_cap = self.cfg.accel_throttle_max
                else:
                    # 2nd+ gear or nominal high-speed acceleration
                    ki_a = 0.38 if (a_err >= 0.0 and a_est < 0.8 and not self._in_high_gear) else 0.26
                    th_cap = self.cfg.accel_throttle_max

                self._accel_throttle_cmd = clamp(
                    self._accel_throttle_cmd + ki_a * a_err * dt_eff,
                    0.0,
                    th_cap,
                )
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
                if d_rem <= self.cfg.precision_stop_tol and abs_speed <= (
                    0.15 if abs(slope_rad) > math.radians(5.0) else 0.10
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
                # Anti-clutch-slam spool-up ceiling in REVERSE (prevents -4.65/-5.18 m/s^2 reverse bite)
                rev_base = (0.012 if not clutch_coupled else 0.0165) * self._tc_1st_gain_scale
                rev_cap = (
                    min(self.cfg.reverse_throttle_max, rev_base + 0.018 * max(0.0, self._low_speed_stall_time - 0.85))
                    if ht_rev_flat
                    else self.cfg.reverse_throttle_max
                )
                ki_rev = (0.045 if a_err_rev >= 0.0 else 0.24) if ht_rev_flat else (0.10 if a_err_rev >= 0.0 else 0.22)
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

        # Ensure raw commands are mutually exclusive before TC/ABS supervision
        if raw_brake > 0.0:
            raw_throttle = 0.0

        # Identify whether flat-ground high-gain MetaCar ABS modulation applies
        # (never restricts steep downhill br_ff >= 0.05, HOLD/PARKING, or near-standstill <= 0.28 m/s).
        metacar_brake_mode = (
            (self._high_gain_brake or self._high_torque_1st_gear)
            and abs_speed > 0.28
            and br_ff < 0.05
            and self.state != LongitudinalState.HOLD
            and gear != GearMode.PARKING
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
                    ht_1st_flat=False,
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
        elif upshift_caught:
            # Fallback upshift snap: cut throttle to 0 immediately on this frame!
            throttle_guarded, brake_guarded, th_cut, br_cut = 0.0, raw_brake, True, False
            tc_active = True
        else:
            throttle_guarded, th_cut, tc_active = self._apply_tc_supervision(
                raw_throttle,
                a_est,
                self._inst_accel,
                speed_pos,
                ht_1st_flat=ht_1st_flat,
                is_flat=(th_ff < 0.05),
            )
            brake_guarded, br_cut, abs_phase = self._apply_abs_supervision(
                raw_brake,
                a_est,
                self._inst_accel,
                abs_speed,
                dt_eff,
                metacar_brake_mode=metacar_brake_mode,
                urgent_stop=urgent_stop,
            )
        self._abs_phase = abs_phase

        # Supervisory Layer (b): Per-step slew-rate limiter with strict throttle/brake mutual exclusion
        if gear == GearMode.PARKING or (self.state == LongitudinalState.HOLD and abs_speed <= 0.12):
            # Firm standstill hold in PARKING / HOLD once stopped
            throttle = 0.0
            brake = max(brake_guarded, self._prev_brake)
        elif stm_bypass_slew:
            throttle = throttle_guarded
            brake = 0.0
        elif brake_guarded > 0.0 or br_cut:
            # Braking (including instant zero-cut when ABS enters RELEASE phase!)
            throttle = 0.0
            eff_br_slew_up = 0.36 if metacar_brake_mode else self.cfg.brake_slew_up
            if br_cut or abs_phase == ABSPhase.HOLD:
                # ABS RELEASE drops instantly; ABS HOLD freezes pressure against hydraulic lag
                max_br = self._prev_brake if abs_phase == ABSPhase.HOLD else (self._prev_brake + eff_br_slew_up * dt_eff)
                brake = min(brake_guarded, max_br)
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
                if th_ff >= 0.05:
                    eff_slew_up = 1.15 if (a_est < -0.20 or travel_speed < 0.0) else 0.45
                else:
                    eff_slew_up = 0.06 if ht_1st_flat else 0.25
            elif (
                (ht_1st_flat or (speed_pos < self.cfg.low_speed_gear_mps and not self._in_high_gear))
                and th_ff < 0.05
                and self.state in (LongitudinalState.ACCEL, LongitudinalState.CRUISE, LongitudinalState.REVERSE)
            ):
                eff_slew_up = 0.055 if self._high_torque_1st_gear else self.cfg.low_speed_slew_up
            else:
                eff_slew_up = self.cfg.throttle_slew_up

            if th_cut:
                # Allow immediate TC throttle cut/feather down to target (including 0.0)
                throttle = min(throttle_guarded, self._prev_throttle + eff_slew_up * dt_eff)
            else:
                # Allow gravity-matching base floor only when launching uphill from standstill in ACCEL.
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
            tc_active=tc_active,
            abs_phase=abs_phase,
            shift_stage=self._shift_stage,
        )

    def _reset_shift_stm(self) -> None:
        """Reset Shift Torque Management (STM) state machine."""
        self._shift_stage = ShiftStage.IDLE
        self._shift_stage_frames = 0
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
            # 1-frame rev-limiter verification with gentle 0.045 probe
            if self._inst_accel >= 0.45:
                self._reset_shift_stm()
                return 0.022
            if self._shift_stage_frames >= 1:
                self._shift_stage = ShiftStage.KICK
                self._shift_stage_frames = 0
            return 0.045

        if self._shift_stage == ShiftStage.KICK:
            # Hard safety abort if speed fell too close to 1st-gear re-engagement OR 2nd gear bit early
            if speed_pos < 4.79 or self._inst_accel > 0.40:
                self._shift_stage = ShiftStage.TORQUE_CUT
                self._shift_stage_frames = 0
                self._accel_throttle_cmd = 0.05
                return 0.0
            # Escalate pulse width cleanly across attempts (1 -> 2 -> 3 frames) while v >= 4.79 m/s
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
                    self._accel_throttle_cmd = 0.075
                    self._reset_shift_stm()
                    return 0.075
                self._shift_stage = ShiftStage.VERIFY
                self._shift_stage_frames = 0
            return 0.0

        if self._shift_stage == ShiftStage.VERIFY:
            # Crisp rev-matched 2nd-gear probe (0.085 gives ~1.1-1.4 m/s^2 in 2nd gear, ~-0.18 in 1st).
            # Wait 5 full frames so 2-3 frame actuator/telemetry lag always settles before escalating!
            if (self._inst_accel > 0.45 and speed_pos > 4.78) or (speed_pos > 5.18 and a_est > 0.30):
                self._in_high_gear = True
                self._accel_throttle_cmd = 0.085
                self._reset_shift_stm()
                return 0.085
            if self._shift_stage_frames >= 5:
                if self._shift_attempt < 3:
                    self._shift_attempt += 1
                    self._shift_stage = ShiftStage.KICK
                    self._shift_stage_frames = 0
                else:
                    # Escalate to standard ramp fallback so vehicle can never deadlock at 4.78 m/s
                    self._shift_stm_exhausted = True
                    self._reset_shift_stm()
                return 0.085
            return 0.085

        return 0.0

    def _apply_tc_supervision(
        self,
        throttle: float,
        a_est: float,
        a_inst: float,
        speed: float,
        ht_1st_flat: bool = False,
        is_flat: bool = True,
    ) -> tuple[float, bool, bool]:
        """Traction Control (TC): jerk-predictive torque limiting and smooth clutch-safe feathering."""
        if throttle <= 0.0:
            return 0.0, False, False

        tc_start = self._guard_start
        tc_hard = self._guard_hard
        span = max(tc_hard - tc_start, 0.4)

        # Jerk-predictive lead compensates MetaCar's 2-3 frame actuator-to-accel delay when
        # acceleration is actively surging (ignored during steady-state cruise/accel).
        a_pos_inst = max(0.0, a_inst)
        jerk_thresh = 4.0 if (ht_1st_flat and is_flat) else 8.0
        jerk_lead = (
            clamp(0.052 * self._jerk_ema, 0.0, 2.0)
            if (a_inst > self._prev_inst_accel and self._jerk_ema > jerk_thresh and a_pos_inst > 0.55)
            else 0.0
        )
        a_pos_pred = a_pos_inst + jerk_lead
        if ht_1st_flat and is_flat:
            a_pos_eff = max(a_est, a_pos_inst, 0.92 * a_pos_pred)
        else:
            a_pos_eff = max(a_est, 0.85 * a_pos_inst, 0.80 * a_pos_pred)

        if a_pos_eff <= tc_start:
            return throttle, False, False

        scale = clamp(1.0 - (a_pos_eff - tc_start) / span, 0.0, 1.0)
        feathered = min(throttle * scale, self._prev_throttle * scale if self._prev_throttle > 0.0 else throttle * scale)

        # Anti-clutch-slam smooth feathering: in 1st gear during moderate overshoot (< 2.8 m/s^2),
        # preserve a tiny keep-alive floor so the clutch doesn't fully disengage and cause a
        # secondary spool-up slam; above 2.8 m/s^2 (or predicted >= 3.4), hard-cut to 0.0!
        hard_cut = (a_pos_inst >= 2.8) or (a_pos_pred >= 3.4) or (a_est >= 2.8) or (scale <= 0.0)
        if ht_1st_flat and speed > 0.45 and not hard_cut:
            feathered = max(feathered, min(throttle, 0.0025))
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
    ) -> tuple[float, bool, ABSPhase]:
        """Anti-lock Braking System (ABS): adaptive brake limit + Bosch 3-phase APPLY/HOLD/RELEASE."""
        if brake <= 0.0:
            self._abs_low_decel_time = 0.0
            return 0.0, False, ABSPhase.OFF

        if speed <= 0.25:
            return brake, False, ABSPhase.APPLY

        d_inst = max(0.0, -a_inst)
        d_est = max(0.0, -a_est)
        decel_jerk_lead = (
            clamp(0.052 * (-self._jerk_ema), 0.0, 2.0)
            if (a_inst < self._prev_inst_accel and (-self._jerk_ema) > 4.0 and d_inst > 0.6)
            else 0.0
        )
        d_pred = d_inst + decel_jerk_lead
        d_eff = max(d_est, d_inst, 0.90 * d_pred)

        # Adaptive brake pressure ceiling (analogous to ABS road-friction mu estimation)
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

            eff_ceiling = min(0.115, self._abs_brake_ceiling * 1.25) if urgent_stop else self._abs_brake_ceiling
            brake = min(brake, eff_ceiling)

        if d_inst > self._guard_hard and self._prev_brake > 0.05 and speed > 0.35:
            self._dyn_brake_scale = max(0.35, self._dyn_brake_scale * 0.85)
        elif d_eff < self._guard_start * 0.65:
            self._dyn_brake_scale = min(1.0, self._dyn_brake_scale + 0.05 * dt)

        brake *= self._dyn_brake_scale

        # Bosch 3-phase hydraulic modulation: RELEASE -> HOLD -> APPLY
        rel_start = 2.45 if metacar_brake_mode else self._guard_start
        rel_hard = 3.35 if metacar_brake_mode else self._guard_hard
        span = max(rel_hard - rel_start, 0.35)

        if d_eff > rel_start:
            # RELEASE phase: immediately dump hydraulic pressure to arrest deceleration overshoot
            scale = clamp(1.0 - (d_eff - rel_start) / span, 0.0, 1.0)
            brake = min(brake * scale, self._prev_brake * scale if self._prev_brake > 0.0 else brake * scale)
            return brake, True, ABSPhase.RELEASE

        if (metacar_brake_mode or d_pred >= 2.2) and (d_inst >= 1.45 or d_pred >= 2.15) and self._prev_brake > 0.01:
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
