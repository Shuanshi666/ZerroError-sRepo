"""Hybrid Pure Pursuit + Stanley lateral controller for forward and reverse driving."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .config import CoreConfig, LateralConfig, VehicleConfig
from .geometry import angle_diff, clamp, deg_to_rad, world_to_ego, wrap_angle
from .path_utils import LaneMatch, ReferencePath


@dataclass
class LateralOutput:
    """Detailed output of the lateral controller."""

    steering: float  # normalized [-1, 1], negative = left, positive = right
    crosstrack_error: float  # signed d (m), positive = ego left of path
    heading_error: float  # radians, path_heading - ego_yaw
    lookahead_distance: float  # meters
    path_s: float  # matched arc length along path
    path_index: int  # matched segment index
    curvature: float  # local path curvature (1/m)


class LateralController:
    """Adaptive Pure Pursuit + Stanley hybrid lateral controller with yaw self-calibration."""

    def __init__(
        self,
        vehicle_cfg: VehicleConfig | None = None,
        lateral_cfg: LateralConfig | None = None,
    ) -> None:
        defaults = CoreConfig()
        self.vcfg = vehicle_cfg or defaults.vehicle
        self.lcfg = lateral_cfg or defaults.lateral
        self._max_steer_rad = deg_to_rad(self.vcfg.max_steer_deg)
        self._prev_steering: float = 0.0
        self._filtered_steer: float = 0.0
        self._last_index: int | None = None
        self._prev_d: float | None = None
        self._d_dot_filt: float = 0.0

        # Runtime yaw calibration state (handles CCW/CW or 90-deg offset ori_z conventions)
        self._prev_pos: tuple[float, float] | None = None
        self._yaw_sign: float = 1.0
        self._yaw_offset: float = 0.0
        self._yaw_sign_locked: bool = False
        self._yaw_offset_initialized: bool = False
        self._yaw_samples: deque[tuple[float, float]] = deque(maxlen=40)
        self._mismatch_streak: int = 0

    def reset(self, keep_calibration: bool = False) -> None:
        """Reset internal smoothing, derivative state, and path index hints.

        Pass ``keep_calibration=True`` when switching paths within the same scene
        (e.g., lane change or APPROACH -> REVERSE_ARC) so learned yaw calibration is retained.
        """
        self._prev_steering = 0.0
        self._filtered_steer = 0.0
        self._last_index = None
        self._prev_d = None
        self._d_dot_filt = 0.0
        self._prev_pos = None
        if not keep_calibration:
            self._yaw_sign = 1.0
            self._yaw_offset = 0.0
            self._yaw_sign_locked = False
            self._yaw_offset_initialized = False
            self._yaw_samples.clear()
            self._mismatch_streak = 0

    @staticmethod
    def _circular_mean_diff(samples: list[tuple[float, float]], sign: float) -> tuple[float, float]:
        """Compute circular mean offset (motion - sign * raw) and mean abs angular residual."""
        s_sum = 0.0
        c_sum = 0.0
        for raw, mot in samples:
            diff = wrap_angle(mot - sign * raw)
            s_sum += math.sin(diff)
            c_sum += math.cos(diff)
        offset = math.atan2(s_sum, c_sum)
        err = sum(abs(angle_diff(mot, wrap_angle(sign * raw + offset))) for raw, mot in samples) / len(samples)
        return offset, err

    def _resolve_heading(
        self,
        ego_x: float,
        ego_y: float,
        raw_yaw_rad: float,
        speed: float,
        path_heading: float,
        reverse: bool,
    ) -> float:
        """Return calibrated xOy CCW vehicle heading in radians.

        If `raw_yaw_rad` is already standard CCW from +x, keeps (sign=+1, offset=0).
        If the simulator reports CW or 90-deg offset Euler ori_z, automatically detects
        and corrects it from initial road alignment and observed (dx, dy) motion.
        """
        raw_yaw = wrap_angle(raw_yaw_rad)

        # Frame-0 sanity check before vehicle moves: detect obvious 90/180 deg convention offset
        if not self._yaw_offset_initialized and not reverse and abs(speed) < 0.35:
            err_std = abs(angle_diff(path_heading, raw_yaw))
            if err_std > math.radians(40.0):
                best_err = err_std
                best_sign = 1.0
                best_off = 0.0
                for s in (1.0, -1.0):
                    for off in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
                        cand = wrap_angle(s * raw_yaw + off)
                        e = abs(angle_diff(path_heading, cand))
                        if e < best_err:
                            best_err = e
                            best_sign = s
                            best_off = off
                if best_err < math.radians(25.0):
                    self._yaw_sign = best_sign
                    self._yaw_offset = best_off
            self._yaw_offset_initialized = True

        # Observe true xOy motion heading ONLY when actually moving forward (speed > 0.4).
        # Using signed `speed > 0.4` (not `abs(speed) > 0.4`) prevents uphill rollback in DRIVE
        # from flipping the calibrated heading by 180 degrees.
        motion_yaw: float | None = None
        if self._prev_pos is not None and not reverse and speed > 0.4:
            dx = ego_x - self._prev_pos[0]
            dy = ego_y - self._prev_pos[1]
            step_dist = math.hypot(dx, dy)
            if step_dist >= 0.06:
                motion_yaw = math.atan2(dy, dx)
                self._yaw_samples.append((raw_yaw, motion_yaw))

                # Check if raw_yaw has varied enough to unambiguously determine sign (+1 vs -1)
                if len(self._yaw_samples) >= 4:
                    raw0 = self._yaw_samples[0][0]
                    yaw_span = max(abs(angle_diff(r, raw0)) for r, _ in self._yaw_samples)
                    samples_list = list(self._yaw_samples)
                    off_pos, err_pos = self._circular_mean_diff(samples_list, 1.0)
                    off_neg, err_neg = self._circular_mean_diff(samples_list, -1.0)

                    if yaw_span >= math.radians(2.5):
                        if err_neg + math.radians(1.5) < err_pos and err_neg < math.radians(12.0):
                            self._yaw_sign = -1.0
                            self._yaw_offset = off_neg
                            self._yaw_sign_locked = True
                        elif err_pos + math.radians(1.5) < err_neg and err_pos < math.radians(12.0):
                            self._yaw_sign = 1.0
                            # Snap tiny offsets near 0 to exact 0 for standard CCW simulators
                            self._yaw_offset = 0.0 if abs(off_pos) < math.radians(4.0) else off_pos
                            self._yaw_sign_locked = True

                # If current calibrated heading persistently disagrees with motion_yaw, realign offset
                cur_cal = wrap_angle(self._yaw_sign * raw_yaw + self._yaw_offset)
                if abs(angle_diff(motion_yaw, cur_cal)) > math.radians(10.0):
                    self._mismatch_streak += 1
                    if self._mismatch_streak >= 3 and len(self._yaw_samples) >= 3:
                        samples_list = list(self._yaw_samples)[-8:]
                        off_pos, err_pos = self._circular_mean_diff(samples_list, 1.0)
                        off_neg, err_neg = self._circular_mean_diff(samples_list, -1.0)
                        if err_neg < err_pos:
                            self._yaw_sign = -1.0
                            self._yaw_offset = off_neg
                        else:
                            self._yaw_sign = 1.0
                            self._yaw_offset = 0.0 if abs(off_pos) < math.radians(4.0) else off_pos
                        self._mismatch_streak = 0
                else:
                    self._mismatch_streak = 0

        if speed >= -0.05 and (
            self._prev_pos is None or math.hypot(ego_x - self._prev_pos[0], ego_y - self._prev_pos[1]) >= 0.03
        ):
            self._prev_pos = (ego_x, ego_y)
        elif speed < -0.1:
            # Reset position anchor while rolling backwards so resuming forward does not compute a backward vector
            self._prev_pos = (ego_x, ego_y)

        calibrated = wrap_angle(self._yaw_sign * raw_yaw + self._yaw_offset)
        # When moving cleanly forward and not yet sign-locked, softly anchor to motion_yaw if discrepancy > 5 deg
        if motion_yaw is not None and not self._yaw_sign_locked and speed > 1.2:
            if abs(angle_diff(motion_yaw, calibrated)) > math.radians(5.0):
                calibrated = wrap_angle(calibrated + 0.5 * angle_diff(motion_yaw, calibrated))
        return calibrated

    def compute(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed: float,
        path: ReferencePath,
        dt: float = 0.05,
        lane_match: LaneMatch | None = None,
        reverse: bool = False,
    ) -> LateralOutput:
        """Compute normalized steering command in [-1, 1] (neg=left, pos=right)."""
        if len(path) < 2:
            return LateralOutput(
                steering=0.0,
                crosstrack_error=0.0,
                heading_error=0.0,
                lookahead_distance=self.lcfg.min_lookahead,
                path_s=0.0,
                path_index=0,
                curvature=0.0,
            )

        if reverse:
            return self._compute_reverse(ego_x, ego_y, ego_yaw_rad, path, dt)
        return self._compute_forward(ego_x, ego_y, ego_yaw_rad, speed, path, dt, lane_match)

    def _compute_forward(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed: float,
        path: ReferencePath,
        dt: float,
        lane_match: LaneMatch | None,
    ) -> LateralOutput:
        proj = path.project(ego_x, ego_y, hint_index=self._last_index)
        self._last_index = proj.index
        dt_eff = max(dt, 1e-3)

        # Calibrate vehicle heading against true xOy motion
        yaw_rad = self._resolve_heading(ego_x, ego_y, ego_yaw_rad, speed, proj.heading, reverse=False)

        v = max(abs(speed), 0.0)
        # Curvature-adaptive lookahead: long & steady on straights, tighter in sharp curves
        kappa_ahead = path.max_abs_curvature_ahead(proj.s, min(proj.s + max(12.0, 1.0 * v), path.total_length))
        ld_base = clamp(
            self.lcfg.k_lookahead * v + self.lcfg.min_lookahead,
            self.lcfg.min_lookahead,
            self.lcfg.max_lookahead,
        )
        curv_shrink = 1.0 + 3.5 * min(kappa_ahead, 0.14)
        ld = clamp(ld_base / curv_shrink, self.lcfg.min_lookahead, self.lcfg.max_lookahead)

        # Pure Pursuit component
        s_look = min(proj.s + ld, path.total_length)
        lx, ly, _, _, _, _ = path.sample_at_s(s_look)
        ex, ey = world_to_ego(lx, ly, ego_x, ego_y, yaw_rad)
        dist = math.hypot(ex, ey)
        alpha = math.atan2(ey, max(ex, 0.1))
        delta_pp = math.atan2(2.0 * self.vcfg.wheelbase * math.sin(alpha), max(dist, 0.5))

        # Stanley component: positive delta turns LEFT
        e_psi = angle_diff(proj.heading, yaw_rad)
        delta_stanley = self.lcfg.k_heading * e_psi - math.atan2(
            self.lcfg.k_stanley * proj.d,
            v + self.lcfg.stanley_softening,
        )

        # Derivative damping on crosstrack error rate to prevent overshoot & oscillation
        if self._prev_d is not None:
            raw_d_dot = clamp((proj.d - self._prev_d) / dt_eff, -5.0, 5.0)
            self._d_dot_filt = 0.35 * raw_d_dot + 0.65 * self._d_dot_filt
        self._prev_d = proj.d
        delta_damp = -self.lcfg.kd_crosstrack * self._d_dot_filt / (v + 3.0)

        # Curvature feedforward (paired with Stanley)
        _, _, _, _, kappa_local, _ = path.sample_at_s(min(proj.s + min(0.30 * ld, 3.0), path.total_length))
        delta_ff = self.lcfg.curvature_ff_gain * math.atan(self.vcfg.wheelbase * kappa_local)

        w_pp = clamp(self.lcfg.pure_pursuit_weight, 0.0, 1.0)
        delta = w_pp * delta_pp + (1.0 - w_pp) * (delta_stanley + delta_ff) + delta_damp

        # Straight-line micro-deadband to keep steering wheel rock-steady on straights
        if abs(kappa_local) < 0.004 and abs(proj.d) < 0.025 and abs(e_psi) < math.radians(0.35):
            delta *= 0.25

        # Convert front-wheel angle (CCW/left positive) to VehicleControl.steering (neg=left, pos=right)
        raw_steer = clamp(-delta / self._max_steer_rad, -self.lcfg.max_steer_cmd, self.lcfg.max_steer_cmd)

        # Lane border clamping to prevent crossing SOLID_LINE / SIDE_LINE / MIDDLE_LINE
        if lane_match is not None:
            raw_steer = self._apply_border_guard(raw_steer, lane_match)

        # Low-pass EMA filter (more responsive in tight curves, smoother on fast straights)
        alpha_filt = self.lcfg.steer_filter_alpha if kappa_ahead < 0.03 else min(0.80, self.lcfg.steer_filter_alpha + 0.25)
        self._filtered_steer = alpha_filt * raw_steer + (1.0 - alpha_filt) * self._filtered_steer

        # Speed-scheduled steering slew-rate limiting (prevents high-speed wheel whipping)
        speed_frac = clamp((v - 5.0) / 8.0, 0.0, 1.0)
        eff_rate = self.lcfg.max_steer_rate + speed_frac * (self.lcfg.high_speed_steer_rate - self.lcfg.max_steer_rate)
        if kappa_ahead > 0.04:
            eff_rate = max(eff_rate, self.lcfg.max_steer_rate)
        max_step = eff_rate * dt_eff
        steer = clamp(self._filtered_steer, self._prev_steering - max_step, self._prev_steering + max_step)
        steer = clamp(steer, -self.lcfg.max_steer_cmd, self.lcfg.max_steer_cmd)
        self._prev_steering = steer

        return LateralOutput(
            steering=steer,
            crosstrack_error=proj.d,
            heading_error=e_psi,
            lookahead_distance=ld,
            path_s=proj.s,
            path_index=proj.index,
            curvature=kappa_local,
        )

    def _compute_reverse(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        path: ReferencePath,
        dt: float,
    ) -> LateralOutput:
        """Rear-axle Pure Pursuit + heading alignment for reverse parking."""
        yaw_rad = wrap_angle(self._yaw_sign * ego_yaw_rad + self._yaw_offset)

        # Approximate rear axle position from vehicle center
        half_wb = 0.5 * self.vcfg.wheelbase
        rear_x = ego_x - half_wb * math.cos(yaw_rad)
        rear_y = ego_y - half_wb * math.sin(yaw_rad)

        proj = path.project(rear_x, rear_y, hint_index=self._last_index)
        self._last_index = proj.index

        ld = self.lcfg.reverse_lookahead
        s_look = min(proj.s + ld, path.total_length)
        lx, ly, _, _, kappa_local, _ = path.sample_at_s(s_look)

        ex, ey = world_to_ego(lx, ly, rear_x, rear_y, yaw_rad)
        dist = math.hypot(ex, ey)

        # In reverse, target is behind (-x in ego frame); positive ey means behind-left
        # Steering LEFT (delta > 0, steering < 0) swings the rear toward +y (behind-left)
        alpha_rev = math.atan2(ey, max(-ex, 0.1))
        delta_pp = math.atan2(2.0 * self.vcfg.wheelbase * math.sin(alpha_rev), max(dist, 0.4))

        # Heading alignment: rear travel vector is ego_yaw + pi
        rear_heading = yaw_rad + math.pi
        e_rev_heading = -angle_diff(proj.heading, rear_heading)
        delta = delta_pp + self.lcfg.reverse_heading_gain * e_rev_heading

        raw_steer = clamp(-delta / self._max_steer_rad, -self.lcfg.max_steer_cmd, self.lcfg.max_steer_cmd)

        dt_eff = max(dt, 1e-3)
        max_step = self.lcfg.reverse_max_steer_rate * dt_eff
        steer = clamp(raw_steer, self._prev_steering - max_step, self._prev_steering + max_step)
        steer = clamp(steer, -self.lcfg.max_steer_cmd, self.lcfg.max_steer_cmd)
        self._prev_steering = steer

        return LateralOutput(
            steering=steer,
            crosstrack_error=proj.d,
            heading_error=e_rev_heading,
            lookahead_distance=ld,
            path_s=proj.s,
            path_index=proj.index,
            curvature=kappa_local,
        )

    def _apply_border_guard(self, steer: float, lane_match: LaneMatch) -> float:
        """Apply smooth, bounded repulsion near non-crossable lane borders without pinballing."""
        # Guard against degenerate or narrower-than-car border geometry causing simultaneous L/R bounce
        total_span = lane_match.dist_to_left_border + lane_match.dist_to_right_border
        if total_span < self.vcfg.width + 0.25:
            return steer

        safe_clearance = 0.5 * self.vcfg.width + self.lcfg.lane_border_margin
        pen_left = (safe_clearance - lane_match.dist_to_left_border) if not lane_match.left_crossable else 0.0
        pen_right = (safe_clearance - lane_match.dist_to_right_border) if not lane_match.right_crossable else 0.0

        # Apply only the dominant side if both penetrate simultaneously
        if pen_left > 0.0 and pen_left >= pen_right:
            nudge = clamp(self.lcfg.border_repulsion_gain * pen_left, 0.0, 0.22)
            steer = max(steer, 0.0) + nudge
        elif pen_right > 0.0 and pen_right > pen_left:
            nudge = clamp(self.lcfg.border_repulsion_gain * pen_right, 0.0, 0.22)
            steer = min(steer, 0.0) - nudge

        return clamp(steer, -self.lcfg.max_steer_cmd, self.lcfg.max_steer_cmd)
