"""Single-vehicle SceneAPI runner, telemetry tracker, and BaseSceneController interface."""

from __future__ import annotations

import csv
import logging
import math
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from metacar import (
    CameraFrame,
    SceneAPI,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
)

from .config import CoreConfig
from .geometry import clamp

logger = logging.getLogger(__name__)
_LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"


@dataclass
class TelemetryStats:
    """Real-time runtime and comfort telemetry for a scene run."""

    frames: int = 0
    elapsed_sec: float = 0.0
    avg_fps: float = 0.0
    max_abs_accel_window: float = 0.0
    max_abs_accel_inst: float = 0.0
    max_speed_mps: float = 0.0
    current_sub_scene: str = ""
    sub_scene_history: list[str] = field(default_factory=list)


class BaseSceneController(ABC):
    """Abstract base class for concise standalone scene scripts."""

    def __init__(self, config: CoreConfig | None = None) -> None:
        self.config = config or CoreConfig()
        self.static_data: SceneStaticData | None = None

    def on_start(self, static_data: SceneStaticData) -> None:
        """Called once after SceneAPI connects and static map data is loaded."""
        self.static_data = static_data

    def on_sub_scene_change(self, old_name: str, new_name: str) -> None:
        """Called whenever `msg.scene_status.sub_scene_name` changes."""

    @abstractmethod
    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl | tuple[VehicleControl, VLAExtensionOutput | None]:
        """Compute vehicle control (and optional VLAExtensionOutput) for the current frame."""

    def on_finish(self, telemetry: TelemetryStats) -> None:
        """Called once when the simulation loop exits."""


class SingleVehicleRunner:
    """Clean wrapper around metacar.SceneAPI with telemetry and lifecycle hooks."""

    def __init__(
        self,
        controller: BaseSceneController,
        api: SceneAPI | None = None,
        log_interval_frames: int = 100,
    ) -> None:
        self.controller = controller
        self.api = api or SceneAPI()
        self.log_interval_frames = log_interval_frames
        self.telemetry = TelemetryStats()
        self._speed_window: deque[tuple[float, float]] = deque(maxlen=5)

    def run(self) -> TelemetryStats:
        """Connect to simulator, run main control loop, and return TelemetryStats."""
        logger.info("Connecting to simulation environment...")
        self.api.connect()
        static_data = self.api.get_scene_static_data()
        logger.info(
            "Connected: %d route points, %d roads, %d sub-scenes",
            len(static_data.route),
            len(static_data.roads),
            len(static_data.sub_scenes),
        )
        self.controller.on_start(static_data)

        t_start = time.perf_counter()
        t_prev = t_start
        prev_speed: float | None = None
        prev_sim_time: float | None = None
        prev_sub_scene = ""

        # Prepare per-frame CSV diagnostic log & text diagnostic log in workspace logs/ directory
        _LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ctrl_name = self.controller.__class__.__name__
        log_path = _LOGS_DIR / f"{ctrl_name}_latest.csv"
        diag_path = _LOGS_DIR / f"{ctrl_name}_diag.txt"
        diag_handler = logging.FileHandler(diag_path, mode="w", encoding="utf-8")
        diag_handler.setLevel(logging.INFO)
        diag_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(diag_handler)

        # Dump static map summary once to diag log for exact post-run debugging
        if static_data.route:
            r_pts = static_data.route
            logger.info(
                "StaticRoute n=%d start=(%.2f,%.2f) mid=(%.2f,%.2f) end=(%.2f,%.2f)",
                len(r_pts),
                float(r_pts[0].x),
                float(r_pts[0].y),
                float(r_pts[len(r_pts) // 2].x),
                float(r_pts[len(r_pts) // 2].y),
                float(r_pts[-1].x),
                float(r_pts[-1].y),
            )
        for r_idx, rd in enumerate(static_data.roads[:16]):
            sl_pts = rd.stop_line or []
            sl_desc = (
                f"({float(sl_pts[0].x):.2f},{float(sl_pts[0].y):.2f})..({float(sl_pts[-1].x):.2f},{float(sl_pts[-1].y):.2f})"
                if sl_pts
                else "empty"
            )
            lane_desc = []
            for ln in (rd.lanes or [])[:4]:
                lpts = ln.path_points or []
                if lpts:
                    lb = ln.left_border.type.name if ln.left_border and ln.left_border.type else "-"
                    rb = ln.right_border.type.name if ln.right_border and ln.right_border.type else "-"
                    lane_desc.append(
                        f"{ln.id}[w={float(ln.width):.1f},({float(lpts[0].x):.1f},{float(lpts[0].y):.1f})"
                        f"->({float(lpts[-1].x):.1f},{float(lpts[-1].y):.1f}),L={lb},R={rb}]"
                    )
            logger.info(
                "Road[%d] id=%s beg=(%.1f,%.1f) end=(%.1f,%.1f) stop_line[%d]=%s lanes=%s",
                r_idx,
                rd.id,
                float(rd.begin_pos.x),
                float(rd.begin_pos.y),
                float(rd.end_pos.x),
                float(rd.end_pos.y),
                len(sl_pts),
                sl_desc,
                "; ".join(lane_desc),
            )

        log_file = log_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow(
            [
                "frame",
                "wall_t",
                "sim_t",
                "dt_wall",
                "dt_sim",
                "pos_x",
                "pos_y",
                "vel_x",
                "vel_y",
                "speed",
                "ori_z",
                "a_inst_wall",
                "a_win_wall",
                "a_inst_sim",
                "cmd_throttle",
                "cmd_brake",
                "cmd_steer",
                "cmd_gear",
                "act_gear",
                "act_throttle",
                "act_brake",
                "act_steer",
                "end_dist",
                "min_obs_dist",
                "tl_info",
                "sub_scene",
            ]
        )
        peak_events: list[tuple[float, int, float, float, float, float]] = []
        last_tl_summary = ""
        dumped_tl_geometry = False
        dumped_slot_obs = False

        try:
            for msg, frames in self.api.main_loop():
                now = time.perf_counter()
                dt = clamp(now - t_prev, 0.005, 0.2) if self.telemetry.frames > 0 else self.controller.config.default_dt
                t_prev = now

                # Track sub-scene changes
                sub_name = msg.scene_status.sub_scene_name if msg.scene_status else ""
                sim_t = float(msg.scene_status.used_time) if msg.scene_status else 0.0
                dt_sim = (sim_t - prev_sim_time) if prev_sim_time is not None else 0.0
                prev_sim_time = sim_t
                # Prefer clean simulation timestep (constant ~0.0333s) over jittery wall-clock dt
                dt_ctrl = dt_sim if 0.005 <= dt_sim <= 0.2 else dt

                if sub_name != prev_sub_scene:
                    self.telemetry.current_sub_scene = sub_name
                    if sub_name:
                        self.telemetry.sub_scene_history.append(sub_name)
                    if self.telemetry.frames > 0:
                        self.controller.on_sub_scene_change(prev_sub_scene, sub_name)
                    prev_sub_scene = sub_name

                # Update speed & acceleration telemetry
                speed = float(msg.main_vehicle.speed)
                self.telemetry.max_speed_mps = max(self.telemetry.max_speed_mps, abs(speed))
                inst_a = 0.0
                inst_a_sim = 0.0
                if prev_speed is not None and dt > 1e-4:
                    inst_a = (speed - prev_speed) / dt
                if prev_speed is not None and dt_sim > 1e-4:
                    inst_a_sim = (speed - prev_speed) / dt_sim
                self.telemetry.max_abs_accel_inst = max(
                    self.telemetry.max_abs_accel_inst, abs(inst_a_sim if dt_sim > 1e-4 else inst_a)
                )
                prev_speed = speed

                elapsed = now - t_start
                # Use sim_t consistently (including frame 0 sim_t=0.0) whenever scene_status is present
                # so frame 0 wall-clock elapsed (~0.08s) never mixes with frame 1..4 sim_t (0.033..0.133s)!
                t_metric = sim_t if msg.scene_status is not None else elapsed
                if self._speed_window and t_metric <= self._speed_window[-1][0]:
                    t_metric = elapsed
                self._speed_window.append((t_metric, speed))
                win_a = 0.0
                if len(self._speed_window) >= 2:
                    t0, v0 = self._speed_window[0]
                    t1, v1 = self._speed_window[-1]
                    if t1 - t0 > 1e-3:
                        win_a = (v1 - v0) / (t1 - t0)
                        self.telemetry.max_abs_accel_window = max(self.telemetry.max_abs_accel_window, abs(win_a))

                # Step controller
                result = self.controller.step(msg, frames, dt_ctrl)
                if isinstance(result, tuple):
                    vc, vla_out = result
                else:
                    vc, vla_out = result, None

                # Global safety invariant: never send throttle and brake simultaneously
                if vc.throttle > 0.0 and vc.brake > 0.0:
                    vc.throttle = 0.0

                self.api.set_vehicle_control(vc, vla_extension=vla_out)

                # Record diagnostic row
                pose = msg.pose_gnss
                end_dist = -1.0
                if msg.scene_status and msg.scene_status.end_point is not None:
                    ep = msg.scene_status.end_point
                    end_dist = math.hypot(float(ep.x) - float(pose.pos_x), float(ep.y) - float(pose.pos_y))
                min_obs_dist = -1.0
                if msg.obstacles:
                    min_obs_dist = min(
                        math.hypot(float(o.pos_x) - float(pose.pos_x), float(o.pos_y) - float(pose.pos_y))
                        for o in msg.obstacles
                    )

                tl_parts: list[str] = []
                if msg.traffic_light_groups:
                    for grp in msg.traffic_light_groups:
                        for lt in grp.traffic_lights:
                            tl_parts.append(
                                f"{lt.road_id}:L={lt.left_state.name[0]}{lt.left_remaining_time:.0f}"
                                f"/S={lt.straight_state.name[0]}{lt.straight_remaining_time:.0f}"
                                f"/R={lt.right_state.name[0]}{lt.right_remaining_time:.0f}"
                            )
                tl_summary = ";".join(tl_parts[:6])
                if msg.obstacles and not dumped_slot_obs:
                    slot_lines = []
                    for o in msg.obstacles:
                        tname = o.type.name if o.type else str(o.type)
                        if tname in ("PARKING_SLOT", "CAR", "STATIC", "ROAD_OBSTACLE"):
                            d_ego = math.hypot(float(o.pos_x) - float(pose.pos_x), float(o.pos_y) - float(pose.pos_y))
                            if tname == "PARKING_SLOT" or d_ego <= 45.0:
                                slot_lines.append(
                                    f"{tname}#{o.id}@({float(o.pos_x):.2f},{float(o.pos_y):.2f},z={float(o.pos_z):.1f},"
                                    f"oz={float(o.ori_z):.1f},L={float(o.length):.1f},W={float(o.width):.1f},"
                                    f"H={float(o.height):.1f},info={o.extra_info or ''})"
                                )
                    if slot_lines:
                        dumped_slot_obs = True
                        logger.info("Frame0-Obs[%d]: %s", len(slot_lines), " | ".join(slot_lines[:12]))
                if msg.traffic_light_groups and not dumped_tl_geometry:
                    dumped_tl_geometry = True
                    logger.info("TL-Groups count=%d", len(msg.traffic_light_groups))
                    for g_idx, grp in enumerate(msg.traffic_light_groups):
                        for lt in grp.traffic_lights:
                            sl_cnt = 0
                            for rd in static_data.roads:
                                if str(rd.id) == str(lt.road_id):
                                    sl_cnt = len(rd.stop_line or [])
                                    break
                            logger.info(
                                "TL-Geom grp=%s(%d/%d) id=%s road=%s pos=(%.2f,%.2f,%.2f) road_stop_line_pts=%d",
                                getattr(grp, "id", ""),
                                g_idx,
                                len(grp.traffic_lights or []),
                                lt.id,
                                lt.road_id,
                                float(lt.position.x),
                                float(lt.position.y),
                                float(lt.position.z),
                                sl_cnt,
                            )
                if tl_summary and tl_summary != last_tl_summary:
                    logger.info("[Frame %d] TrafficLights: %s", self.telemetry.frames, tl_summary)
                    last_tl_summary = tl_summary

                csv_writer.writerow(
                    [
                        self.telemetry.frames,
                        f"{elapsed:.4f}",
                        f"{sim_t:.4f}",
                        f"{dt:.4f}",
                        f"{dt_sim:.4f}",
                        f"{float(pose.pos_x):.3f}",
                        f"{float(pose.pos_y):.3f}",
                        f"{float(pose.vel_x):.3f}",
                        f"{float(pose.vel_y):.3f}",
                        f"{speed:.3f}",
                        f"{float(pose.ori_z):.2f}",
                        f"{inst_a:.3f}",
                        f"{win_a:.3f}",
                        f"{inst_a_sim:.3f}",
                        f"{vc.throttle:.3f}",
                        f"{vc.brake:.3f}",
                        f"{vc.steering:.4f}",
                        vc.gear.name,
                        msg.main_vehicle.gear.name if msg.main_vehicle and msg.main_vehicle.gear else "",
                        f"{float(msg.main_vehicle.throttle):.3f}",
                        f"{float(msg.main_vehicle.brake):.3f}",
                        f"{float(msg.main_vehicle.steering):.4f}",
                        f"{end_dist:.3f}",
                        f"{min_obs_dist:.3f}",
                        tl_summary,
                        sub_name,
                    ]
                )
                if abs(win_a) > 4.5 or abs(inst_a) > 5.0:
                    peak_events.append((abs(inst_a), self.telemetry.frames, speed, vc.throttle, vc.brake, win_a))

                self.telemetry.frames += 1
                self.telemetry.elapsed_sec = elapsed
                self.telemetry.avg_fps = self.telemetry.frames / max(elapsed, 1e-6)

                if self.log_interval_frames > 0 and self.telemetry.frames % self.log_interval_frames == 0:
                    logger.info(
                        "[Frame %d] sub_scene=%s speed=%.2f m/s th=%.2f br=%.2f st=%.3f end_d=%.2f m max|a|_win=%.2f m/s^2",
                        self.telemetry.frames,
                        sub_name or "-",
                        speed,
                        vc.throttle,
                        vc.brake,
                        vc.steering,
                        end_dist,
                        self.telemetry.max_abs_accel_window,
                    )
        finally:
            log_file.close()
            logger.info("Diagnostic CSV saved to: %s", log_path)
            if peak_events:
                peak_events.sort(reverse=True)
                top = peak_events[:5]
                logger.info(
                    "Top accel frames (|a_inst|, frame, v, th, br, a_win): %s",
                    [(round(a, 2), f, round(v, 2), round(th, 2), round(br, 2), round(aw, 2)) for a, f, v, th, br, aw in top],
                )
            self.controller.on_finish(self.telemetry)
            root_logger.removeHandler(diag_handler)
            diag_handler.close()

        return self.telemetry
