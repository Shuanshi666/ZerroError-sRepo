"""Unified `metacar_multiagent.ScenarioTaskAPI` runner with 20 Hz heartbeat, dual connection modes & telemetry."""

from __future__ import annotations

from abc import ABC, abstractmethod
import csv
import logging
import math
from pathlib import Path
import time
from typing import Mapping

from metacar import VehicleControl
from metacar_multiagent import (
    MultiVehicleSceneStaticData,
    ScenarioAPIError,
    ScenarioConnectionError,
    ScenarioObservation,
    ScenarioTaskAPI,
    ScenarioTaskDefinition,
    ScenarioTaskState,
    ScenarioVehicleState,
)

logger = logging.getLogger(__name__)
_LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"


class BaseMultiAgentCoordinator(ABC):
    """Abstract coordinator interface for multi-vehicle MetaCar scenarios."""

    @abstractmethod
    def on_start(
        self,
        api: ScenarioTaskAPI,
        static_data: MultiVehicleSceneStaticData,
        task_def: ScenarioTaskDefinition,
    ) -> None:
        """Initialize road graph, fleet controllers, and task assignments once connected."""

    @abstractmethod
    def step(
        self,
        api: ScenarioTaskAPI,
        task_state: ScenarioTaskState,
        states: Mapping[str, ScenarioVehicleState],
        observations: Mapping[str, ScenarioObservation],
        dt: float,
        elapsed_s: float,
    ) -> tuple[dict[str, VehicleControl], bool]:
        """Compute controls for all vehicles and return `(controls_by_vid, is_episode_done)`."""


class MultiAgentRunner:
    """Robust 20 Hz multi-agent execution loop with dual connect/listen support and diagnostic logs."""

    def __init__(
        self,
        coordinator: BaseMultiAgentCoordinator,
        api: ScenarioTaskAPI | None = None,
        host: str = "127.0.0.1",
        port: int = 9100,
        listen: bool = False,
        target_hz: float = 20.0,
        max_duration_s: float = 610.0,
    ) -> None:
        self.coordinator = coordinator
        self.api = api or ScenarioTaskAPI(host=host, port=port, timeout=3.0, listen=listen)
        self.target_dt = 1.0 / max(5.0, float(target_hz))
        self.max_duration_s = float(max_duration_s)

    def _dump_initial_diagnostics(
        self,
        static_data: MultiVehicleSceneStaticData,
        task_def: ScenarioTaskDefinition,
        observations: Mapping[str, ScenarioObservation],
    ) -> None:
        junction_arms = list(getattr(static_data, "junction_arms", None) or [])
        logger.info(
            "MultiAgent Task: id=%s name=%s problem=%s seed=%d roads=%d vehicles=%d static_objs=%d sig_approaches=%d junction_arms=%d",
            task_def.scenario_id,
            task_def.scenario_name,
            task_def.problem_type,
            task_def.instance_seed,
            len(static_data.roads),
            len(static_data.vehicles),
            len(static_data.static_objects),
            len(static_data.traffic_signal_approaches),
            len(junction_arms),
        )
        for arm in junction_arms:
            sl = getattr(arm, "stop_line", None)
            sl_str = (
                f"({float(sl[0].x):.1f},{float(sl[0].y):.1f})-({float(sl[1].x):.1f},{float(sl[1].y):.1f})"
                if sl and len(sl) >= 2
                else "-"
            )
            logger.info(
                "  JunctionArm arm=%s->opp=%s in=(%s:%s) out=(%s:%s) stop_line=%s",
                getattr(arm, "arm", "?"),
                getattr(arm, "opposite_arm", "?"),
                getattr(arm, "inbound_road_id", ""),
                getattr(arm, "inbound_lane_id", ""),
                getattr(arm, "exit_road_id", ""),
                getattr(arm, "exit_lane_id", ""),
                sl_str,
            )
        for v in static_data.vehicles:
            logger.info(
                "  Vehicle id=%s role=%s size=(%.2fx%.2fx%.2f) vmax=%.2f m/s",
                v.vehicle_id,
                v.role,
                v.length_m,
                v.width_m,
                v.height_m,
                v.maximum_speed_mps,
            )
        for obj in task_def.shared_task_objects:
            pos_str = (
                f"({obj.position.x:.1f},{obj.position.y:.1f})"
                if obj.position is not None
                else "hidden"
            )
            reg_str = ""
            if obj.uncertainty_region is not None:
                ur = obj.uncertainty_region
                c_s = f"({ur.center.x:.1f},{ur.center.y:.1f})" if ur.center else "-"
                mn_s = f"({ur.minimum.x:.1f},{ur.minimum.y:.1f})" if ur.minimum else "-"
                mx_s = f"({ur.maximum.x:.1f},{ur.maximum.y:.1f})" if ur.maximum else "-"
                reg_str = f" ureg={ur.shape}[c={c_s},r={ur.radius_m},min={mn_s},max={mx_s}]"
            logger.info(
                "  SharedObj id=%s type=%s state=%s lv=%s pos=%s size=(%.1fx%.1f) roads=%s%s",
                obj.object_id,
                obj.object_type,
                obj.state,
                obj.information_level,
                pos_str,
                float(obj.length_m or 0.0),
                float(obj.width_m or 0.0),
                obj.road_ids,
                reg_str,
            )
        for sobj in (static_data.static_objects or [])[:24]:
            logger.info(
                "  StaticObj id=%s cat=%s name=%s pos=(%.1f,%.1f) oz=%.1f size=(%.1fx%.1fx%.1f)",
                sobj.id,
                sobj.category,
                sobj.display_name,
                float(sobj.position.x),
                float(sobj.position.y),
                float(sobj.orientation_degrees.z),
                float(sobj.length_m),
                float(sobj.width_m),
                float(sobj.height_m),
            )
        for vid, obs in observations.items():
            vis_desc = [
                f"{o.object_id}[{o.object_type},d={o.distance_m:.1f},st={o.state},hint={o.hint!r},tok={'Y' if o.observation_token else 'N'}]"
                for o in (obs.visible_objects or [])[:8]
            ]
            logger.info(
                "  Frame0 Obs %s: vis[%d]=%s | obs=%d | tsignals=%d",
                vid,
                len(obs.visible_objects),
                "; ".join(vis_desc),
                len(obs.obstacles),
                len(obs.traffic_signals),
            )

    def run(self) -> int:
        """Connect, run control/interaction loop until completion or disconnect, return tick count."""
        _LOGS_DIR.mkdir(parents=True, exist_ok=True)
        coord_name = self.coordinator.__class__.__name__
        csv_path = _LOGS_DIR / f"{coord_name}_latest.csv"
        diag_path = _LOGS_DIR / f"{coord_name}_diag.txt"

        diag_handler = logging.FileHandler(diag_path, mode="w", encoding="utf-8")
        diag_handler.setLevel(logging.INFO)
        diag_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(diag_handler)

        ticks = 0
        vehicle_ids: list[str] = []
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "tick",
                "elapsed_s",
                "dt",
                "vehicle_id",
                "pos_x",
                "pos_y",
                "ori_z",
                "speed_mps",
                "accel_est",
                "cmd_th",
                "cmd_br",
                "cmd_st",
                "cmd_gear",
                "phase",
                "signals_ok",
                "owner",
            ]
        )

        prev_speeds: dict[str, float] = {}
        try:
            with self.api as api:
                static_data = api.get_scene_static_data()
                task_def = api.announced_task or api.get_task()
                vehicle_ids = [v.vehicle_id for v in static_data.vehicles] or api.get_vehicle_ids()

                self.coordinator.on_start(api, static_data, task_def)

                t_start = time.monotonic()
                t_prev = t_start
                dumped_frame0 = False
                prev_sig_cnt = -1
                prev_rb_act = False
                prev_unlocked_dest = -1
                prev_owner = ""
                prev_phase = ""
                step_ms_acc = 0.0
                rpc_ms_acc = 0.0
                tick_ms_acc = 0.0
                win_ticks = 0
                last_rpc_ms = 0.0
                cached_obs: dict[str, ScenarioObservation] = {}

                def _is_mission_ended_error(exc: Exception) -> bool:
                    msg = str(exc).lower()
                    return (
                        "mission has ended" in msg
                        or "locked by the judge" in msg
                        or "session has ended" in msg
                        or "task has ended" in msg
                    )

                while True:
                    now = time.monotonic()
                    elapsed_s = now - t_start
                    if elapsed_s > self.max_duration_s:
                        logger.warning("Reached max_duration_s=%.1f; stopping.", self.max_duration_s)
                        break

                    dt = max(0.01, min(0.40, now - t_prev)) if ticks > 0 else self.target_dt
                    t_prev = now

                    try:
                        t_rpc0 = time.monotonic()
                        if ticks == 0:
                            task_state = api.get_task_state()
                            state_list = api.get_vehicle_states()
                            states = {s.vehicle_id: s for s in state_list}
                            observations = {vid: api.get_observation(vid) for vid in states}
                        else:
                            state_list = api.get_vehicle_states()
                            states = {s.vehicle_id: s for s in state_list}
                            throttle_stationary = len(states) >= 5 and last_rpc_ms > 48.0
                            observations = {}
                            fresh_obs_ref: ScenarioObservation | None = None
                            for v_idx, (vid, st) in enumerate(states.items()):
                                is_still = abs(float(st.speed_mps)) < 0.08
                                if (
                                    throttle_stationary
                                    and is_still
                                    and vid in cached_obs
                                    and ((ticks + v_idx) % 2 == 1)
                                ):
                                    observations[vid] = cached_obs[vid]
                                else:
                                    obs_v = api.get_observation(vid)
                                    observations[vid] = obs_v
                                    if fresh_obs_ref is None:
                                        fresh_obs_ref = obs_v
                            if fresh_obs_ref is not None and throttle_stationary:
                                for vid, obs_v in list(observations.items()):
                                    if obs_v is cached_obs.get(vid):
                                        observations[vid] = obs_v.model_copy(
                                            update={
                                                "traffic_signals": fresh_obs_ref.traffic_signals,
                                                "shared_task_objects": fresh_obs_ref.shared_task_objects,
                                                "phase": fresh_obs_ref.phase,
                                                "verified_signal_count": fresh_obs_ref.verified_signal_count,
                                                "total_signal_count": fresh_obs_ref.total_signal_count,
                                                "roadblock_active": fresh_obs_ref.roadblock_active,
                                                "intersection_owner": fresh_obs_ref.intersection_owner,
                                                "unlocked_destination_count": fresh_obs_ref.unlocked_destination_count,
                                                "total_destination_count": fresh_obs_ref.total_destination_count,
                                            }
                                        )
                            # Synthesize ScenarioTaskState directly from fresh observation to eliminate 1 RPC/tick
                            first_obs = fresh_obs_ref or (next(iter(observations.values()), None))
                            if first_obs is not None and (first_obs.phase or first_obs.shared_task_objects):
                                task_state = ScenarioTaskState(
                                    instance_seed=task_def.instance_seed,
                                    intersection_owner=first_obs.intersection_owner,
                                    phase=first_obs.phase,
                                    roadblock_active=first_obs.roadblock_active,
                                    shared_task_objects=first_obs.shared_task_objects,
                                    total_destination_count=getattr(first_obs, "total_destination_count", 0),
                                    total_signal_count=first_obs.total_signal_count,
                                    unlocked_destination_count=getattr(first_obs, "unlocked_destination_count", 0),
                                    verified_signal_count=first_obs.verified_signal_count,
                                )
                            else:
                                task_state = api.get_task_state()
                        cached_obs.update(observations)
                        last_rpc_ms = (time.monotonic() - t_rpc0) * 1000.0
                        rpc_ms_acc += last_rpc_ms
                    except ScenarioConnectionError as exc:
                        logger.info("MultiAgent simulation disconnected cleanly: %s", exc)
                        break
                    except ScenarioAPIError as exc:
                        if _is_mission_ended_error(exc):
                            logger.info("MultiAgent mission ended by judge during query: %s", exc)
                            break
                        logger.warning("Transient API query error: %s", exc)
                        time.sleep(0.05)
                        continue

                    if not dumped_frame0:
                        dumped_frame0 = True
                        self._dump_initial_diagnostics(static_data, task_def, observations)

                    # Log key mission state transitions immediately
                    if ticks > 0:
                        if task_state.verified_signal_count != prev_sig_cnt:
                            logger.info(
                                "[Event t=%.1fs] Signals verified: %d -> %d/%d",
                                elapsed_s,
                                prev_sig_cnt,
                                task_state.verified_signal_count,
                                task_state.total_signal_count,
                            )
                        if task_state.roadblock_active != prev_rb_act:
                            logger.info(
                                "[Event t=%.1fs] Roadblock active: %s -> %s",
                                elapsed_s,
                                prev_rb_act,
                                task_state.roadblock_active,
                            )
                        if task_state.unlocked_destination_count != prev_unlocked_dest:
                            logger.info(
                                "[Event t=%.1fs] Destinations unlocked: %d -> %d/%d",
                                elapsed_s,
                                prev_unlocked_dest,
                                task_state.unlocked_destination_count,
                                task_state.total_destination_count,
                            )
                        if task_state.intersection_owner != prev_owner:
                            logger.info(
                                "[Event t=%.1fs] Intersection owner: %s -> %s",
                                elapsed_s,
                                prev_owner or "-",
                                task_state.intersection_owner or "-",
                            )
                        if task_state.phase != prev_phase:
                            logger.info(
                                "[Event t=%.1fs] Phase: %s -> %s",
                                elapsed_s,
                                prev_phase or "-",
                                task_state.phase or "-",
                            )
                    prev_sig_cnt = task_state.verified_signal_count
                    prev_rb_act = task_state.roadblock_active
                    prev_unlocked_dest = task_state.unlocked_destination_count
                    prev_owner = task_state.intersection_owner
                    prev_phase = task_state.phase

                    t_step0 = time.monotonic()
                    controls, done = self.coordinator.step(api, task_state, states, observations, dt, elapsed_s)
                    step_ms_acc += (time.monotonic() - t_step0) * 1000.0

                    # Ensure every active vehicle receives a heartbeat control command
                    for vid in states:
                        if vid not in controls:
                            controls[vid] = VehicleControl(brake=1.0)

                    try:
                        api.set_vehicle_controls(controls)
                    except ScenarioConnectionError as exc:
                        logger.info("MultiAgent control channel closed: %s", exc)
                        break
                    except ScenarioAPIError as exc:
                        if _is_mission_ended_error(exc):
                            logger.info("MultiAgent mission ended by judge during control send: %s", exc)
                            break
                        logger.warning("Transient set_vehicle_controls error: %s", exc)

                    for vid, st in states.items():
                        vc = controls[vid]
                        prev_v = prev_speeds.get(vid, float(st.speed_mps))
                        acc = (float(st.speed_mps) - prev_v) / max(dt, 1e-3)
                        prev_speeds[vid] = float(st.speed_mps)
                        writer.writerow(
                            [
                                ticks,
                                f"{elapsed_s:.3f}",
                                f"{dt:.4f}",
                                vid,
                                f"{float(st.pose.pos_x):.2f}",
                                f"{float(st.pose.pos_y):.2f}",
                                f"{float(st.pose.ori_z):.1f}",
                                f"{float(st.speed_mps):.2f}",
                                f"{acc:.2f}",
                                f"{vc.throttle:.3f}",
                                f"{vc.brake:.3f}",
                                f"{vc.steering:.3f}",
                                vc.gear.name,
                                task_state.phase,
                                f"{task_state.verified_signal_count}/{task_state.total_signal_count}",
                                task_state.intersection_owner,
                            ]
                        )

                    loop_dur = time.monotonic() - now
                    tick_ms_acc += loop_dur * 1000.0
                    win_ticks += 1
                    ticks += 1
                    if ticks % 100 == 0:
                        avg_step = step_ms_acc / max(1, win_ticks)
                        avg_rpc = rpc_ms_acc / max(1, win_ticks)
                        avg_tick = tick_ms_acc / max(1, win_ticks)
                        logger.info(
                            "[Tick %d t=%.1fs] phase=%s sig=%d/%d rb_act=%s owner=%s dest=%d/%d | avg_rpc=%.1fms avg_step=%.1fms avg_tick=%.1fms",
                            ticks,
                            elapsed_s,
                            task_state.phase,
                            task_state.verified_signal_count,
                            task_state.total_signal_count,
                            task_state.roadblock_active,
                            task_state.intersection_owner or "-",
                            task_state.unlocked_destination_count,
                            task_state.total_destination_count,
                            avg_rpc,
                            avg_step,
                            avg_tick,
                        )
                        step_ms_acc = 0.0
                        rpc_ms_acc = 0.0
                        tick_ms_acc = 0.0
                        win_ticks = 0

                    if done:
                        logger.info("Coordinator signaled completion at t=%.2fs (ticks=%d).", elapsed_s, ticks)
                        break

                    sleep_s = self.target_dt - loop_dur
                    if sleep_s > 0.002:
                        time.sleep(sleep_s)

                # Cleanly park all vehicles before exit
                if vehicle_ids:
                    try:
                        api.stop_vehicles(vehicle_ids)
                    except ScenarioAPIError:
                        pass
        finally:
            csv_file.close()
            root_logger.removeHandler(diag_handler)
            diag_handler.close()

        return ticks
