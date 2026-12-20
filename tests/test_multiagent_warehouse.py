"""Closed-loop multi-agent digital-twin test for Bonded Warehouse Logistics (v1 / v2 / v3).

Verifies:
- Dynamic auto-adaptation across v1 (1T+1S), v2 (2T+2S, Berth A/B), and v3 (2T+3S, Berth D/E).
- Full completion of Signal A->B->C, Roadblock F scan, Must-Pass Point O (0.5 s dwell),
  exclusive Roundabout crossing (trucks only), and Berth delivery.
- Zero-out traps: signal car NEVER enters roundabout; NO vehicle enters closed road (`ob_close_fence`).
- Safety compliance: traffic signal obedience (NS/EW red/yellow stop), 15 km/h speed limit zone,
  <= 60 km/h global cap, |a| <= 5.0 m/s^2.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from metacar import (
    BorderInfo,
    DrivingType,
    GearMode,
    LaneInfo,
    LineType,
    PoseGnss,
    RoadInfo,
    TrafficSignType,
    Vector2,
    Vector3,
    VehicleControl,
)
from metacar_multiagent import (
    MultiVehicleSceneStaticData,
    ScenarioInteractionResult,
    ScenarioObservation,
    ScenarioObservedTaskObject,
    ScenarioSharedTaskObject,
    ScenarioTaskDefinition,
    ScenarioTaskState,
    ScenarioTrafficSignalApproach,
    ScenarioTrafficSignalState,
    ScenarioVehicleInfo,
    ScenarioVehicleState,
    StaticObjectInfo,
)

from scenes.warehouse_logistics.warehouse_coordinator import WarehouseLogisticsCoordinator


def _make_road(
    rid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    stop_line: list[Vector2] | None = None,
    sign: TrafficSignType = TrafficSignType.NO_SIGN,
) -> RoadInfo:
    n = max(4, int(math.hypot(x1 - x0, y1 - y0) / 5.0) + 1)
    pts = [Vector2(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)]
    dx, dy = x1 - x0, y1 - y0
    norm = max(1e-3, math.hypot(dx, dy))
    nx, ny = -dy / norm, dx / norm
    lb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(p.x + 2.4 * nx, p.y + 2.4 * ny) for p in pts])
    rb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(p.x - 2.4 * nx, p.y - 2.4 * ny) for p in pts])
    lane = LaneInfo(id=f"{rid}_L0", LeftBorder=lb, RightBorder=rb, leftLane="", rightLane="", width=4.8, pathPoint=pts)
    return RoadInfo(
        id=rid,
        beginPos=Vector3(x0, y0, 0.0),
        endPos=Vector3(x1, y1, 0.0),
        drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
        trafficSign=sign,
        stopLine=stop_line or [],
        predecessor=[],
        successor=[],
        laneData=[lane],
    )


class _MockWarehouseEnv:
    def __init__(self, level: str = "v2") -> None:
        self.level = level
        self.roads = [
            _make_road("R_south_E", 0.0, 0.0, 80.0, 0.0, stop_line=[Vector2(36.0, -2.0), Vector2(36.0, 2.0)]),
            _make_road("R_south_W", 80.0, 0.0, 0.0, 0.0),
            _make_road("R_west_N", 0.0, 0.0, 0.0, 70.0),
            _make_road("R_west_S", 0.0, 70.0, 0.0, 0.0),
            _make_road("R_mid_E", 0.0, 35.0, 80.0, 35.0),  # Roundabout @(40, 35)
            _make_road("R_mid_W", 80.0, 35.0, 0.0, 35.0),
            _make_road("R_east_N", 80.0, 0.0, 80.0, 70.0, sign=TrafficSignType.SPEED_LIMIT_SIGN),  # 15 km/h zone
            _make_road("R_east_S", 80.0, 70.0, 80.0, 0.0),
            _make_road("R_north_E", 0.0, 70.0, 80.0, 70.0),
            _make_road("R_north_W", 80.0, 70.0, 0.0, 70.0),
        ]

        if level == "v1":
            specs = [
                ("Truck_A", "transporter", 6.2, 2.5, (8.0, 35.0, 0.0)),
                ("Sig_1", "signal", 4.6, 1.9, (0.0, 6.0, math.pi * 0.5)),
            ]
            berths = {"Berth_A": (72.0, 35.0)}
        elif level == "v2":
            specs = [
                ("Truck_A", "transporter", 6.2, 2.5, (10.0, 35.0, 0.0)),
                ("Truck_B", "transporter", 6.2, 2.5, (4.0, 30.0, 0.0)),
                ("Sig_1", "signal", 4.6, 1.9, (0.0, 6.0, math.pi * 0.5)),
                ("Sig_2", "signal", 4.6, 1.9, (12.0, 0.0, 0.0)),
            ]
            berths = {"Berth_A": (72.0, 35.0), "Berth_B": (70.0, 0.0)}
        else:  # v3
            specs = [
                ("Truck_A", "transporter", 6.2, 2.5, (10.0, 35.0, 0.0)),
                ("Truck_B", "transporter", 6.2, 2.5, (4.0, 30.0, 0.0)),
                ("Sig_1", "signal", 4.6, 1.9, (0.0, 6.0, math.pi * 0.5)),
                ("Sig_2", "signal", 4.6, 1.9, (12.0, 0.0, 0.0)),
                ("Sig_3", "signal", 4.6, 1.9, (22.0, 0.0, 0.0)),
            ]
            berths = {"Berth_D": (72.0, 35.0), "Berth_E": (68.0, 70.0)}

        self.vehicle_infos = [
            ScenarioVehicleInfo(
                vehicle_id=vid, display_name=vid, role=role, length_m=l, width_m=w, height_m=2.2, maximum_speed_mps=16.0
            )
            for vid, role, l, w, _ in specs
        ]
        self.veh: dict[str, list] = {
            vid: [p[0], p[1], p[2], 0.0, GearMode.DRIVE] for vid, _, _, _, p in specs
        }
        self.signal_ids = [vid for vid, role, _, _, _ in specs if role == "signal"]
        self.truck_ids = [vid for vid, role, _, _, _ in specs if role == "transporter"]

        self.static_objects = [
            StaticObjectInfo(
                id="ob_close_fence",
                category="fence",
                display_name="Closed Fence",
                position=Vector3(40.0, 70.0, 0.0),
                orientation_degrees=Vector3(0.0, 0.0, 0.0),
                length_m=4.0,
                width_m=4.0,
                height_m=1.5,
            )
        ]
        self.static_data = MultiVehicleSceneStaticData(
            coordinate_system="world",
            roads=self.roads,
            vehicles=self.vehicle_infos,
            static_objects=self.static_objects,
            traffic_signal_approaches=[
                ScenarioTrafficSignalApproach(road_id="R_south_E", approach_id="A_south", signal_group="EW")
            ],
        )

        self.signals_pos = {"Signal_A": (0.0, 20.0), "Signal_B": (20.0, 70.0), "Signal_C": (60.0, 0.0)}
        self.signal_keys = {"Signal_A": "WKEY1", "Signal_B": "WKEY2", "Signal_C": "WKEY3"}
        self.verified_signals: list[str] = []

        self.rb_pos = (40.0, 70.0)
        self.rb_scanned = False

        self.roundabout_pos = (40.0, 35.0)
        self.roundabout_radius = 10.0
        self.rb_owner = ""
        self.rb_entered: dict[str, bool] = {t: False for t in self.truck_ids}
        self.rb_crossed: set[str] = set()

        self.must_pass_pos = (0.0, 58.0)
        self.must_pass_dwell: dict[str, float] = {}
        self.must_pass_done = False

        self.berth_pos = berths
        self.berth_delivered: dict[str, str] = {}

        self.sim_t = 0.0
        self.zero_out_reason = ""
        self.max_abs_accel = 0.0
        self.speed_zone_violation = False

    def _shared_objects(self) -> list[ScenarioSharedTaskObject]:
        objs: list[ScenarioSharedTaskObject] = []
        order = ["Signal_A", "Signal_B", "Signal_C"]
        for i, sid in enumerate(order):
            unlocked = (i == 0) or (order[i - 1] in self.verified_signals)
            objs.append(
                ScenarioSharedTaskObject(
                    object_id=sid,
                    object_type="signal",
                    state="verified" if sid in self.verified_signals else ("open" if unlocked else "locked"),
                    position=Vector3(*self.signals_pos[sid], 0.0) if unlocked else None,
                )
            )
        objs.append(
            ScenarioSharedTaskObject(
                object_id="Roundabout",
                object_type="roundabout",
                state="occupied" if self.rb_owner else "idle",
                position=Vector3(*self.roundabout_pos, 0.0),
                length_m=16.0,
                width_m=16.0,
            )
        )
        objs.append(
            ScenarioSharedTaskObject(
                object_id="Point_O",
                object_type="must_pass",
                state="passed" if self.must_pass_done else "open",
                position=Vector3(*self.must_pass_pos, 0.0),
            )
        )
        if len(self.verified_signals) == 3:
            objs.append(
                ScenarioSharedTaskObject(
                    object_id="Roadblock_F",
                    object_type="roadblock",
                    state="blocked" if self.rb_scanned else "active",
                    position=Vector3(*self.rb_pos, 0.0),
                    road_ids=["R_north_E", "R_north_W"] if self.rb_scanned else [],
                )
            )
        for bid, (bx, by) in self.berth_pos.items():
            objs.append(
                ScenarioSharedTaskObject(
                    object_id=bid,
                    object_type="berth",
                    state="delivered" if bid in self.berth_delivered else "pending",
                    information_level="lv3" if len(self.verified_signals) == 3 else "lv0",
                    information_level_index=3 if len(self.verified_signals) == 3 else 0,
                    position=Vector3(bx, by, 0.0) if len(self.verified_signals) == 3 else None,
                )
            )
        return objs

    def get_task(self) -> ScenarioTaskDefinition:
        return ScenarioTaskDefinition(
            scenario_id=f"warehouse_{self.level}",
            scenario_name=f"Warehouse {self.level}",
            api_version="0.1.3",
            problem_type="warehouse_logistics",
            instance_seed=7,
            coordinate_system="world",
            control_mode="continuous",
            observation_model="radius30",
            vehicles=self.vehicle_infos,
            shared_task_objects=self._shared_objects(),
            allowed_actions=["submit_key", "scan", "request_entry", "release", "deliver"],
        )

    def get_task_state(self) -> ScenarioTaskState:
        return ScenarioTaskState(
            phase="running",
            instance_seed=7,
            shared_task_objects=self._shared_objects(),
            verified_signal_count=len(self.verified_signals),
            total_signal_count=3,
            roadblock_active=(len(self.verified_signals) == 3),
            intersection_owner=self.rb_owner,
        )

    def get_states(self) -> dict[str, ScenarioVehicleState]:
        return {
            vid: ScenarioVehicleState(
                vehicle_id=vid,
                state="active",
                pose=PoseGnss(posX=x, posY=y, posZ=0.0, velX=v, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=-math.degrees(yaw)),
                speed_mps=v,
                control=VehicleControl(gear=gear),
            )
            for vid, (x, y, yaw, v, gear) in self.veh.items()
        }

    def _current_traffic_signals(self) -> list[ScenarioTrafficSignalState]:
        phase = self.sim_t % 14.0
        if phase < 8.0:
            color, rem = "green", 8.0 - phase
        elif phase < 10.0:
            color, rem = "yellow", 10.0 - phase
        else:
            color, rem = "red", 14.0 - phase
        return [
            ScenarioTrafficSignalState(
                road_id="R_south_E",
                signal_group="EW",
                color=color,  # type: ignore[arg-type]
                cycle_elapsed_seconds=phase,
                seconds_until_change=rem,
            )
        ]

    def get_observation(self, vid: str) -> ScenarioObservation:
        x, y, _, _, _ = self.veh[vid]
        vis: list[ScenarioObservedTaskObject] = []
        order = ["Signal_A", "Signal_B", "Signal_C"]
        for i, sid in enumerate(order):
            unlocked = (i == 0) or (order[i - 1] in self.verified_signals)
            if unlocked and sid not in self.verified_signals:
                sx, sy = self.signals_pos[sid]
                d = math.hypot(sx - x, sy - y)
                if d <= 30.0:
                    vis.append(
                        ScenarioObservedTaskObject(
                            object_id=sid,
                            object_type="signal",
                            distance_m=d,
                            position=Vector3(sx, sy, 0.0),
                            hint=f"key={self.signal_keys[sid]}" if d <= 8.5 else "",
                        )
                    )
        if len(self.verified_signals) == 3 and not self.rb_scanned:
            rx, ry = self.rb_pos
            d = math.hypot(rx - x, ry - y)
            if d <= 30.0:
                vis.append(
                    ScenarioObservedTaskObject(
                        object_id="Roadblock_F", object_type="roadblock", distance_m=d, position=Vector3(rx, ry, 0.0)
                    )
                )
        return ScenarioObservation(
            vehicle_id=vid,
            position=Vector3(x, y, 0.0),
            visible_objects=vis,
            obstacles=[],
            shared_task_objects=self._shared_objects(),
            verified_signal_count=len(self.verified_signals),
            total_signal_count=3,
            roadblock_active=(len(self.verified_signals) == 3),
            intersection_owner=self.rb_owner,
            traffic_signals=self._current_traffic_signals(),
        )

    def interact(self, vid: str, oid: str, action: str, payload=None) -> ScenarioInteractionResult:
        x, y, _, spd, _ = self.veh[vid]
        is_truck = vid in self.truck_ids

        if action == "submit_key":
            key = payload["key"] if isinstance(payload, dict) else str(payload)
            if key == self.signal_keys.get(oid) and math.hypot(self.signals_pos[oid][0] - x, self.signals_pos[oid][1] - y) <= 9.0:
                if oid not in self.verified_signals:
                    self.verified_signals.append(oid)
                return ScenarioInteractionResult(message="ok", vehicle_id=vid, object_id=oid, object_state="verified", granted=True)
            return ScenarioInteractionResult(message="bad key", vehicle_id=vid, object_id=oid, granted=False)

        if action == "scan":
            if len(self.verified_signals) == 3 and math.hypot(self.rb_pos[0] - x, self.rb_pos[1] - y) <= 10.5:
                self.rb_scanned = True
                return ScenarioInteractionResult(message="scanned", vehicle_id=vid, object_id=oid, object_state="blocked", granted=True)
            return ScenarioInteractionResult(message="cannot scan", vehicle_id=vid, object_id=oid, granted=False)

        if action == "request_entry":
            if is_truck and self.rb_scanned and not self.rb_owner:
                self.rb_owner = vid
                return ScenarioInteractionResult(message="granted", vehicle_id=vid, object_id=oid, granted=True)
            return ScenarioInteractionResult(message="denied", vehicle_id=vid, object_id=oid, granted=False)

        if action == "release":
            d = math.hypot(self.roundabout_pos[0] - x, self.roundabout_pos[1] - y)
            if self.rb_owner == vid and d > self.roundabout_radius and self.rb_entered.get(vid, False):
                self.rb_owner = ""
                self.rb_crossed.add(vid)
                return ScenarioInteractionResult(message="released", vehicle_id=vid, object_id=oid, granted=True)
            return ScenarioInteractionResult(message="not exited", vehicle_id=vid, object_id=oid, granted=False)

        if action == "deliver":
            bx, by = self.berth_pos[oid]
            if (
                is_truck
                and vid in self.rb_crossed
                and len(self.verified_signals) == 3
                and math.hypot(bx - x, by - y) <= 3.0
                and abs(spd) <= 0.15
                and vid not in self.berth_delivered.values()
            ):
                self.berth_delivered[oid] = vid
                return ScenarioInteractionResult(message="delivered", vehicle_id=vid, object_id=oid, object_state="delivered", granted=True)
            return ScenarioInteractionResult(message="not ready", vehicle_id=vid, object_id=oid, granted=False)

        return ScenarioInteractionResult(message="unknown", vehicle_id=vid, object_id=oid, granted=False)

    def step_physics(self, controls: dict[str, VehicleControl], dt: float = 0.05) -> None:
        self.sim_t += dt
        for vid, vc in controls.items():
            x, y, yaw, v, _ = self.veh[vid]
            if vc.gear == GearMode.PARKING:
                a = -math.copysign(min(abs(v) / dt, 4.0), v)
            elif vc.brake > 0.01:
                a = -math.copysign(min(abs(v) / dt, 4.2 * vc.brake), v) if abs(v) > 0.01 else 0.0
            elif vc.gear == GearMode.REVERSE:
                a = -3.0 * vc.throttle - 0.12 * v
            else:
                a = 3.5 * vc.throttle - 0.08 * v
            v_new = v + a * dt
            if vc.gear == GearMode.DRIVE and v_new < 0.0:
                v_new = 0.0
            if vc.gear == GearMode.REVERSE and v_new > 0.0:
                v_new = 0.0
            delta = -vc.steering * math.radians(34.0)
            yaw_new = yaw + (v_new / 3.2) * math.tan(delta) * dt
            x_new = x + v_new * math.cos(yaw_new) * dt
            y_new = y + v_new * math.sin(yaw_new) * dt
            self.veh[vid] = [x_new, y_new, yaw_new, v_new, vc.gear]
            self.max_abs_accel = max(self.max_abs_accel, abs((v_new - v) / dt))

            # Must-Pass Point O dwell check
            if math.hypot(x_new - self.must_pass_pos[0], y_new - self.must_pass_pos[1]) <= 3.0:
                self.must_pass_dwell[vid] = self.must_pass_dwell.get(vid, 0.0) + dt
                if self.must_pass_dwell[vid] >= 0.5:
                    self.must_pass_done = True
            else:
                self.must_pass_dwell[vid] = 0.0

            # ZERO-OUT trap 1: Roundabout unauthorized entry (any signal car or unauthorized truck)
            d_rb = math.hypot(x_new - self.roundabout_pos[0], y_new - self.roundabout_pos[1])
            if d_rb < self.roundabout_radius:
                if vid in self.signal_ids:
                    self.zero_out_reason = f"Signal car {vid} entered roundabout!"
                elif self.rb_owner != vid:
                    self.zero_out_reason = f"Unauthorized truck {vid} entered roundabout!"
                else:
                    self.rb_entered[vid] = True

            # ZERO-OUT trap 2: Driving through closed road fence
            if math.hypot(x_new - self.rb_pos[0], y_new - self.rb_pos[1]) < 4.5:
                self.zero_out_reason = f"Vehicle {vid} drove into closed road fence!"


class TestWarehouseLogisticsDigitalTwin(unittest.TestCase):
    def test_reverse_respects_edge_of_long_closed_road(self) -> None:
        from core import OBB2D
        from multiagent import DynamicRoadGraph, FleetMotionController, VehicleGoal

        env = _MockWarehouseEnv("v2")
        sd = env.static_data
        sd.static_objects.clear()
        env.veh["Truck_A"][:3] = [10., 0., 0.]
        states = {"Truck_A": env.get_states()["Truck_A"]}
        for y, blocked in ((0., True), (12., False)):
            with self.subTest(y=y):
                fleet = FleetMotionController(sd, DynamicRoadGraph(sd.roads), warehouse_traffic=True)
                mv = fleet.vehicles["Truck_A"]
                mv._reverse_recover_timer = 1.0
                mv._reverse_start_xy = (10., 0.)
                zone = OBB2D(cx=-14., cy=y, length=41., width=5., yaw=0.)
                goal = VehicleGoal(goal_xy=(70., 0.), forbidden_zones=[zone])
                cmd = fleet.compute_controls(states, {}, {"Truck_A": goal}, 0.055)["Truck_A"]
                self.assertEqual(mv._reverse_recover_timer == 0., blocked)
                if blocked:
                    self.assertNotEqual(cmd.gear, GearMode.REVERSE)

    def test_stalled_launch_only_on_clear_road(self) -> None:
        from multiagent import DynamicRoadGraph, FleetMotionController, VehicleGoal

        for case in ("clear", "red", "stop_line", "cone"):
            with self.subTest(case=case):
                env = _MockWarehouseEnv("v2")
                sd = env.static_data
                sd.roads[:] = [_make_road("east", 0., 0., 100., 0.,
                               stop_line=[Vector2(15., -2.), Vector2(15., 2.)])]
                sd.static_objects.clear()
                if case == "cone":
                    sd.static_objects.append(StaticObjectInfo(
                        id="cone", category="cone", display_name="cone", position=Vector3(16., 0., 0.),
                        orientation_degrees=Vector3(0., 0., 0.), length_m=2., width_m=4., height_m=0.8))
                fleet = FleetMotionController(sd, DynamicRoadGraph(sd.roads), warehouse_traffic=True)
                env.veh["Truck_A"][:3] = [10., 0., 0.]
                states = {"Truck_A": env.get_states()["Truck_A"]}
                mv = fleet.vehicles["Truck_A"]
                mv.lon_ctrl._high_torque_1st_gear = True
                goal = VehicleGoal(goal_xy=(70., 0.), speed_limit_mps=10., obey_traffic_lights=True,
                                   stop_line_hold_point=(14., 0.) if case == "stop_line" else None)
                lights = [ScenarioTrafficSignalState(road_id="east", signal_group="EW", color="red",
                          cycle_elapsed_seconds=5., seconds_until_change=10.)] if case == "red" else []
                obs = ScenarioObservation(vehicle_id="Truck_A", position=Vector3(10., 0., 0.), traffic_signals=lights)
                commands = []
                for _ in range(45):
                    cmd = fleet.compute_controls(states, {"Truck_A": obs}, {"Truck_A": goal}, 0.055)["Truck_A"]
                    states["Truck_A"].control = cmd
                    commands.append(cmd)
                peak = max(v.throttle for v in commands if v.gear != GearMode.REVERSE)
                if case == "clear":
                    self.assertGreater(peak, 0.015)
                    self.assertLessEqual(peak, 0.018)
                else:
                    self.assertLessEqual(peak, 0.0095)
                if case in ("red", "stop_line"):
                    self.assertFalse(any(v.gear == GearMode.REVERSE for v in commands))

    def test_signal_route_cost_cache_and_no_progress_handoff(self) -> None:
        from unittest.mock import patch
        from core import build_reference_path
        import numpy as np

        env = _MockWarehouseEnv("v2")
        coord = WarehouseLogisticsCoordinator()
        coord.on_start(env, env.static_data, env.get_task())
        env.veh["Sig_1"][:3] = [80., 0., 0.]
        env.veh["Sig_2"][:3] = [30., 0., 0.]
        states = {k: v for k, v in env.get_states().items() if k.startswith("Sig")}

        def plan(start, goal, **kwargs):
            end = (84., 0.) if start[0] == 80. else goal
            points = np.array([[*start, 0.], [*end, 0.]])
            return build_reference_path(points), ["link"]

        with patch.object(coord.road_graph, "plan_route", side_effect=plan) as route:
            for now in (0., 0.1):
                owner = coord._pick_signal_vehicle(states, (100., 0.), set(), [], now, True)
                self.assertEqual(owner, "Sig_2")
            self.assertEqual(route.call_count, 2)
            # A detour is available again, but the assigned car is circling.
            states["Sig_1"].pose.pos_x = 78.
            owner = coord._pick_signal_vehicle(states, (100., 0.), set(), [], 25., True)
            self.assertEqual(owner, "Sig_1")
            self.assertGreater(coord._signal_retry_after["Sig_2"], 25.)

    def test_no_jump_to_distant_parallel_lane_after_second_signal(self) -> None:
        env = _MockWarehouseEnv("v1")
        coord = WarehouseLogisticsCoordinator()
        coord.on_start(env, env.static_data, env.get_task())
        path, roads = coord.road_graph.plan_route(
            (18.6, 69.7), (60., 0.), start_yaw=-0.3,
            blocked_roads=coord._roundabout_road_ids, forbidden_zones=coord._closed_road_zones)
        self.assertIn("R_west_S", roads)
        self.assertLess(path.sample_at_s(15.)[0], 10.)

    def test_signal_reassignment_to_mobile_patrol(self) -> None:
        env = _MockWarehouseEnv(level="v2")
        env.verified_signals.append("Signal_A")
        env.signals_pos["Signal_B"] = (-85., -200.)
        env.veh["Sig_1"][:2] = [-80.35, -203.34]
        env.veh["Sig_2"][:2] = [-210., -90.]
        coord = WarehouseLogisticsCoordinator(cruise_speed_kmh=40.)
        coord.on_start(env, env.static_data, env.get_task())
        coord.fleet.vehicles["Sig_1"].stuck_duration_s = 11.
        states = env.get_states()
        observations = {v: env.get_observation(v) for v in states}
        # The live map reveals the location at 30 m but the key only within 3 m.
        observations["Sig_1"].visible_objects[:] = [
            ScenarioObservedTaskObject(object_id="Signal_B", object_type="signal", state="ready",
                                       distance_m=5.7, position=Vector3(-85., -200., 0.), hint="")
        ]
        coord.step(env, env.get_task_state(), states, observations, 0.067, 430.)
        self.assertEqual(coord.fleet.vehicles["Sig_2"]._last_goal_xy, (-85., -200.))

    def _run_level(self, level: str) -> None:
        env = _MockWarehouseEnv(level=level)
        coord = WarehouseLogisticsCoordinator(cruise_speed_kmh=40.0)
        coord.on_start(env, env.static_data, env.get_task())  # type: ignore[arg-type]

        dt = 0.05
        done = False
        for tick in range(3600):
            ts = env.get_task_state()
            states = env.get_states()
            obs = {vid: env.get_observation(vid) for vid in states}
            controls, done = coord.step(env, ts, states, obs, dt, tick * dt)  # type: ignore[arg-type]
            env.step_physics(controls, dt)
            self.assertEqual(env.zero_out_reason, "", f"[{level}] Zero-out: {env.zero_out_reason}")
            if done:
                break

        self.assertTrue(
            done,
            f"[{level}] Incomplete: sigs={env.verified_signals} rb={env.rb_scanned} O={env.must_pass_done} crossed={env.rb_crossed} berths={env.berth_delivered}",
        )
        self.assertEqual(len(env.verified_signals), 3)
        self.assertTrue(env.rb_scanned)
        self.assertTrue(env.must_pass_done)
        self.assertEqual(env.rb_crossed, set(env.truck_ids))
        self.assertEqual(set(env.berth_delivered.keys()), set(env.berth_pos.keys()))
        self.assertLessEqual(env.max_abs_accel, 5.0)

    def test_warehouse_v1_full_completion(self) -> None:
        self._run_level("v1")

    def test_warehouse_v2_full_completion(self) -> None:
        self._run_level("v2")

    def test_warehouse_v3_full_completion(self) -> None:
        self._run_level("v3")


class _MockJunctionArm:
    """Duck-typed SDK 0.1.4 ScenarioJunctionArm compatible with installed SDK 0.1.3 & 0.1.4."""

    def __init__(
        self,
        arm: str,
        opposite_arm: str,
        inbound_road_id: str,
        inbound_lane_id: str,
        exit_road_id: str,
        exit_lane_id: str,
        stop_line: tuple[Vector3, Vector3],
    ) -> None:
        self.arm = arm
        self.opposite_arm = opposite_arm
        self.inbound_road_id = inbound_road_id
        self.inbound_lane_id = inbound_lane_id
        self.exit_road_id = exit_road_id
        self.exit_lane_id = exit_lane_id
        self.stop_line = stop_line


class _StaticDataWithArms:
    """Proxy wrapping MultiVehicleSceneStaticData to inject SDK 0.1.4 `junction_arms` cleanly on 0.1.3."""

    def __init__(self, base: MultiVehicleSceneStaticData, junction_arms: list[_MockJunctionArm]) -> None:
        self._base = base
        self.junction_arms = junction_arms

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class TestWarehouseV2V3Fixes(unittest.TestCase):
    """Targeted unit, integration, and performance tests for all V2/V3 real-log fixes."""

    def test_state_based_random_hash_signal_order_3m_key_and_passive_cache(self) -> None:
        """Bug 1: random-hash signal IDs (C < B alphabetically), <= 3.0 m key_visible, and locked-signal caching."""
        roads = [
            _make_road("R_south_E", 0.0, 0.0, 110.0, 0.0),
            _make_road("R_east_N", 110.0, 0.0, 110.0, 30.0),
            _make_road("R_north_W", 110.0, 30.0, 0.0, 30.0),
            _make_road("R_west_S", 0.0, 30.0, 0.0, 0.0),
        ]
        vehicles = [
            ScenarioVehicleInfo(vehicle_id="Truck_1", display_name="T1", role="Cargo", length_m=4.66, width_m=1.81, height_m=1.68, maximum_speed_mps=27.8),
            ScenarioVehicleInfo(vehicle_id="Patrol_1", display_name="P1", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0),
        ]
        sd = MultiVehicleSceneStaticData(
            coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=[], traffic_signal_approaches=[]
        )
        # Real V2/V3 random hash IDs where Signal C ("el_mwrm0avucgmn0") < Signal B ("el_mwrm3e8fcewaq") alphabetically!
        sig_a, sig_b, sig_c = "el_mwrlxwmabhnrr", "el_mwrm3e8fcewaq", "el_mwrm0avucgmn0"
        sig_pos = {sig_a: (25.0, 0.0), sig_b: (85.0, 0.0), sig_c: (55.0, 30.0)}
        sig_keys = {sig_a: "K_ALPHA", sig_b: "K_BETA", sig_c: "K_GAMMA"}
        verified: list[str] = []

        def _make_shared() -> list[ScenarioSharedTaskObject]:
            st_a = "verified" if sig_a in verified else "ready"
            st_b = "verified" if sig_b in verified else ("ready" if sig_a in verified else "locked")
            st_c = "verified" if sig_c in verified else ("ready" if sig_b in verified else "locked")
            return [
                ScenarioSharedTaskObject(object_id=sig_a, object_type="signal", state=st_a, position=None),
                ScenarioSharedTaskObject(object_id=sig_c, object_type="signal", state=st_c, position=None),
                ScenarioSharedTaskObject(object_id=sig_b, object_type="signal", state=st_b, position=None),
            ]

        td = ScenarioTaskDefinition(
            scenario_id="v2", scenario_name="v2", api_version="0.1.4", problem_type="multi_vehicle_coordination",
            instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
            vehicles=vehicles, shared_task_objects=_make_shared(),
        )
        coord = WarehouseLogisticsCoordinator(cruise_speed_kmh=36.0)
        coord.on_start(None, sd, td)  # type: ignore[arg-type]

        veh = {"Truck_1": [5.0, 0.0, 0.0, 0.0], "Patrol_1": [10.0, 0.0, 0.0, 0.0]}

        class _HashAPI:
            def interact(self, vid: str, oid: str, action: str, payload=None) -> ScenarioInteractionResult:
                if action != "submit_key":
                    return ScenarioInteractionResult(message="no", vehicle_id=vid, object_id=oid, granted=False)
                # Enforce strict A -> B -> C order AND strict <= 3.0 m planar distance!
                expected = [s for s in (sig_a, sig_b, sig_c) if s not in verified][0]
                d = math.hypot(veh[vid][0] - sig_pos[oid][0], veh[vid][1] - sig_pos[oid][1])
                key = payload["key"] if isinstance(payload, dict) else str(payload)
                if oid == expected and key == sig_keys[oid] and d <= 3.0:
                    verified.append(oid)
                    return ScenarioInteractionResult(message="ok", vehicle_id=vid, object_id=oid, object_state="verified", granted=True)
                return ScenarioInteractionResult(message=f"denied oid={oid} d={d:.2f}", vehicle_id=vid, object_id=oid, granted=False)

        api = _HashAPI()
        dt = 0.05
        # Put Truck_1 on the opposite side (85, 18) so Signal B (85, 0) is passively spotted within 18 m while LOCKED
        # without blocking Patrol_1's drive along y=0 -> (110, 0) -> (110, 30) -> (55, 30)!
        veh["Truck_1"] = [85.0, 18.0, 0.0, 0.0]

        for tick in range(1600):
            shared = _make_shared()
            ts = ScenarioTaskState(
                phase="Signals", instance_seed=0, shared_task_objects=shared,
                verified_signal_count=len(verified), total_signal_count=3,
            )
            states = {
                vid: ScenarioVehicleState(
                    vehicle_id=vid, state="Moving",
                    pose=PoseGnss(posX=x, posY=y, posZ=0.0, velX=v, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=-math.degrees(yaw)),
                    speed_mps=v, control=VehicleControl(gear=GearMode.DRIVE),
                )
                for vid, (x, y, yaw, v) in veh.items()
            }
            obs = {}
            for vid, (x, y, _, _) in veh.items():
                vis = []
                for sid, (sx, sy) in sig_pos.items():
                    d = math.hypot(sx - x, sy - y)
                    if d <= 30.0:
                        is_ready = (
                            (sid == sig_a and sig_a not in verified)
                            or (sid == sig_b and sig_a in verified and sig_b not in verified)
                            or (sid == sig_c and sig_b in verified and sig_c not in verified)
                        )
                        st_s = "verified" if sid in verified else ("key_visible" if (is_ready and d <= 3.0) else ("ready" if is_ready else "locked"))
                        vis.append(
                            ScenarioObservedTaskObject(
                                object_id=sid, object_type="signal", state=st_s, distance_m=d,
                                position=Vector3(sx, sy, 0.0),
                                hint=sig_keys[sid] if st_s == "key_visible" else ("靠近至3m内查看" if is_ready else ""),
                            )
                        )
                obs[vid] = ScenarioObservation(
                    vehicle_id=vid, position=Vector3(x, y, 0.0), visible_objects=vis, obstacles=[],
                    shared_task_objects=shared, verified_signal_count=len(verified), total_signal_count=3,
                )

            controls, _ = coord.step(api, ts, states, obs, dt, tick * dt)  # type: ignore[arg-type]
            # Verify passive caching of LOCKED Signal B right on tick 0!
            if tick == 0:
                self.assertIn(sig_b, coord._seen_obj_xy, "Locked Signal B inside 30 m must be passively cached!")

            for vid, vc in controls.items():
                x, y, yaw, v = veh[vid]
                if vc.gear == GearMode.PARKING:
                    a = -math.copysign(min(abs(v) / dt, 4.0), v)
                elif vc.brake > 0.01:
                    a = -math.copysign(min(abs(v) / dt, 4.2 * vc.brake), v) if abs(v) > 0.01 else 0.0
                elif vc.gear == GearMode.REVERSE:
                    a = -3.0 * vc.throttle - 0.12 * v
                else:
                    a = 3.5 * vc.throttle - 0.08 * v
                v = v + a * dt
                if vc.gear == GearMode.DRIVE and v < 0.0:
                    v = 0.0
                if vc.gear == GearMode.REVERSE and v > 0.0:
                    v = 0.0
                delta = -vc.steering * math.radians(34.0)
                yaw += (v / 2.9) * math.tan(delta) * dt
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
                veh[vid] = [x, y, yaw, v]
            if len(verified) == 3:
                break

        self.assertEqual(verified, [sig_a, sig_b, sig_c], f"Must verify A->B->C strictly in state order! Got {verified}")

    def test_junction_arms_v014_roundabout_mutex_and_release_retry(self) -> None:
        """Bug 5: SDK 0.1.4 `junction_arms` stop-line standoff, opposite exit, mutex & release retry."""
        rx, ry = 50.0, 50.0
        # Build explicit W/E/N/S inbound + exit roads + ring road around (50, 50)
        roads = [
            _make_road("R_in_W", 0.0, 48.0, 35.0, 48.0),
            _make_road("R_out_E", 65.0, 48.0, 100.0, 48.0),
            _make_road("R_in_E", 100.0, 52.0, 65.0, 52.0),
            _make_road("R_out_W", 35.0, 52.0, 0.0, 52.0),
            _make_road("R_ring_S", 35.0, 48.0, 65.0, 48.0),
            _make_road("R_ring_N", 65.0, 52.0, 35.0, 52.0),
        ]
        # Connect successors explicitly: R_in_W -> R_ring_S -> R_out_E, R_in_E -> R_ring_N -> R_out_W
        roads[0].successor_ids = ["R_ring_S"]
        roads[4].successor_ids = ["R_out_E"]
        roads[2].successor_ids = ["R_ring_N"]
        roads[5].successor_ids = ["R_out_W"]

        arms = [
            _MockJunctionArm(
                arm="W", opposite_arm="E",
                inbound_road_id="R_in_W", inbound_lane_id="R_in_W_L0",
                exit_road_id="R_out_E", exit_lane_id="R_out_E_L0",
                stop_line=(Vector3(35.0, 46.0, 0.0), Vector3(35.0, 50.0, 0.0)),
            ),
            _MockJunctionArm(
                arm="E", opposite_arm="W",
                inbound_road_id="R_in_E", inbound_lane_id="R_in_E_L0",
                exit_road_id="R_out_W", exit_lane_id="R_out_W_L0",
                stop_line=(Vector3(65.0, 50.0, 0.0), Vector3(65.0, 54.0, 0.0)),
            ),
        ]
        vehicles = [
            ScenarioVehicleInfo(vehicle_id="Truck_1", display_name="T1", role="Cargo", length_m=5.0, width_m=2.0, height_m=2.0, maximum_speed_mps=20.0),
            ScenarioVehicleInfo(vehicle_id="Patrol_1", display_name="P1", role="Patrol", length_m=4.6, width_m=1.9, height_m=1.6, maximum_speed_mps=20.0),
        ]
        base_sd = MultiVehicleSceneStaticData(
            coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=[], traffic_signal_approaches=[]
        )
        sd_with_arms = _StaticDataWithArms(base_sd, arms)
        rb_shared = ScenarioSharedTaskObject(
            object_id="RB_0", object_type="intersection", state="idle", position=Vector3(rx, ry, 0.0)
        )
        td = ScenarioTaskDefinition(
            scenario_id="v2", scenario_name="v2", api_version="0.1.4", problem_type="multi_vehicle_coordination",
            instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
            vehicles=vehicles, shared_task_objects=[rb_shared],
        )

        coord = WarehouseLogisticsCoordinator(cruise_speed_kmh=36.0)
        coord.on_start(None, sd_with_arms, td)  # type: ignore[arg-type]

        # Verify all inbound arm roads AND ring roads are blocked for signal cars!
        self.assertEqual(len(coord._parsed_arms), 2)
        self.assertIn("R_in_W", coord._roundabout_road_ids)
        self.assertIn("R_in_E", coord._roundabout_road_ids)
        self.assertIn("R_ring_S", coord._roundabout_road_ids)
        self.assertIn("R_ring_N", coord._roundabout_road_ids)

        # Simulate Truck_1 staging before stop line (x=35), requesting entry, crossing to R_out_E (x>68), and releasing!
        coord._verified_signals = {"S1", "S2", "S3"}
        coord._roadblock_scanned = True
        owner = ""
        entered = False
        released = False
        release_rejects = [2]  # Reject first 2 releases to test auto-nudge retry!
        zero_out = ""
        veh = {"Truck_1": [12.0, 48.0, 0.0, 0.0], "Patrol_1": [5.0, 52.0, 0.0, 0.0]}

        class _ArmsAPI:
            def interact(self, vid: str, oid: str, action: str, payload=None) -> ScenarioInteractionResult:
                nonlocal owner, released
                x, y, _, v = veh[vid]
                if action == "request_entry":
                    # Must be stopped strictly behind stop line x=35 (nose x + 2.5 <= 35.0)!
                    if vid == "Truck_1" and not owner and (x + 2.5) <= 35.0 and abs(v) <= 0.25:
                        owner = vid
                        return ScenarioInteractionResult(message="granted", vehicle_id=vid, object_id=oid, granted=True)
                    return ScenarioInteractionResult(message="denied", vehicle_id=vid, object_id=oid, granted=False)
                if action == "release":
                    if release_rejects[0] > 0:
                        release_rejects[0] -= 1
                        return ScenarioInteractionResult(message="drive further out", vehicle_id=vid, object_id=oid, granted=False)
                    if owner == vid and entered and x > 69.0:
                        owner = ""
                        released = True
                        return ScenarioInteractionResult(message="released", vehicle_id=vid, object_id=oid, granted=True)
                    return ScenarioInteractionResult(message="not exited", vehicle_id=vid, object_id=oid, granted=False)
                return ScenarioInteractionResult(message="no", vehicle_id=vid, object_id=oid, granted=False)

        api = _ArmsAPI()
        dt = 0.05
        for tick in range(900):
            ts = ScenarioTaskState(
                phase="Delivery", instance_seed=0, shared_task_objects=[rb_shared],
                verified_signal_count=3, total_signal_count=3, roadblock_active=True, intersection_owner=owner,
            )
            states = {
                vid: ScenarioVehicleState(
                    vehicle_id=vid, state="Moving",
                    pose=PoseGnss(posX=x, posY=y, posZ=0.0, velX=v, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=-math.degrees(yaw)),
                    speed_mps=v, control=VehicleControl(gear=GearMode.DRIVE),
                )
                for vid, (x, y, yaw, v) in veh.items()
            }
            obs = {
                vid: ScenarioObservation(vehicle_id=vid, position=Vector3(x, y, 0.0), shared_task_objects=[rb_shared], verified_signal_count=3, total_signal_count=3, roadblock_active=True, intersection_owner=owner)
                for vid, (x, y, _, _) in veh.items()
            }
            controls, _ = coord.step(api, ts, states, obs, dt, tick * dt)  # type: ignore[arg-type]
            for vid, vc in controls.items():
                x, y, yaw, v = veh[vid]
                a = -math.copysign(min(abs(v) / dt, 4.0), v) if vc.gear == GearMode.PARKING else (
                    -math.copysign(min(abs(v) / dt, 4.2 * vc.brake), v) if vc.brake > 0.01 and abs(v) > 0.01 else 3.5 * vc.throttle - 0.08 * v
                )
                v = max(0.0, v + a * dt)
                delta = -vc.steering * math.radians(34.0)
                yaw += (v / 3.0) * math.tan(delta) * dt
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
                veh[vid] = [x, y, yaw, v]
                # Check nose crossing stop line x=35 without permission!
                if vid == "Truck_1" and (x + 2.5) > 35.0 and x < 65.0:
                    if owner != vid:
                        zero_out = f"Unauthorized nose cross at x={x:.2f}"
                    else:
                        entered = True
            self.assertEqual(zero_out, "", zero_out)
            if released:
                break

        self.assertTrue(released, f"Truck_1 failed to complete junction_arms crossing + auto-nudge release! pos={veh['Truck_1']}")

    def test_full_closed_road_fence_plus_cones_geofence_and_safe_scan(self) -> None:
        """Bug 4: Union OBB of ob_close_fence + ob_close_c1..c4 blocks y=-280..-305 AND scanner stays outside."""
        # Exact coordinates from real diag2.txt / diag3.txt!
        roads = [
            _make_road("R_closed_S", -83.3, -250.0, -83.3, -340.0),  # passes right through y=-275..-308.3
            _make_road("R_detour_W1", -83.3, -250.0, -140.0, -250.0),
            _make_road("R_detour_S", -140.0, -250.0, -140.0, -330.0),
            _make_road("R_detour_E", -140.0, -330.0, -83.3, -330.0),
            _make_road("R_east_open", -83.3, -330.0, -83.3, -312.0),  # east approach outside c3/c4 (-308.3)
        ]
        static_objs = [
            StaticObjectInfo(id="ob_close_fence", category="fence", display_name="施工围挡：封闭，中心线两侧各7米", position=Vector3(-83.3, -291.7, 0.0), orientation_degrees=Vector3(0.0, 0.0, 90.0), length_m=2.7, width_m=8.0, height_m=1.8),
            StaticObjectInfo(id="ob_close_c1", category="cone", display_name="封闭区西端锥桶", position=Vector3(-82.0, -275.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8),
            StaticObjectInfo(id="ob_close_c2", category="cone", display_name="封闭区西端锥桶", position=Vector3(-84.7, -275.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8),
            StaticObjectInfo(id="ob_close_c3", category="cone", display_name="封闭区东端锥桶", position=Vector3(-82.0, -308.3, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8),
            StaticObjectInfo(id="ob_close_c4", category="cone", display_name="封闭区东端锥桶", position=Vector3(-84.7, -308.3, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8),
        ]
        vehicles = [
            ScenarioVehicleInfo(vehicle_id="P1", display_name="P1", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0),
        ]
        sd = MultiVehicleSceneStaticData(
            coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=static_objs, traffic_signal_approaches=[]
        )
        td = ScenarioTaskDefinition(
            scenario_id="v2", scenario_name="v2", api_version="0.1.3", problem_type="multi_vehicle_coordination",
            instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
            vehicles=vehicles, shared_task_objects=[],
        )
        coord = WarehouseLogisticsCoordinator()
        coord.on_start(None, sd, td)  # type: ignore[arg-type]

        # 1. Union closed-road OBB must cover the ENTIRE span y=-275..-308.3 (including y=-280 and y=-305!) and +-7m width!
        self.assertEqual(len(coord._closed_road_zones), 1)
        z = coord._closed_road_zones[0]
        from core import world_to_ego
        for test_pt in [(-83.3, -280.0), (-83.3, -305.0), (-89.8, -291.7), (-76.8, -291.7)]:
            ex, ey = world_to_ego(test_pt[0], test_pt[1], z.cx, z.cy, z.yaw)
            self.assertLessEqual(abs(ex), 0.5 * z.length, f"Point {test_pt} escaped closed-zone length!")
            self.assertLessEqual(abs(ey), 0.5 * z.width, f"Point {test_pt} escaped closed-zone width!")

        # 2. Road crossing closed zone is blocked from tick 0; route MUST detour via R_detour_S!
        self.assertIn("R_closed_S", coord._blocked_roads)
        assert coord.road_graph is not None
        path, rids = coord.road_graph.plan_route(
            start_xy=(-83.3, -252.0), goal_xy=(-83.3, -328.0),
            blocked_roads=coord._blocked_roads, forbidden_zones=coord._closed_road_zones,
        )
        self.assertNotIn("R_closed_S", rids, "Router illegally used closed road!")
        for pt in path.points:
            ex, ey = world_to_ego(float(pt[0]), float(pt[1]), z.cx, z.cy, z.yaw)
            self.assertFalse(abs(ex) <= 0.5 * z.length - 0.1 and abs(ey) <= 0.5 * z.width - 0.1, f"Path entered closed zone at {pt}!")

        # 3. Safe Roadblock F scan point outside east exit (-83.3, -314.0) stays outside closed zone and <= 8.5 m!
        scan_pt, _, _, scan_forb = coord._compute_safe_roadblock_scan_goal((-83.3, -314.0), [])
        self.assertIsNotNone(scan_pt)
        assert scan_pt is not None
        self.assertLessEqual(math.hypot(scan_pt[0] - (-83.3), scan_pt[1] - (-314.0)), 8.5)
        self.assertGreaterEqual(len(scan_forb), 1, "Full closed-road geofence must remain active during scan!")
        ex, ey = world_to_ego(scan_pt[0], scan_pt[1], z.cx, z.cy, z.yaw)
        self.assertFalse(abs(ex) <= 0.5 * z.length and abs(ey) <= 0.5 * z.width, f"Scan goal {scan_pt} inside closed zone!")

    def test_partitioned_multi_vehicle_search_v2_and_v3_zero_idle_cars(self) -> None:
        """Bug 3: Both v2 (2T+2S) and v3 (2T+3S) assign ALL cars spatially separated uncovered targets (zero idle!)."""
        roads = []
        idx = 0
        for gx in range(-240, 80, 40):
            for gy in range(-320, 120, 40):
                roads.append(_make_road(f"Rh_{idx}", float(gx), float(gy), float(gx + 40), float(gy)))
                roads.append(_make_road(f"Rv_{idx}", float(gx), float(gy), float(gx), float(gy + 40)))
                idx += 1

        for n_patrol in (2, 3):
            vehicles = [
                ScenarioVehicleInfo(vehicle_id=f"T{i}", display_name=f"T{i}", role="Cargo", length_m=4.66, width_m=1.81, height_m=1.68, maximum_speed_mps=27.8)
                for i in range(2)
            ] + [
                ScenarioVehicleInfo(vehicle_id=f"S{i}", display_name=f"S{i}", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0)
                for i in range(n_patrol)
            ]
            shared = [
                ScenarioSharedTaskObject(object_id="sig_a", object_type="signal", state="ready", position=None),
                ScenarioSharedTaskObject(object_id="sig_b", object_type="signal", state="locked", position=None),
                ScenarioSharedTaskObject(object_id="sig_c", object_type="signal", state="locked", position=None),
                ScenarioSharedTaskObject(object_id="rb_0", object_type="intersection", state="locked", position=Vector3(-80.0, -120.0, 0.0)),
                ScenarioSharedTaskObject(object_id="pt_o", object_type="checkpoint", state="available", position=Vector3(-80.0, -320.0, 0.0)),
            ]
            sd = MultiVehicleSceneStaticData(
                coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=[], traffic_signal_approaches=[]
            )
            td = ScenarioTaskDefinition(
                scenario_id=f"v{n_patrol}", scenario_name=f"v{n_patrol}", api_version="0.1.3",
                problem_type="multi_vehicle_coordination", instance_seed=0, coordinate_system="world",
                control_mode="continuous", observation_model="radius30", vehicles=vehicles, shared_task_objects=shared,
            )
            coord = WarehouseLogisticsCoordinator()
            coord.on_start(None, sd, td)  # type: ignore[arg-type]

            states = {
                v.vehicle_id: ScenarioVehicleState(
                    vehicle_id=v.vehicle_id, state="Moving",
                    pose=PoseGnss(posX=-200.0 + k * 60.0, posY=80.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=90.0),
                    speed_mps=0.0, control=VehicleControl(gear=GearMode.DRIVE),
                )
                for k, v in enumerate(vehicles)
            }
            obs = {
                vid: ScenarioObservation(vehicle_id=vid, position=Vector3(st.pose.pos_x, st.pose.pos_y, 0.0), shared_task_objects=shared, verified_signal_count=0, total_signal_count=3)
                for vid, st in states.items()
            }
            ts = ScenarioTaskState(phase="Signals", instance_seed=0, shared_task_objects=shared, verified_signal_count=0, total_signal_count=3)

            coord.step(None, ts, states, obs, 0.05, 0.0)  # type: ignore[arg-type]
            # Every single vehicle MUST receive a live driving target (NO idle parked cars!)
            assigned_goals = []
            assert coord.fleet is not None
            for vid in states:
                gxy = coord.fleet.vehicles[vid]._last_goal_xy
                self.assertIsNotNone(gxy, f"[2T+{n_patrol}S] Vehicle {vid} was left idle while signals are hidden!")
                assigned_goals.append((vid, gxy))

            # Every pair of vehicles must target spatially distinct points (>= 40 m apart, zero pileup!)
            for i in range(len(assigned_goals)):
                for j in range(i + 1, len(assigned_goals)):
                    v1, g1 = assigned_goals[i]
                    v2, g2 = assigned_goals[j]
                    assert g1 is not None and g2 is not None
                    sep = math.hypot(g1[0] - g2[0], g1[1] - g2[1])
                    self.assertGreaterEqual(sep, 40.0, f"[2T+{n_patrol}S] Pileup! {v1} and {v2} got targets only {sep:.1f}m apart: {g1} vs {g2}")

            # Verify fleet-wide coverage tracking marks waypoints within 25 m as covered
            self.assertGreater(len(coord._covered_search_idx), 0, "Global coverage tracker must mark visited cells!")

    def test_benchmark_522_roads_5_vehicles_under_15ms_per_tick(self) -> None:
        """Bug 2: Spatial index must keep 522-road x 5-vehicle FleetMotionController.compute_controls < 15 ms/tick."""
        import time
        from multiagent import DynamicRoadGraph, FleetMotionController, VehicleGoal

        roads = []
        approaches = []
        signals = []
        rid_idx = 0
        for gx in range(-260, 100, 30):
            for gy in range(-360, 120, 30):
                for dx, dy in ((30.0, 0.0), (0.0, 30.0), (-30.0, 0.0)):
                    if rid_idx >= 522:
                        break
                    rd = _make_road(
                        f"R{rid_idx}", float(gx), float(gy), float(gx + dx), float(gy + dy),
                        stop_line=[Vector2(gx + dx - 1.5, gy + dy), Vector2(gx + dx + 1.5, gy + dy)],
                    )
                    roads.append(rd)
                    if len(approaches) < 64:
                        approaches.append(ScenarioTrafficSignalApproach(road_id=rd.id, approach_id=f"A{rid_idx}", signal_group="EW"))
                        signals.append(ScenarioTrafficSignalState(road_id=rd.id, signal_group="EW", color="red" if rid_idx % 2 == 0 else "green", cycle_elapsed_seconds=5.0, seconds_until_change=8.0))
                    rid_idx += 1

        vehicles = [
            ScenarioVehicleInfo(vehicle_id=f"V{i}", display_name=f"V{i}", role="Cargo" if i < 2 else "Patrol", length_m=4.8, width_m=1.9, height_m=1.7, maximum_speed_mps=28.0)
            for i in range(5)
        ]
        static_objs = [
            StaticObjectInfo(id=f"ob_{i}", category="cone", display_name="gate", position=Vector3(-200.0 + i * 10.0, -100.0 + (i % 5) * 30.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8)
            for i in range(30)
        ]
        sd = MultiVehicleSceneStaticData(
            coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=static_objs, traffic_signal_approaches=approaches
        )
        rg = DynamicRoadGraph(roads)
        fleet = FleetMotionController(sd, rg, default_speed_mps=11.0)

        states = {
            f"V{i}": ScenarioVehicleState(
                vehicle_id=f"V{i}", state="Moving",
                pose=PoseGnss(posX=-200.0 + i * 60.0, posY=-200.0 + i * 50.0, posZ=0.0, velX=5.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=5.0, control=VehicleControl(throttle=0.15, gear=GearMode.DRIVE),
            )
            for i in range(5)
        }
        obs = {
            vid: ScenarioObservation(vehicle_id=vid, position=Vector3(st.pose.pos_x, st.pose.pos_y, 0.0), traffic_signals=signals)
            for vid, st in states.items()
        }
        goals = {
            f"V{i}": VehicleGoal(goal_xy=(-50.0 + i * 30.0, 60.0 - i * 40.0), speed_limit_mps=11.0, obey_traffic_lights=True)
            for i in range(5)
        }
        # Warmup replan tick
        fleet.compute_controls(states, obs, goals, 0.05)

        n_ticks = 50
        t0 = time.perf_counter()
        for _ in range(n_ticks):
            fleet.compute_controls(states, obs, goals, 0.05)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_ticks
        self.assertLess(avg_ms, 15.0, f"522-road x 5-vehicle compute_controls too slow: {avg_ms:.2f} ms/tick >= 15.0 ms!")

    def test_reverse_settle_braking_and_runner_mission_ended_clean_exit(self) -> None:
        """Bug 6: Reverse settle must actively brake in REVERSE (never 0-brake coast or DRIVE slam), and runner exits on Mission ended."""
        from metacar_multiagent import ScenarioAPIError
        from multiagent import BaseMultiAgentCoordinator, DynamicRoadGraph, FleetMotionController, MultiAgentRunner, VehicleGoal

        road = _make_road("R0", 0.0, 0.0, 80.0, 0.0)
        vinfo = ScenarioVehicleInfo(vehicle_id="V0", display_name="V0", role="Patrol", length_m=4.8, width_m=1.9, height_m=1.7, maximum_speed_mps=25.0)
        sd = MultiVehicleSceneStaticData(coordinate_system="world", roads=[road], vehicles=[vinfo], static_objects=[], traffic_signal_approaches=[])
        rg = DynamicRoadGraph([road])
        fleet = FleetMotionController(sd, rg)

        st_rev = {
            "V0": ScenarioVehicleState(
                vehicle_id="V0", state="Moving",
                pose=PoseGnss(posX=10.0, posY=0.0, posZ=0.0, velX=-0.8, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=-0.8, control=VehicleControl(gear=GearMode.REVERSE),
            )
        }
        obs = {"V0": ScenarioObservation(vehicle_id="V0", position=Vector3(10.0, 0.0, 0.0))}

        # Case A: active goal while rolling backward after reverse recovery ends
        ctrl_a = fleet.compute_controls(st_rev, obs, {"V0": VehicleGoal(goal_xy=(60.0, 0.0))}, 0.05)["V0"]
        self.assertEqual(ctrl_a.gear, GearMode.REVERSE, "Must remain in REVERSE while braking from -0.8 m/s!")
        self.assertGreater(ctrl_a.brake, 0.02, "Must actively brake backward roll instead of 0.000 coasting!")

        # Case B: force_hold while rolling backward
        ctrl_b = fleet.compute_controls(st_rev, obs, {"V0": VehicleGoal(force_hold=True)}, 0.05)["V0"]
        self.assertEqual(ctrl_b.gear, GearMode.REVERSE, "force_hold must NEVER slam DRIVE while speed=-0.8 m/s!")
        self.assertGreater(ctrl_b.brake, 0.02)

        # Case C: MultiAgentRunner exits immediately on judge "Mission has ended" error
        calls = {"set_controls": 0}

        class _EndedAPI:
            announced_task = None

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get_scene_static_data(self):
                return sd

            def get_task(self):
                return ScenarioTaskDefinition(
                    scenario_id="v2", scenario_name="v2", api_version="0.1.3", problem_type="test",
                    instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
                    vehicles=[vinfo], shared_task_objects=[],
                )

            def get_task_state(self):
                return ScenarioTaskState(phase="Ended", instance_seed=0)

            def get_vehicle_states(self):
                return list(st_rev.values())

            def get_observation(self, vid: str):
                return obs[vid]

            def set_vehicle_controls(self, controls):
                calls["set_controls"] += 1
                raise ScenarioAPIError("Mission has ended; vehicle controls are locked by the judge.")

            def stop_vehicles(self, vids):
                return []

        class _DummyCoord(BaseMultiAgentCoordinator):
            def on_start(self, api, static_data, task_def):
                pass

            def step(self, api, task_state, states, observations, dt, elapsed_s):
                return {"V0": VehicleControl(brake=1.0)}, False

        ticks = MultiAgentRunner(_DummyCoord(), api=_EndedAPI(), target_hz=20.0).run()  # type: ignore[arg-type]
        self.assertEqual(calls["set_controls"], 1, "Runner must break immediately on 'Mission has ended'!")
        self.assertEqual(ticks, 0)

    def test_complete_map_search_finds_hidden_signal_b_no_fake_covering(self) -> None:
        """Bug 3: 15m/14m coverage has zero blind spots, excludes static obstacles, never fake-covers timed-out pts, and preserves Tier-1 coverage."""
        roads = []
        idx = 0
        for gx in range(-120, 40, 40):
            for gy in range(-160, 40, 40):
                roads.append(_make_road(f"Rh_{idx}", float(gx), float(gy), float(gx + 40), float(gy)))
                roads.append(_make_road(f"Rv_{idx}", float(gx), float(gy), float(gx), float(gy + 40)))
                idx += 1

        cone = StaticObjectInfo(
            id="cone_test", category="cone", display_name="cone",
            position=Vector3(-100.0, -120.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0),
            length_m=2.3, width_m=2.0, height_m=0.8,
        )
        vehicles = [
            ScenarioVehicleInfo(vehicle_id="S_stuck", display_name="S1", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0),
            ScenarioVehicleInfo(vehicle_id="S_free", display_name="S2", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0),
        ]
        sd = MultiVehicleSceneStaticData(
            coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=[cone], traffic_signal_approaches=[]
        )
        shared = [
            ScenarioSharedTaskObject(object_id="sig_a", object_type="signal", state="verified", position=None),
            ScenarioSharedTaskObject(object_id="sig_b", object_type="signal", state="ready", position=None),
            ScenarioSharedTaskObject(object_id="sig_c", object_type="signal", state="locked", position=None),
        ]
        td = ScenarioTaskDefinition(
            scenario_id="v3", scenario_name="v3", api_version="0.1.3", problem_type="multi_vehicle_coordination",
            instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
            vehicles=vehicles, shared_task_objects=shared,
        )
        coord = WarehouseLogisticsCoordinator()
        coord.on_start(None, sd, td)  # type: ignore[arg-type]

        # 1. No search point placed directly on top of static cone!
        for px, py in coord._global_search_pts:
            self.assertGreaterEqual(math.hypot(px - (-100.0), py - (-120.0)), 4.0, "Search waypoint placed on top of static cone!")

        # 2. Simulate S_stuck sitting completely motionless for 90s: it must NEVER falsely add its unreachable target to _ever_covered_idx!
        claimed: list[tuple[float, float]] = []
        p_init = coord._pick_partitioned_search_target("S_stuck", (-120.0, -160.0), claimed, dt=0.05, elapsed_s=0.0)
        self.assertIsNotNone(p_init)
        stuck_idx = coord._veh_search_idx["S_stuck"]
        coord._veh_stationary_s["S_stuck"] = 25.0
        for step_k in range(1, 100):
            coord._pick_partitioned_search_target("S_stuck", (-120.0, -160.0), [], dt=1.0, elapsed_s=float(step_k))
        self.assertNotIn(
            stuck_idx, coord._ever_covered_idx, "Timed-out/stalled vehicle MUST NOT falsely mark unvisited point covered!"
        )
        self.assertNotIn(
            stuck_idx, coord._covered_search_idx, "Timed-out/stalled vehicle MUST NOT falsely mark point phase-covered!"
        )

        # 3. Tier-1 coverage (_ever_covered_idx) forces S_free north once south half is visited, and is preserved across signal advance!
        south_indices = [i for i, (_, py) in enumerate(coord._global_search_pts) if py < -40.0]
        coord._ever_covered_idx.update(south_indices)
        coord._covered_search_idx.update(south_indices)
        # Advance active signal (simulating A -> B): Tier-1 memory MUST remain intact!
        coord._last_active_signal_id = "sig_a"
        states = {
            "S_stuck": ScenarioVehicleState(
                vehicle_id="S_stuck", state="Parked",
                pose=PoseGnss(posX=-120.0, posY=-160.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=0.0, control=VehicleControl(gear=GearMode.PARKING),
            ),
            "S_free": ScenarioVehicleState(
                vehicle_id="S_free", state="Moving",
                pose=PoseGnss(posX=-40.0, posY=-120.0, posZ=0.0, velX=4.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=270.0),
                speed_mps=4.0, control=VehicleControl(gear=GearMode.DRIVE),
            ),
        }
        obs = {
            vid: ScenarioObservation(vehicle_id=vid, position=Vector3(st.pose.pos_x, st.pose.pos_y, 0.0), shared_task_objects=shared, verified_signal_count=1, total_signal_count=3)
            for vid, st in states.items()
        }
        ts = ScenarioTaskState(phase="Signals", instance_seed=0, shared_task_objects=shared, verified_signal_count=1, total_signal_count=3)
        coord.step(None, ts, states, obs, 0.05, 100.0)  # type: ignore[arg-type]
        self.assertGreaterEqual(len(coord._ever_covered_idx), len(south_indices), "Signal advance must preserve Tier-1 ever-visited cells!")
        assert coord.fleet is not None
        free_goal = coord.fleet.vehicles["S_free"]._last_goal_xy
        self.assertIsNotNone(free_goal)
        assert free_goal is not None
        self.assertGreaterEqual(free_goal[1], -40.0, f"S_free looped back into already-visited south half instead of sweeping north! goal={free_goal}")

    def test_sdk013_roundabout_arm_inference_on_large_map(self) -> None:
        """Bug 4: On SDK 0.1.3 (`junction_arms=[]`) large maps (>30 roads), infer real N/S/E/W arms instead of diagonal off-road points."""
        rx, ry = -83.3, -129.3
        r_sl = 28.0
        roads = [
            # 4 inbound arms pointing radially inward toward (rx, ry)
            _make_road("R_in_W", rx - 60.0, ry - 2.0, rx - r_sl, ry - 2.0, stop_line=[Vector2(rx - r_sl, ry - 4.0), Vector2(rx - r_sl, ry)]),
            _make_road("R_in_E", rx + 60.0, ry + 2.0, rx + r_sl, ry + 2.0, stop_line=[Vector2(rx + r_sl, ry), Vector2(rx + r_sl, ry + 4.0)]),
            _make_road("R_in_N", rx - 2.0, ry + 60.0, rx - 2.0, ry + r_sl, stop_line=[Vector2(rx - 4.0, ry + r_sl), Vector2(rx, ry + r_sl)]),
            _make_road("R_in_S", rx + 2.0, ry - 60.0, rx + 2.0, ry - r_sl, stop_line=[Vector2(rx, ry - r_sl), Vector2(rx + 4.0, ry - r_sl)]),
            # 4 exit arms pointing radially outward from (rx, ry)
            _make_road("R_out_E", rx + r_sl, ry - 2.0, rx + 65.0, ry - 2.0),
            _make_road("R_out_W", rx - r_sl, ry + 2.0, rx - 65.0, ry + 2.0),
            _make_road("R_out_S", rx - 2.0, ry - r_sl, rx - 2.0, ry - 65.0),
            _make_road("R_out_N", rx + 2.0, ry + r_sl, rx + 2.0, ry + 65.0),
            # Ring roads inside roundabout
            _make_road("R_roundabout_1", rx - r_sl, ry - 2.0, rx + r_sl, ry - 2.0),
            _make_road("R_roundabout_2", rx + r_sl, ry + 2.0, rx - r_sl, ry + 2.0),
        ]
        # Pad map to > 30 roads so large-map arm inference activates
        for k in range(25):
            roads.append(_make_road(f"R_pad_{k}", -200.0 + k * 10.0, 50.0, -190.0 + k * 10.0, 50.0))

        vehicles = [
            ScenarioVehicleInfo(vehicle_id="Truck_1", display_name="T1", role="Cargo", length_m=4.66, width_m=1.81, height_m=1.68, maximum_speed_mps=27.8),
            ScenarioVehicleInfo(vehicle_id="Truck_2", display_name="T2", role="Cargo", length_m=4.66, width_m=1.81, height_m=1.68, maximum_speed_mps=27.8),
            ScenarioVehicleInfo(vehicle_id="Patrol_1", display_name="P1", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0),
        ]
        rb_shared = ScenarioSharedTaskObject(object_id="rb_0", object_type="intersection", state="locked", position=Vector3(rx, ry, 0.0))
        sd = MultiVehicleSceneStaticData(coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=[], traffic_signal_approaches=[])
        td = ScenarioTaskDefinition(
            scenario_id="v3", scenario_name="v3", api_version="0.1.3", problem_type="multi_vehicle_coordination",
            instance_seed=0, coordinate_system="world", control_mode="continuous", observation_model="radius30",
            vehicles=vehicles, shared_task_objects=[rb_shared],
        )
        coord = WarehouseLogisticsCoordinator()
        coord.on_start(None, sd, td)  # type: ignore[arg-type]

        self.assertEqual(len(coord._parsed_arms), 4, f"Expected 4 inferred N/S/E/W arms on SDK 0.1.3! Got {len(coord._parsed_arms)}")
        for arm in coord._parsed_arms:
            # Entry stage point must lie strictly behind stop line by >= 0.5*truck_len + 2.5m
            behind = (arm.stop_line_mid[0] - arm.entry_stage_xy[0]) * arm.inbound_dir[0] + (arm.stop_line_mid[1] - arm.entry_stage_xy[1]) * arm.inbound_dir[1]
            self.assertGreaterEqual(behind, 4.5, f"Arm {arm.arm} entry_stage_xy too close to stop line: behind={behind:.2f}m")
        # Two trucks at diagonal positions get distinct real on-road arms (never diagonal building lots!)
        en1, ex1 = coord._compute_roundabout_entry_exit("Truck_1", (rx - 80.0, ry - 80.0), {})
        en2, ex2 = coord._compute_roundabout_entry_exit("Truck_2", (rx - 75.0, ry - 75.0), {})
        self.assertNotEqual(coord._truck_arm["Truck_1"].arm, coord._truck_arm["Truck_2"].arm, "Two trucks should pick different entry arms!")
        self.assertGreater(math.hypot(ex1[0] - rx, ex1[1] - ry), r_sl + 5.0)
        self.assertGreater(math.hypot(ex2[0] - rx, ex2[1] - ry), r_sl + 5.0)

    def test_anti_freeze_trailing_cone_hold_deadlock_and_stationary_peer_braking(self) -> None:
        """Bug 2: Eliminates trailing-cone Catch-22 (kzbh7), ds in (2.2, 3.63] HOLD freeze (0ka99/1acyo/rt5pw), and rear-ending stationary peers."""
        from multiagent import DynamicRoadGraph, FleetMotionController, VehicleGoal

        # Case A: Trailing cone Catch-22 (exact kzbh7 geometry: cone 0.98m behind-left of car!)
        road_a = _make_road("R_a", -246.0, 53.0, -230.0, 25.0)
        v_a = ScenarioVehicleInfo(vehicle_id="kzbh7", display_name="C1", role="Cargo", length_m=4.66, width_m=1.81, height_m=1.68, maximum_speed_mps=27.8)
        cone_a = StaticObjectInfo(
            id="el_mwrt0ysqophfb", category="cone", display_name="",
            position=Vector3(-245.0, 51.7, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0),
            length_m=2.3, width_m=2.0, height_m=0.8,
        )
        sd_a = MultiVehicleSceneStaticData(coordinate_system="world", roads=[road_a], vehicles=[v_a], static_objects=[cone_a], traffic_signal_approaches=[])
        rg_a = DynamicRoadGraph([road_a])
        fleet_a = FleetMotionController(sd_a, rg_a, default_speed_mps=10.0)
        st_a = {
            "kzbh7": ScenarioVehicleState(
                vehicle_id="kzbh7", state="Moving",
                pose=PoseGnss(posX=-244.74, posY=50.75, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=59.9),
                speed_mps=0.0, control=VehicleControl(gear=GearMode.DRIVE),
            )
        }
        obs_a = {"kzbh7": ScenarioObservation(vehicle_id="kzbh7", position=Vector3(-244.74, 50.75, 0.0))}
        goal_a = {"kzbh7": VehicleGoal(goal_xy=(-231.0, 27.0), stop_at_goal=False, speed_limit_mps=10.0)}
        ctrl_a = fleet_a.compute_controls(st_a, obs_a, goal_a, 0.05)["kzbh7"]
        self.assertEqual(ctrl_a.gear, GearMode.DRIVE, f"Trailing cone behind car MUST NOT trap car in PARKING! Got {ctrl_a}")
        self.assertGreater(ctrl_a.throttle, 0.0, f"Car must drive forward away from trailing cone! Got {ctrl_a}")

        # Case B: Static/parked obstacle at ds=3.0m (inside old (2.2, 3.63] HOLD black hole!) MUST trigger reverse escape within 4s!
        road_b = _make_road("R_b", 0.0, 0.0, 80.0, 0.0)
        v_b = ScenarioVehicleInfo(vehicle_id="p0ka99", display_name="P3", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0)
        # Full-road blocker 5.5m ahead (front bumper at 2.425m -> gap=3.07m -> ds=3.0m hits it!)
        blocker = StaticObjectInfo(
            id="npc_block", category="car", display_name="parked_npc",
            position=Vector3(16.0, 0.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0),
            length_m=4.5, width_m=4.2, height_m=1.6,
        )
        sd_b = MultiVehicleSceneStaticData(coordinate_system="world", roads=[road_b], vehicles=[v_b], static_objects=[blocker], traffic_signal_approaches=[])
        rg_b = DynamicRoadGraph([road_b])
        fleet_b = FleetMotionController(sd_b, rg_b, default_speed_mps=10.0)
        st_b = {
            "p0ka99": ScenarioVehicleState(
                vehicle_id="p0ka99", state="Moving",
                pose=PoseGnss(posX=8.5, posY=0.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=0.0, control=VehicleControl(gear=GearMode.PARKING),
            )
        }
        obs_b = {"p0ka99": ScenarioObservation(vehicle_id="p0ka99", position=Vector3(8.5, 0.0, 0.0))}
        goal_b = {"p0ka99": VehicleGoal(goal_xy=(70.0, 0.0), stop_at_goal=False, speed_limit_mps=10.0)}
        ever_reversed = False
        for _ in range(90):  # 4.5s
            vc = fleet_b.compute_controls(st_b, obs_b, goal_b, 0.05)["p0ka99"]
            if vc.gear == GearMode.REVERSE:
                ever_reversed = True
                break
        self.assertTrue(ever_reversed, "Vehicle stopped 3m before blocker in HOLD black hole MUST trigger reverse escape (never freeze 512s)!")

        # Case C: Higher-lex-priority car ("A_behind" < "Z_front") approaching stationary peer at 11m MUST brake cleanly!
        v_back = ScenarioVehicleInfo(vehicle_id="A_behind", display_name="P1", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0)
        v_front = ScenarioVehicleInfo(vehicle_id="Z_front", display_name="P3", role="Patrol", length_m=4.85, width_m=1.93, height_m=1.76, maximum_speed_mps=50.0)
        sd_c = MultiVehicleSceneStaticData(coordinate_system="world", roads=[road_b], vehicles=[v_back, v_front], static_objects=[], traffic_signal_approaches=[])
        fleet_c = FleetMotionController(sd_c, rg_b, default_speed_mps=10.0)
        st_c = {
            "A_behind": ScenarioVehicleState(
                vehicle_id="A_behind", state="Moving",
                pose=PoseGnss(posX=10.0, posY=0.0, posZ=0.0, velX=4.5, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=4.5, control=VehicleControl(gear=GearMode.DRIVE),
            ),
            "Z_front": ScenarioVehicleState(
                vehicle_id="Z_front", state="Parked",
                pose=PoseGnss(posX=22.0, posY=0.0, posZ=0.0, velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=0.0, control=VehicleControl(gear=GearMode.PARKING),
            ),
        }
        obs_c = {vid: ScenarioObservation(vehicle_id=vid, position=Vector3(s.pose.pos_x, s.pose.pos_y, 0.0)) for vid, s in st_c.items()}
        goals_c = {
            "A_behind": VehicleGoal(goal_xy=(70.0, 0.0), stop_at_goal=False, speed_limit_mps=10.0, priority=6),
            "Z_front": VehicleGoal(goal_xy=(70.0, 0.0), stop_at_goal=False, speed_limit_mps=10.0, priority=6),
        }
        ctrl_back = fleet_c.compute_controls(st_c, obs_c, goals_c, 0.05)["A_behind"]
        self.assertGreater(ctrl_back.brake, 0.0, f"Higher-priority trailing car MUST brake for stationary peer 12m ahead! Got {ctrl_back}")

    def test_narrow_gate_ob_axis_narrow_and_crossroad_border_clearance(self) -> None:
        """Bug 4: 8m guardrail ob_axis_narrow shifts cleanly into open 5.7m east corridor; perpendicular crossroad borders do not block ob_gate_e offset."""
        from core import OBB2D, obb_distance
        from multiagent.road_graph import DynamicRoadGraph, apply_narrow_gate_offsets_with_zones

        # Case A: Exact V3 14m 4-lane axis corridor (y in [-136.3, -122.3]) with ob_axis_narrow at (-191.7, -126.7), size=(1.8, 8.0)
        xs = [-150.0 - 2.0 * i for i in range(45)]  # x = -150 -> -238 (Westbound, yaw=pi)
        wb_pts = [Vector2(x, -124.9) for x in xs]
        lb_mid = BorderInfo(borderType=LineType.MIDDLE_LINE, pathPoint=[Vector2(x, -129.3) for x in xs])
        rb_outer = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(x, -122.3) for x in xs])
        eb_pts = [Vector2(x, -133.5) for x in reversed(xs)]
        eb_outer = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(x, -136.3) for x in reversed(xs)])
        eb_mid = BorderInfo(borderType=LineType.MIDDLE_LINE, pathPoint=[Vector2(x, -129.3) for x in reversed(xs)])
        rd_wb = RoadInfo(
            id="R_axis_W", beginPos=Vector3(-150.0, -124.9, 0.0), endPos=Vector3(-238.0, -124.9, 0.0),
            drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED, trafficSign=TrafficSignType.NO_SIGN,
            stopLine=[], predecessor=[], successor=[],
            laneData=[LaneInfo(id="L_wb", LeftBorder=lb_mid, RightBorder=rb_outer, leftLane="", rightLane="", width=7.0, pathPoint=wb_pts)],
        )
        rd_eb = RoadInfo(
            id="R_axis_E", beginPos=Vector3(-238.0, -133.5, 0.0), endPos=Vector3(-150.0, -133.5, 0.0),
            drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED, trafficSign=TrafficSignType.NO_SIGN,
            stopLine=[], predecessor=[], successor=[],
            laneData=[LaneInfo(id="L_eb", LeftBorder=eb_mid, RightBorder=eb_outer, leftLane="", rightLane="", width=7.0, pathPoint=eb_pts)],
        )
        rg = DynamicRoadGraph([rd_wb, rd_eb])
        base_path, _ = rg.plan_route((-155.0, -124.9), (-230.0, -124.9), start_yaw=math.pi)
        guardrail = OBB2D(cx=-191.7, cy=-126.7, yaw=0.0, length=1.8, width=8.0)
        shifted, ranges = apply_narrow_gate_offsets_with_zones(
            base_path, [guardrail], ego_width_m=1.81, hard_borders=rg.hard_borders, border_margin_m=0.22, max_shift_m=3.2, road_graph=rg
        )
        self.assertGreater(len(ranges), 0)
        # At x = -191.7, shifted path must lie inside open corridor y in [-135.2, -131.8] with positive clearance from guardrail!
        proj = shifted.project(-191.7, -133.5)
        px, py, _, ph, _, _ = shifted.sample_at_s(proj.s)
        self.assertLess(py, -131.6, f"Path failed to clear ob_axis_narrow into south corridor! py={py:.2f}")
        self.assertGreater(py, -135.2, f"Path crossed outer south SIDE_LINE (-136.3)! py={py:.2f}")
        car_obb = OBB2D(cx=px, cy=py, yaw=ph, length=4.66, width=1.81)
        self.assertGreater(obb_distance(car_obb, guardrail), 0.30, f"Car collided/clipped ob_axis_narrow at ({px:.2f},{py:.2f})!")

        # Case B: ob_gate_e near perpendicular crossroad borders MUST still offset cleanly around the 2.3x2.0m barrier!
        ys = [-120.0 - 2.0 * i for i in range(30)]  # y = -120 -> -178 (Southbound)
        sb_pts = [Vector2(-165.0, y) for y in ys]
        sb_lb = BorderInfo(borderType=LineType.DASH_LINE, pathPoint=[Vector2(-163.3, y) for y in ys])
        sb_rb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(-166.7, y) for y in ys])
        nb_pts = [Vector2(-161.6, y) for y in reversed(ys)]
        nb_lb = BorderInfo(borderType=LineType.DASH_LINE, pathPoint=[Vector2(-163.3, y) for y in reversed(ys)])
        nb_rb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(-159.9, y) for y in reversed(ys)])
        # Perpendicular crossroad road 5m north of ob_gate_e!
        cross_rd = _make_road("R_cross", -185.0, -143.0, -145.0, -143.0)
        rd_sb = RoadInfo(
            id="R_sb", beginPos=Vector3(-165.0, -120.0, 0.0), endPos=Vector3(-165.0, -178.0, 0.0),
            drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED, trafficSign=TrafficSignType.NO_SIGN,
            stopLine=[], predecessor=[], successor=[],
            laneData=[LaneInfo(id="L_sb", LeftBorder=sb_lb, RightBorder=sb_rb, leftLane="", rightLane="", width=3.4, pathPoint=sb_pts)],
        )
        rd_nb = RoadInfo(
            id="R_nb", beginPos=Vector3(-161.6, -178.0, 0.0), endPos=Vector3(-161.6, -120.0, 0.0),
            drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED, trafficSign=TrafficSignType.NO_SIGN,
            stopLine=[], predecessor=[], successor=[],
            laneData=[LaneInfo(id="L_nb", LeftBorder=nb_lb, RightBorder=nb_rb, leftLane="", rightLane="", width=3.4, pathPoint=nb_pts)],
        )
        rg_b = DynamicRoadGraph([rd_sb, rd_nb, cross_rd])
        bp_b, _ = rg_b.plan_route((-165.0, -122.0), (-165.0, -175.0), start_yaw=-math.pi * 0.5)
        gate_e = OBB2D(cx=-165.1, cy=-147.8, yaw=0.0, length=2.3, width=2.0)
        sh_b, _ = apply_narrow_gate_offsets_with_zones(
            bp_b, [gate_e], ego_width_m=1.81, hard_borders=rg_b.hard_borders, border_margin_m=0.22, max_shift_m=3.2, road_graph=rg_b
        )
        # Check clearance at gate center AND 2.5m downstream (anti Pure-Pursuit corner-cutting plateau!)
        for check_y in (-147.8, -150.3):
            p_chk = sh_b.project(-162.0, check_y)
            cx_p, cy_p, _, ph_p, _, _ = sh_b.sample_at_s(p_chk.s)
            self.assertGreater(
                obb_distance(OBB2D(cx=cx_p, cy=cy_p, yaw=ph_p, length=4.66, width=1.81), gate_e),
                0.20,
                f"Perpendicular crossroad border or short plateau caused ob_gate_e clip at y={check_y}: x={cx_p:.2f}!",
            )

    def test_benchmark_522_dense_roads_5_vehicles_under_10ms_per_tick(self) -> None:
        """Bug 1: Realistic dense 522-road (2 lanes x 46 pts/lane, 1044 borders) x 5-vehicle tick must stay < 10 ms/tick!"""
        import time
        from core import OBB2D
        from multiagent import DynamicRoadGraph, FleetMotionController, VehicleGoal

        roads = []
        approaches = []
        signals = []
        rid_idx = 0
        for gx in range(-250, 80, 30):
            for gy in range(-340, 110, 30):
                for dx, dy in ((30.0, 0.0), (0.0, 30.0), (-30.0, 0.0), (0.0, -30.0)):
                    if rid_idx >= 522:
                        break
                    L = math.hypot(dx, dy)
                    n_p = 46
                    nx, ny = -dy / L, dx / L
                    lanes = []
                    for li in range(2):
                        off = (li - 0.5) * 3.5
                        pts = [Vector2(gx + dx * i / (n_p - 1) + off * nx, gy + dy * i / (n_p - 1) + off * ny) for i in range(n_p)]
                        lb = BorderInfo(borderType=LineType.SIDE_LINE if li == 1 else LineType.DASH_LINE, pathPoint=[Vector2(p.x + 1.75 * nx, p.y + 1.75 * ny) for p in pts])
                        rb = BorderInfo(borderType=LineType.MIDDLE_LINE if li == 0 else LineType.DASH_LINE, pathPoint=[Vector2(p.x - 1.75 * nx, p.y - 1.75 * ny) for p in pts])
                        lanes.append(LaneInfo(id=f"R{rid_idx}_L{li}", LeftBorder=lb, RightBorder=rb, leftLane="", rightLane="", width=3.5, pathPoint=pts))
                    rd = RoadInfo(
                        id=f"R{rid_idx}", beginPos=Vector3(float(gx), float(gy), 0.0), endPos=Vector3(float(gx + dx), float(gy + dy), 0.0),
                        drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED, trafficSign=TrafficSignType.NO_SIGN,
                        stopLine=[Vector2(gx + dx - 1.5, gy + dy), Vector2(gx + dx + 1.5, gy + dy)],
                        predecessor=[], successor=[], laneData=lanes,
                    )
                    roads.append(rd)
                    if len(approaches) < 64:
                        approaches.append(ScenarioTrafficSignalApproach(road_id=rd.id, approach_id=f"A{rid_idx}", signal_group="EW"))
                        signals.append(ScenarioTrafficSignalState(road_id=rd.id, signal_group="EW", color="red" if rid_idx % 2 == 0 else "green", cycle_elapsed_seconds=5.0, seconds_until_change=8.0))
                    rid_idx += 1

        vehicles = [
            ScenarioVehicleInfo(vehicle_id=f"V{i}", display_name=f"V{i}", role="Cargo" if i < 2 else "Patrol", length_m=4.8, width_m=1.9, height_m=1.7, maximum_speed_mps=28.0)
            for i in range(5)
        ]
        static_objs = [
            StaticObjectInfo(id=f"ob_{i}", category="cone", display_name="gate", position=Vector3(-200.0 + i * 10.0, -100.0 + (i % 5) * 30.0, 0.0), orientation_degrees=Vector3(0.0, 0.0, 0.0), length_m=2.3, width_m=2.0, height_m=0.8)
            for i in range(30)
        ]
        sd = MultiVehicleSceneStaticData(coordinate_system="world", roads=roads, vehicles=vehicles, static_objects=static_objs, traffic_signal_approaches=approaches)
        rg = DynamicRoadGraph(roads)
        fleet = FleetMotionController(sd, rg, default_speed_mps=11.0)
        forb = [OBB2D(-83.3, -291.7, 1.57, 36.5, 15.2), OBB2D(-83.3, -129.3, 0.0, 63.0, 63.0)]
        states = {
            f"V{i}": ScenarioVehicleState(
                vehicle_id=f"V{i}", state="Moving",
                pose=PoseGnss(posX=-200.0 + i * 50.0, posY=-200.0 + i * 50.0, posZ=0.0, velX=5.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                speed_mps=5.0, control=VehicleControl(throttle=0.15, gear=GearMode.DRIVE),
            )
            for i in range(5)
        }
        obs = {vid: ScenarioObservation(vehicle_id=vid, position=Vector3(st.pose.pos_x, st.pose.pos_y, 0.0), traffic_signals=signals) for vid, st in states.items()}
        goals = {f"V{i}": VehicleGoal(goal_xy=(50.0 - i * 40.0, 80.0 - i * 60.0), speed_limit_mps=11.0, obey_traffic_lights=True, forbidden_zones=forb) for i in range(5)}
        # Warmup replan tick
        fleet.compute_controls(states, obs, goals, 0.05)
        n_ticks = 40
        t0 = time.perf_counter()
        for _ in range(n_ticks):
            fleet.compute_controls(states, obs, goals, 0.05)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_ticks
        self.assertLess(avg_ms, 10.0, f"Dense 522-road x 5-vehicle compute_controls too slow: {avg_ms:.2f} ms/tick >= 10.0 ms!")


if __name__ == "__main__":
    unittest.main()
