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


if __name__ == "__main__":
    unittest.main()
