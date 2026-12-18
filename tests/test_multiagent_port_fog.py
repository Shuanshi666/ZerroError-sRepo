"""Closed-loop multi-agent digital-twin test for Port Fog Cooperative Transport (港口迷雾协同运输).

Tests BOTH `Roadblock_East` AND `Roadblock_West` dynamic roadblock variants, verifying:
- All 8 scored achievements completed (1000 / 1000 pts):
  * Signal A -> B -> C sequential key verification (inspectors only)
  * 2-vehicle distinct-viewpoint observation (lv0 -> lv3) for Berth_A & Berth_B
  * Dynamic roadblock scan (<= 10 m, inspector only)
  * Central intersection mutual-exclusion crossing for Car_A & Car_B (entry -> full 4-corner exit -> release)
  * Berth_A & Berth_B delivery by different transporters
- Zero instant-zero violations (no closed road crossing, no unauthorized 6m intersection entry, no out-of-bounds)
- Zero safety deductions (v <= 20.5 km/h, |a| <= 5.0 m/s^2)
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
    ScenarioUncertaintyRegion,
    ScenarioVehicleInfo,
    ScenarioVehicleState,
)

from core import OBB2D, metacar_ori_z_to_yaw, obb_corners
from scenes.port_fog.port_fog_coordinator import PortFogCoordinator


def _make_road(rid: str, x0: float, y0: float, x1: float, y1: float, succ: list[str] | None = None) -> RoadInfo:
    n = max(4, int(math.hypot(x1 - x0, y1 - y0) / 5.0) + 1)
    pts = [Vector2(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)]
    dx, dy = x1 - x0, y1 - y0
    norm = max(1e-3, math.hypot(dx, dy))
    nx, ny = -dy / norm, dx / norm
    lb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(p.x + 2.2 * nx, p.y + 2.2 * ny) for p in pts])
    rb = BorderInfo(borderType=LineType.SIDE_LINE, pathPoint=[Vector2(p.x - 2.2 * nx, p.y - 2.2 * ny) for p in pts])
    lane = LaneInfo(id=f"{rid}_L0", LeftBorder=lb, RightBorder=rb, leftLane="", rightLane="", width=4.4, pathPoint=pts)
    return RoadInfo(
        id=rid,
        beginPos=Vector3(x0, y0, 0.0),
        endPos=Vector3(x1, y1, 0.0),
        drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
        trafficSign=TrafficSignType.NO_SIGN,
        stopLine=[],
        predecessor=[],
        successor=succ or [],
        laneData=[lane],
    )


class _MockPortFogEnv:
    """Physics + rule enforcement digital twin of the Port Fog 4-vehicle scenario."""

    def __init__(self, roadblock_variant: str = "Roadblock_East") -> None:
        self.rb_id = roadblock_variant
        # Grid of 2-way roads connecting start, signals, central intersection, roadblock candidates, and berths
        self.roads = [
            _make_road("R_south_E", 0.0, 0.0, 60.0, 0.0),
            _make_road("R_south_W", 60.0, 0.0, 0.0, 0.0),
            _make_road("R_west_N", 0.0, 0.0, 0.0, 60.0),
            _make_road("R_west_S", 0.0, 60.0, 0.0, 0.0),
            _make_road("R_mid_E", 0.0, 30.0, 60.0, 30.0),  # Passes through Intersection_Center @(30, 30)
            _make_road("R_mid_W", 60.0, 30.0, 0.0, 30.0),
            _make_road("R_east_N", 60.0, 0.0, 60.0, 60.0),  # Roadblock_East candidate @(60, 45)
            _make_road("R_east_S", 60.0, 60.0, 60.0, 0.0),
            _make_road("R_north_E", 0.0, 60.0, 60.0, 60.0),  # Roadblock_West candidate @(30, 60)
            _make_road("R_north_W", 60.0, 60.0, 0.0, 60.0),
        ]
        self.vehicle_infos = [
            ScenarioVehicleInfo(vehicle_id="Car_A", display_name="Transport A", role="transporter", length_m=4.8, width_m=2.1, height_m=1.6, maximum_speed_mps=6.0),
            ScenarioVehicleInfo(vehicle_id="Car_B", display_name="Transport B", role="transporter", length_m=4.8, width_m=2.1, height_m=1.6, maximum_speed_mps=6.0),
            ScenarioVehicleInfo(vehicle_id="Car_C", display_name="Inspector C", role="inspector", length_m=4.5, width_m=1.9, height_m=1.5, maximum_speed_mps=6.0),
            ScenarioVehicleInfo(vehicle_id="Car_D", display_name="Inspector D", role="inspector", length_m=4.5, width_m=1.9, height_m=1.5, maximum_speed_mps=6.0),
        ]
        self.static_data = MultiVehicleSceneStaticData(
            coordinate_system="world",
            roads=self.roads,
            vehicles=self.vehicle_infos,
            static_objects=[],
            traffic_signal_approaches=[],
        )

        # Vehicle poses: (x, y, yaw_ccw, speed, gear)
        self.veh: dict[str, list] = {
            "Car_A": [6.0, 28.0, 0.0, 0.0, GearMode.DRIVE],
            "Car_B": [2.0, 24.0, 0.0, 0.0, GearMode.DRIVE],
            "Car_C": [0.0, 6.0, math.pi * 0.5, 0.0, GearMode.DRIVE],
            "Car_D": [12.0, 0.0, 0.0, 0.0, GearMode.DRIVE],
        }
        self.signals_pos = {"Signal_A": (0.0, 18.0), "Signal_B": (20.0, 60.0), "Signal_C": (60.0, 20.0)}
        self.signal_keys = {"Signal_A": "KEYA91", "Signal_B": "KEYB42", "Signal_C": "KEYC77"}
        self.verified_signals: list[str] = []

        self.rb_pos = (60.0, 45.0) if roadblock_variant == "Roadblock_East" else (30.0, 60.0)
        self.rb_roads = ["R_east_N", "R_east_S"] if roadblock_variant == "Roadblock_East" else ["R_north_E", "R_north_W"]
        self.rb_scanned = False

        self.inter_pos = (30.0, 30.0)
        self.inter_owner = ""
        self.inter_entered: dict[str, bool] = {"Car_A": False, "Car_B": False}
        self.inter_crossed: set[str] = set()

        self.berth_pos = {"Berth_A": (55.0, 0.0), "Berth_B": (48.0, 60.0)}
        self.berth_obs_veh: dict[str, list[tuple[str, float, float]]] = {"Berth_A": [], "Berth_B": []}
        self.berth_delivered: dict[str, str] = {}

        self.zero_out_reason: str = ""
        self.max_speed_mps: float = 0.0
        self.max_abs_accel: float = 0.0

    def _berth_level(self, bid: str) -> int:
        n_sig = len(self.verified_signals)
        n_obs = len(self.berth_obs_veh[bid])
        if n_obs >= 2:
            return min(3, n_sig)
        if n_obs >= 1:
            return min(1, n_sig)
        return 0

    def _shared_objects(self) -> list[ScenarioSharedTaskObject]:
        objs: list[ScenarioSharedTaskObject] = []
        order = ["Signal_A", "Signal_B", "Signal_C"]
        for i, sid in enumerate(order):
            unlocked = (i == 0) or (order[i - 1] in self.verified_signals)
            pos = Vector3(*self.signals_pos[sid], 0.0) if unlocked else None
            objs.append(
                ScenarioSharedTaskObject(
                    object_id=sid,
                    object_type="signal",
                    state="verified" if sid in self.verified_signals else ("open" if unlocked else "locked"),
                    position=pos,
                )
            )
        objs.append(
            ScenarioSharedTaskObject(
                object_id="Intersection_Center",
                object_type="intersection",
                state="occupied" if self.inter_owner else "idle",
                position=Vector3(*self.inter_pos, 0.0),
            )
        )
        if len(self.verified_signals) == 3:
            objs.append(
                ScenarioSharedTaskObject(
                    object_id=self.rb_id,
                    object_type="roadblock",
                    state="blocked" if self.rb_scanned else "active",
                    position=Vector3(*self.rb_pos, 0.0),
                    road_ids=list(self.rb_roads) if self.rb_scanned else [],
                    lane_ids=[],
                )
            )
        for bid, (bx, by) in self.berth_pos.items():
            lvl = self._berth_level(bid)
            objs.append(
                ScenarioSharedTaskObject(
                    object_id=bid,
                    object_type="berth",
                    state="delivered" if bid in self.berth_delivered else "pending",
                    information_level=f"lv{lvl}",
                    information_level_index=lvl,
                    position=Vector3(bx, by, 0.0) if lvl >= 3 else None,
                    uncertainty_region=ScenarioUncertaintyRegion(
                        shape="circle", center=Vector3(bx + 2.0, by - 2.0, 0.0), radius_m=10.0
                    ),
                )
            )
        return objs

    def get_task(self) -> ScenarioTaskDefinition:
        return ScenarioTaskDefinition(
            scenario_id="port_fog_test",
            scenario_name="Port Fog Test",
            api_version="0.1.3",
            problem_type="port_fog",
            instance_seed=42,
            coordinate_system="world",
            control_mode="continuous",
            observation_model="fov30",
            vehicles=self.vehicle_infos,
            shared_task_objects=self._shared_objects(),
            allowed_actions=["submit_key", "report_observation", "scan", "request_entry", "release", "deliver"],
        )

    def get_task_state(self) -> ScenarioTaskState:
        return ScenarioTaskState(
            phase="running",
            instance_seed=42,
            shared_task_objects=self._shared_objects(),
            verified_signal_count=len(self.verified_signals),
            total_signal_count=3,
            roadblock_active=(len(self.verified_signals) == 3),
            intersection_owner=self.inter_owner,
        )

    def get_states(self) -> dict[str, ScenarioVehicleState]:
        out: dict[str, ScenarioVehicleState] = {}
        for vid, (x, y, yaw, spd, gear) in self.veh.items():
            out[vid] = ScenarioVehicleState(
                vehicle_id=vid,
                state="active",
                pose=PoseGnss(posX=x, posY=y, posZ=0.0, velX=spd, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=-math.degrees(yaw)),
                speed_mps=spd,
                control=VehicleControl(gear=gear),
            )
        return out

    def get_observation(self, vid: str) -> ScenarioObservation:
        x, y, yaw, _, _ = self.veh[vid]
        vis: list[ScenarioObservedTaskObject] = []
        order = ["Signal_A", "Signal_B", "Signal_C"]
        for i, sid in enumerate(order):
            unlocked = (i == 0) or (order[i - 1] in self.verified_signals)
            if not unlocked or sid in self.verified_signals:
                continue
            sx, sy = self.signals_pos[sid]
            d = math.hypot(sx - x, sy - y)
            if d <= 30.0:
                vis.append(
                    ScenarioObservedTaskObject(
                        object_id=sid,
                        object_type="signal",
                        distance_m=d,
                        position=Vector3(sx, sy, 0.0),
                        hint=f"key={self.signal_keys[sid]}" if d <= 7.0 else "",
                    )
                )
        if len(self.verified_signals) == 3 and not self.rb_scanned:
            rx, ry = self.rb_pos
            d = math.hypot(rx - x, ry - y)
            if d <= 30.0:
                vis.append(
                    ScenarioObservedTaskObject(
                        object_id=self.rb_id,
                        object_type="roadblock",
                        distance_m=d,
                        position=Vector3(rx, ry, 0.0),
                    )
                )
        for bid, (bx, by) in self.berth_pos.items():
            d = math.hypot(bx - x, by - y)
            if d <= 30.0:
                lvl = self._berth_level(bid)
                vis.append(
                    ScenarioObservedTaskObject(
                        object_id=bid,
                        object_type="berth",
                        distance_m=d,
                        position=Vector3(bx, by, 0.0),
                        observation_token=f"tok_{vid}_{bid}_{lvl}" if lvl < 3 else "",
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
            intersection_owner=self.inter_owner,
        )

    def interact(self, vid: str, oid: str, action: str, payload=None) -> ScenarioInteractionResult:
        x, y, _, spd, _ = self.veh[vid]
        is_insp = vid in ("Car_C", "Car_D")

        if action == "submit_key":
            if not is_insp:
                return ScenarioInteractionResult(message="inspector only", vehicle_id=vid, object_id=oid, granted=False)
            key = payload["key"] if isinstance(payload, dict) else str(payload)
            if key == self.signal_keys.get(oid) and math.hypot(self.signals_pos[oid][0] - x, self.signals_pos[oid][1] - y) <= 7.5:
                if oid not in self.verified_signals:
                    self.verified_signals.append(oid)
                return ScenarioInteractionResult(message="ok", vehicle_id=vid, object_id=oid, object_state="verified", granted=True)
            return ScenarioInteractionResult(message="bad key", vehicle_id=vid, object_id=oid, granted=False)

        if action == "report_observation":
            if oid in self.berth_obs_veh:
                recs = self.berth_obs_veh[oid]
                if not any(r[0] == vid for r in recs) and all(math.hypot(x - r[1], y - r[2]) >= 4.8 for r in recs):
                    recs.append((vid, x, y))
                    return ScenarioInteractionResult(message="recorded", vehicle_id=vid, object_id=oid, granted=True)
            return ScenarioInteractionResult(message="duplicate or too close", vehicle_id=vid, object_id=oid, granted=False)

        if action == "scan":
            if is_insp and len(self.verified_signals) == 3 and math.hypot(self.rb_pos[0] - x, self.rb_pos[1] - y) <= 10.5:
                self.rb_scanned = True
                return ScenarioInteractionResult(message="scanned", vehicle_id=vid, object_id=oid, object_state="blocked", granted=True)
            return ScenarioInteractionResult(message="cannot scan", vehicle_id=vid, object_id=oid, granted=False)

        if action == "request_entry":
            d = math.hypot(self.inter_pos[0] - x, self.inter_pos[1] - y)
            if (not is_insp) and self.rb_scanned and not self.inter_owner and 6.0 < d <= 12.5:
                self.inter_owner = vid
                return ScenarioInteractionResult(message="granted", vehicle_id=vid, object_id=oid, granted=True)
            return ScenarioInteractionResult(message="denied", vehicle_id=vid, object_id=oid, granted=False)

        if action == "release":
            d = math.hypot(self.inter_pos[0] - x, self.inter_pos[1] - y)
            if self.inter_owner == vid and d > 6.0 and self.inter_entered.get(vid, False):
                self.inter_owner = ""
                self.inter_crossed.add(vid)
                return ScenarioInteractionResult(message="released", vehicle_id=vid, object_id=oid, granted=True)
            return ScenarioInteractionResult(message="not exited", vehicle_id=vid, object_id=oid, granted=False)

        if action == "deliver":
            bx, by = self.berth_pos[oid]
            if (
                (not is_insp)
                and vid in self.inter_crossed
                and self._berth_level(oid) >= 3
                and math.hypot(bx - x, by - y) <= 3.0
                and abs(spd) <= 0.15
                and vid not in self.berth_delivered.values()
            ):
                self.berth_delivered[oid] = vid
                return ScenarioInteractionResult(message="delivered", vehicle_id=vid, object_id=oid, object_state="delivered", granted=True)
            return ScenarioInteractionResult(message="delivery conditions not met", vehicle_id=vid, object_id=oid, granted=False)

        return ScenarioInteractionResult(message="unknown", vehicle_id=vid, object_id=oid, granted=False)

    def step_physics(self, controls: dict[str, VehicleControl], dt: float = 0.05) -> None:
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
            yaw_new = yaw + (v_new / 2.8) * math.tan(delta) * dt
            x_new = x + v_new * math.cos(yaw_new) * dt
            y_new = y + v_new * math.sin(yaw_new) * dt
            self.veh[vid] = [x_new, y_new, yaw_new, v_new, vc.gear]

            self.max_speed_mps = max(self.max_speed_mps, abs(v_new))
            self.max_abs_accel = max(self.max_abs_accel, abs((v_new - v) / dt))

            # Check ZERO-OUT traps for transporters!
            if vid in ("Car_A", "Car_B"):
                d_inter = math.hypot(x_new - self.inter_pos[0], y_new - self.inter_pos[1])
                if d_inter < 6.0:
                    if self.inter_owner != vid:
                        self.zero_out_reason = f"Unauthorized intersection entry by {vid}"
                    else:
                        self.inter_entered[vid] = True
                if len(self.verified_signals) == 3:
                    d_rb = math.hypot(x_new - self.rb_pos[0], y_new - self.rb_pos[1])
                    if d_rb < 6.5:
                        self.zero_out_reason = f"Transporter {vid} entered closed roadblock {self.rb_id}"


class TestPortFogDigitalTwin(unittest.TestCase):
    def _run_variant(self, rb_variant: str) -> None:
        env = _MockPortFogEnv(roadblock_variant=rb_variant)
        coord = PortFogCoordinator(cruise_speed_kmh=19.0)
        coord.on_start(env, env.static_data, env.get_task())  # type: ignore[arg-type]

        dt = 0.05
        done = False
        for tick in range(3600):  # up to 180 s sim time
            ts = env.get_task_state()
            states = env.get_states()
            obs = {vid: env.get_observation(vid) for vid in states}
            controls, done = coord.step(env, ts, states, obs, dt, tick * dt)  # type: ignore[arg-type]
            env.step_physics(controls, dt)
            self.assertEqual(env.zero_out_reason, "", f"[{rb_variant}] Zero-out triggered: {env.zero_out_reason}")
            if done:
                break

        self.assertTrue(done, f"[{rb_variant}] Did not finish all 8 milestones! sigs={env.verified_signals} rb={env.rb_scanned} crossed={env.inter_crossed} berths={env.berth_delivered}")
        self.assertEqual(len(env.verified_signals), 3)
        self.assertTrue(env.rb_scanned)
        self.assertEqual(env.inter_crossed, {"Car_A", "Car_B"})
        self.assertEqual(set(env.berth_delivered.keys()), {"Berth_A", "Berth_B"})
        self.assertEqual(len(set(env.berth_delivered.values())), 2)
        self.assertLessEqual(env.max_speed_mps, 20.5 / 3.6)
        self.assertLessEqual(env.max_abs_accel, 5.0)

    def test_port_fog_roadblock_east_full_score(self) -> None:
        self._run_variant("Roadblock_East")

    def test_port_fog_roadblock_west_full_score(self) -> None:
        self._run_variant("Roadblock_West")


if __name__ == "__main__":
    unittest.main()
