"""Tests for Continuous Scenarios 1~5 unified dispatcher (continuous_runner.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from metacar import (
    GearMode,
    MainVehicleInfo,
    PoseGnss,
    SceneStaticData,
    SceneStatus,
    SensorInfo,
    SimCarMsg,
    SubSceneInfo,
    Vector3,
)

from scenes.continuous.continuous_runner import (
    ContinuousSceneController,
    SlopeFollowStopController,
    _get_lon_ctrl,
    resolve_element_controller_cls,
)
from scenes.elements.e01_straight import StraightController
from scenes.elements.e03_follow import FollowController
from scenes.elements.e04_emergency_stop import EmergencyStopController
from scenes.elements.e05_right_angle_turn import RightAngleTurnController
from scenes.elements.e07_continuous_turn import ContinuousTurnController
from scenes.elements.e08_circular_turn import CircularTurnController
from scenes.elements.e10_ramp import RampController
from scenes.elements.e11_lane_change import LaneChangeController
from scenes.elements.e12_auxiliary_road import AuxiliaryRoadController
from scenes.elements.e13_roundabout import RoundaboutController
from scenes.elements.e14_left_overtake import LeftOvertakeController
from scenes.elements.e15_complex_overtake import ComplexOvertakeController
from scenes.elements.e17_t_junction import TJunctionController
from scenes.elements.e18_crossroad import CrossroadController
from scenes.elements.e21_vertical_parking import VerticalParkingController
from scenes.elements.e22_parallel_parking import ParallelParkingController
from scenes.elements.e25_green_no_entry import GreenNoEntryController
from scenes.elements.e27_cut_out import CutOutController


class TestContinuousDispatcher(unittest.TestCase):
    def test_all_continuous_scene_1_to_5_element_names_resolve_accurately(self) -> None:
        expected_map = {
            "直角转弯": RightAngleTurnController,
            "车辆变道": LaneChangeController,
            "车辆直行": StraightController,
            "连续转弯": ContinuousTurnController,
            "垂直泊车": VerticalParkingController,
            "垂直车道泊车": VerticalParkingController,
            "环岛驶入、驶出": RoundaboutController,
            "左侧车道超车": LeftOvertakeController,
            "车辆跟随": FollowController,
            "平行车道泊车": ParallelParkingController,
            "十字路口通行": CrossroadController,
            "匝道行驶": RampController,
            "复杂路况超车": ComplexOvertakeController,
            "车辆紧急停止": EmergencyStopController,
            "辅路驶入、驶出": AuxiliaryRoadController,
            "车辆切出": CutOutController,
            "车辆切出：局部路径规划": CutOutController,
            "连续环形转弯": CircularTurnController,
            "绿灯禁行": GreenNoEntryController,
            "上下坡跟车": SlopeFollowStopController,
            "丁字路口通行": TJunctionController,
        }
        for name, expected_cls in expected_map.items():
            with self.subTest(sub_scene_name=name):
                self.assertIs(resolve_element_controller_cls(name), expected_cls)

    def test_plant_id_handoff_and_restart_detection(self) -> None:
        route = [Vector3(float(i * 2), 0.0, 0.0) for i in range(60)]
        sd = SceneStaticData(
            route=route,
            roads=[],
            sub_scenes=[
                SubSceneInfo(SubSceneName="车辆直行", StartPoint=Vector3(0.0, 0.0, 0.0), EndPoint=Vector3(50.0, 0.0, 0.0)),
                SubSceneInfo(SubSceneName="上下坡跟车", StartPoint=Vector3(50.0, 0.0, 0.0), EndPoint=Vector3(100.0, 0.0, 0.0)),
            ],
            vla_extension=None,
        )
        disp = ContinuousSceneController()
        disp.on_start(sd)
        self.assertIsInstance(disp.active_controller, StraightController)

        # Simulate learned MetaCar high-torque plant identification on first sub-scene
        lon1 = _get_lon_ctrl(disp.active_controller)
        assert lon1 is not None
        lon1._high_torque_1st_gear = True
        lon1._tc_1st_gain_scale = 0.82

        # Switch to sub-scene 2 -> verify plant ID is seamlessly inherited!
        disp.on_sub_scene_change("车辆直行", "上下坡跟车")
        self.assertIsInstance(disp.active_controller, SlopeFollowStopController)
        lon2 = _get_lon_ctrl(disp.active_controller)
        assert lon2 is not None
        self.assertTrue(lon2._high_torque_1st_gear)
        self.assertAlmostEqual(lon2._tc_1st_gain_scale, 0.82)

        # Verify teleport/restart detection resets sub-scene controller cleanly while preserving plant ID
        def _msg(x: float, t: float) -> SimCarMsg:
            return SimCarMsg(
                Trajectory=route,
                PoseGnss=PoseGnss(posX=x, posY=0.0, posZ=0.0, velX=3.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0),
                DataMainVehicle=MainVehicleInfo(
                    mainVehicleId=0, speed=3.0, gear=GearMode.DRIVE, throttle=0.0, brake=0.0, steering=0.0,
                    length=4.81, width=2.18, height=1.55,
                    Signal_Light_LeftBlinker=False, Signal_Light_RightBlinker=False,
                    Signal_Light_DoubleFlash=False, Signal_Light_BrakeLight=False, Signal_Light_FrontLight=False,
                ),
                Sensor=SensorInfo(egoRGBCams=[], v2xCams=[]),
                ObstacleEntryList=[],
                TrafficLightStateLists=[],
                SceneStatus=SceneStatus(SubSceneName="上下坡跟车", UsedTime=t, TimeLimit=200.0, EndPoint=Vector3(100.0, 0.0, 0.0)),
            )

        ctrl_before = disp.active_controller
        disp.step(_msg(70.0, 12.0), [], 0.05)
        # Sudden jump back to x=50.0 (restart!)
        disp.step(_msg(50.0, 12.05), [], 0.05)
        self.assertIsNot(disp.active_controller, ctrl_before)
        lon3 = _get_lon_ctrl(disp.active_controller)
        assert lon3 is not None
        self.assertTrue(lon3._high_torque_1st_gear)


if __name__ == "__main__":
    unittest.main()
