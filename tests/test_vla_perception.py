"""Unit tests for Stage 1 VLA perception module (vla_perception.py)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import cv2
import numpy as np
from metacar import BuildingInfo, ObstacleInfo, ObstacleType, RegionInfo, RegionType, VLATextOutput

from scenes.vla.vla_perception import (
    AsyncOCRWorker,
    OCRDetection,
    OCRStabilizer,
    SignboardOCR,
    check_parking_violations,
    classify_color_badge,
    extract_sticker_ids,
    fuse_vehicle_type,
    is_function_zone_violation,
    match_building,
    normalized_levenshtein_similarity,
    parse_function_zone_rule,
    parse_function_zone_rules,
    parse_navigation_instruction,
    sort_ocr_detections,
)


def _make_building(
    bld_id: str,
    name: str,
    pos_x: float = 0.0,
    pos_y: float = 0.0,
) -> BuildingInfo:
    return BuildingInfo(
        id=bld_id,
        displayName=name,
        posX=pos_x,
        posY=pos_y,
        posZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=0.0,
        length=20.0,
        width=15.0,
        height=12.0,
    )


def _make_region(
    reg_id: str,
    reg_type: RegionType,
    pos_x: float,
    pos_y: float,
    length: float,
    width: float,
    ori_z: float = 0.0,
) -> RegionInfo:
    return RegionInfo(
        id=reg_id,
        type=reg_type,
        posX=pos_x,
        posY=pos_y,
        posZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=ori_z,
        length=length,
        width=width,
    )


def _make_vehicle(
    veh_id: int,
    pos_x: float,
    pos_y: float,
    length: float = 4.5,
    width: float = 1.9,
    ori_z: float = 0.0,
    extra_info: str | None = None,
) -> ObstacleInfo:
    return ObstacleInfo(
        id=veh_id,
        type=ObstacleType.CAR,
        posX=pos_x,
        posY=pos_y,
        posZ=0.0,
        velX=0.0,
        velY=0.0,
        velZ=0.0,
        oriX=0.0,
        oriY=0.0,
        oriZ=ori_z,
        length=length,
        width=width,
        height=1.5,
        RedundantValue=extra_info,
    )


class TestInstructionSplitter(unittest.TestCase):
    """Tests for Table 11 Chinese instruction semantic splitting and building matching."""

    def test_table11_reference_examples(self) -> None:
        cases = [
            (
                "在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h",
                "在 100 秒内",
                "锦汇华庭 B 栋一单元门口",
                "到达，并且全程不得超过 30km/h",
                100.0,
                30.0,
                False,
                False,
            ),
            (
                "限时 100 秒内抵达锦汇华庭 B 栋一单元门口，行驶全程时速小于等于 30km/h",
                "限时 100 秒内",
                "锦汇华庭 B 栋一单元门口",
                "抵达，行驶全程时速小于等于 30km/h",
                100.0,
                30.0,
                False,
                False,
            ),
            (
                "100 秒内去到仁安综合医院门诊门口停车，并且全程不得超过 30km/h",
                "100 秒内",
                "仁安综合医院门诊门口",
                "去到并停车，并且全程不得超过 30km/h",
                100.0,
                30.0,
                False,
                True,
            ),
            (
                "100 秒内找到空的停车位停车，并且全程不得超过 30km/h",
                "100 秒内",
                "空的停车位",
                "找到并停车，并且全程不得超过 30km/h",
                100.0,
                30.0,
                True,
                True,
            ),
        ]

        for (
            raw_text,
            exp_time,
            exp_loc,
            exp_action,
            exp_time_s,
            exp_speed,
            exp_empty_slot,
            exp_parking,
        ) in cases:
            with self.subTest(raw_text=raw_text):
                parsed = parse_navigation_instruction(raw_text)
                self.assertEqual(parsed.ocr_text, raw_text)

                sim_time = normalized_levenshtein_similarity(parsed.time_phrase, exp_time)
                sim_loc = normalized_levenshtein_similarity(parsed.location_phrase, exp_loc)
                sim_act = normalized_levenshtein_similarity(parsed.action_phrase, exp_action)

                self.assertGreaterEqual(
                    sim_time, 0.90, f"time_phrase mismatch: {parsed.time_phrase!r} vs {exp_time!r}"
                )
                self.assertGreaterEqual(
                    sim_loc, 0.90, f"location_phrase mismatch: {parsed.location_phrase!r} vs {exp_loc!r}"
                )
                self.assertGreaterEqual(
                    sim_act, 0.90, f"action_phrase mismatch: {parsed.action_phrase!r} vs {exp_action!r}"
                )

                self.assertEqual(parsed.time_limit_s, exp_time_s)
                self.assertAlmostEqual(parsed.speed_limit_kmh, exp_speed, places=2)
                self.assertEqual(parsed.requires_empty_slot, exp_empty_slot)
                self.assertEqual(parsed.requires_parking, exp_parking)

                vla_out = parsed.to_vla_text_output()
                self.assertIsInstance(vla_out, VLATextOutput)
                self.assertEqual(vla_out.ocr_text, raw_text)
                self.assertEqual(vla_out.time_phrase, parsed.time_phrase)
                self.assertEqual(vla_out.location_phrase, parsed.location_phrase)
                self.assertEqual(vla_out.action_phrase, parsed.action_phrase)

    def test_match_building_fuzzy(self) -> None:
        buildings = [
            _make_building("b1", "锦汇华庭B栋一单元", 10.0, 20.0),
            _make_building("b2", "仁安综合医院门诊楼", 50.0, 80.0),
            _make_building("b3", "阳光商业广场", -30.0, 15.0),
        ]

        matched, score = match_building("锦汇华庭 B 栋一单元门口", buildings)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "b1")
        self.assertGreaterEqual(score, 0.85)

        matched2, score2 = match_building("仁安综合医院门诊门口", buildings)
        self.assertIsNotNone(matched2)
        assert matched2 is not None
        self.assertEqual(matched2.id, "b2")
        self.assertGreaterEqual(score2, 0.70)


class TestOCRAndStickers(unittest.TestCase):
    """End-to-end tests for RapidOCR, reading-order sorting, stabilization, and sticker IDs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ocr = SignboardOCR(min_score=0.4, enhance_contrast=False)

    def test_reading_order_sort_and_stabilizer(self) -> None:
        detections = [
            OCRDetection(box=((100, 60), (200, 60), (200, 90), (100, 90)), text="第二行右", score=0.95),
            OCRDetection(box=((10, 10), (90, 10), (90, 40), (10, 40)), text="第一行左", score=0.95),
            OCRDetection(box=((10, 62), (90, 62), (90, 92), (10, 92)), text="第二行左", score=0.95),
            OCRDetection(box=((100, 12), (200, 12), (200, 42), (100, 42)), text="第一行右", score=0.95),
        ]
        grouped = sort_ocr_detections(detections)
        self.assertEqual(len(grouped), 2)
        self.assertEqual([d.text for d in grouped[0]], ["第一行左", "第一行右"])
        self.assertEqual([d.text for d in grouped[1]], ["第二行左", "第二行右"])

        stabilizer = OCRStabilizer(window_size=5, min_votes=3)
        self.assertIsNone(stabilizer.update("限时100秒内到达A栋"))
        self.assertIsNone(stabilizer.update("限时100秒内到达B栋"))
        self.assertIsNone(stabilizer.update("限时100秒内到达A栋"))
        stable = stabilizer.update("限时100秒内到达A栋")
        self.assertEqual(stable, "限时100秒内到达A栋")
        self.assertTrue(stabilizer.is_stable)

    def test_rapidocr_end_to_end_synthetic_sticker_ids(self) -> None:
        # Render a clean synthetic signboard/sticker image with OpenCV.
        img = np.full((240, 520, 3), 255, dtype=np.uint8)
        cv2.putText(
            img,
            "A102",
            (40, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.2,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "B05",
            (300, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.2,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )

        stickers = extract_sticker_ids(img, ocr=self.ocr, min_score=0.4)
        self.assertIn("A102", stickers, f"Expected 'A102' in {stickers}")
        self.assertIn("B05", stickers, f"Expected 'B05' in {stickers}")


class TestColorBadgeAndRules(unittest.TestCase):
    """Tests for HSV color badge classifier and function-zone rule parser."""

    def test_classify_color_badge_bgr(self) -> None:
        color_bgr_samples = {
            "blue": (230, 50, 20),
            "red": (20, 30, 230),
            "green": (30, 210, 40),
            "yellow": (20, 225, 235),
        }

        for expected_color, bgr in color_bgr_samples.items():
            with self.subTest(expected_color=expected_color):
                # Neutral gray vehicle hood with a centered colored badge.
                img = np.full((160, 160, 3), 180, dtype=np.uint8)
                cv2.rectangle(img, (40, 40), (120, 120), bgr, thickness=-1)
                res = classify_color_badge(img)
                self.assertEqual(res.color, expected_color)
                self.assertGreaterEqual(res.confidence, 0.85)

    def test_parse_function_zone_rule(self) -> None:
        rule_color = parse_function_zone_rule("本区域仅允许贴蓝色标识的车辆停放。")
        self.assertEqual(rule_color.mode, "allow_only")
        self.assertEqual(rule_color.feature_type, "color")
        self.assertEqual(rule_color.target_value, "blue")
        self.assertFalse(is_function_zone_violation(rule_color, vehicle_color="blue"))
        self.assertTrue(is_function_zone_violation(rule_color, vehicle_color="red"))

        rule_vehicle = parse_function_zone_rule("三轮车不得停入本区域。")
        self.assertEqual(rule_vehicle.mode, "forbid")
        self.assertEqual(rule_vehicle.feature_type, "vehicle_type")
        self.assertEqual(rule_vehicle.target_value, "tricycle")
        self.assertTrue(is_function_zone_violation(rule_vehicle, vehicle_type="tricycle"))
        self.assertFalse(is_function_zone_violation(rule_vehicle, vehicle_type="car"))


class TestParkingViolationGeometry(unittest.TestCase):
    """Tests for 2D OBB parking compliance geometry."""

    def test_check_parking_violations_obb(self) -> None:
        regions = [
            _make_region("slot_1", RegionType.NORMAL_PARKING, pos_x=0.0, pos_y=0.0, length=6.0, width=3.0, ori_z=0.0),
            _make_region("slot_2", RegionType.NORMAL_PARKING, pos_x=10.0, pos_y=0.0, length=6.0, width=3.0, ori_z=45.0),
            _make_region("no_park_1", RegionType.RESTRICTED_PARKING, pos_x=20.0, pos_y=0.0, length=6.0, width=3.0, ori_z=0.0),
        ]

        # 1. Legally parked inside slot_1 (aligned)
        veh_legal_1 = _make_vehicle(1, pos_x=0.0, pos_y=0.0, length=4.5, width=1.9, ori_z=0.0, extra_info="A01")
        # 2. Legally parked inside rotated slot_2
        veh_legal_2 = _make_vehicle(2, pos_x=10.0, pos_y=0.0, length=4.5, width=1.9, ori_z=45.0, extra_info="A02")
        # 3. Slightly over the line of slot_1 (center shifted by 1.0m in y -> edge at 1.0 + 0.95 = 1.95 > 1.5)
        veh_over_line = _make_vehicle(3, pos_x=0.0, pos_y=1.0, length=4.5, width=1.9, ori_z=0.0, extra_info="A03")
        # 4. Inside restricted parking zone
        veh_restricted = _make_vehicle(4, pos_x=20.0, pos_y=0.0, length=4.5, width=1.9, ori_z=0.0, extra_info="A04")
        # 5. Corner clipping restricted parking zone (no_park_1 spans x=[17,23], y=[-1.5,1.5])
        veh_clip_restricted = _make_vehicle(5, pos_x=15.0, pos_y=0.0, length=4.5, width=1.9, ori_z=0.0, extra_info="A05")

        violations = check_parking_violations(
            [veh_legal_1, veh_legal_2, veh_over_line, veh_restricted, veh_clip_restricted],
            regions,
        )

        by_id = {v.vehicle_id: v for v in violations}
        self.assertNotIn(1, by_id)
        self.assertNotIn(2, by_id)

        self.assertIn(3, by_id)
        self.assertEqual(by_id[3].reason, "out_of_parking_bounds")
        self.assertEqual(by_id[3].sticker_id, "A03")

        self.assertIn(4, by_id)
        self.assertEqual(by_id[4].reason, "restricted_parking")
        self.assertEqual(by_id[4].region_id, "no_park_1")

        self.assertIn(5, by_id)
        self.assertEqual(by_id[5].reason, "restricted_parking")
        self.assertEqual(by_id[5].region_id, "no_park_1")


class TestAsyncOCRAndRealRuleSemantics(unittest.TestCase):
    """Tests for non-blocking AsyncOCRWorker, max_side downscaling, and compound Task 3 rules."""

    def test_async_ocr_worker_non_blocking_latest_overwrite_and_reset(self) -> None:
        worker = AsyncOCRWorker(sync_mode=False, name="TestAsyncOCR")
        try:
            executed: list[int] = []

            def _slow_job(val: int) -> int:
                time.sleep(0.06)
                executed.append(val)
                return val

            t0 = time.perf_counter()
            worker.submit(lambda: _slow_job(1))
            time.sleep(0.01)  # let job 1 start
            # Overwrite pending slot multiple times -> only latest pending (4) should run after 1!
            worker.submit(lambda: _slow_job(2))
            worker.submit(lambda: _slow_job(3))
            worker.submit(lambda: _slow_job(4))
            submit_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(submit_ms, 30.0, f"Async submit blocked unexpectedly: {submit_ms:.1f}ms")

            collected: list[int] = []
            deadline = time.perf_counter() + 1.0
            while time.perf_counter() < deadline and 4 not in collected:
                collected.extend(worker.poll())
                time.sleep(0.01)

            self.assertIn(4, collected)
            self.assertNotIn(2, executed, "Stale pending job 2 should have been overwritten")
            self.assertNotIn(3, executed, "Stale pending job 3 should have been overwritten")

            # Reset must discard stale in-flight result
            worker.submit(lambda: _slow_job(99))
            time.sleep(0.01)
            worker.reset()
            time.sleep(0.08)
            self.assertEqual(worker.poll(), [], "Post-reset stale in-flight result must be discarded")
        finally:
            worker.stop()

    def test_preprocess_frame_max_side_downscale(self) -> None:
        big = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        out = SignboardOCR.preprocess_frame(big, input_format="bgr", enhance_contrast=False, max_side=960)
        self.assertLessEqual(max(out.shape[0], out.shape[1]), 960)
        self.assertEqual(out.shape[1], 960)
        self.assertEqual(out.shape[0], 540)

    def test_real_task3_compound_rules_blue_sedan_and_tricycle(self) -> None:
        # Both newline-separated and single-line colon-less real MetaCar formats
        for raw in ("R01不允许蓝色小轿车\nR02禁止三轮车", "R01不允许蓝色小轿车 R02禁止三轮车"):
            rules = parse_function_zone_rules(raw)
            self.assertEqual(len(rules), 2, f"Failed splitting {raw!r} -> {rules}")
            r1, r2 = rules
            self.assertEqual(r1.rule_code, "R01")
            self.assertEqual(r1.mode, "forbid")
            self.assertEqual(r1.feature_type, "color")
            self.assertEqual(r1.target_value, "blue")
            self.assertEqual(r1.secondary_vehicle_type, "car")

            self.assertEqual(r2.rule_code, "R02")
            self.assertEqual(r2.mode, "forbid")
            self.assertEqual(r2.feature_type, "vehicle_type")
            self.assertEqual(r2.target_value, "tricycle")

            # Blue sedan violates R01, complies with R02
            self.assertTrue(is_function_zone_violation(r1, vehicle_color="blue", vehicle_type="sedan"))
            self.assertFalse(is_function_zone_violation(r2, vehicle_color="blue", vehicle_type="sedan"))

            # Red sedan complies with both
            self.assertFalse(is_function_zone_violation(r1, vehicle_color="red", vehicle_type="sedan"))
            self.assertFalse(is_function_zone_violation(r2, vehicle_color="red", vehicle_type="sedan"))

            # Blue tricycle violates R02, must NOT false-positive R01 ("蓝色小轿车")!
            self.assertFalse(is_function_zone_violation(r1, vehicle_color="blue", vehicle_type="tricycle"))
            self.assertTrue(is_function_zone_violation(r2, vehicle_color="blue", vehicle_type="tricycle"))

        # Single non-R01 rule without colon preserves exact code R02
        single_r2 = parse_function_zone_rules("R02禁止三轮车")
        self.assertEqual(len(single_r2), 1)
        self.assertEqual(single_r2[0].rule_code, "R02")

        # Compact tricycle dimensions beat noisy visual/CAR prior
        fused_tri, _ = fuse_vehicle_type("suv", 0.75, ObstacleType.CAR, length_m=2.8, width_m=1.3, height_m=1.6)
        self.assertEqual(fused_tri, "tricycle")


if __name__ == "__main__":
    unittest.main()
