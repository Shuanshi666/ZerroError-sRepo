"""Comprehensive stress tests and benchmarks for lightweight OpenCV vision models and OCR."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

_CODE_DIR = str(Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenes.vla.train_vision_model import (
    generate_color_badge_sample,
    generate_vehicle_type_sample,
)
from scenes.vla.vla_perception import (
    COLOR_BADGE_CLASSES,
    VEHICLE_TYPE_CLASSES,
    LightweightVisionClassifier,
    SignboardOCR,
    is_function_zone_violation,
    match_building,
    parse_function_zone_rule,
    parse_navigation_instruction,
)

_MODELS_DIR = Path(__file__).resolve().parents[1] / "code" / "scenes" / "vla" / "models"


def _find_chinese_font(font_size: int = 34) -> ImageFont.FreeTypeFont | None:
    candidates = (
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    )
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), font_size)
            except OSError:
                continue
    return None


def _render_degraded_signboard(
    lines: list[str],
    font: ImageFont.FreeTypeFont,
    angle_deg: float = 0.0,
    low_contrast: bool = False,
    noise_sigma: float = 0.0,
    blur_ksize: int = 0,
    seed: int = 123,
) -> np.ndarray:
    """Render a synthetic Chinese signboard image with realistic camera degradations."""
    w, h = 920, 220
    bg_val = 210 if low_contrast else 245
    fg_val = 95 if low_contrast else 18
    pil_img = Image.new("RGB", (w, h), color=(bg_val, bg_val, bg_val))
    draw = ImageDraw.Draw(pil_img)

    # Outer signboard border
    draw.rectangle([10, 10, w - 11, h - 11], outline=(fg_val, fg_val, fg_val), width=4)

    y = 42
    for line in lines:
        draw.text((38, y), line, fill=(fg_val, fg_val, fg_val), font=font)
        y += 66

    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if abs(angle_deg) > 1e-3:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
        bgr = cv2.warpAffine(bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if blur_ksize >= 3:
        bgr = cv2.GaussianBlur(bgr, (blur_ksize, blur_ksize), 0.7)

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_sigma, size=bgr.shape).astype(np.float32)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return bgr


class TestLightweightVisionModels(unittest.TestCase):
    """Accuracy, latency, artifact integrity, and fallback tests for trained XML models."""

    @classmethod
    def setUpClass(cls) -> None:
        t0 = time.perf_counter()
        cls.clf = LightweightVisionClassifier(models_dir=_MODELS_DIR)
        cls.load_ms = (time.perf_counter() - t0) * 1000.0

    def test_model_artifacts_exist_and_load_fast(self) -> None:
        for name in (
            "color_badge_model.xml",
            "color_badge_meta.json",
            "vehicle_type_model.xml",
            "vehicle_type_meta.json",
        ):
            path = _MODELS_DIR / name
            self.assertTrue(path.is_file(), f"Missing model artifact: {path}")
            self.assertGreater(path.stat().st_size, 100, f"Artifact unexpectedly small: {path}")

        self.assertTrue(self.clf.has_color_model)
        self.assertTrue(self.clf.has_vehicle_model)
        self.assertLess(self.load_ms, 500.0, f"Model load too slow: {self.load_ms:.1f} ms")

        color_meta = json.loads((_MODELS_DIR / "color_badge_meta.json").read_text(encoding="utf-8"))
        vehicle_meta = json.loads((_MODELS_DIR / "vehicle_type_meta.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(color_meta["val_accuracy"], 0.92)
        self.assertGreaterEqual(vehicle_meta["val_accuracy"], 0.92)

    def test_color_badge_heldout_accuracy_and_latency(self) -> None:
        rng = np.random.default_rng(20261209)
        samples: list[tuple[str, np.ndarray]] = []
        for cls_name in COLOR_BADGE_CLASSES:
            for _ in range(30):
                samples.append((cls_name, generate_color_badge_sample(cls_name, rng)))

        correct = 0
        per_class_correct: dict[str, int] = {c: 0 for c in COLOR_BADGE_CLASSES}
        t0 = time.perf_counter()
        for expected, crop in samples:
            pred, conf = self.clf.predict_color_badge(crop)
            self.assertIn(pred, COLOR_BADGE_CLASSES)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
            if pred == expected:
                correct += 1
                per_class_correct[expected] += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        acc = correct / len(samples)
        avg_ms = elapsed_ms / len(samples)
        self.assertGreaterEqual(acc, 0.92, f"Color badge held-out accuracy too low: {acc:.4f}")
        self.assertLess(avg_ms, 5.0, f"Color badge inference too slow: {avg_ms:.3f} ms/crop")
        for cls_name, cnt in per_class_correct.items():
            self.assertGreaterEqual(
                cnt / 30.0,
                0.85,
                f"Low per-class color accuracy for {cls_name}: {cnt}/30",
            )

    def test_vehicle_type_heldout_accuracy_and_latency(self) -> None:
        rng = np.random.default_rng(20261210)
        samples: list[tuple[str, np.ndarray]] = []
        for cls_name in VEHICLE_TYPE_CLASSES:
            for _ in range(30):
                samples.append((cls_name, generate_vehicle_type_sample(cls_name, rng)))

        correct = 0
        per_class_correct: dict[str, int] = {c: 0 for c in VEHICLE_TYPE_CLASSES}
        t0 = time.perf_counter()
        for expected, crop in samples:
            pred, conf = self.clf.predict_vehicle_type(crop)
            self.assertIn(pred, VEHICLE_TYPE_CLASSES)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
            if pred == expected:
                correct += 1
                per_class_correct[expected] += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        acc = correct / len(samples)
        avg_ms = elapsed_ms / len(samples)
        self.assertGreaterEqual(acc, 0.92, f"Vehicle type held-out accuracy too low: {acc:.4f}")
        self.assertLess(avg_ms, 5.0, f"Vehicle type inference too slow: {avg_ms:.3f} ms/crop")
        for cls_name, cnt in per_class_correct.items():
            self.assertGreaterEqual(
                cnt / 30.0,
                0.85,
                f"Low per-class vehicle accuracy for {cls_name}: {cnt}/30",
            )

    def test_graceful_fallback_when_models_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            fallback_clf = LightweightVisionClassifier(models_dir=tmp_dir)
            self.assertFalse(fallback_clf.has_color_model)
            self.assertFalse(fallback_clf.has_vehicle_model)

            blue_img = np.full((120, 120, 3), 160, dtype=np.uint8)
            cv2.rectangle(blue_img, (30, 30), (90, 90), (235, 50, 20), -1)
            color, conf = fallback_clf.predict_color_badge(blue_img)
            self.assertEqual(color, "blue")
            self.assertGreater(conf, 0.5)

            narrow_crop = np.full((100, 105, 3), 120, dtype=np.uint8)
            vtype, vconf = fallback_clf.predict_vehicle_type(narrow_crop)
            self.assertEqual(vtype, "tricycle")
            self.assertGreater(vconf, 0.0)

    def test_function_zone_rule_integration(self) -> None:
        rng = np.random.default_rng(777)

        rule_no_tricycle = parse_function_zone_rule("三轮车不得停入本区域。")
        tricycle_crop = generate_vehicle_type_sample("tricycle", rng)
        sedan_crop = generate_vehicle_type_sample("sedan", rng)
        pred_tri, _ = self.clf.predict_vehicle_type(tricycle_crop)
        pred_sed, _ = self.clf.predict_vehicle_type(sedan_crop)
        self.assertEqual(pred_tri, "tricycle")
        self.assertEqual(pred_sed, "sedan")
        self.assertTrue(is_function_zone_violation(rule_no_tricycle, vehicle_type=pred_tri))
        self.assertFalse(is_function_zone_violation(rule_no_tricycle, vehicle_type=pred_sed))

        rule_blue_only = parse_function_zone_rule("本区域仅允许贴蓝色标识的车辆停放。")
        blue_crop = generate_color_badge_sample("blue", rng)
        red_crop = generate_color_badge_sample("red", rng)
        pred_blue, _ = self.clf.predict_color_badge(blue_crop)
        pred_red, _ = self.clf.predict_color_badge(red_crop)
        self.assertEqual(pred_blue, "blue")
        self.assertEqual(pred_red, "red")
        self.assertFalse(is_function_zone_violation(rule_blue_only, vehicle_color=pred_blue))
        self.assertTrue(is_function_zone_violation(rule_blue_only, vehicle_color=pred_red))


class TestSignboardOCRAndInstructionStress(unittest.TestCase):
    """Stress tests for SignboardOCR on degraded images and 12+ Chinese instruction phrasings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ocr = SignboardOCR(min_score=0.35, enhance_contrast=True)
        cls.font = _find_chinese_font(34)

    def test_fourteen_chinese_instruction_variations(self) -> None:
        cases = [
            # (raw_text, exp_time_s, exp_speed_kmh, exp_empty, exp_park, exp_loc_substr)
            ("在100秒内到达锦汇华庭B栋一单元门口，并且全程不得超过30km/h", 100.0, 30.0, False, False, "锦汇华庭"),
            ("限时80秒内抵达仁安综合医院门诊门口，行驶全程时速小于等于25km/h", 80.0, 25.0, False, False, "仁安综合医院"),
            ("请在120秒以内前往科技园C座正门口停车，限速20公里/小时", 120.0, 20.0, False, True, "科技园C座"),
            ("要求在2分钟内开往阳光商业广场入口处停靠，全程不超过35km/h", 120.0, 35.0, False, True, "阳光商业广场"),
            ("1.5分钟以内驶往中心图书馆大门等待，时速<=15km/h", 90.0, 15.0, False, False, "中心图书馆"),
            ("100秒内找到空的停车位停车，并且全程不得超过30km/h", 100.0, 30.0, True, True, "停车位"),
            ("请在90秒内寻找空闲车位泊车，全程限速20km/h", 90.0, 20.0, True, True, "车位"),
            ("限定60秒内找到空余停车位并停靠，不超过25公里/小时", 60.0, 25.0, True, True, "停车位"),
            ("于150秒内驶向体育馆南门门口停车，全程时速≤40km/h", 150.0, 40.0, False, True, "体育馆南门"),
            ("需在75秒内去到行政办公楼A座，不大于30km/h", 75.0, 30.0, False, False, "行政办公楼A座"),
            ("请于45秒内开到消防通道旁空着的车位驻车", 45.0, 30.0, True, True, "车位"),
            ("限时2分钟到达国际会展中心正门口，全程低于25km/h。", 120.0, 25.0, False, False, "国际会展中心"),
            ("前往明德实验中学东门停车，全程不得超过20公里每小时", None, 20.0, False, True, "明德实验中学"),
            ("在110s内抵达星河写字楼3号楼入口，限速30km/h", 110.0, 30.0, False, False, "星河写字楼"),
        ]

        self.assertGreaterEqual(len(cases), 12)
        for text, exp_time, exp_speed, exp_empty, exp_park, exp_loc_sub in cases:
            with self.subTest(text=text):
                parsed = parse_navigation_instruction(text)
                self.assertEqual(parsed.time_limit_s, exp_time)
                self.assertAlmostEqual(parsed.speed_limit_kmh, exp_speed, places=2)
                self.assertEqual(parsed.requires_empty_slot, exp_empty)
                self.assertEqual(parsed.requires_parking, exp_park)
                self.assertIn(exp_loc_sub, parsed.location_phrase)
                self.assertTrue(bool(parsed.action_phrase))

    def test_signboard_ocr_degraded_chinese_end_to_end(self) -> None:
        if self.font is None:
            self.skipTest("No Chinese TrueType font available on host for synthetic signboard rendering.")

        class _DummyBuilding:
            def __init__(self, bid: str, name: str) -> None:
                self.id = bid
                self.name = name

        buildings = [
            _DummyBuilding("b1", "锦汇华庭B栋一单元"),
            _DummyBuilding("b2", "仁安综合医院门诊楼"),
            _DummyBuilding("b3", "阳光商业广场"),
        ]

        scenarios = [
            (
                "clean_rotated",
                ["在100秒内到达锦汇华庭B栋一单元门口，", "并且全程不得超过30km/h"],
                dict(angle_deg=2.5, low_contrast=False, noise_sigma=4.0, blur_ksize=0, seed=101),
                100.0,
                30.0,
                "b1",
                False,
            ),
            (
                "low_contrast_noisy",
                ["限时90秒内去到仁安综合医院门诊门口停车，", "全程限速25km/h"],
                dict(angle_deg=-2.0, low_contrast=True, noise_sigma=8.0, blur_ksize=3, seed=202),
                90.0,
                25.0,
                "b2",
                False,
            ),
            (
                "empty_slot_noisy",
                ["请在80秒内找到空的停车位停车，", "全程不得超过20km/h"],
                dict(angle_deg=1.8, low_contrast=True, noise_sigma=6.0, blur_ksize=3, seed=303),
                80.0,
                20.0,
                None,
                True,
            ),
        ]

        for name, lines, render_kw, exp_time, exp_speed, exp_bid, exp_empty in scenarios:
            with self.subTest(scenario=name):
                img = _render_degraded_signboard(lines, self.font, **render_kw)
                ocr_res = self.ocr.recognize(img, input_format="bgr", enhance_contrast=True)
                self.assertTrue(len(ocr_res.text) >= 10, f"OCR returned too little text: {ocr_res.text!r}")

                parsed = parse_navigation_instruction(ocr_res.text)
                self.assertEqual(parsed.time_limit_s, exp_time, f"OCR text: {ocr_res.text!r}")
                self.assertAlmostEqual(parsed.speed_limit_kmh, exp_speed, places=1, msg=f"OCR text: {ocr_res.text!r}")
                self.assertEqual(parsed.requires_empty_slot, exp_empty, f"OCR text: {ocr_res.text!r}")

                if exp_bid is not None:
                    matched, score = match_building(parsed.location_phrase, buildings)
                    self.assertIsNotNone(matched, f"Failed building match for {parsed.location_phrase!r}")
                    assert matched is not None
                    self.assertEqual(matched.id, exp_bid)
                    self.assertGreaterEqual(score, 0.65)


if __name__ == "__main__":
    unittest.main()
