"""Reproducible lightweight OpenCV vision model training pipeline for VLA tasks.

Generates diverse synthetic training & validation datasets with realistic camera
augmentations (perspective warp, illumination/color-temperature shifts, shadows,
glare, blur, sensor noise, partial occlusion, background clutter), optionally
blends real simulator crops via ``--real-data-dir``, and trains two fast CPU
OpenCV XML MLP models:

1. ``color_badge_model.xml``: Multi-class (blue, red, green, yellow, white, none)
   using HSV histograms + LAB moments + center-weighted contrast features.
2. ``vehicle_type_model.xml``: Multi-class (tricycle, sedan, suv, truck, bus)
   using pure-OpenCV+NumPy HOG + aspect ratio + contour compactness + wheel-arch
   features.

Usage:
    python code/scenes/vla/train_vision_model.py
    python code/scenes/vla/train_vision_model.py --samples-per-class 300 --real-data-dir path/to/crops
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Callable, Sequence

import cv2
import numpy as np

# Ensure `code/` is importable when invoked as a standalone script.
_CODE_DIR = str(Path(__file__).resolve().parents[2])
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from scenes.vla.vla_perception import (  # noqa: E402
    COLOR_BADGE_CLASSES,
    VEHICLE_TYPE_CLASSES,
    LightweightVisionClassifier,
    _OpenCVXMLMLP,
    extract_color_badge_features,
    extract_vehicle_type_features,
)

_DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "models"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Realistic Camera & Environmental Augmentation Pipeline
# ---------------------------------------------------------------------------


def apply_camera_augmentations(
    image_bgr: np.ndarray,
    rng: np.random.Generator,
    allow_perspective: bool = True,
    max_warp_frac: float = 0.08,
    color_temp_strength: float = 12.0,
) -> np.ndarray:
    """Apply realistic camera/simulator degradations to a BGR crop."""
    img = image_bgr.copy()
    h, w = img.shape[:2]

    # 1. Random perspective warp
    if allow_perspective and rng.random() < 0.75:
        dx = w * max_warp_frac
        dy = h * max_warp_frac
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32) * np.array([dx, dy], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Directional shadow or sunlight glare gradient
    if rng.random() < 0.65:
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(1.0, w - 1)) - 0.5
        yy = (yy / max(1.0, h - 1)) - 0.5
        proj = xx * np.cos(angle) + yy * np.sin(angle)
        proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-6)
        if rng.random() < 0.55:
            # Shadow darkening on one side
            strength = float(rng.uniform(0.20, 0.45))
            gain = 1.0 - strength * proj
            img = np.clip(img.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)
        else:
            # Glare highlight on one side
            glare = float(rng.uniform(15.0, 48.0)) * (proj**2)
            img = np.clip(img.astype(np.float32) + glare[:, :, None], 0, 255).astype(np.uint8)

    # 3. Brightness, contrast, and color-temperature shift
    if rng.random() < 0.85:
        alpha = float(rng.uniform(0.76, 1.25))
        beta = float(rng.uniform(-22.0, 22.0))
        f_img = img.astype(np.float32) * alpha + beta
        if color_temp_strength > 0.0:
            temp = float(rng.uniform(-color_temp_strength, color_temp_strength))
            f_img[:, :, 0] -= temp  # B
            f_img[:, :, 2] += temp  # R
        img = np.clip(f_img, 0, 255).astype(np.uint8)

    # 4. Gaussian blur
    if rng.random() < 0.45:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), float(rng.uniform(0.4, 1.2)))

    # 5. Sensor noise (Gaussian + occasional salt-and-pepper)
    if rng.random() < 0.65:
        sigma = float(rng.uniform(3.0, 12.0))
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.25:
        sp_prob = float(rng.uniform(0.004, 0.018))
        mask = rng.random((h, w))
        img[mask < sp_prob * 0.5] = 0
        img[mask > 1.0 - sp_prob * 0.5] = 255

    # 6. Partial occlusion (small dark/gray bar or corner patch)
    if rng.random() < 0.35:
        occ_w = int(rng.integers(max(4, w // 10), max(6, w // 4)))
        occ_h = int(rng.integers(max(4, h // 10), max(6, h // 4)))
        # Keep occlusion mostly near edges so the target remains identifiable
        edge_choice = int(rng.integers(0, 4))
        if edge_choice == 0:
            ox, oy = int(rng.integers(0, max(1, w - occ_w))), 0
        elif edge_choice == 1:
            ox, oy = int(rng.integers(0, max(1, w - occ_w))), max(0, h - occ_h)
        elif edge_choice == 2:
            ox, oy = 0, int(rng.integers(0, max(1, h - occ_h)))
        else:
            ox, oy = max(0, w - occ_w), int(rng.integers(0, max(1, h - occ_h)))
        occ_val = int(rng.integers(25, 110))
        img[oy : oy + occ_h, ox : ox + occ_w] = (occ_val, occ_val, occ_val)

    return img


# ---------------------------------------------------------------------------
# Synthetic Dataset Generators
# ---------------------------------------------------------------------------


def _make_hood_background(h: int, w: int, rng: np.random.Generator, avoid_bright_white: bool = False) -> np.ndarray:
    """Render a realistic vehicle hood/panel background with subtle metallic paint, texture and clutter."""
    if avoid_bright_white:
        base_v = int(rng.integers(40, 150))
    else:
        base_v = int(rng.integers(40, 195))
    # Realistic neutral automotive paints (silver/gray/black/white/charcoal/warm metallic)
    if rng.random() < 0.25:
        tint = rng.integers(-16, 17, size=3)
    else:
        tint = rng.integers(-10, 11, size=3)
    base_bgr = np.clip(np.array([base_v, base_v, base_v]) + tint, 22, 222).astype(np.uint8)
    img = np.full((h, w, 3), base_bgr, dtype=np.uint8)

    # Subtle panel gradient / specular reflection
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    grad = yy * float(rng.uniform(-22.0, 22.0))
    img = np.clip(img.astype(np.float32) + grad[:, :, None], 0, 255).astype(np.uint8)

    # Optional subtle hood seam / background line clutter near borders
    if rng.random() < 0.60:
        n_lines = int(rng.integers(1, 4))
        for _ in range(n_lines):
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            line_v = int(np.clip(base_v + int(rng.integers(-38, 38)), 18, 215))
            cv2.line(img, p1, p2, (line_v, line_v, line_v), thickness=int(rng.integers(1, 3)), lineType=cv2.LINE_AA)

    return img


def generate_color_badge_sample(label: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a realistic vehicle badge crop for one of COLOR_BADGE_CLASSES."""
    size = int(rng.integers(80, 148))
    h = size
    w = int(size * float(rng.uniform(0.88, 1.15)))

    # For white badges, ensure the surrounding hood is darker/medium so the badge is visible.
    img = _make_hood_background(h, w, rng, avoid_bright_white=(label == "white"))

    if label != "none":
        # Pick realistic HSV color and convert to BGR
        if label == "blue":
            hue = int(rng.integers(98, 132))
            sat = int(rng.integers(135, 255))
            val = int(rng.integers(110, 250))
        elif label == "red":
            hue = int(rng.integers(0, 9)) if rng.random() < 0.5 else int(rng.integers(170, 180))
            sat = int(rng.integers(140, 255))
            val = int(rng.integers(115, 250))
        elif label == "green":
            hue = int(rng.integers(42, 82))
            sat = int(rng.integers(120, 255))
            val = int(rng.integers(100, 240))
        elif label == "yellow":
            hue = int(rng.integers(19, 34))
            sat = int(rng.integers(140, 255))
            val = int(rng.integers(150, 255))
        elif label == "white":
            hue = int(rng.integers(0, 180))
            sat = int(rng.integers(0, 26))
            val = int(rng.integers(222, 255))
        else:
            raise ValueError(f"Unknown color badge label: {label}")

        swatch = np.array([[[hue, sat, val]]], dtype=np.uint8)
        bgr_tuple = tuple(int(c) for c in cv2.cvtColor(swatch, cv2.COLOR_HSV2BGR)[0, 0])

        # Badge geometry: cover BOTH distant off-center badges (5..20m) AND close-up tight-fill crops (75..100% fill)!
        if label != "white" and rng.random() < 0.22:
            cx, cy = w // 2, h // 2
            bw = int(w * float(rng.uniform(0.78, 1.04)))
            bh = int(h * float(rng.uniform(0.78, 1.04)))
            shape_kind = "rect"
        else:
            cx = int(w * float(rng.uniform(0.36, 0.64)))
            cy = int(h * float(rng.uniform(0.36, 0.64)))
            bw = int(w * float(rng.uniform(0.24, 0.64)))
            bh = int(h * float(rng.uniform(0.24, 0.64)))
            shape_kind = str(rng.choice(["rect", "circle", "poly"]))
        if shape_kind == "rect":
            x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
            x2, y2 = min(w, cx + bw // 2), min(h, cy + bh // 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), bgr_tuple, thickness=-1)
            if bw < int(w * 0.92) and rng.random() < 0.45:
                border_c = (40, 40, 40) if label == "white" else (235, 235, 235)
                cv2.rectangle(img, (x1, y1), (x2, y2), border_c, thickness=2, lineType=cv2.LINE_AA)
        elif shape_kind == "circle":
            rad = max(10, min(bw, bh) // 2)
            cv2.circle(img, (cx, cy), rad, bgr_tuple, thickness=-1, lineType=cv2.LINE_AA)
            if rng.random() < 0.45:
                border_c = (40, 40, 40) if label == "white" else (235, 235, 235)
                cv2.circle(img, (cx, cy), rad, border_c, thickness=2, lineType=cv2.LINE_AA)
        else:
            pts = np.array(
                [
                    [cx - bw // 2, cy - bh // 2],
                    [cx + bw // 2, cy - int(bh * 0.44)],
                    [cx + int(bw * 0.46), cy + bh // 2],
                    [cx - int(bw * 0.46), cy + int(bh * 0.45)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [pts], bgr_tuple, lineType=cv2.LINE_AA)

        # Optionally imprint alphanumeric sticker ID text inside the badge (compact or hyphenated like C-02)
        if rng.random() < 0.45:
            sep = "-" if rng.random() < 0.5 else ""
            code = f"{chr(int(rng.integers(65, 72)))}{sep}{int(rng.integers(1, 99)):02d}"
            txt_c = (25, 25, 25) if label in ("white", "yellow") else (245, 245, 245)
            scale = float(rng.uniform(0.45, 0.75))
            cv2.putText(
                img,
                code,
                (max(4, cx - bw // 3), min(h - 4, cy + bh // 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                txt_c,
                1,
                cv2.LINE_AA,
            )
    else:
        # "none": add realistic non-badge hood reflections, small decals/vents, or asphalt clutter
        if rng.random() < 0.50:
            vent_v = int(rng.integers(35, 95))
            vx1, vy1 = int(w * 0.25), int(h * 0.70)
            vx2, vy2 = int(w * 0.75), int(h * 0.85)
            cv2.rectangle(img, (vx1, vy1), (vx2, vy2), (vent_v, vent_v, vent_v), thickness=-1)

    return apply_camera_augmentations(
        img,
        rng,
        allow_perspective=True,
        max_warp_frac=0.07,
        color_temp_strength=10.0,
    )


def _make_road_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Render a cluttered outdoor road/parking-lot background for a vehicle crop."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * float(rng.uniform(0.28, 0.48)))

    # Upper background: sky / building facade / foliage
    sky_b = int(rng.integers(150, 235))
    sky_g = int(rng.integers(145, 225))
    sky_r = int(rng.integers(135, 215))
    img[:horizon, :] = (sky_b, sky_g, sky_r)

    # Background building blocks or poles
    if rng.random() < 0.70:
        for _ in range(int(rng.integers(1, 4))):
            bx1 = int(rng.integers(0, max(1, w - 10)))
            bw = int(rng.integers(max(8, w // 8), max(12, w // 3)))
            by1 = int(rng.integers(0, max(1, horizon - 4)))
            bv = int(rng.integers(95, 180))
            cv2.rectangle(img, (bx1, by1), (min(w - 1, bx1 + bw), horizon), (bv, bv, bv), -1)

    # Lower background: asphalt road
    road_v = int(rng.integers(68, 128))
    img[horizon:, :] = (road_v, road_v, road_v)

    # Asphalt speckle texture
    speck = rng.integers(-12, 13, size=(h - horizon, w, 1))
    img[horizon:, :] = np.clip(img[horizon:, :].astype(np.int16) + speck, 0, 255).astype(np.uint8)

    # Optional parking line or curb
    if rng.random() < 0.50:
        ly = int(rng.integers(max(horizon + 2, int(h * 0.78)), max(horizon + 3, h - 2)))
        line_c = (210, 210, 210) if rng.random() < 0.7 else (60, 195, 215)
        cv2.line(img, (0, ly), (w - 1, ly), line_c, thickness=int(rng.integers(1, 3)), lineType=cv2.LINE_AA)

    return img


def _random_vehicle_paint(rng: np.random.Generator) -> tuple[int, int, int]:
    """Pick a realistic vehicle body BGR paint color."""
    palette = [
        (225, 225, 225),  # white
        (185, 185, 190),  # silver
        (110, 110, 115),  # gray
        (45, 45, 50),  # black
        (175, 95, 45),  # blue
        (50, 55, 185),  # red
        (45, 165, 210),  # yellow/amber
        (65, 130, 65),  # green
        (140, 155, 170),  # champagne
    ]
    base = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.int16)
    jitter = rng.integers(-20, 21, size=3)
    c = np.clip(base + jitter, 25, 245)
    return int(c[0]), int(c[1]), int(c[2])


def _shade_color(bgr: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(c * factor, 0, 255)) for c in bgr)  # type: ignore[return-value]


def _draw_wheel(img: np.ndarray, cx: int, cy: int, rad: int) -> None:
    rad = max(3, rad)
    cv2.circle(img, (cx, cy), rad, (28, 28, 30), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(2, int(rad * 0.55)), (145, 148, 152), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(1, int(rad * 0.22)), (65, 65, 70), thickness=-1, lineType=cv2.LINE_AA)


def generate_vehicle_type_sample(label: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a realistic cluttered vehicle crop for one of VEHICLE_TYPE_CLASSES."""
    base_h = int(rng.integers(68, 116))
    if label == "tricycle":
        ar = float(rng.uniform(1.00, 1.48))
    elif label == "sedan":
        ar = float(rng.uniform(1.85, 2.45))
    elif label == "suv":
        ar = float(rng.uniform(1.58, 2.12))
    elif label == "truck":
        ar = float(rng.uniform(1.95, 2.65))
    elif label == "bus":
        ar = float(rng.uniform(2.55, 3.40))
    else:
        raise ValueError(f"Unknown vehicle type label: {label}")

    h = base_h
    w = max(56, int(round(h * ar)))
    img = _make_road_background(h, w, rng)

    paint = _random_vehicle_paint(rng)
    dark_paint = _shade_color(paint, 0.72)
    glass_c = (78, 65, 58)
    outline_c = (35, 35, 38)

    # Margins inside the crop
    mx = int(w * float(rng.uniform(0.06, 0.13)))
    my_top = int(h * float(rng.uniform(0.10, 0.18)))
    my_bot = int(h * float(rng.uniform(0.08, 0.14)))
    vx1, vx2 = mx, w - mx
    vy1, vy2 = my_top, h - my_bot
    vw = max(20, vx2 - vx1)
    vh = max(20, vy2 - vy1)

    # Ground shadow under vehicle
    cv2.ellipse(
        img,
        (vx1 + vw // 2, vy2),
        (int(vw * 0.46), max(3, int(vh * 0.08))),
        0,
        0,
        360,
        (38, 38, 40),
        -1,
    )

    if label == "tricycle":
        # Open/semi-enclosed front handlebar + compact rear cargo bed + small exposed wheels
        wheel_r = max(4, int(vh * float(rng.uniform(0.13, 0.17))))
        wheel_y = vy2 - wheel_r
        # Rear cargo box (right 58% of vehicle)
        box_x1 = vx1 + int(vw * 0.36)
        box_x2 = vx2 - int(vw * 0.04)
        box_y1 = vy1 + int(vh * 0.24)
        box_y2 = wheel_y - int(vh * 0.04)
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), paint, -1)
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), outline_c, 1, cv2.LINE_AA)
        # Optional canopy frame over rear cargo
        if rng.random() < 0.60:
            canopy_pts = np.array(
                [
                    [box_x1, box_y1],
                    [box_x1 + int(vw * 0.06), vy1 + int(vh * 0.04)],
                    [box_x2 - int(vw * 0.04), vy1 + int(vh * 0.04)],
                    [box_x2, box_y1],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [canopy_pts], dark_paint, lineType=cv2.LINE_AA)
            # Open side window gap
            cv2.rectangle(
                img,
                (box_x1 + int(vw * 0.08), vy1 + int(vh * 0.09)),
                (box_x2 - int(vw * 0.08), box_y1 - 2),
                glass_c,
                -1,
            )
        # Front handlebar / fairing / seat (left 38%)
        front_x = vx1 + int(vw * 0.14)
        seat_x = vx1 + int(vw * 0.34)
        # Chassis bar
        cv2.line(
            img,
            (front_x, wheel_y),
            (box_x1 + 4, box_y2),
            dark_paint,
            thickness=max(3, vh // 14),
            lineType=cv2.LINE_AA,
        )
        # Front fork & handlebar post
        cv2.line(
            img,
            (front_x, wheel_y),
            (front_x + int(vw * 0.08), vy1 + int(vh * 0.22)),
            outline_c,
            thickness=max(2, vh // 18),
            lineType=cv2.LINE_AA,
        )
        # Front shield / headlight
        cv2.rectangle(
            img,
            (front_x - int(vw * 0.04), vy1 + int(vh * 0.28)),
            (front_x + int(vw * 0.10), vy1 + int(vh * 0.62)),
            paint,
            -1,
        )
        # Driver seat
        cv2.rectangle(
            img,
            (seat_x - int(vw * 0.10), vy1 + int(vh * 0.45)),
            (seat_x, vy1 + int(vh * 0.58)),
            (40, 40, 45),
            -1,
        )
        # 3-wheel cue: single front wheel + visible rear twin-axle offset
        _draw_wheel(img, front_x, wheel_y, wheel_r)
        _draw_wheel(img, box_x2 - int(vw * 0.18), wheel_y - 2, max(3, int(wheel_r * 0.88)))
        _draw_wheel(img, box_x2 - int(vw * 0.11), wheel_y, wheel_r)

    elif label == "sedan":
        # Classic 3-box silhouette: hood + sloping greenhouse + distinct trunk
        wheel_r = max(5, int(vh * float(rng.uniform(0.16, 0.20))))
        wheel_y = vy2 - wheel_r
        belt_y = vy1 + int(vh * 0.44)
        body_bot = wheel_y + int(wheel_r * 0.15)
        # Lower body (hood + cabin base + trunk)
        lower_pts = np.array(
            [
                [vx1 + int(vw * 0.02), belt_y + int(vh * 0.08)],
                [vx1 + int(vw * 0.24), belt_y],
                [vx2 - int(vw * 0.18), belt_y],
                [vx2 - int(vw * 0.02), belt_y + int(vh * 0.06)],
                [vx2, body_bot],
                [vx1, body_bot],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [lower_pts], paint, lineType=cv2.LINE_AA)
        # Upper greenhouse (sloping front & rear pillars, distinct trunk behind)
        roof_pts = np.array(
            [
                [vx1 + int(vw * 0.25), belt_y + 2],
                [vx1 + int(vw * 0.39), vy1 + int(vh * 0.08)],
                [vx2 - int(vw * 0.32), vy1 + int(vh * 0.08)],
                [vx2 - int(vw * 0.18), belt_y + 2],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [roof_pts], paint, lineType=cv2.LINE_AA)
        # Windows
        win_pts = np.array(
            [
                [vx1 + int(vw * 0.29), belt_y - 1],
                [vx1 + int(vw * 0.41), vy1 + int(vh * 0.14)],
                [vx2 - int(vw * 0.34), vy1 + int(vh * 0.14)],
                [vx2 - int(vw * 0.22), belt_y - 1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [win_pts], glass_c, lineType=cv2.LINE_AA)
        # B-pillar
        mid_x = vx1 + int(vw * 0.53)
        cv2.line(img, (mid_x, vy1 + int(vh * 0.12)), (mid_x, belt_y), paint, 2)
        # Headlight & taillight
        cv2.rectangle(img, (vx1, belt_y + int(vh * 0.10)), (vx1 + int(vw * 0.06), belt_y + int(vh * 0.20)), (220, 235, 245), -1)
        cv2.rectangle(img, (vx2 - int(vw * 0.05), belt_y + int(vh * 0.08)), (vx2, belt_y + int(vh * 0.18)), (40, 45, 215), -1)
        # 2 wheels
        _draw_wheel(img, vx1 + int(vw * 0.22), wheel_y, wheel_r)
        _draw_wheel(img, vx2 - int(vw * 0.22), wheel_y, wheel_r)

    elif label == "suv":
        # Taller 2-box silhouette: hood + tall long roof extending to rear tailgate
        wheel_r = max(5, int(vh * float(rng.uniform(0.18, 0.22))))
        wheel_y = vy2 - wheel_r
        belt_y = vy1 + int(vh * 0.42)
        body_bot = wheel_y + int(wheel_r * 0.05)
        # Lower body
        cv2.rectangle(img, (vx1, belt_y), (vx2, body_bot), paint, -1)
        # Tall 2-box greenhouse all the way to the rear
        roof_pts = np.array(
            [
                [vx1 + int(vw * 0.23), belt_y + 2],
                [vx1 + int(vw * 0.34), vy1 + int(vh * 0.04)],
                [vx2 - int(vw * 0.06), vy1 + int(vh * 0.04)],
                [vx2 - int(vw * 0.01), belt_y + 2],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [roof_pts], paint, lineType=cv2.LINE_AA)
        # 3 side windows (front, middle, rear cargo glass)
        win_y1, win_y2 = vy1 + int(vh * 0.11), belt_y - 2
        for sx1, sx2 in ((0.28, 0.48), (0.51, 0.72), (0.75, 0.92)):
            cv2.rectangle(img, (vx1 + int(vw * sx1), win_y1), (vx1 + int(vw * sx2), win_y2), glass_c, -1)
        # Roof rail
        cv2.line(img, (vx1 + int(vw * 0.35), vy1 + int(vh * 0.03)), (vx2 - int(vw * 0.08), vy1 + int(vh * 0.03)), outline_c, 2)
        # Lower dark cladding
        cv2.rectangle(img, (vx1, body_bot - max(3, vh // 14)), (vx2, body_bot), (50, 50, 54), -1)
        _draw_wheel(img, vx1 + int(vw * 0.22), wheel_y, wheel_r)
        _draw_wheel(img, vx2 - int(vw * 0.21), wheel_y, wheel_r)

    elif label == "truck":
        # Distinct front cab + vertical gap + tall rectangular box cargo body
        wheel_r = max(5, int(vh * float(rng.uniform(0.16, 0.20))))
        wheel_y = vy2 - wheel_r
        chassis_y = wheel_y - int(wheel_r * 0.25)

        cab_x1 = vx1
        cab_x2 = vx1 + int(vw * 0.29)
        cab_y1 = vy1 + int(vh * 0.16)
        box_x1 = vx1 + int(vw * 0.33)
        box_x2 = vx2
        box_y1 = vy1 + int(vh * 0.02)

        # Cargo box (often white/silver/distinct from cab)
        box_paint = (225, 225, 228) if rng.random() < 0.65 else paint
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, chassis_y), box_paint, -1)
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, chassis_y), outline_c, 1, cv2.LINE_AA)
        # Vertical cargo ribs
        for frac in (0.48, 0.64, 0.80):
            rx = vx1 + int(vw * frac)
            cv2.line(img, (rx, box_y1 + 2), (rx, chassis_y - 2), _shade_color(box_paint, 0.85), 1)

        # Front cab
        cab_pts = np.array(
            [
                [cab_x1, cab_y1 + int(vh * 0.24)],
                [cab_x1 + int(vw * 0.06), cab_y1],
                [cab_x2, cab_y1],
                [cab_x2, chassis_y + int(vh * 0.08)],
                [cab_x1, chassis_y + int(vh * 0.08)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [cab_pts], paint, lineType=cv2.LINE_AA)
        # Cab window
        cv2.rectangle(
            img,
            (cab_x1 + int(vw * 0.06), cab_y1 + int(vh * 0.07)),
            (cab_x2 - int(vw * 0.04), cab_y1 + int(vh * 0.34)),
            glass_c,
            -1,
        )
        # Dark chassis beam connecting cab & cargo
        cv2.rectangle(img, (cab_x1, chassis_y), (box_x2 - int(vw * 0.03), chassis_y + max(4, vh // 11)), (45, 45, 50), -1)
        _draw_wheel(img, vx1 + int(vw * 0.16), wheel_y, wheel_r)
        _draw_wheel(img, vx2 - int(vw * 0.20), wheel_y, wheel_r)

    elif label == "bus":
        # Long, tall flat-front/flat-rear rectangular body with uniform passenger windows
        wheel_r = max(5, int(vh * float(rng.uniform(0.15, 0.19))))
        wheel_y = vy2 - wheel_r
        body_bot = wheel_y + int(wheel_r * 0.12)
        cv2.rectangle(img, (vx1, vy1 + int(vh * 0.04)), (vx2, body_bot), paint, -1)
        cv2.rectangle(img, (vx1, vy1 + int(vh * 0.04)), (vx2, body_bot), outline_c, 1, cv2.LINE_AA)

        # Row of 5-7 uniform passenger windows along upper half
        n_win = int(rng.integers(5, 8))
        win_y1 = vy1 + int(vh * 0.14)
        win_y2 = vy1 + int(vh * 0.48)
        margin_x = int(vw * 0.04)
        span = max(10, vw - 2 * margin_x)
        step = span / float(n_win)
        for i in range(n_win):
            wx1 = vx1 + margin_x + int(i * step) + 2
            wx2 = vx1 + margin_x + int((i + 1) * step) - 2
            if wx2 > wx1:
                cv2.rectangle(img, (wx1, win_y1), (wx2, win_y2), glass_c, -1)

        # Horizontal accent stripe below windows
        stripe_y1 = vy1 + int(vh * 0.56)
        stripe_y2 = vy1 + int(vh * 0.65)
        cv2.rectangle(img, (vx1 + 1, stripe_y1), (vx2 - 1, stripe_y2), dark_paint, -1)

        _draw_wheel(img, vx1 + int(vw * 0.20), wheel_y, wheel_r)
        _draw_wheel(img, vx2 - int(vw * 0.22), wheel_y, wheel_r)

    # Random left/right facing flip
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)

    # Simulate occasional oblique 3/4 camera viewpoint foreshortening (~25% of crops)
    if rng.random() < 0.25:
        src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        squeeze = float(rng.uniform(0.08, 0.16))
        if rng.random() < 0.5:
            dst_pts = np.array(
                [[w * squeeze, h * 0.05], [w - 1, 0], [w - 1, h - 1], [w * squeeze, h * 0.95]],
                dtype=np.float32,
            )
        else:
            dst_pts = np.array(
                [[0, 0], [w * (1.0 - squeeze), h * 0.05], [w * (1.0 - squeeze), h * 0.95], [0, h - 1]],
                dtype=np.float32,
            )
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src_pts, dst_pts), (w, h), borderMode=cv2.BORDER_REPLICATE)

    return apply_camera_augmentations(
        img,
        rng,
        allow_perspective=True,
        max_warp_frac=0.07,
        color_temp_strength=12.0,
    )


# ---------------------------------------------------------------------------
# Optional Real Crop Loader (for fine-tuning with MetaCar captures)
# ---------------------------------------------------------------------------


def load_real_crops(
    real_data_dir: Path | None,
    task_name: str,
    classes: Sequence[str],
    feature_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Load optional real labeled crops from ``<real_data_dir>/<task_name>/<class>/*``
    or ``<real_data_dir>/<class>/*``.
    """
    if real_data_dir is None or not real_data_dir.is_dir():
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)

    task_dir = real_data_dir / task_name
    base_dir = task_dir if task_dir.is_dir() else real_data_dir

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for class_idx, cls_name in enumerate(classes):
        cls_dir = base_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in _IMAGE_EXTS:
                continue
            data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            xs.append(feature_fn(img))
            ys.append(class_idx)

    if not xs:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.vstack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# Pure NumPy Mini-Batch Adam MLP Trainer
# ---------------------------------------------------------------------------


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    classes: tuple[str, ...],
    hidden_dim: int = 64,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 4e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> tuple[_OpenCVXMLMLP, dict[str, float]]:
    """Train a 2-layer ReLU MLP with Adam + L2 regularization + cosine LR schedule."""
    rng = np.random.default_rng(seed)
    n_train, in_dim = x_train.shape
    n_classes = len(classes)

    mean = x_train.mean(axis=0).astype(np.float32)
    std = np.maximum(x_train.std(axis=0).astype(np.float32), 1e-4)

    x_tr = (x_train - mean) / std
    x_va = (x_val - mean) / std

    # He initialization
    w1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = (rng.standard_normal((hidden_dim, n_classes)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros(n_classes, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_val_acc = -1.0
    best_weights = [p.copy() for p in params]

    for epoch in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + float(np.cos(np.pi * epoch / max(1, epochs))))
        cur_lr = max(cur_lr, lr * 0.05)

        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx] + rng.normal(0.0, 0.025, size=(len(idx), in_dim)).astype(np.float32)
            yb = y_train[idx]
            bsz = float(xb.shape[0])

            # Forward
            z1 = xb @ w1 + b1
            h1 = np.maximum(0.0, z1)
            logits = h1 @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)

            # Label-smoothed cross-entropy gradient (improves calibration on real simulator crops)
            smooth = 0.03
            targets = np.full_like(probs, smooth / float(n_classes))
            targets[np.arange(xb.shape[0]), yb] += 1.0 - smooth
            dlogits = (probs - targets) / bsz

            dw2 = h1.T @ dlogits + weight_decay * w2
            db2 = dlogits.sum(axis=0)
            dh1 = dlogits @ w2.T
            dz1 = dh1 * (z1 > 0.0)
            dw1 = xb.T @ dz1 + weight_decay * w1
            db1 = dz1.sum(axis=0)

            step += 1
            grads = [dw1, db1, dw2, db2]
            for i, (p, g) in enumerate(zip(params, grads)):
                m_buf[i] = beta1 * m_buf[i] + (1.0 - beta1) * g
                v_buf[i] = beta2 * v_buf[i] + (1.0 - beta2) * (g * g)
                m_hat = m_buf[i] / (1.0 - beta1**step)
                v_hat = v_buf[i] / (1.0 - beta2**step)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation check
        val_logits = np.maximum(0.0, x_va @ w1 + b1) @ w2 + b2
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == y_val))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = [p.copy() for p in params]

    w1_b, b1_b, w2_b, b2_b = best_weights
    tr_preds = np.argmax(np.maximum(0.0, x_tr @ w1_b + b1_b) @ w2_b + b2_b, axis=1)
    train_acc = float(np.mean(tr_preds == y_train))

    model = _OpenCVXMLMLP(
        classes=classes,
        mean=mean,
        std=std,
        w1=w1_b,
        b1=b1_b,
        w2=w2_b,
        b2=b2_b,
    )
    metrics = {
        "train_accuracy": train_acc,
        "val_accuracy": best_val_acc,
        "n_train": int(n_train),
        "n_val": int(x_val.shape[0]),
        "input_dim": int(in_dim),
        "hidden_dim": int(hidden_dim),
    }
    return model, metrics


def build_dataset(
    classes: tuple[str, ...],
    generator_fn: Callable[[str, np.random.Generator], np.ndarray],
    feature_fn: Callable[[np.ndarray], np.ndarray],
    samples_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Generate stratified synthetic features and keep a small sample of raw crops for timing."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    sample_crops: list[np.ndarray] = []

    for cls_idx, cls_name in enumerate(classes):
        for i in range(samples_per_class):
            crop = generator_fn(cls_name, rng)
            xs.append(feature_fn(crop))
            ys.append(cls_idx)
            if i < 10:
                sample_crops.append(crop)

    return np.vstack(xs).astype(np.float32), np.array(ys, dtype=np.int64), sample_crops


def train_and_save_all(
    out_dir: Path = _DEFAULT_OUT_DIR,
    samples_per_class: int = 300,
    val_ratio: float = 0.20,
    real_data_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Train both color badge and vehicle appearance models and save XML + metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, object]] = {}

    tasks = [
        (
            "color_badge",
            COLOR_BADGE_CLASSES,
            generate_color_badge_sample,
            extract_color_badge_features,
            64,
            "color_badge_model.xml",
            "color_badge_meta.json",
        ),
        (
            "vehicle_type",
            VEHICLE_TYPE_CLASSES,
            generate_vehicle_type_sample,
            extract_vehicle_type_features,
            96,
            "vehicle_type_model.xml",
            "vehicle_type_meta.json",
        ),
    ]

    for task_idx, (task_name, classes, gen_fn, feat_fn, hidden_dim, xml_name, meta_name) in enumerate(tasks):
        t0 = time.perf_counter()
        n_val_per_cls = max(30, int(round(samples_per_class * val_ratio)))
        n_tr_per_cls = max(100, samples_per_class - n_val_per_cls)

        x_tr, y_tr, _ = build_dataset(classes, gen_fn, feat_fn, n_tr_per_cls, seed=seed + task_idx * 100)
        x_va, y_va, bench_crops = build_dataset(classes, gen_fn, feat_fn, n_val_per_cls, seed=seed + 5000 + task_idx * 100)

        # Optional real data blending (80/20 split, upsampled x3 in training for domain adaptation)
        x_real, y_real = load_real_crops(real_data_dir, task_name, classes, feat_fn)
        n_real = int(x_real.shape[0])
        if n_real > 0:
            rng_split = np.random.default_rng(seed + 9000 + task_idx)
            perm = rng_split.permutation(n_real)
            split_k = max(1, int(round(n_real * (1.0 - val_ratio))))
            tr_r_idx = perm[:split_k]
            va_r_idx = perm[split_k:]
            x_tr = np.vstack([x_tr, np.repeat(x_real[tr_r_idx], 3, axis=0)])
            y_tr = np.concatenate([y_tr, np.repeat(y_real[tr_r_idx], 3, axis=0)])
            if len(va_r_idx) > 0:
                x_va = np.vstack([x_va, x_real[va_r_idx]])
                y_va = np.concatenate([y_va, y_real[va_r_idx]])

        model, metrics = train_mlp(
            x_tr,
            y_tr,
            x_va,
            y_va,
            classes=classes,
            hidden_dim=hidden_dim,
            epochs=85,
            batch_size=64,
            lr=4e-3,
            weight_decay=1.5e-3,
            seed=seed + task_idx * 17,
        )

        xml_path = out_dir / xml_name
        model.save_xml(xml_path)
        size_kb = xml_path.stat().st_size / 1024.0

        # Benchmark end-to-end single-crop latency (feature extraction + MLP inference)
        reloaded = _OpenCVXMLMLP.load_xml(xml_path)
        t_inf0 = time.perf_counter()
        for crop in bench_crops:
            reloaded.predict(feat_fn(crop))
        avg_ms = ((time.perf_counter() - t_inf0) / max(1, len(bench_crops))) * 1000.0

        # Per-class validation accuracy
        per_class_acc: dict[str, float] = {}
        for cls_idx, cls_name in enumerate(classes):
            mask = y_va == cls_idx
            if np.any(mask):
                preds = [reloaded.predict(row)[0] for row in x_va[mask]]
                per_class_acc[cls_name] = round(float(np.mean([p == cls_name for p in preds])), 4)

        meta: dict[str, object] = {
            "task": task_name,
            "model_file": xml_name,
            "model_type": "opencv_xml_mlp_v1",
            "classes": list(classes),
            "train_accuracy": round(float(metrics["train_accuracy"]), 4),
            "val_accuracy": round(float(metrics["val_accuracy"]), 4),
            "per_class_val_accuracy": per_class_acc,
            "n_train": int(metrics["n_train"]),
            "n_val": int(metrics["n_val"]),
            "n_real_samples": n_real,
            "input_dim": int(metrics["input_dim"]),
            "hidden_dim": int(metrics["hidden_dim"]),
            "model_size_kb": round(size_kb, 2),
            "avg_inference_ms": round(avg_ms, 3),
            "train_elapsed_s": round(time.perf_counter() - t0, 2),
            "seed": seed,
        }
        (out_dir / meta_name).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[task_name] = meta

    # Smoke-test loading via LightweightVisionClassifier
    clf = LightweightVisionClassifier(models_dir=out_dir)
    if not (clf.has_color_model and clf.has_vehicle_model):
        raise RuntimeError("Saved models failed to reload in LightweightVisionClassifier.")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight OpenCV XML vision models for VLA tasks.")
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR, help="Output directory for XML models.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=300,
        help="Synthetic samples per class (300 -> 1800 color badge / 1500 vehicle type samples).",
    )
    parser.add_argument(
        "--real-data-dir",
        type=Path,
        default=None,
        help="Optional directory with real labeled crops (<dir>/<task>/<class>/*.png).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    summary = train_and_save_all(
        out_dir=args.out_dir,
        samples_per_class=args.samples_per_class,
        real_data_dir=args.real_data_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
