"""Local lightweight OCR and OpenCV vision module for VLA driving tasks.

Provides:
1. SignboardOCR & OCRStabilizer: Local CPU ONNX OCR (RapidOCR) with ROI cropping,
   contrast enhancement, top-to-bottom / left-to-right reading order sorting,
   and multi-frame voting stabilization.
2. parse_navigation_instruction & match_building: Semantic splitter producing
   VLATextOutput-compatible phrases (time/location/action), structured navigation
   constraints, and normalized Levenshtein fuzzy building matching.
3. check_parking_violations: 2D oriented bounding box (OBB) geometry checker for
   NORMAL_PARKING and RESTRICTED_PARKING compliance.
4. extract_sticker_ids, classify_color_badge, parse_function_zone_rule:
   Alphanumeric sticker ID extraction, HSV color badge classification, and
   function-zone rule parsing.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

try:
    from metacar import BuildingInfo, ObstacleInfo, RegionInfo, RegionType, VLATextOutput
except ImportError:  # pragma: no cover - fallback when metacar is unavailable
    BuildingInfo = Any  # type: ignore[misc, assignment]
    ObstacleInfo = Any  # type: ignore[misc, assignment]
    RegionInfo = Any  # type: ignore[misc, assignment]
    RegionType = Any  # type: ignore[misc, assignment]
    VLATextOutput = Any  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# String distance & similarity utilities
# ---------------------------------------------------------------------------


def levenshtein_distance(source: str, target: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    if len(source) < len(target):
        source, target = target, source

    prev_row = list(range(len(target) + 1))
    for i, ch_s in enumerate(source, start=1):
        curr_row = [i]
        for j, ch_t in enumerate(target, start=1):
            cost = 0 if ch_s == ch_t else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,  # insertion
                    prev_row[j] + 1,  # deletion
                    prev_row[j - 1] + cost,  # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def normalized_levenshtein_similarity(source: str, target: str) -> float:
    """Compute normalized Levenshtein similarity in [0.0, 1.0]."""
    max_len = max(len(source), len(target))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(source, target) / max_len)


def _normalize_for_matching(text: str) -> str:
    """Lowercase and strip whitespace and common punctuation for fuzzy matching."""
    cleaned = re.sub(r"[\s，,。\.、:：;；!！?？\-_（）()\[\]【】]+", "", text)
    return cleaned.lower()


# ---------------------------------------------------------------------------
# 1. Local Lightweight OCR & Multi-frame Stabilization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OCRDetection:
    """Single text box detection from OCR."""

    box: tuple[tuple[float, float], ...]
    text: str
    score: float

    @property
    def x_min(self) -> float:
        return min(pt[0] for pt in self.box)

    @property
    def x_max(self) -> float:
        return max(pt[0] for pt in self.box)

    @property
    def y_min(self) -> float:
        return min(pt[1] for pt in self.box)

    @property
    def y_max(self) -> float:
        return max(pt[1] for pt in self.box)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


@dataclass(frozen=True)
class OCRResult:
    """Aggregated OCR output sorted in natural reading order."""

    text: str
    lines: list[str]
    detections: list[OCRDetection]


def sort_ocr_detections(
    detections: Sequence[OCRDetection],
    line_merge_ratio: float = 0.55,
) -> list[list[OCRDetection]]:
    """Group OCR detections into lines and sort top-to-bottom, left-to-right."""
    if not detections:
        return []

    by_y = sorted(detections, key=lambda d: (d.y_center, d.x_min))
    lines: list[list[OCRDetection]] = []
    line_y_centers: list[float] = []
    line_heights: list[float] = []

    for det in by_y:
        placed = False
        for idx, (ly, lh) in enumerate(zip(line_y_centers, line_heights)):
            threshold = line_merge_ratio * max(lh, det.height)
            if abs(det.y_center - ly) <= threshold:
                lines[idx].append(det)
                count = len(lines[idx])
                line_y_centers[idx] = ((ly * (count - 1)) + det.y_center) / count
                line_heights[idx] = max(lh, det.height)
                placed = True
                break
        if not placed:
            lines.append([det])
            line_y_centers.append(det.y_center)
            line_heights.append(det.height)

    # Sort lines top-to-bottom and tokens within each line left-to-right.
    order = sorted(range(len(lines)), key=lambda i: line_y_centers[i])
    sorted_lines: list[list[OCRDetection]] = []
    for idx in order:
        sorted_lines.append(sorted(lines[idx], key=lambda d: d.x_min))
    return sorted_lines


def _join_line_tokens(tokens: Sequence[str]) -> str:
    """Join adjacent tokens on the same line with smart ASCII spacing."""
    result = ""
    for tok in tokens:
        part = tok.strip()
        if not part:
            continue
        if not result:
            result = part
            continue
        # Add space if both boundary characters are ASCII alphanumeric.
        if result[-1].isascii() and result[-1].isalnum() and part[0].isascii() and part[0].isalnum():
            result = f"{result} {part}"
        else:
            result = f"{result}{part}"
    return result


class SignboardOCR:
    """Local CPU ONNX OCR wrapper using RapidOCR with OpenCV preprocessing."""

    def __init__(
        self,
        engine: Callable[..., Any] | None = None,
        min_score: float = 0.45,
        enhance_contrast: bool = True,
        line_merge_ratio: float = 0.55,
    ) -> None:
        self._engine = engine
        self.min_score = min_score
        self.enhance_contrast = enhance_contrast
        self.line_merge_ratio = line_merge_ratio

    def _get_engine(self) -> Callable[..., Any]:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    @staticmethod
    def preprocess_frame(
        image: np.ndarray,
        input_format: str = "bgr",
        roi: tuple[float, float, float, float] | None = None,
        enhance_contrast: bool = True,
        min_height: int = 0,
        pad_px: int = 0,
    ) -> np.ndarray:
        """Crop ROI, convert to BGR, optionally upscale/pad and apply CLAHE contrast enhancement.

        Args:
            image: Input OpenCV image (H x W x 3 or grayscale H x W).
            input_format: "bgr" or "rgb".
            roi: Optional crop box (x1, y1, x2, y2). Values in [0, 1] are treated
                 as normalized coordinates; values > 1 are treated as pixel coordinates.
            enhance_contrast: Whether to apply gentle LAB CLAHE contrast enhancement.
            min_height: If > 0 and cropped height < min_height, upscale proportionally.
            pad_px: Optional white border padding in pixels around the crop.
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        frame = image
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif input_format.lower() == "rgb":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame = frame.copy()

        h, w = frame.shape[:2]
        if roi is not None:
            x1, y1, x2, y2 = roi
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
                ix1 = max(0, min(w - 1, int(round(x1 * w))))
                iy1 = max(0, min(h - 1, int(round(y1 * h))))
                ix2 = max(ix1 + 1, min(w, int(round(x2 * w))))
                iy2 = max(iy1 + 1, min(h, int(round(y2 * h))))
            else:
                ix1 = max(0, min(w - 1, int(round(x1))))
                iy1 = max(0, min(h - 1, int(round(y1))))
                ix2 = max(ix1 + 1, min(w, int(round(x2))))
                iy2 = max(iy1 + 1, min(h, int(round(y2))))
            frame = frame[iy1:iy2, ix1:ix2]

        if min_height > 0 and frame.shape[0] < min_height:
            scale = float(min_height) / float(max(1, frame.shape[0]))
            frame = cv2.resize(
                frame,
                (max(1, int(round(frame.shape[1] * scale))), min_height),
                interpolation=cv2.INTER_CUBIC,
            )

        if pad_px > 0:
            frame = cv2.copyMakeBorder(
                frame,
                pad_px,
                pad_px,
                pad_px,
                pad_px,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )

        if enhance_contrast:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l_chan)
            frame = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        return frame

    def recognize(
        self,
        image: np.ndarray,
        input_format: str = "bgr",
        roi: tuple[float, float, float, float] | None = None,
        enhance_contrast: bool | None = None,
        min_score: float | None = None,
        min_height: int = 0,
        pad_px: int = 0,
        line_separator: str = "",
    ) -> OCRResult:
        """Run OCR on a frame and return detections sorted in reading order."""
        use_enhance = self.enhance_contrast if enhance_contrast is None else enhance_contrast
        score_thresh = self.min_score if min_score is None else min_score

        processed = self.preprocess_frame(
            image,
            input_format=input_format,
            roi=roi,
            enhance_contrast=use_enhance,
            min_height=min_height,
            pad_px=pad_px,
        )

        engine = self._get_engine()
        raw_output = engine(processed)
        raw_items = raw_output[0] if isinstance(raw_output, tuple) else raw_output
        if not raw_items:
            return OCRResult(text="", lines=[], detections=[])

        detections: list[OCRDetection] = []
        for item in raw_items:
            if not item or len(item) < 3:
                continue
            box_raw, text_raw, score_raw = item[0], item[1], item[2]
            score = float(score_raw)
            text = str(text_raw).strip()
            if not text or score < score_thresh:
                continue
            box = tuple((float(pt[0]), float(pt[1])) for pt in box_raw)
            detections.append(OCRDetection(box=box, text=text, score=score))

        grouped = sort_ocr_detections(detections, line_merge_ratio=self.line_merge_ratio)
        ordered_detections = [det for line in grouped for det in line]
        lines = [_join_line_tokens([det.text for det in line]) for line in grouped]
        full_text = line_separator.join(lines) if line_separator else _join_line_tokens(lines)
        return OCRResult(text=full_text, lines=lines, detections=ordered_detections)


class OCRStabilizer:
    """Multi-frame voting / stabilization helper to suppress single-frame OCR jitter."""

    def __init__(
        self,
        window_size: int = 5,
        min_votes: int = 2,
        fuzzy_threshold: float = 0.88,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if min_votes < 1:
            raise ValueError("min_votes must be >= 1")
        self.window_size = window_size
        self.min_votes = min_votes
        self.fuzzy_threshold = fuzzy_threshold
        self._history: deque[str] = deque(maxlen=window_size)
        self._stable_text: str | None = None

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._history.clear()
        self._stable_text = None

    @property
    def stable_text(self) -> str | None:
        return self._stable_text

    @property
    def is_stable(self) -> bool:
        return self._stable_text is not None

    def update(self, text: str) -> str | None:
        """Push a new frame's OCR text and return stabilized text once consensus is reached."""
        cleaned = text.strip()
        if not cleaned:
            return self._stable_text

        self._history.append(cleaned)

        # Group near-identical strings using normalized Levenshtein similarity,
        # while requiring alphanumeric tokens (building letters, numbers) to match.
        clusters: list[list[str]] = []
        for sample in self._history:
            sample_tokens = re.findall(r"[A-Za-z0-9]+", sample.upper())
            matched_cluster = None
            for cluster in clusters:
                anchor = cluster[0]
                if (
                    re.findall(r"[A-Za-z0-9]+", anchor.upper()) == sample_tokens
                    and normalized_levenshtein_similarity(sample, anchor) >= self.fuzzy_threshold
                ):
                    matched_cluster = cluster
                    break
            if matched_cluster is not None:
                matched_cluster.append(sample)
            else:
                clusters.append([sample])

        best_cluster = max(clusters, key=len)
        if len(best_cluster) >= self.min_votes:
            # Prefer most frequent exact string inside the winning cluster; break ties by length.
            counts = Counter(best_cluster)
            winner = max(counts.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
            self._stable_text = winner
        return self._stable_text


# ---------------------------------------------------------------------------
# 2. Navigation Instruction Semantic Splitter & Building Matcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedInstruction:
    """Structured output of navigation instruction semantic splitting."""

    ocr_text: str
    time_phrase: str
    location_phrase: str
    action_phrase: str
    time_limit_s: float | None
    speed_limit_kmh: float
    target_building_query: str
    requires_empty_slot: bool
    requires_parking: bool

    def to_vla_text_output(self) -> VLATextOutput:
        """Convert to metacar.VLATextOutput for submission."""
        return VLATextOutput(
            ocr_text=self.ocr_text,
            time_phrase=self.time_phrase,
            location_phrase=self.location_phrase,
            action_phrase=self.action_phrase,
        )


_TIME_PHRASE_RE = re.compile(
    r"(?P<phrase>(?:请在|请于|需要在|需在|要求在|限定在|限时|限定|在|于)?\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>秒钟|秒|分钟|分|min|s|S)\s*"
    r"(?:以内|之内|内)?)"
)

_LEAD_VERBS = (
    "到达",
    "抵达",
    "去到",
    "前往",
    "驶往",
    "驶向",
    "开往",
    "开到",
    "找到",
    "寻找",
    "泊入",
    "停入",
    "停到",
    "停在",
    "进入",
    "来到",
    "到",
    "去",
)

_TAIL_ACTIONS = (
    "停车",
    "泊车",
    "停靠",
    "驻车",
    "停留",
    "等待",
)

_SPEED_LIMIT_PATTERNS = (
    re.compile(r"(?:不超过|不得超过|小于等于|不大于|≤|<=|限速|低于)\s*(\d+(?:\.\d+)?)\s*(?:km/h|kmh|公里/小时|公里每小时|千米/小时|迈)?", re.IGNORECASE),
    re.compile(r"(\d+(?:\.\d+)?)\s*(?:km/h|kmh|公里/小时|公里每小时|千米/小时)", re.IGNORECASE),
)

_BUILDING_SUFFIX_RE = re.compile(r"(?:正?门口|大门|入口处?|出口处?|附近|旁边|旁|处)$")
_HEADER_PREFIX_RE = re.compile(r"^(?:任务说明|任务提示|任务指令|导航指令|导航提示|提示|指令)\s*[:：]\s*")
_IMPLICIT_CONSTRAINT_RE = re.compile(
    r"(?=(?:并且|且|同时)?(?:行驶全程|全程|行驶中|行驶过程中?)?(?:时速|速度|车速)?(?:不得超过|不超过|小于等于|不大于|≤|<=|低于|限速))"
)


def _parse_time_seconds(val_str: str, unit_str: str) -> float:
    val = float(val_str)
    unit_lower = unit_str.lower()
    if unit_lower in ("分", "分钟", "min"):
        return val * 60.0
    return val


def _extract_speed_limit(text: str, default_kmh: float = 30.0) -> float:
    for pattern in _SPEED_LIMIT_PATTERNS:
        match = pattern.search(text)
        if match:
            try:
                return float(match.group(1))
            except (TypeError, ValueError):
                continue
    return default_kmh


def parse_navigation_instruction(
    ocr_text: str,
    default_speed_limit_kmh: float = 30.0,
) -> ParsedInstruction:
    """Split a Chinese navigation signboard instruction into VLATextOutput fields.

    Produces ``time_phrase``, ``location_phrase``, and ``action_phrase`` aligned
    with the competition Table 11 semantic split specification, alongside
    structured navigation fields (``time_limit_s``, ``speed_limit_kmh``,
    ``target_building_query``, ``requires_empty_slot``, ``requires_parking``).
    """
    raw_text = ocr_text.strip()
    # Strip optional signboard header prefix (e.g. "任务说明：...") for semantic parsing
    cleaned_for_parse = _HEADER_PREFIX_RE.sub("", raw_text).strip()
    # Normalize trailing sentence period for clean phrase splitting while keeping ocr_text intact.
    working = cleaned_for_parse.rstrip("。.!！")

    # Split main navigation clause and secondary constraint clause (e.g. speed limit).
    clause_split = re.split(r"[，,;；]", working, maxsplit=1)
    main_clause = clause_split[0].strip()
    constraint_clause = clause_split[1].strip() if len(clause_split) > 1 else ""

    # Fallback when OCR omits the comma before "并且全程不得超过30km/h" / "行驶全程时速小于等于30km/h"
    if not constraint_clause:
        imp_match = _IMPLICIT_CONSTRAINT_RE.search(main_clause)
        if imp_match and imp_match.start() > 2:
            constraint_clause = main_clause[imp_match.start() :].strip()
            main_clause = main_clause[: imp_match.start()].strip()

    # 1. Extract time phrase from main clause (fallback: full working text).
    time_phrase = ""
    time_limit_s: float | None = None
    remaining_main = main_clause

    time_match = _TIME_PHRASE_RE.search(main_clause)
    if time_match:
        time_phrase = time_match.group("phrase").strip()
        time_limit_s = _parse_time_seconds(time_match.group("val"), time_match.group("unit"))
        # Remove the matched time phrase from main_clause to isolate verb + location.
        remaining_main = (
            main_clause[: time_match.start()] + main_clause[time_match.end() :]
        ).strip()
    elif constraint_clause:
        alt_match = _TIME_PHRASE_RE.search(constraint_clause)
        if alt_match:
            time_phrase = alt_match.group("phrase").strip()
            time_limit_s = _parse_time_seconds(alt_match.group("val"), alt_match.group("unit"))

    # 2. Extract leading navigation verb from remaining_main.
    lead_verb = ""
    body = remaining_main
    for verb in _LEAD_VERBS:
        if body.startswith(verb):
            lead_verb = verb
            body = body[len(verb) :].strip()
            break

    # Fallback: search for verb inside remaining_main if prefixed by polite/filler words.
    if not lead_verb:
        for verb in _LEAD_VERBS:
            idx = body.find(verb)
            if 0 <= idx <= 4:
                lead_verb = verb
                body = body[idx + len(verb) :].strip()
                break

    # 3. Extract optional trailing action verb (e.g., "停车") after location.
    tail_action = ""
    for action in _TAIL_ACTIONS:
        if body.endswith(action) and len(body) > len(action):
            tail_action = action
            body = body[: -len(action)].strip()
            # Strip optional conjunction "并" / "并在此" at the end of location.
            body = re.sub(r"(?:并在此|并且|并)$", "", body).strip()
            break

    location_phrase = body

    # 4. Assemble action_phrase per Table 11 convention.
    if lead_verb and tail_action:
        verb_phrase = f"{lead_verb}并{tail_action}"
    elif lead_verb:
        verb_phrase = lead_verb
    elif tail_action:
        verb_phrase = tail_action
    else:
        verb_phrase = ""

    if verb_phrase and constraint_clause:
        action_phrase = f"{verb_phrase}，{constraint_clause}"
    elif constraint_clause:
        action_phrase = constraint_clause
    else:
        action_phrase = verb_phrase

    # 5. Extract structured navigation fields.
    speed_limit_kmh = _extract_speed_limit(working, default_kmh=default_speed_limit_kmh)
    requires_empty_slot = bool(re.search(r"空(?:闲|余|着)?(?:的)?(?:停车位|车位)", working))
    requires_parking = bool(
        tail_action in ("停车", "泊车", "停靠", "驻车")
        or requires_empty_slot
        or re.search(r"(?:停车|泊车|停靠|停车位|车位)", working)
    )
    target_building_query = _BUILDING_SUFFIX_RE.sub("", location_phrase).strip() or location_phrase

    return ParsedInstruction(
        ocr_text=raw_text,
        time_phrase=time_phrase,
        location_phrase=location_phrase,
        action_phrase=action_phrase,
        time_limit_s=time_limit_s,
        speed_limit_kmh=speed_limit_kmh,
        target_building_query=target_building_query,
        requires_empty_slot=requires_empty_slot,
        requires_parking=requires_parking,
    )


def is_valid_navigation_instruction(parsed: ParsedInstruction) -> bool:
    """Return True if a parsed OCR string looks like an actionable VLA navigation instruction."""
    if not parsed.ocr_text or len(parsed.ocr_text) < 4:
        return False
    has_target = bool(parsed.location_phrase) or parsed.requires_empty_slot
    has_signal = (
        parsed.time_limit_s is not None
        or bool(parsed.action_phrase)
        or parsed.requires_empty_slot
        or parsed.requires_parking
    )
    return has_target and has_signal


def match_building(
    location_phrase: str,
    buildings: Sequence[BuildingInfo],
    min_similarity: float = 0.25,
) -> tuple[BuildingInfo | None, float]:
    """Fuzzy-match a location phrase against BuildingInfo list using normalized Levenshtein similarity.

    Returns ``(best_building, best_score)``. If no building reaches ``min_similarity``,
    returns ``(None, best_score)``.
    """
    if not location_phrase or not buildings:
        return None, 0.0

    query_full = _normalize_for_matching(location_phrase)
    query_stripped = _normalize_for_matching(_BUILDING_SUFFIX_RE.sub("", location_phrase))
    queries = [q for q in (query_full, query_stripped) if q]
    if not queries:
        return None, 0.0

    best_building: BuildingInfo | None = None
    best_score = 0.0

    for bld in buildings:
        name = getattr(bld, "name", "") or ""
        name_norm = _normalize_for_matching(name)
        name_stripped = _normalize_for_matching(_BUILDING_SUFFIX_RE.sub("", name))
        candidates = [c for c in (name_norm, name_stripped) if c]
        if not candidates:
            continue

        score = 0.0
        for q in queries:
            for c in candidates:
                sim = normalized_levenshtein_similarity(q, c)
                if c in q or q in c:
                    # Slight containment boost when building name is an exact substring
                    # (e.g., "锦汇华庭B栋" inside "锦汇华庭B栋一单元门口").
                    containment = min(len(q), len(c)) / max(len(q), len(c))
                    sim = max(sim, 0.5 * (sim + containment) + 0.15)
                score = max(score, min(1.0, sim))

        if score > best_score:
            best_score = score
            best_building = bld

    if best_score < min_similarity:
        return None, best_score
    return best_building, best_score


# ---------------------------------------------------------------------------
# 3. Parking Region Violation Geometry Checker (2D OBB)
# ---------------------------------------------------------------------------


Point2D = tuple[float, float]


@dataclass(frozen=True)
class ParkingViolation:
    """Geometry-based parking compliance verdict for a single static vehicle."""

    vehicle_id: int | str
    reason: str  # "restricted_parking" | "out_of_parking_bounds"
    region_id: str | None = None
    sticker_id: str | None = None
    corners: tuple[Point2D, Point2D, Point2D, Point2D] = field(default_factory=tuple)  # type: ignore[arg-type]


def _get_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
        elif hasattr(obj, name):
            return getattr(obj, name)
    return default


def _get_yaw_rad(obj: Any) -> float:
    """Extract xOy CCW yaw in radians from an ObstacleInfo/RegionInfo/dict object.

    MetaCar reports clockwise Euler ``ori_z`` in degrees (empirically verified:
    ``yaw_ccw_rad = -math.radians(ori_z)``). Explicit ``yaw_rad`` is returned as-is.
    """
    yaw_rad = _get_attr(obj, "yaw_rad")
    if yaw_rad is not None:
        return float(yaw_rad)
    ori_z = _get_attr(obj, "ori_z", "oriZ", "yaw_deg", default=0.0)
    return -math.radians(float(ori_z))


def compute_obb_corners(
    pos_x: float,
    pos_y: float,
    length: float,
    width: float,
    yaw_rad: float,
) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    """Compute the 4 world-space corners of a 2D oriented bounding box (CCW order)."""
    hl = 0.5 * float(length)
    hw = 0.5 * float(width)
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)

    local_corners = ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))
    world = tuple(
        (pos_x + lx * c - ly * s, pos_y + lx * s + ly * c) for lx, ly in local_corners
    )
    return world  # type: ignore[return-value]


def point_in_obb(
    point: Point2D,
    center_x: float,
    center_y: float,
    length: float,
    width: float,
    yaw_rad: float,
    tolerance: float = 0.0,
) -> bool:
    """Return True if a 2D point lies inside (or within tolerance of) an OBB."""
    dx = point[0] - center_x
    dy = point[1] - center_y
    c = math.cos(-yaw_rad)
    s = math.sin(-yaw_rad)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return (
        abs(lx) <= (0.5 * length + tolerance)
        and abs(ly) <= (0.5 * width + tolerance)
    )


def _project_polygon(corners: Sequence[Point2D], axis: Point2D) -> tuple[float, float]:
    dots = [pt[0] * axis[0] + pt[1] * axis[1] for pt in corners]
    return min(dots), max(dots)


def obb_intersects(
    corners_a: Sequence[Point2D],
    corners_b: Sequence[Point2D],
    margin: float = 0.0,
) -> bool:
    """Check whether two 2D OBBs intersect using the Separating Axis Theorem (SAT)."""
    for poly in (corners_a, corners_b):
        for i in range(2):
            p1 = poly[i]
            p2 = poly[(i + 1) % len(poly)]
            ex = p2[0] - p1[0]
            ey = p2[1] - p1[1]
            norm = math.hypot(ex, ey)
            if norm < 1e-9:
                continue
            axis = (-ey / norm, ex / norm)
            min_a, max_a = _project_polygon(corners_a, axis)
            min_b, max_b = _project_polygon(corners_b, axis)
            if (max_a + margin) < min_b or (max_b + margin) < min_a:
                return False
    return True


def _is_region_type(region: Any, target_name: str, target_value: int) -> bool:
    rtype = _get_attr(region, "type")
    if rtype is None:
        return False
    if hasattr(rtype, "name") and rtype.name == target_name:
        return True
    if hasattr(rtype, "value") and rtype.value == target_value:
        return True
    if isinstance(rtype, int) and rtype == target_value:
        return True
    if isinstance(rtype, str) and rtype.upper() == target_name:
        return True
    return False


def check_parking_violations(
    vehicles: Sequence[Any],
    regions: Sequence[Any],
    normal_tolerance: float = 0.0,
    restricted_margin: float = 0.0,
) -> list[ParkingViolation]:
    """Check static vehicles against NORMAL_PARKING and RESTRICTED_PARKING regions.

    A vehicle is marked as violating if:
    1. Its OBB overlaps any RESTRICTED_PARKING region (any corner inside or SAT overlap), OR
    2. NORMAL_PARKING regions are present and the vehicle is NOT completely inside
       any single NORMAL_PARKING region (i.e., over-the-line or out-of-bounds).
    """
    normal_regions: list[tuple[str, float, float, float, float, float]] = []
    restricted_regions: list[tuple[str, tuple[Point2D, Point2D, Point2D, Point2D]]] = []

    for reg in regions:
        reg_id = str(_get_attr(reg, "id", default=""))
        rx = float(_get_attr(reg, "pos_x", "posX", default=0.0))
        ry = float(_get_attr(reg, "pos_y", "posY", default=0.0))
        rl = float(_get_attr(reg, "length", default=0.0))
        rw = float(_get_attr(reg, "width", default=0.0))
        ryaw = _get_yaw_rad(reg)

        if _is_region_type(reg, "RESTRICTED_PARKING", 1):
            restricted_regions.append((reg_id, compute_obb_corners(rx, ry, rl, rw, ryaw)))
        elif _is_region_type(reg, "NORMAL_PARKING", 0):
            normal_regions.append((reg_id, rx, ry, rl, rw, ryaw))

    violations: list[ParkingViolation] = []
    for veh in vehicles:
        veh_id = _get_attr(veh, "id", default="unknown")
        sticker_id = _get_attr(veh, "sticker_id", "extra_info", default=None)
        vx = float(_get_attr(veh, "pos_x", "posX", default=0.0))
        vy = float(_get_attr(veh, "pos_y", "posY", default=0.0))
        vl = float(_get_attr(veh, "length", default=0.0))
        vw = float(_get_attr(veh, "width", default=0.0))
        vyaw = _get_yaw_rad(veh)
        veh_corners = compute_obb_corners(vx, vy, vl, vw, vyaw)

        # Rule 1: Overlap with any RESTRICTED_PARKING region.
        violated_restricted: str | None = None
        for reg_id, reg_corners in restricted_regions:
            if obb_intersects(veh_corners, reg_corners, margin=restricted_margin):
                violated_restricted = reg_id
                break

        if violated_restricted is not None:
            violations.append(
                ParkingViolation(
                    vehicle_id=veh_id,
                    reason="restricted_parking",
                    region_id=violated_restricted,
                    sticker_id=sticker_id,
                    corners=veh_corners,
                )
            )
            continue

        # Rule 2: Must be completely contained in at least one NORMAL_PARKING region.
        if normal_regions:
            inside_any_normal = False
            for _, rx, ry, rl, rw, ryaw in normal_regions:
                if all(
                    point_in_obb(corner, rx, ry, rl, rw, ryaw, tolerance=normal_tolerance)
                    for corner in veh_corners
                ):
                    inside_any_normal = True
                    break

            if not inside_any_normal:
                violations.append(
                    ParkingViolation(
                        vehicle_id=veh_id,
                        reason="out_of_parking_bounds",
                        region_id=None,
                        sticker_id=sticker_id,
                        corners=veh_corners,
                    )
                )

    return violations


# ---------------------------------------------------------------------------
# 4. Sticker ID Extraction, Color Badge Classifier, Function Zone Rule Parser
# ---------------------------------------------------------------------------


_STICKER_ID_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,3}[-_ ]?\d{1,4}|\d{1,4}[-_ ]?[A-Za-z]{1,3})(?![A-Za-z0-9])")


def extract_sticker_ids(
    image_bgr: np.ndarray,
    ocr: SignboardOCR | None = None,
    min_score: float = 0.4,
    roi: tuple[float, float, float, float] | None = None,
) -> list[str]:
    """Detect and return normalized alphanumeric vehicle sticker IDs from a BGR frame."""
    reader = ocr if ocr is not None else SignboardOCR(min_score=min_score, enhance_contrast=False)
    result = reader.recognize(
        image_bgr,
        input_format="bgr",
        roi=roi,
        enhance_contrast=False,
        min_score=min_score,
        min_height=96,
        pad_px=16,
        line_separator=" ",
    )

    found: list[str] = []
    seen: set[str] = set()
    candidates = [det.text for det in result.detections]
    if result.text:
        candidates.append(result.text)

    for text in candidates:
        for match in _STICKER_ID_RE.finditer(text):
            code = re.sub(r"[-_ ]+", "", match.group(1)).upper()
            if code and code not in seen:
                seen.add(code)
                found.append(code)
    return found


@dataclass(frozen=True)
class ColorBadgeResult:
    """Result of HSV color badge classification."""

    color: str  # "blue" | "red" | "green" | "yellow" | "unknown"
    color_cn: str  # "蓝色" | "红色" | "绿色" | "黄色" | "未知"
    confidence: float
    ratios: dict[str, float]


_COLOR_CN_MAP: dict[str, str] = {
    "blue": "蓝色",
    "red": "红色",
    "green": "绿色",
    "yellow": "黄色",
    "unknown": "未知",
}


def classify_color_badge(
    image_bgr: np.ndarray,
    min_ratio: float = 0.02,
) -> ColorBadgeResult:
    """Classify the dominant color badge in a BGR image using OpenCV HSV masks."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    total_pixels = float(hsv.shape[0] * hsv.shape[1])

    red_mask_1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([170, 70, 50]), np.array([179, 255, 255]))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    yellow_mask = cv2.inRange(hsv, np.array([18, 70, 70]), np.array([36, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([37, 60, 50]), np.array([86, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))

    ratios = {
        "red": float(np.count_nonzero(red_mask)) / total_pixels,
        "yellow": float(np.count_nonzero(yellow_mask)) / total_pixels,
        "green": float(np.count_nonzero(green_mask)) / total_pixels,
        "blue": float(np.count_nonzero(blue_mask)) / total_pixels,
    }

    best_color, best_ratio = max(ratios.items(), key=lambda kv: kv[1])
    if best_ratio < min_ratio:
        return ColorBadgeResult(
            color="unknown",
            color_cn=_COLOR_CN_MAP["unknown"],
            confidence=0.0,
            ratios=ratios,
        )

    total_colored = sum(ratios.values())
    confidence = best_ratio / total_colored if total_colored > 0.0 else 0.0
    return ColorBadgeResult(
        color=best_color,
        color_cn=_COLOR_CN_MAP[best_color],
        confidence=confidence,
        ratios=ratios,
    )


@dataclass(frozen=True)
class FunctionZoneRule:
    """Structured representation of a function-zone entrance rule."""

    mode: str  # "allow_only" | "forbid"
    feature_type: str  # "color" | "vehicle_type"
    target_value: str  # normalized label e.g. "blue", "tricycle"
    raw_text: str


_ALLOW_ONLY_RE = re.compile(r"(?:仅允许|只允许|仅限|只限|只能|仅能|仅可供|仅可)")
_FORBID_RE = re.compile(r"(?:不得|禁止|严禁|不允许|不可|不能|禁停|勿停|谢绝)")

_RULE_COLOR_MAP: tuple[tuple[str, str], ...] = (
    ("蓝色", "blue"),
    ("蓝", "blue"),
    ("红色", "red"),
    ("红", "red"),
    ("绿色", "green"),
    ("绿", "green"),
    ("黄色", "yellow"),
    ("黄", "yellow"),
    ("白色", "white"),
    ("黑色", "black"),
    ("橙色", "orange"),
    ("紫色", "purple"),
)

_RULE_VEHICLE_TYPE_MAP: tuple[tuple[str, str], ...] = (
    ("三轮车", "tricycle"),
    ("电动三轮", "tricycle"),
    ("小汽车", "car"),
    ("私家车", "car"),
    ("轿车", "car"),
    ("小车", "car"),
    ("卡车", "truck"),
    ("货车", "truck"),
    ("大货车", "truck"),
    ("公交车", "bus"),
    ("大巴", "bus"),
    ("客车", "bus"),
    ("摩托车", "motorcycle"),
    ("电动车", "bicycle"),
    ("自行车", "bicycle"),
    ("非机动车", "bicycle"),
    ("特种车辆", "special_vehicle"),
    ("特种车", "special_vehicle"),
)


def parse_function_zone_rule(rule_text: str) -> FunctionZoneRule:
    """Parse Chinese function-zone rule text into a structured FunctionZoneRule.

    Examples:
        - "本区域仅允许贴蓝色标识的车辆停放。"
          -> FunctionZoneRule(mode="allow_only", feature_type="color", target_value="blue", ...)
        - "三轮车不得停入本区域。"
          -> FunctionZoneRule(mode="forbid", feature_type="vehicle_type", target_value="tricycle", ...)
    """
    cleaned = rule_text.strip()

    if _FORBID_RE.search(cleaned):
        mode = "forbid"
    elif _ALLOW_ONLY_RE.search(cleaned):
        mode = "allow_only"
    else:
        mode = "forbid" if "不" in cleaned or "禁" in cleaned else "allow_only"

    # Check color restriction first when badge/color cues appear or any color keyword matches.
    for keyword, normalized in _RULE_COLOR_MAP:
        if keyword in cleaned:
            return FunctionZoneRule(
                mode=mode,
                feature_type="color",
                target_value=normalized,
                raw_text=cleaned,
            )

    for keyword, normalized in _RULE_VEHICLE_TYPE_MAP:
        if keyword in cleaned:
            return FunctionZoneRule(
                mode=mode,
                feature_type="vehicle_type",
                target_value=normalized,
                raw_text=cleaned,
            )

    return FunctionZoneRule(
        mode=mode,
        feature_type="unknown",
        target_value="unknown",
        raw_text=cleaned,
    )


def is_function_zone_violation(
    rule: FunctionZoneRule,
    vehicle_color: str | None = None,
    vehicle_type: str | None = None,
) -> bool:
    """Evaluate whether a vehicle violates a parsed FunctionZoneRule."""
    if rule.feature_type == "color":
        actual = (vehicle_color or "unknown").lower()
    elif rule.feature_type == "vehicle_type":
        actual = (vehicle_type or "unknown").lower()
    else:
        return False

    if rule.mode == "allow_only":
        return actual != rule.target_value
    if rule.mode == "forbid":
        return actual == rule.target_value
    return False


# ---------------------------------------------------------------------------
# 5. Lightweight Trained Vision Classifiers (OpenCV XML + Pure NumPy)
# ---------------------------------------------------------------------------

COLOR_BADGE_CLASSES: tuple[str, ...] = ("blue", "red", "green", "yellow", "white", "none")
VEHICLE_TYPE_CLASSES: tuple[str, ...] = ("tricycle", "sedan", "suv", "truck", "bus")

_DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"


def _make_center_gaussian_weights(height: int, width: int, sigma: float = 0.30) -> np.ndarray:
    """Create a normalized 2D Gaussian weight map emphasizing the crop center."""
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    weights = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma)).astype(np.float32)
    return weights


_COLOR_CENTER_WEIGHTS_48 = _make_center_gaussian_weights(48, 48, sigma=0.32)
_COLOR_CENTER_MASK_48 = np.zeros((48, 48), dtype=bool)
_COLOR_CENTER_MASK_48[11:37, 11:37] = True
_COLOR_BORDER_MASK_48 = ~_COLOR_CENTER_MASK_48


def extract_color_badge_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract illumination-robust HSV + LAB + center-weighted color badge features.

    Returns a 1D float32 feature vector of length 138.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    if image_bgr.ndim == 2:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image_bgr

    interp = cv2.INTER_AREA if (bgr.shape[0] > 48 or bgr.shape[1] > 48) else cv2.INTER_LINEAR
    small = cv2.resize(bgr, (48, 48), interpolation=interp)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    h_chan = hsv[:, :, 0]
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    w_flat = _COLOR_CENTER_WEIGHTS_48.ravel()
    h_flat = h_chan.ravel()
    s_flat = s_chan.ravel()
    v_flat = v_chan.ravel()

    # 1. Global HSV histograms (18 + 8 + 8 = 34)
    h_glob, _ = np.histogram(h_flat, bins=18, range=(0, 180))
    s_glob, _ = np.histogram(s_flat, bins=8, range=(0, 256))
    v_glob, _ = np.histogram(v_flat, bins=8, range=(0, 256))
    n_pix = float(h_flat.size)
    feat_glob_hsv = np.concatenate(
        (h_glob.astype(np.float32) / n_pix, s_glob.astype(np.float32) / n_pix, v_glob.astype(np.float32) / n_pix)
    )

    # 2. Center-weighted HSV histograms (18 + 8 + 8 = 34)
    w_sum = float(w_flat.sum()) + 1e-6
    h_cw, _ = np.histogram(h_flat, bins=18, range=(0, 180), weights=w_flat)
    s_cw, _ = np.histogram(s_flat, bins=8, range=(0, 256), weights=w_flat)
    v_cw, _ = np.histogram(v_flat, bins=8, range=(0, 256), weights=w_flat)
    feat_cw_hsv = np.concatenate(
        (h_cw.astype(np.float32) / w_sum, s_cw.astype(np.float32) / w_sum, v_cw.astype(np.float32) / w_sum)
    )

    # 3. High-saturation center-weighted Hue histogram + vivid ratios (18 + 2 = 20)
    vivid_mask = (s_flat >= 50) & (v_flat >= 35)
    vivid_w = w_flat * vivid_mask.astype(np.float32)
    vivid_w_sum = float(vivid_w.sum())
    if vivid_w_sum > 1e-4:
        h_vivid, _ = np.histogram(h_flat, bins=18, range=(0, 180), weights=vivid_w)
        h_vivid = h_vivid.astype(np.float32) / vivid_w_sum
    else:
        h_vivid = np.zeros(18, dtype=np.float32)
    vivid_global_ratio = float(np.mean(vivid_mask))
    vivid_center_ratio = float(vivid_w_sum / w_sum)
    feat_vivid = np.concatenate((h_vivid, np.array([vivid_global_ratio, vivid_center_ratio], dtype=np.float32)))

    # 4. LAB moments: mean, std, q10, q50, q90 on global & center ROI (15 + 15 = 30)
    lab_center = lab[_COLOR_CENTER_MASK_48]
    lab_border = lab[_COLOR_BORDER_MASK_48]
    lab_all = lab.reshape(-1, 3)

    lab_stats: list[float] = []
    for arr in (lab_all, lab_center):
        means = arr.mean(axis=0) / 255.0
        stds = arr.std(axis=0) / 255.0
        q10, q50, q90 = np.percentile(arr, [10, 50, 90], axis=0) / 255.0
        lab_stats.extend(means.tolist())
        lab_stats.extend(stds.tolist())
        lab_stats.extend(q10.tolist())
        lab_stats.extend(q50.tolist())
        lab_stats.extend(q90.tolist())
    feat_lab = np.array(lab_stats, dtype=np.float32)

    # 5. Center vs border contrast features (8)
    s_center = s_chan[_COLOR_CENTER_MASK_48].astype(np.float32)
    s_border = s_chan[_COLOR_BORDER_MASK_48].astype(np.float32)
    v_center = v_chan[_COLOR_CENTER_MASK_48].astype(np.float32)
    v_border = v_chan[_COLOR_BORDER_MASK_48].astype(np.float32)

    lab_diff = (lab_center.mean(axis=0) - lab_border.mean(axis=0)) / 255.0
    s_diff = float(s_center.mean() - s_border.mean()) / 255.0
    v_diff = float(v_center.mean() - v_border.mean()) / 255.0
    white_center = float(np.mean((s_center < 45.0) & (v_center > 175.0)))
    white_border = float(np.mean((s_border < 45.0) & (v_border > 175.0)))
    bright_excess = float(np.mean(v_center > (float(v_border.mean()) + 25.0)))
    feat_contrast = np.array(
        [
            float(lab_diff[0]),
            float(lab_diff[1]),
            float(lab_diff[2]),
            s_diff,
            v_diff,
            white_center,
            white_border,
            bright_excess,
        ],
        dtype=np.float32,
    )

    # 6. Soft color-region ratios in global & center ROI (12)
    def _color_ratios(h_arr: np.ndarray, s_arr: np.ndarray, v_arr: np.ndarray) -> list[float]:
        sat = (s_arr >= 45) & (v_arr >= 35)
        red = sat & ((h_arr <= 12) | (h_arr >= 165))
        yellow = sat & (h_arr >= 15) & (h_arr <= 38)
        green = sat & (h_arr >= 39) & (h_arr <= 88)
        blue = sat & (h_arr >= 92) & (h_arr <= 140)
        white = (s_arr < 48) & (v_arr >= 175)
        neutral = (s_arr < 48) & (v_arr < 175)
        return [
            float(np.mean(red)),
            float(np.mean(yellow)),
            float(np.mean(green)),
            float(np.mean(blue)),
            float(np.mean(white)),
            float(np.mean(neutral)),
        ]

    feat_ratios = np.array(
        _color_ratios(h_chan, s_chan, v_chan)
        + _color_ratios(
            h_chan[_COLOR_CENTER_MASK_48],
            s_chan[_COLOR_CENTER_MASK_48],
            v_chan[_COLOR_CENTER_MASK_48],
        ),
        dtype=np.float32,
    )

    return np.concatenate((feat_glob_hsv, feat_cw_hsv, feat_vivid, feat_lab, feat_contrast, feat_ratios)).astype(
        np.float32
    )


def _compute_fast_hog(gray_48x32: np.ndarray) -> np.ndarray:
    """Compute a fast pure-OpenCV+NumPy HOG descriptor on a 32x48 (H x W) grayscale image.

    Uses 8x8 pixel cells (4x6 cells), 9 unsigned orientation bins (0..180 deg),
    and overlapping 2x2 cell blocks (3x5 = 15 blocks) with L2-Hys normalization.
    Returns a 1D float32 vector of length 540.
    """
    gx = cv2.Sobel(gray_48x32, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray_48x32, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)

    n_bins = 9
    bin_width = 180.0 / n_bins  # 20 deg
    bin_float = angle / bin_width
    bin_low = np.floor(bin_float).astype(np.int32) % n_bins
    bin_high = (bin_low + 1) % n_bins
    frac = bin_float - np.floor(bin_float)
    w_high = mag * frac
    w_low = mag * (1.0 - frac)

    # Reshape into (4, 8, 6, 8) -> (4, 6, 64)
    ny, nx = 4, 6
    b_low_cells = bin_low.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(ny, nx, 64)
    b_high_cells = bin_high.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(ny, nx, 64)
    w_low_cells = w_low.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(ny, nx, 64)
    w_high_cells = w_high.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(ny, nx, 64)

    cell_hist = np.zeros((ny, nx, n_bins), dtype=np.float32)
    for b in range(n_bins):
        cell_hist[:, :, b] = (
            np.sum(np.where(b_low_cells == b, w_low_cells, 0.0), axis=2)
            + np.sum(np.where(b_high_cells == b, w_high_cells, 0.0), axis=2)
        )

    # Assemble 2x2 overlapping blocks (3 x 5 x 36)
    blocks = np.concatenate(
        (
            cell_hist[:-1, :-1, :],
            cell_hist[:-1, 1:, :],
            cell_hist[1:, :-1, :],
            cell_hist[1:, 1:, :],
        ),
        axis=2,
    )
    norm = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks / norm, 0.2)
    norm2 = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + 1e-6)
    blocks = blocks / norm2
    return blocks.ravel().astype(np.float32)


def extract_vehicle_type_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract HOG + aspect-ratio + contour compactness + wheel-arch features for vehicle crops.

    Returns a 1D float32 feature vector of length 568.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    h0, w0 = image_bgr.shape[:2]
    ar = float(w0) / float(max(1, h0))
    log_ar = math.log(max(0.15, min(10.0, ar)))
    ar_clamped = min(ar, 4.0) / 4.0

    if image_bgr.ndim == 2:
        gray_full = image_bgr
    else:
        gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    interp = cv2.INTER_AREA if (h0 > 32 or w0 > 48) else cv2.INTER_LINEAR
    gray = cv2.resize(gray_full, (48, 32), interpolation=interp)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. Fast HOG features (540 dims)
    hog_feat = _compute_fast_hog(blurred)

    # 2. Canny edge map & spatial edge density grid (3x4 = 12 dims)
    med = float(np.median(blurred))
    lo = int(max(15.0, 0.66 * med))
    hi = int(min(255.0, max(lo + 30.0, 1.33 * med)))
    edges = cv2.Canny(blurred, lo, hi)
    edge_bin = (edges > 0).astype(np.float32)

    grid_feats: list[float] = []
    row_splits = (0, 11, 21, 32)
    col_splits = (0, 12, 24, 36, 48)
    for r0, r1 in zip(row_splits[:-1], row_splits[1:]):
        for c0, c1 in zip(col_splits[:-1], col_splits[1:]):
            grid_feats.append(float(edge_bin[r0:r1, c0:c1].mean()))

    # 3. Contour compactness / silhouette geometry (7 dims)
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = float(48 * 32)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        bx, by, bw, bh = cv2.boundingRect(largest)
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))

        fill_total = area / total_area
        fill_bbox = area / float(max(1, bw * bh))
        bbox_ar = float(bw) / float(max(1, bh))
        compactness = (4.0 * math.pi * area) / (perim * perim + 1e-6)
        solidity = area / (hull_area + 1e-6)
        cx = (bx + 0.5 * bw) / 48.0
        cy = (by + 0.5 * bh) / 32.0
    else:
        fill_total, fill_bbox, bbox_ar, compactness, solidity, cx, cy = (
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.5,
            0.5,
        )

    contour_feats = [fill_total, fill_bbox, min(bbox_ar, 4.0) / 4.0, compactness, solidity, cx, cy]

    # 4. Lower-band wheel-arch / dark-region statistics (6 dims)
    lower = blurred[20:32, :]
    dark_thresh = max(30.0, float(np.percentile(blurred, 28)))
    dark_lower = (lower < dark_thresh).astype(np.float32)
    q_means = [float(dark_lower[:, i * 12 : (i + 1) * 12].mean()) for i in range(4)]
    lower_edge = float(edge_bin[20:32, :].mean())
    lr_sym = 1.0 - abs(q_means[0] - q_means[3])
    wheel_feats = q_means + [lower_edge, lr_sym]

    geom = np.array([ar_clamped, log_ar, min(ar, 6.0) / 6.0] + contour_feats + grid_feats + wheel_feats, dtype=np.float32)
    return np.concatenate((hog_feat, geom)).astype(np.float32)


class _OpenCVXMLMLP:
    """Lightweight 2-layer ReLU MLP stored in standard OpenCV XML format."""

    def __init__(
        self,
        classes: tuple[str, ...],
        mean: np.ndarray,
        std: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
    ) -> None:
        self.classes = classes
        self.mean = mean.astype(np.float32).ravel()
        self.std = np.maximum(std.astype(np.float32).ravel(), 1e-5)
        self.w1 = w1.astype(np.float32)
        self.b1 = b1.astype(np.float32).ravel()
        self.w2 = w2.astype(np.float32)
        self.b2 = b2.astype(np.float32).ravel()

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        x = (features.astype(np.float32).ravel() - self.mean) / self.std
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        probs = exp_l / float(np.sum(exp_l) + 1e-12)
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])

    def save_xml(self, path: str | Path) -> None:
        """Serialize model weights to OpenCV XML (Unicode-path safe on Windows)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fs = cv2.FileStorage(".xml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
        fs.write("model_type", "opencv_xml_mlp_v1")
        fs.write("classes_csv", ",".join(self.classes))
        fs.write("mean", self.mean.reshape(1, -1))
        fs.write("std", self.std.reshape(1, -1))
        fs.write("W1", self.w1)
        fs.write("b1", self.b1.reshape(1, -1))
        fs.write("W2", self.w2)
        fs.write("b2", self.b2.reshape(1, -1))
        xml_str = fs.releaseAndGetString()
        target.write_text(xml_str, encoding="utf-8")

    @classmethod
    def load_xml(cls, path: str | Path) -> "_OpenCVXMLMLP":
        """Load model weights from OpenCV XML (Unicode-path safe on Windows)."""
        src = Path(path)
        xml_str = src.read_text(encoding="utf-8")
        fs = cv2.FileStorage(xml_str, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        if not fs.isOpened():
            raise RuntimeError(f"Failed to parse OpenCV XML model: {src}")
        try:
            classes_csv = fs.getNode("classes_csv").string()
            classes = tuple(c.strip() for c in classes_csv.split(",") if c.strip())
            mean = fs.getNode("mean").mat()
            std = fs.getNode("std").mat()
            w1 = fs.getNode("W1").mat()
            b1 = fs.getNode("b1").mat()
            w2 = fs.getNode("W2").mat()
            b2 = fs.getNode("b2").mat()
        finally:
            fs.release()
        if not classes or w1 is None or w2 is None or mean is None or std is None:
            raise RuntimeError(f"Incomplete model fields in: {src}")
        return cls(classes=classes, mean=mean, std=std, w1=w1, b1=b1, w2=w2, b2=b2)


class LightweightVisionClassifier:
    """Fast local CPU classifier for vehicle color badges and vehicle appearance types.

    Automatically loads trained OpenCV XML models from ``code/scenes/vla/models/``
    when available, with graceful fallback to rule-based OpenCV heuristics if model
    weights are absent.
    """

    def __init__(self, models_dir: str | Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else _DEFAULT_MODELS_DIR
        self._color_model: _OpenCVXMLMLP | None = None
        self._vehicle_model: _OpenCVXMLMLP | None = None
        self._load_models()

    def _load_models(self) -> None:
        color_path = self.models_dir / "color_badge_model.xml"
        if color_path.is_file():
            try:
                self._color_model = _OpenCVXMLMLP.load_xml(color_path)
            except Exception:
                self._color_model = None

        vehicle_path = self.models_dir / "vehicle_type_model.xml"
        if vehicle_path.is_file():
            try:
                self._vehicle_model = _OpenCVXMLMLP.load_xml(vehicle_path)
            except Exception:
                self._vehicle_model = None

    @property
    def has_color_model(self) -> bool:
        return self._color_model is not None

    @property
    def has_vehicle_model(self) -> bool:
        return self._vehicle_model is not None

    def predict_color_badge(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Predict badge color in ``{blue, red, green, yellow, white, none}`` with confidence."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        if self._color_model is not None:
            feats = extract_color_badge_features(image_bgr)
            return self._color_model.predict(feats)

        # Graceful fallback to rule-based HSV classifier.
        res = classify_color_badge(image_bgr)
        if res.color != "unknown":
            return res.color, float(res.confidence)

        # Check for a centered bright white badge on a darker background.
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        roi = hsv[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
        white_ratio = float(np.mean((roi[:, :, 1] < 45) & (roi[:, :, 2] > 185)))
        if white_ratio >= 0.35:
            return "white", min(0.9, white_ratio)
        return "none", 0.7

    def predict_vehicle_type(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Predict vehicle type in ``{tricycle, sedan, suv, truck, bus}`` with confidence."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        if self._vehicle_model is not None:
            feats = extract_vehicle_type_features(image_bgr)
            return self._vehicle_model.predict(feats)

        # Graceful fallback heuristic based on crop aspect ratio.
        h, w = image_bgr.shape[:2]
        ar = float(w) / float(max(1, h))
        if ar < 1.15:
            return "tricycle", 0.55
        if ar < 1.65:
            return "suv", 0.50
        if ar < 2.25:
            return "sedan", 0.50
        if ar < 2.85:
            return "truck", 0.50
        return "bus", 0.55
