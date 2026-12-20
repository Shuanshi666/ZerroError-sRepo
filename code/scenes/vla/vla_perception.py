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
import logging
import math
from pathlib import Path
import re
import threading
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

_logger = logging.getLogger(__name__)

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

            try:
                self._engine = RapidOCR(
                    use_cls=False,
                    intra_op_num_threads=4,
                    inter_op_num_threads=1,
                    det_limit_type="max",
                    det_limit_side_len=960,
                )
            except TypeError:
                try:
                    self._engine = RapidOCR(
                        use_cls=False,
                        intra_op_num_threads=4,
                        inter_op_num_threads=1,
                    )
                except TypeError:
                    self._engine = RapidOCR()
        return self._engine

    def warm_up(self) -> None:
        """Eagerly load ONNX OCR sessions and run a tiny dummy inference before the scene timer starts."""
        try:
            engine = self._get_engine()
            dummy = np.full((64, 160, 3), 240, dtype=np.uint8)
            engine(dummy)
        except Exception:
            pass

    @staticmethod
    def preprocess_frame(
        image: np.ndarray,
        input_format: str = "bgr",
        roi: tuple[float, float, float, float] | None = None,
        enhance_contrast: bool = True,
        min_height: int = 0,
        pad_px: int = 0,
        max_side: int = 960,
    ) -> np.ndarray:
        """Crop ROI, convert to BGR, optionally downscale/upscale/pad and apply CLAHE contrast enhancement.

        Args:
            image: Input OpenCV image (H x W x 3 or grayscale H x W).
            input_format: "bgr" or "rgb".
            roi: Optional crop box (x1, y1, x2, y2). Values in [0, 1] are treated
                 as normalized coordinates; values > 1 are treated as pixel coordinates.
            enhance_contrast: Whether to apply gentle LAB CLAHE contrast enhancement.
            min_height: If > 0 and cropped height < min_height, upscale proportionally.
            pad_px: Optional white border padding in pixels around the crop.
            max_side: If > 0 and max(H, W) > max_side after ROI crop, downscale proportionally.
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

        if max_side > 0:
            cur_max = max(frame.shape[0], frame.shape[1])
            if cur_max > max_side:
                scale = float(max_side) / float(cur_max)
                frame = cv2.resize(
                    frame,
                    (max(1, int(round(frame.shape[1] * scale))), max(1, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )

        if min_height > 0 and frame.shape[0] < min_height:
            scale = float(min_height) / float(max(1, frame.shape[0]))
            new_w = max(1, int(round(frame.shape[1] * scale)))
            if new_w > 1280:
                scale = 1280.0 / float(max(1, frame.shape[1]))
                new_w = 1280
                min_h_eff = max(1, int(round(frame.shape[0] * scale)))
            else:
                min_h_eff = min_height
            frame = cv2.resize(
                frame,
                (new_w, min_h_eff),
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
        max_side: int = 960,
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
            max_side=max_side,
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


class AsyncOCRWorker:
    """Single-thread non-blocking background OCR worker with latest-slot overwrite.

    Eliminates 2-5 s synchronous RapidOCR control-loop freezes by running OCR jobs on a single
    daemon thread with a 1-slot latest-frame overwrite buffer (ZERO queue buildup, ZERO main-loop
    blocking). When ``sync_mode=True``, jobs run inline so unit tests with mock OCRs stay 100%
    deterministic and synchronous.
    """

    def __init__(self, sync_mode: bool = False, name: str = "AsyncOCRWorker") -> None:
        self.sync_mode = bool(sync_mode)
        self._name = name
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending_job: tuple[int, Callable[[], Any]] | None = None
        self._results: deque[tuple[int, Any]] = deque(maxlen=8)
        self._generation: int = 0
        self._busy: bool = False
        self._stop_flag: bool = False
        self._thread: threading.Thread | None = None

    @property
    def is_busy(self) -> bool:
        if self.sync_mode:
            return False
        with self._lock:
            return self._busy or (self._pending_job is not None)

    def start(self) -> None:
        if self.sync_mode:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_flag = False
            self._thread = threading.Thread(target=self._run_loop, name=self._name, daemon=True)
            self._thread.start()

    def submit(self, job_fn: Callable[[], Any]) -> bool:
        """Schedule a callable OCR job. Overwrites any unstarted stale job; never blocks."""
        if self.sync_mode:
            try:
                res = job_fn()
            except Exception as exc:  # pragma: no cover
                _logger.warning("%s sync job error: %s", self._name, exc)
                return False
            if res is not None:
                self._results.append((self._generation, res))
            return True

        self.start()
        with self._lock:
            self._pending_job = (self._generation, job_fn)
        self._wake.set()
        return True

    def poll(self) -> list[Any]:
        """Drain and return all completed results from the current generation without blocking."""
        with self._lock:
            gen = self._generation
            out = [res for r_gen, res in self._results if r_gen == gen]
            self._results.clear()
        return out

    def reset(self) -> None:
        """Invalidate any in-flight jobs and clear pending/completed buffers."""
        with self._lock:
            self._generation += 1
            self._pending_job = None
            self._results.clear()

    def stop(self) -> None:
        """Gracefully signal the background daemon thread to exit."""
        with self._lock:
            self._stop_flag = True
            self._pending_job = None
            self._results.clear()
            thread = self._thread
        self._wake.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.25)

    def _run_loop(self) -> None:
        while True:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            while True:
                with self._lock:
                    if self._stop_flag:
                        self._busy = False
                        return
                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        self._busy = False
                        break
                    self._busy = True
                    job_gen, fn = job

                try:
                    res = fn()
                except Exception as exc:  # pragma: no cover
                    _logger.warning("%s async job error: %s", self._name, exc)
                    res = None

                with self._lock:
                    if res is not None and job_gen == self._generation and not self._stop_flag:
                        self._results.append((job_gen, res))
                    if self._pending_job is None:
                        self._busy = False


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


_CHINESE_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _chinese_number_to_float(token: str) -> float | None:
    """Convert Arabic or simple Chinese numerals (e.g., '两', '一百', '九十', '半') to float."""
    s = token.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    if s == "半":
        return 0.5
    total = 0
    curr = 0
    matched_any = False
    for ch in s:
        if ch in _CHINESE_DIGITS:
            curr = _CHINESE_DIGITS[ch]
            matched_any = True
        elif ch == "十":
            total += (curr if curr > 0 else 1) * 10
            curr = 0
            matched_any = True
        elif ch == "百":
            total += (curr if curr > 0 else 1) * 100
            curr = 0
            matched_any = True
        else:
            return None
    return float(total + curr) if matched_any else None


_TIME_PHRASE_RE = re.compile(
    r"(?P<phrase>(?:最迟在|最迟于|最迟|最晚在|最晚于|最晚|必须在|必须于|务必在|务必于|至多在|至多|请在|请于|需要在|需在|要求在|限定在|限制在|限于|限时在|限时|限定|限|在|于)?\s*"
    r"(?P<val>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百半]+)\s*"
    r"(?P<unit>秒钟|秒|分钟|分|min|s|S)\s*"
    r"(?:时间限制内|时间内|的时间内|以内|之内|内)?)"
)

_OCR_TYPO_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("井且", "并且"),
    ("井全程", "并全程"),
    ("小于等干", "小于等于"),
    ("不得超讨", "不得超过"),
    ("停军", "停车"),
    ("停靠军", "停靠"),
    ("一单兀", "一单元"),
    ("二单兀", "二单元"),
    ("三单兀", "三单元"),
)


def normalize_vla_ocr_text(
    raw_text: str,
    buildings: Sequence[BuildingInfo] = (),
) -> str:
    """Repair common PP-OCRv4 Chinese glyph confusions and fuzzy-match building names in OCR text."""
    text = raw_text.strip()
    if not text:
        return text
    for bad, good in _OCR_TYPO_REPLACEMENTS:
        if bad in text:
            text = text.replace(bad, good)

    if not buildings:
        return text

    # Fuzzy building-name span correction (e.g. "147培训套地" -> "147培训基地", "锦汇华座B栋" -> "锦汇华庭B栋")
    best_span: tuple[float, int, int, str] | None = None
    for bld in buildings:
        bname = str(getattr(bld, "name", "") or "").strip()
        if len(bname) < 3 or bname in text:
            continue
        b_alnum = re.findall(r"[A-Za-z0-9]+", bname.upper())
        blen = len(bname)
        for win_len in (blen, blen - 1, blen + 1):
            if win_len < 3 or win_len > len(text):
                continue
            for start in range(0, len(text) - win_len + 1):
                sub = text[start : start + win_len]
                # Require any ASCII building code/number (e.g. "147", "B") to agree
                if b_alnum and re.findall(r"[A-Za-z0-9]+", sub.upper()) != b_alnum:
                    continue
                sim = normalized_levenshtein_similarity(sub, bname)
                if sim >= 0.68:
                    if best_span is None or sim > best_span[0]:
                        best_span = (sim, start, start + win_len, bname)

    if best_span is not None:
        _, s_idx, e_idx, replacement = best_span
        text = text[:s_idx] + replacement + text[e_idx:]
    return text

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
    "停稳",
    "停下",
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
    r"(?=(?:并且|且|同时)?(?:行驶全程|全程|途中|中途|行驶中|行驶过程中?)?(?:最高车速|最高时速|时速|速度|车速)?(?:须|必须)?(?:不得超过|不超过|小于等于|不大于|≤|<=|低于|限速))"
)


def _parse_time_seconds(val_str: str, unit_str: str) -> float | None:
    val = _chinese_number_to_float(val_str)
    if val is None:
        return None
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


_STICKER_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"sticker[_-]?\d{1,4}"
    r"|[A-Za-z]{1,3}[-_ ]?\d{1,4}"
    r"|\d{1,4}[-_ ]?[A-Za-z]{1,3}"
    r")(?!\s*(?:km|m/s|mph|min|sec|秒|分|栋|座|单元|号楼))(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def detect_signboard_crops(
    image_bgr: np.ndarray,
    max_crops: int = 3,
) -> list[np.ndarray]:
    """Locate prominent rectangular signboards/panels and return perspective-rectified crops.

    Prioritizes MetaCar's high-contrast yellow instruction boards via fast HSV segmentation
    (with slight padding so edge glyphs are never clipped), then falls back to downscaled Canny
    quadrilateral detection for white/blue/neutral rule boards.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    if h < 48 or w < 48:
        return []

    img_area = float(h * w)
    candidates: list[tuple[float, np.ndarray]] = []

    # Work on a downscaled copy when frame is large (>960 px wide) for 4x faster contour detection
    scale = min(1.0, 960.0 / float(max(w, 1)))
    work = cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 0.99 else image_bgr
    wh, ww = work.shape[:2]
    work_area = float(wh * ww)

    # 1. Fast HSV yellow & blue signboard detectors (MetaCar VLA Task 1/3 boards)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, np.array([15, 65, 95]), np.array([39, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([95, 75, 65]), np.array([132, 255, 255]))
    k_y = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    inv_s = 1.0 / scale
    for mask, prio_mult in ((yellow_mask, 2.5), (blue_mask, 1.8)):
        m_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_y, iterations=2)
        m_contours, _ = cv2.findContours(m_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in m_contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.0025 * work_area or area > 0.85 * work_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            ar = float(bw) / float(max(1, bh))
            if not (0.60 <= ar <= 6.8):
                continue
            pad_x = max(6, int(round(bw * inv_s * 0.06)))
            pad_y = max(5, int(round(bh * inv_s * 0.06)))
            x1 = max(0, int(round(bx * inv_s)) - pad_x)
            y1 = max(0, int(round(by * inv_s)) - pad_y)
            x2 = min(w, int(round((bx + bw) * inv_s)) + pad_x)
            y2 = min(h, int(round((by + bh) * inv_s)) + pad_y)
            if (x2 - x1) >= 36 and (y2 - y1) >= 18:
                candidates.append((area * inv_s * inv_s * prio_mult, image_bgr[y1:y2, x1:x2].copy()))

    # 2. General Canny quadrilateral detector (handles white/neutral/rotated rule boards)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.004 * work_area or area > 0.88 * work_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32) * inv_s
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1).ravel()
            ordered = np.array(
                [
                    pts[int(np.argmin(s))],
                    pts[int(np.argmin(diff))],
                    pts[int(np.argmax(s))],
                    pts[int(np.argmax(diff))],
                ],
                dtype=np.float32,
            )
            # Slightly expand quad outward by 4% around centroid so edge characters are never cropped
            ctr = ordered.mean(axis=0, keepdims=True)
            ordered = np.clip(ctr + (ordered - ctr) * 1.04, [0.0, 0.0], [w - 1.0, h - 1.0]).astype(np.float32)
            w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
            w_bot = float(np.linalg.norm(ordered[2] - ordered[3]))
            h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
            h_right = float(np.linalg.norm(ordered[2] - ordered[1]))
            dst_w = int(max(w_top, w_bot))
            dst_h = int(max(h_left, h_right))
            if dst_w < 36 or dst_h < 18:
                continue
            ar = float(dst_w) / float(max(1, dst_h))
            if not (0.55 <= ar <= 8.0):
                continue
            dst = np.array(
                [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                dtype=np.float32,
            )
            mat = cv2.getPerspectiveTransform(ordered, dst)
            warped = cv2.warpPerspective(image_bgr, mat, (dst_w, dst_h))
            candidates.append((area * inv_s * inv_s, warped))

    candidates.sort(key=lambda kv: kv[0], reverse=True)
    return [c[1] for c in candidates[:max_crops]]


def normalize_sticker_code(raw: str, preserve_hyphen: bool = True) -> str:
    """Normalize a raw sticker OCR string while preserving canonical separator formats (e.g. C-02, A102)."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if cleaned.lower().startswith("sticker"):
        m = re.match(r"sticker[_ -]?(\d{1,4})", cleaned, re.IGNORECASE)
        if m:
            return f"sticker_{m.group(1)}"
    cleaned = re.sub(r"\s+", "", cleaned)
    if preserve_hyphen and "-" in cleaned:
        parts = [p for p in cleaned.split("-") if p]
        return "-".join(parts).upper()
    return re.sub(r"[-_ ]+", "", cleaned).upper()


_SIGNBOARD_LINE_KEYWORDS: tuple[str, ...] = (
    "禁止",
    "允许",
    "不得",
    "规则",
    "三轮",
    "小轿车",
    "标识",
    "区域",
    "停放",
    "任务",
    "违规",
    "检测",
    "到达",
    "秒内",
    "km/h",
    "限速",
)


@dataclass(frozen=True)
class StickerDetection:
    """Localized alphanumeric vehicle sticker detection in original image pixel coordinates."""

    code: str
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    raw_text: str


def extract_sticker_detections(
    image_bgr: np.ndarray,
    ocr: SignboardOCR | None = None,
    min_score: float = 0.35,
    roi: tuple[float, float, float, float] | None = None,
    preserve_hyphen: bool = True,
    min_height: int = 0,
    pad_px: int = 8,
    max_side: int = 960,
    ignore_signboard_lines: bool = True,
) -> list[StickerDetection]:
    """Detect vehicle sticker IDs and return exact bounding boxes in ORIGINAL image coordinates."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    orig_h, orig_w = image_bgr.shape[:2]
    ix1, iy1, ix2, iy2 = 0, 0, orig_w, orig_h
    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        if max(abs(rx1), abs(ry1), abs(rx2), abs(ry2)) <= 1.0:
            ix1 = max(0, min(orig_w - 1, int(round(rx1 * orig_w))))
            iy1 = max(0, min(orig_h - 1, int(round(ry1 * orig_h))))
            ix2 = max(ix1 + 1, min(orig_w, int(round(rx2 * orig_w))))
            iy2 = max(iy1 + 1, min(orig_h, int(round(ry2 * orig_h))))
        else:
            ix1 = max(0, min(orig_w - 1, int(round(rx1))))
            iy1 = max(0, min(orig_h - 1, int(round(ry1))))
            ix2 = max(ix1 + 1, min(orig_w, int(round(rx2))))
            iy2 = max(iy1 + 1, min(orig_h, int(round(ry2))))

    crop_w = max(1, ix2 - ix1)
    crop_h = max(1, iy2 - iy1)
    scale_x = 1.0
    scale_y = 1.0
    cur_w, cur_h = crop_w, crop_h
    if max_side > 0:
        cur_max = max(cur_h, cur_w)
        if cur_max > max_side:
            s = float(max_side) / float(cur_max)
            cur_w = max(1, int(round(cur_w * s)))
            cur_h = max(1, int(round(cur_h * s)))
    if min_height > 0 and cur_h < min_height:
        s = float(min_height) / float(max(1, cur_h))
        new_w = max(1, int(round(cur_w * s)))
        if new_w > 1280:
            s = 1280.0 / float(max(1, cur_w))
            cur_w = 1280
            cur_h = max(1, int(round(cur_h * s)))
        else:
            cur_w = new_w
            cur_h = min_height
    scale_x = float(cur_w) / float(crop_w)
    scale_y = float(cur_h) / float(crop_h)

    reader = ocr if ocr is not None else SignboardOCR(min_score=min_score, enhance_contrast=False)
    result = reader.recognize(
        image_bgr,
        input_format="bgr",
        roi=roi,
        enhance_contrast=False,
        min_score=min_score,
        min_height=min_height,
        pad_px=pad_px,
        line_separator=" ",
        max_side=max_side,
    )

    found: list[StickerDetection] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for det in result.detections:
        raw = det.text.strip()
        if not raw:
            continue
        if ignore_signboard_lines and any(kw in raw for kw in _SIGNBOARD_LINE_KEYWORDS):
            continue
        ox1 = int(max(0, min(orig_w - 1, math.floor((det.x_min - pad_px) / max(scale_x, 1e-6) + ix1))))
        oy1 = int(max(0, min(orig_h - 1, math.floor((det.y_min - pad_px) / max(scale_y, 1e-6) + iy1))))
        ox2 = int(max(ox1 + 1, min(orig_w, math.ceil((det.x_max - pad_px) / max(scale_x, 1e-6) + ix1))))
        oy2 = int(max(oy1 + 1, min(orig_h, math.ceil((det.y_max - pad_px) / max(scale_y, 1e-6) + iy1))))
        for match in _STICKER_ID_RE.finditer(raw):
            code = normalize_sticker_code(match.group(1), preserve_hyphen=preserve_hyphen)
            if not code:
                continue
            # Reject rule codes like R01/R02 when embedded in a Chinese rule sentence
            if ignore_signboard_lines and re.fullmatch(r"R0?[1-9]", code) and re.search(r"[\u4e00-\u9fff]", raw):
                continue
            key = (code, ox1 // 12, oy1 // 12)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            found.append(
                StickerDetection(
                    code=code,
                    bbox_xyxy=(ox1, oy1, ox2, oy2),
                    score=float(det.score),
                    raw_text=raw,
                )
            )
    return found


def extract_sticker_ids(
    image_bgr: np.ndarray,
    ocr: SignboardOCR | None = None,
    min_score: float = 0.4,
    roi: tuple[float, float, float, float] | None = None,
    preserve_hyphen: bool = True,
) -> list[str]:
    """Detect and return normalized alphanumeric vehicle sticker IDs from a BGR frame."""
    reader = ocr if ocr is not None else SignboardOCR(min_score=min_score, enhance_contrast=False)
    candidates: list[str] = []

    for enhance in (False, True):
        result = reader.recognize(
            image_bgr,
            input_format="bgr",
            roi=roi,
            enhance_contrast=enhance,
            min_score=min_score,
            min_height=96,
            pad_px=16,
            line_separator=" ",
        )
        for det in result.detections:
            candidates.append(det.text)
        if result.text:
            candidates.append(result.text)
        if candidates and not enhance:
            # Fast exit when crisp raw pass already finds a sticker token
            if any(_STICKER_ID_RE.search(c) for c in candidates):
                break

    found: list[str] = []
    seen: set[str] = set()
    for text in candidates:
        for match in _STICKER_ID_RE.finditer(text):
            code = normalize_sticker_code(match.group(1), preserve_hyphen=preserve_hyphen)
            if code and code not in seen:
                seen.add(code)
                found.append(code)
    return found


class StickerIDTracker:
    """Per-vehicle multi-frame weighted consensus tracker for sticker IDs."""

    def __init__(self, min_votes: int = 2) -> None:
        self.min_votes = max(1, int(min_votes))
        self._votes: dict[str, Counter[str]] = {}

    def reset(self) -> None:
        self._votes.clear()

    def update(self, vehicle_key: int | str, sticker_ids: Sequence[str], weight: float = 1.0) -> str | None:
        key = str(vehicle_key)
        bucket = self._votes.setdefault(key, Counter())
        w_int = max(1, int(round(weight * 10)))
        for sid in sticker_ids:
            norm = normalize_sticker_code(sid, preserve_hyphen=True)
            if norm:
                bucket[norm] += w_int
        return self.get_best(key)

    def get_best(self, vehicle_key: int | str, require_consensus: bool = True) -> str | None:
        bucket = self._votes.get(str(vehicle_key))
        if not bucket:
            return None
        best_code, score = bucket.most_common(1)[0]
        if require_consensus and score < self.min_votes * 10:
            return None
        return best_code

    def is_confirmed(self, vehicle_key: int | str) -> bool:
        return self.get_best(vehicle_key, require_consensus=True) is not None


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
    "orange": "橙色",
    "purple": "紫色",
    "white": "白色",
    "black": "黑色",
    "unknown": "未知",
}


def classify_color_badge(
    image_bgr: np.ndarray,
    min_ratio: float = 0.02,
    include_extended: bool = False,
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

    ratios: dict[str, float] = {
        "red": float(np.count_nonzero(red_mask)) / total_pixels,
        "yellow": float(np.count_nonzero(yellow_mask)) / total_pixels,
        "green": float(np.count_nonzero(green_mask)) / total_pixels,
        "blue": float(np.count_nonzero(blue_mask)) / total_pixels,
    }
    if include_extended:
        orange_mask = cv2.inRange(hsv, np.array([11, 90, 80]), np.array([17, 255, 255]))
        purple_mask = cv2.inRange(hsv, np.array([136, 65, 50]), np.array([168, 255, 255]))
        ratios["orange"] = float(np.count_nonzero(orange_mask)) / total_pixels
        ratios["purple"] = float(np.count_nonzero(purple_mask)) / total_pixels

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
    rule_code: str = "R01"
    secondary_vehicle_type: str | None = None


_ALLOW_ONLY_RE = re.compile(r"(?:仅允许|只允许|仅限|只限|只能|仅能|仅可供|仅可)")
_FORBID_RE = re.compile(r"(?:不得|禁止|严禁|不允许|不可|不能|禁停|勿停|谢绝)")
_RULE_CODE_RE = re.compile(
    r"(?:^|[\s\[【(（])(R[-_]?\d{1,3}|RULE[-_]?\d{1,3})(?=[\s\]】)）:：.\-\u4e00-\u9fff]|$)",
    re.IGNORECASE,
)
_RULE_NUM_PREFIX_RE = re.compile(r"^\s*(?:规则\s*|第\s*)?(\d{1,2})\s*[.、:：)）]\s*")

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
    ("白", "white"),
    ("黑色", "black"),
    ("黑", "black"),
    ("橙色", "orange"),
    ("紫色", "purple"),
)

_RULE_VEHICLE_TYPE_MAP: tuple[tuple[str, str], ...] = (
    ("三轮车", "tricycle"),
    ("电动三轮", "tricycle"),
    ("小轿车", "car"),
    ("小汽车", "car"),
    ("私家车", "car"),
    ("轿车", "car"),
    ("小车", "car"),
    ("越野车", "suv"),
    ("SUV", "suv"),
    ("suv", "suv"),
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

_VEHICLE_TYPE_ALIASES: dict[str, frozenset[str]] = {
    "car": frozenset({"car", "sedan", "suv"}),
    "sedan": frozenset({"sedan", "car"}),
    "suv": frozenset({"suv", "car"}),
    "tricycle": frozenset({"tricycle", "three_wheeler"}),
    "truck": frozenset({"truck", "van"}),
    "bus": frozenset({"bus"}),
    "motorcycle": frozenset({"motorcycle", "rider"}),
    "bicycle": frozenset({"bicycle", "bicycle_static", "ebike"}),
    "special_vehicle": frozenset({"special_vehicle"}),
}


def _extract_rule_code(text: str, default_index: int = 1) -> str:
    m = _RULE_CODE_RE.search(text)
    if m:
        raw = m.group(1).upper().replace("_", "").replace("-", "")
        if raw.startswith("RULE"):
            raw = "R" + raw[4:]
        num_part = raw[1:]
        if num_part.isdigit():
            return f"R{int(num_part):02d}"
        return raw
    m2 = _RULE_NUM_PREFIX_RE.match(text)
    if m2:
        return f"R{int(m2.group(1)):02d}"
    return f"R{default_index:02d}"


_RULE_OCR_TYPO_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("黄止", "禁止"),
    ("梦止", "禁止"),
    ("林止", "禁止"),
    ("楚止", "禁止"),
    ("慧止", "禁止"),
    ("焚止", "禁止"),
    ("禁正", "禁止"),
    ("禁上", "禁止"),
    ("三抢理", "三轮车"),
    ("三抢车", "三轮车"),
    ("三伦车", "三轮车"),
    ("三抡车", "三轮车"),
    ("三轮军", "三轮车"),
    ("三轮理", "三轮车"),
    ("三抢", "三轮车"),
    ("小桥车", "小轿车"),
    ("小较车", "小轿车"),
    ("小轿军", "小轿车"),
    ("小桥军", "小轿车"),
    ("不充许", "不允许"),
    ("不兄许", "不允许"),
    ("不允许多", "不允许"),
    ("仪允许", "仅允许"),
    ("汉允许", "仅允许"),
    ("仅充许", "仅允许"),
    ("篮色", "蓝色"),
    ("兰色", "蓝色"),
    ("虹色", "红色"),
    ("录色", "绿色"),
    ("禄色", "绿色"),
    ("簧色", "黄色"),
)

_RULE_CODE_OCR_FIX_RE = re.compile(
    r"(?<![A-Za-z0-9])[1IlPBKA](0[1-9]|[1-9]\d?)(?=\s*[:：.\-]?[\u4e00-\u9fff])"
)

_EXPLICIT_COLOR_MAP: tuple[tuple[str, str], ...] = (
    ("蓝色", "blue"),
    ("红色", "red"),
    ("绿色", "green"),
    ("黄色", "yellow"),
    ("白色", "white"),
    ("黑色", "black"),
    ("橙色", "orange"),
    ("紫色", "purple"),
)

_SINGLE_CHAR_COLOR_MAP: tuple[tuple[str, str], ...] = (
    ("蓝", "blue"),
    ("红", "red"),
    ("绿", "green"),
    ("黄", "yellow"),
    ("白", "white"),
    ("黑", "black"),
)

_SINGLE_COLOR_AFTER = frozenset("色标牌贴车小轿三货卡客摩电的")
_SINGLE_COLOR_BEFORE = frozenset("贴为带有禁限许")


def normalize_rule_ocr_text(raw_text: str) -> str:
    """Repair common distant/low-res PP-OCRv4 confusions on VLA Task 3 rule signboards."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    for bad, good in _RULE_OCR_TYPO_REPLACEMENTS:
        if bad in text:
            text = text.replace(bad, good)
    text = _RULE_CODE_OCR_FIX_RE.sub(r"R\1", text)
    return text


def _match_rule_color(cleaned: str) -> str | None:
    for keyword, normalized in _EXPLICIT_COLOR_MAP:
        if keyword in cleaned:
            return normalized
    for ch, normalized in _SINGLE_CHAR_COLOR_MAP:
        start = 0
        while True:
            idx = cleaned.find(ch, start)
            if idx < 0:
                break
            nxt = cleaned[idx + 1] if idx + 1 < len(cleaned) else ""
            prv = cleaned[idx - 1] if idx > 0 else ""
            if nxt != "止" and (nxt in _SINGLE_COLOR_AFTER or prv in _SINGLE_COLOR_BEFORE):
                return normalized
            start = idx + 1
    return None


def parse_function_zone_rule(rule_text: str, default_index: int = 1) -> FunctionZoneRule:
    """Parse Chinese function-zone rule text into a structured FunctionZoneRule.

    Examples:
        - "本区域仅允许贴蓝色标识的车辆停放。"
          -> FunctionZoneRule(mode="allow_only", feature_type="color", target_value="blue", rule_code="R01")
        - "R01不允许蓝色小轿车"
          -> FunctionZoneRule(mode="forbid", feature_type="color", target_value="blue", rule_code="R01", secondary_vehicle_type="car")
        - "R02: 三轮车不得停入本区域。"
          -> FunctionZoneRule(mode="forbid", feature_type="vehicle_type", target_value="tricycle", rule_code="R02")
    """
    cleaned = normalize_rule_ocr_text(rule_text)
    rule_code = _extract_rule_code(cleaned, default_index=default_index)

    if _FORBID_RE.search(cleaned):
        mode = "forbid"
    elif _ALLOW_ONLY_RE.search(cleaned):
        mode = "allow_only"
    else:
        mode = "forbid" if "不" in cleaned or "禁" in cleaned else "allow_only"

    matched_vtype: str | None = None
    for keyword, normalized in _RULE_VEHICLE_TYPE_MAP:
        if keyword in cleaned:
            matched_vtype = normalized
            break

    # Check color restriction first; preserve any explicit vehicle-type qualifier (e.g., "蓝色小轿车")
    # so a blue tricycle does not false-positive a "forbid blue sedan" rule!
    matched_color = _match_rule_color(cleaned)
    if matched_color is not None:
        return FunctionZoneRule(
            mode=mode,
            feature_type="color",
            target_value=matched_color,
            raw_text=cleaned,
            rule_code=rule_code,
            secondary_vehicle_type=matched_vtype,
        )

    if matched_vtype is not None:
        return FunctionZoneRule(
            mode=mode,
            feature_type="vehicle_type",
            target_value=matched_vtype,
            raw_text=cleaned,
            rule_code=rule_code,
        )

    return FunctionZoneRule(
        mode=mode,
        feature_type="unknown",
        target_value="unknown",
        raw_text=cleaned,
        rule_code=rule_code,
    )


def parse_function_zone_rules(board_text: str) -> list[FunctionZoneRule]:
    """Split a multi-rule function-zone signboard into all recognized FunctionZoneRule entries."""
    raw = normalize_rule_ocr_text(board_text)
    if not raw:
        return []
    # Split on newlines, semicolons, periods, or explicit rule code markers (with or without colon!)
    segments = [
        seg.strip()
        for seg in re.split(
            r"[\n;；。]+|(?=(?:R[-_]?\d{1,2}|规则\s*\d)\s*(?:[:：.\-]|[\u4e00-\u9fff]))",
            raw,
            flags=re.IGNORECASE,
        )
        if seg and seg.strip()
    ]
    rules: list[FunctionZoneRule] = []
    seen_codes: set[str] = set()
    idx = 1
    for seg in segments:
        parsed = parse_function_zone_rule(seg, default_index=idx)
        if parsed.feature_type == "unknown":
            continue
        code = parsed.rule_code
        if code in seen_codes:
            code = f"R{idx:02d}"
            parsed = FunctionZoneRule(
                mode=parsed.mode,
                feature_type=parsed.feature_type,
                target_value=parsed.target_value,
                raw_text=parsed.raw_text,
                rule_code=code,
                secondary_vehicle_type=parsed.secondary_vehicle_type,
            )
        seen_codes.add(parsed.rule_code)
        rules.append(parsed)
        idx += 1

    if not rules:
        single = parse_function_zone_rule(raw, default_index=1)
        if single.feature_type != "unknown":
            rules.append(single)
    return rules


def fuse_vehicle_type(
    visual_pred: str | None,
    visual_conf: float = 0.0,
    obstacle_type: Any = None,
    length_m: float = 0.0,
    width_m: float = 0.0,
    height_m: float = 0.0,
) -> tuple[str, float]:
    """Fuse visual vehicle-type MLP prediction with MetaCar ObstacleType and 3D dimensions."""
    scores: dict[str, float] = {
        "tricycle": 0.0,
        "sedan": 0.0,
        "suv": 0.0,
        "truck": 0.0,
        "bus": 0.0,
        "motorcycle": 0.0,
        "bicycle": 0.0,
        "special_vehicle": 0.0,
    }
    if visual_pred and visual_pred in scores:
        scores[visual_pred] += max(0.0, min(1.0, float(visual_conf))) * 1.15

    # Incorporate MetaCar ObstacleType prior (high precision for non-CAR classes)
    ot_name = getattr(obstacle_type, "name", str(obstacle_type or "")).upper()
    if ot_name == "TRUCK":
        scores["truck"] += 1.4
    elif ot_name == "BUS":
        scores["bus"] += 1.5
    elif ot_name == "SPECIAL_VEHICLE":
        scores["special_vehicle"] += 1.35
        scores["tricycle"] += 0.35
    elif ot_name == "MOTORCYCLE":
        scores["motorcycle"] += 1.15
        scores["tricycle"] += 0.50
    elif ot_name == "RIDER":
        scores["motorcycle"] += 0.85
        scores["tricycle"] += 0.60
    elif ot_name in ("BICYCLE", "BICYCLE_STATIC"):
        scores["bicycle"] += 1.15
        scores["tricycle"] += 0.55
    elif ot_name == "CAR":
        scores["sedan"] += 0.35
        scores["suv"] += 0.30

    # Incorporate physical 3D dimensions (L, W, H) — highly discriminative for tricycle / truck / bus
    if length_m > 0.4 and width_m > 0.3:
        if 1.75 <= length_m <= 3.45 and 0.88 <= width_m <= 1.60:
            # Classic electric/cargo tricycle footprint (far narrower/shorter than any 4-wheel sedan/SUV)
            scores["tricycle"] += 1.75
        elif length_m <= 3.3 and width_m <= 1.55:
            scores["tricycle"] += 1.25
        elif length_m >= 8.2:
            if height_m >= 2.7:
                scores["bus"] += 0.9
                scores["truck"] += 0.7
            else:
                scores["truck"] += 0.85
        elif length_m >= 5.6 and width_m >= 2.15:
            scores["truck"] += 0.85
        elif 3.6 <= length_m <= 5.4:
            if height_m >= 1.65:
                scores["suv"] += 0.45
            else:
                scores["sedan"] += 0.45

    best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
    total = sum(scores.values())
    conf = (best_score / total) if total > 1e-6 else 0.0
    return best_type, float(min(1.0, conf))


def is_function_zone_violation(
    rule: FunctionZoneRule,
    vehicle_color: str | None = None,
    vehicle_type: str | None = None,
) -> bool:
    """Evaluate whether a vehicle violates a parsed FunctionZoneRule."""
    if rule.feature_type == "color":
        actual_color = (vehicle_color or "unknown").lower()
        matches = actual_color == rule.target_value
        if matches and rule.secondary_vehicle_type is not None:
            actual_vtype = (vehicle_type or "").lower()
            if actual_vtype and actual_vtype != "unknown":
                aliases = _VEHICLE_TYPE_ALIASES.get(
                    rule.secondary_vehicle_type, frozenset({rule.secondary_vehicle_type})
                )
                matches = actual_vtype in aliases
    elif rule.feature_type == "vehicle_type":
        actual = (vehicle_type or "unknown").lower()
        aliases = _VEHICLE_TYPE_ALIASES.get(rule.target_value, frozenset({rule.target_value}))
        matches = actual in aliases
    else:
        return False

    if rule.mode == "allow_only":
        return not matches
    if rule.mode == "forbid":
        return matches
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

    # Fast integer bin indices for bincount (5-8x faster than np.histogram on 48x48 crops)
    h_bin = np.minimum((h_flat.astype(np.int32) * 18) // 180, 17)
    s_bin = (s_flat >> 5).astype(np.int32)
    v_bin = (v_flat >> 5).astype(np.int32)

    # 1. Global HSV histograms (18 + 8 + 8 = 34)
    inv_n = 1.0 / float(h_flat.size)
    feat_glob_hsv = np.concatenate(
        (
            np.bincount(h_bin, minlength=18).astype(np.float32) * inv_n,
            np.bincount(s_bin, minlength=8).astype(np.float32) * inv_n,
            np.bincount(v_bin, minlength=8).astype(np.float32) * inv_n,
        )
    )

    # 2. Center-weighted HSV histograms (18 + 8 + 8 = 34)
    w_sum = float(w_flat.sum()) + 1e-6
    inv_w = 1.0 / w_sum
    feat_cw_hsv = np.concatenate(
        (
            np.bincount(h_bin, weights=w_flat, minlength=18).astype(np.float32) * inv_w,
            np.bincount(s_bin, weights=w_flat, minlength=8).astype(np.float32) * inv_w,
            np.bincount(v_bin, weights=w_flat, minlength=8).astype(np.float32) * inv_w,
        )
    )

    # 3. High-saturation center-weighted Hue histogram + vivid ratios (18 + 2 = 20)
    vivid_mask = (s_flat >= 50) & (v_flat >= 35)
    vivid_w = np.where(vivid_mask, w_flat, 0.0)
    vivid_w_sum = float(vivid_w.sum())
    if vivid_w_sum > 1e-4:
        h_vivid = np.bincount(h_bin, weights=vivid_w, minlength=18).astype(np.float32) / vivid_w_sum
    else:
        h_vivid = np.zeros(18, dtype=np.float32)
    vivid_global_ratio = float(vivid_mask.mean())
    vivid_center_ratio = float(vivid_w_sum * inv_w)
    feat_vivid = np.concatenate((h_vivid, np.array([vivid_global_ratio, vivid_center_ratio], dtype=np.float32)))

    # 4. LAB moments: mean, std, q10, q50, q90 on global & center ROI (15 + 15 = 30)
    lab_center = lab[_COLOR_CENTER_MASK_48]
    lab_border = lab[_COLOR_BORDER_MASK_48]
    lab_all = lab.reshape(-1, 3)

    lab_stats: list[float] = []
    inv255 = 1.0 / 255.0
    for arr in (lab_all, lab_center):
        means = arr.mean(axis=0) * inv255
        stds = arr.std(axis=0) * inv255
        n_rows = arr.shape[0]
        k10 = int(0.10 * (n_rows - 1))
        k50 = int(0.50 * (n_rows - 1))
        k90 = int(0.90 * (n_rows - 1))
        part = np.partition(arr, (k10, k50, k90), axis=0)
        q10 = part[k10] * inv255
        q50 = part[k50] * inv255
        q90 = part[k90] * inv255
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

    # Reshape into (4, 6, 64) and accumulate 9-bin cell histograms via single vectorized bincount (~3x faster!)
    ny, nx = 4, 6
    n_cells = ny * nx
    b_low_cells = bin_low.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(n_cells, 64)
    b_high_cells = bin_high.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(n_cells, 64)
    w_low_cells = w_low.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(n_cells, 64)
    w_high_cells = w_high.reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3).reshape(n_cells, 64)

    cell_offsets = (np.arange(n_cells, dtype=np.int32) * n_bins)[:, None]
    flat_low = (cell_offsets + b_low_cells).ravel()
    flat_high = (cell_offsets + b_high_cells).ravel()
    total_bins = n_cells * n_bins
    hist_flat = (
        np.bincount(flat_low, weights=w_low_cells.ravel(), minlength=total_bins)
        + np.bincount(flat_high, weights=w_high_cells.ravel(), minlength=total_bins)
    )
    cell_hist = hist_flat.astype(np.float32).reshape(ny, nx, n_bins)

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

    def predict_color_badge_for_rule(
        self,
        crops_bgr: Sequence[np.ndarray],
        target_color: str | None = None,
    ) -> tuple[str, float]:
        """Predict badge/body color across multiple sub-crops, supporting extended rule colors."""
        if not crops_bgr:
            return "none", 0.0
        # If the rule explicitly targets orange/purple, check HSV extended detector directly too
        if target_color in ("orange", "purple"):
            best_ext_conf = 0.0
            for crop in crops_bgr:
                res = classify_color_badge(crop, min_ratio=0.015, include_extended=True)
                if res.color == target_color and res.confidence > best_ext_conf:
                    best_ext_conf = res.confidence
            if best_ext_conf >= 0.45:
                return target_color, float(best_ext_conf)

        # If the rule explicitly targets black vehicle bodies/badges, check low-value neutral ratio
        if target_color == "black":
            best_black_ratio = 0.0
            for crop in crops_bgr[1:3] if len(crops_bgr) >= 3 else crops_bgr:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                dark_ratio = float(np.mean((hsv[:, :, 1] < 55) & (hsv[:, :, 2] < 65)))
                best_black_ratio = max(best_black_ratio, dark_ratio)
            if best_black_ratio >= 0.42:
                return "black", float(min(0.95, best_black_ratio))

        votes: dict[str, float] = {}
        for idx, crop in enumerate(crops_bgr):
            pred, conf = self.predict_color_badge(crop)
            # Down-weight "none" slightly when another sub-crop clearly sees a vivid color badge/body;
            # weight center body sub-crops (idx 1, 2) slightly higher than full/sky-edge crops.
            crop_w = 1.15 if idx in (1, 2) else 0.90
            w = conf * crop_w * (0.65 if pred == "none" else 1.0)
            votes[pred] = votes.get(pred, 0.0) + w
            hsv_res = classify_color_badge(crop, min_ratio=0.025)
            if hsv_res.color != "unknown" and hsv_res.confidence >= 0.60:
                votes[hsv_res.color] = votes.get(hsv_res.color, 0.0) + 0.45 * crop_w * hsv_res.confidence

        best_c, best_w = max(votes.items(), key=lambda kv: kv[1])
        total_w = sum(votes.values())
        return best_c, float(best_w / total_w) if total_w > 1e-6 else 0.0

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
