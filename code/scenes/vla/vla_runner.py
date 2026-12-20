"""Unified auto-detecting entrypoint for all 3 VLA tasks (Task 1 / Task 2 / Task 3).

Automatically inspects `static_data.vla_extension` (buildings, regions: NORMAL_PARKING /
RESTRICTED_PARKING / FUNCTION_ZONE) and `sub_scene_name` to dispatch to:
- Task 1 (`VLATextNavigationController`): Text Navigation & Normative Parking -> `text_info`
- Task 2 (`VLAParkingViolationController`): Parking Violation Detection -> `parking_result`
- Task 3 (`VLAFunctionZoneController`): Function Zone Compliance Audit -> `function_zone_result`
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from metacar import (  # noqa: E402
    CameraFrame,
    RegionType,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
)

from core import BaseSceneController, CoreConfig, SingleVehicleRunner  # noqa: E402
from scenes.vla.vla_function_zone import VLAFunctionZoneController  # noqa: E402
from scenes.vla.vla_parking_violation import VLAParkingViolationController  # noqa: E402
from scenes.vla.vla_text_navigation import VLATextNavigationController  # noqa: E402

logger = logging.getLogger(__name__)


def detect_vla_task_type(static_data: SceneStaticData | None, sub_scene_name: str = "") -> str:
    """Infer VLA task ('task1', 'task2', 'task3') from sub_scene_name and VLAExtension regions."""
    name = (sub_scene_name or "").lower()
    if static_data and static_data.sub_scenes:
        name = f"{name} " + " ".join(s.name.lower() for s in static_data.sub_scenes)

    if any(k in name for k in ("功能区", "合规", "function_zone", "functionzone", "compliance")):
        return "task3"
    if any(k in name for k in ("违规", "违停", "parking_violation", "parking_detect", "violation")):
        return "task2"
    if any(k in name for k in ("文本", "导航", "规范停车", "text_nav", "navigation")):
        return "task1"

    vla_ext = static_data.vla_extension if static_data else None
    if vla_ext is not None:
        rtypes = {r.type for r in (vla_ext.regions or [])}
        if RegionType.FUNCTION_ZONE in rtypes:
            return "task3"
        if RegionType.RESTRICTED_PARKING in rtypes and not vla_ext.buildings:
            return "task2"
        if vla_ext.buildings:
            return "task1"
        if RegionType.RESTRICTED_PARKING in rtypes:
            return "task2"

    return "task1"


class UnifiedVLAController(BaseSceneController):
    """Auto-dispatching wrapper that supports all 3 VLA task modes seamlessly."""

    def __init__(
        self,
        task_mode: str = "auto",
        instruction_override: str | None = None,
        rule_override: str | None = None,
        collect_crops_dir: str | Path | None = None,
        config: CoreConfig | None = None,
    ) -> None:
        super().__init__(config or CoreConfig())
        self.task_mode = task_mode.lower()
        self.instruction_override = instruction_override
        self.rule_override = rule_override
        self.collect_crops_dir = collect_crops_dir
        self._active_task: str = ""
        self._delegate: BaseSceneController | None = None

    def _build_delegate(self, task_key: str) -> BaseSceneController:
        if task_key == "task3":
            return VLAFunctionZoneController(
                rule_override=self.rule_override,
                collect_crops_dir=self.collect_crops_dir,
            )
        if task_key == "task2":
            return VLAParkingViolationController(
                collect_crops_dir=self.collect_crops_dir,
            )
        return VLATextNavigationController(
            instruction_override=self.instruction_override,
            collect_crops_dir=self.collect_crops_dir,
        )

    def on_start(self, static_data: SceneStaticData) -> None:
        super().on_start(static_data)
        if self.task_mode in ("1", "task1", "text"):
            key = "task1"
        elif self.task_mode in ("2", "task2", "parking"):
            key = "task2"
        elif self.task_mode in ("3", "task3", "function"):
            key = "task3"
        else:
            key = detect_vla_task_type(static_data)

        self._active_task = key
        self._delegate = self._build_delegate(key)
        self._delegate.on_start(static_data)
        logger.info("UnifiedVLAController selected %s -> %s", key, self._delegate.__class__.__name__)

    def on_sub_scene_change(self, old_name: str, new_name: str) -> None:
        if self.task_mode == "auto" and self.static_data is not None:
            new_key = detect_vla_task_type(self.static_data, new_name)
            if new_key != self._active_task:
                if self._delegate is not None and hasattr(self._delegate, "_ocr_worker"):
                    self._delegate._ocr_worker.stop()
                self._active_task = new_key
                self._delegate = self._build_delegate(new_key)
                self._delegate.on_start(self.static_data)
                logger.info("UnifiedVLAController switched on sub_scene='%s' -> %s", new_name, new_key)
                return
        if self._delegate is not None:
            self._delegate.on_sub_scene_change(old_name, new_name)

    def on_finish(self, telemetry) -> None:
        if self._delegate is not None:
            self._delegate.on_finish(telemetry)
        super().on_finish(telemetry)

    def step(
        self,
        msg: SimCarMsg,
        frames: list[CameraFrame],
        dt: float,
    ) -> VehicleControl | tuple[VehicleControl, VLAExtensionOutput | None]:
        assert self._delegate is not None
        return self._delegate.step(msg, frames, dt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified VLA controller (auto-detects Tasks 1, 2, 3).")
    parser.add_argument(
        "--task",
        type=str,
        default="auto",
        choices=("auto", "1", "2", "3", "task1", "task2", "task3"),
        help="VLA task mode ('auto' infers from static_data.vla_extension).",
    )
    parser.add_argument("--instruction", type=str, default=None, help="Optional Task 1 instruction override.")
    parser.add_argument("--rule", type=str, default=None, help="Optional Task 3 rule text override.")
    parser.add_argument("--collect-crops", type=Path, default=None, help="Optional dir to save real camera crops.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    SingleVehicleRunner(
        UnifiedVLAController(
            task_mode=args.task,
            instruction_override=args.instruction,
            rule_override=args.rule,
            collect_crops_dir=args.collect_crops,
        )
    ).run()


if __name__ == "__main__":
    main()
