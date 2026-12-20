"""Automated zero-regression Difftest against git baseline `f8b64a2` for all 27 element controllers.

Verifies two ironclad invariants:
1. Git integrity check: `code/core/` and `code/scenes/elements/` have zero unexpected diffs vs baseline.
2. Subprocess bit-level SHA-256 difftest: spawns isolated subprocesses loading git baseline `f8b64a2`
   and the current working tree, running representative closed-loop single-element controllers and
   asserting 100% bit-identical `(throttle, brake, steering, gear)` trajectories (`0 diff`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BASELINE_COMMIT = "f8b64a2"

_PROBE_SCRIPT = r"""
import hashlib, json, math, sys
from pathlib import Path
code_dir = sys.argv[1]
sys.path.insert(0, code_dir)

from metacar import (
    GearMode, MainVehicleInfo, ObstacleInfo, ObstacleType, PoseGnss,
    SceneStaticData, SceneStatus, SensorInfo, SimCarMsg, Vector3,
)
import importlib, inspect, struct
def run_probe(ctrl_cls, slope_deg=0.0):
    ctrl = ctrl_cls()
    route = [Vector3(float(i * 2), 0.0, 0.0) for i in range(60)]
    sd = SceneStaticData(route=route, roads=[], sub_scenes=[], vla_extension=None)
    ctrl.on_start(sd)
    x, v = 0.0, 0.0
    h = hashlib.sha256()
    for step_i in range(80):
        obs = [ObstacleInfo(
            id=1, type=ObstacleType.CAR, posX=25.0 + step_i * 0.25, posY=0.0, posZ=0.0,
            velX=5.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=0.0,
            length=4.6, width=1.9, height=1.5, RedundantValue=None,
        )]
        msg = SimCarMsg(
            Trajectory=route,
            PoseGnss=PoseGnss(posX=x, posY=0.0, posZ=0.0, velX=v, velY=0.0, velZ=0.0, oriX=0.0, oriY=-slope_deg, oriZ=0.0),
            DataMainVehicle=MainVehicleInfo(
                mainVehicleId=0, speed=v, gear=GearMode.DRIVE, throttle=0.0, brake=0.0, steering=0.0,
                length=4.81, width=2.18, height=1.55,
                Signal_Light_LeftBlinker=False, Signal_Light_RightBlinker=False,
                Signal_Light_DoubleFlash=False, Signal_Light_BrakeLight=False, Signal_Light_FrontLight=False,
            ),
            Sensor=SensorInfo(egoRGBCams=[], v2xCams=[]),
            ObstacleEntryList=obs,
            TrafficLightStateLists=[],
            SceneStatus=SceneStatus(SubSceneName="", UsedTime=step_i * 0.05, TimeLimit=100.0, EndPoint=Vector3(110.0, 0.0, 0.0)),
        )
        vc = ctrl.step(msg, [], 0.05)
        h.update(struct.pack("!ddd", vc.throttle, vc.brake, vc.steering))
        h.update(f"{vc.gear.value};".encode())
        v = max(0.0, v + (3.2 * vc.throttle - 4.0 * vc.brake) * 0.05)
        x += v * 0.05
    return h.hexdigest()

out = {}
for path in sorted((Path(code_dir) / "scenes" / "elements").glob("e[0-9][0-9]_*.py")):
    mod = importlib.import_module("scenes.elements." + path.stem)
    cls, = [obj for name, obj in inspect.getmembers(mod, inspect.isclass)
            if obj.__module__ == mod.__name__ and name.endswith("Controller")]
    key = path.stem[:3]
    out[key] = run_probe(cls, slope_deg=10.0 if key == "e16" else 0.0)
assert set(out) == {f"e{i:02d}" for i in range(1, 28)}
print(json.dumps(out))
"""


class TestElementsZeroRegressionDifftest(unittest.TestCase):
    def test_git_core_and_elements_unchanged_from_baseline(self) -> None:
        proc = subprocess.run(
            ["git", "diff", "--name-only", _BASELINE_COMMIT, "--", "code/core", "code/scenes/elements"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        changed = [line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.endswith(".pyc")]
        self.assertEqual(
            changed,
            [],
            f"Unexpected modifications in core/elements vs {_BASELINE_COMMIT}: {changed}",
        )

    def test_bit_exact_difftest_against_git_baseline(self) -> None:
        for revision in (_BASELINE_COMMIT, "HEAD"):
            with self.subTest(revision=revision):
                self._compare_revision(revision)

    def _compare_revision(self, revision: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            archive = subprocess.run(
                ["git", "archive", revision, "code/core", "code/scenes/elements"],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                check=True,
            )
            import io
            import tarfile

            with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:*") as tf:
                tf.extractall(tmp_root)

            # Ensure package __init__.py files exist in extracted tree
            (tmp_root / "code" / "scenes" / "__init__.py").touch()

            probe_file = tmp_root / "_probe.py"
            probe_file.write_text(_PROBE_SCRIPT, encoding="utf-8")

            res_base = subprocess.run(
                [sys.executable, "-B", str(probe_file), str(tmp_root / "code")],
                capture_output=True,
                text=True,
                check=True,
            )
            res_curr = subprocess.run(
                [sys.executable, "-B", str(probe_file), str(_REPO_ROOT / "code")],
                capture_output=True,
                text=True,
                check=True,
            )
            hashes_base = json.loads(res_base.stdout.strip())
            hashes_curr = json.loads(res_curr.stdout.strip())
            self.assertEqual(hashes_curr, hashes_base, f"Difftest mismatch: curr={hashes_curr} vs base={hashes_base}")


if __name__ == "__main__":
    unittest.main()
