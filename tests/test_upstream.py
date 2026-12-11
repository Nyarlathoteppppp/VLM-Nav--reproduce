"""Exercise the actual upstream FCN branch without importing the simulator."""

import ast
import json
import math
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from scripts.navigator import ACTIONS, FLAGS

ROOT = Path(".cache/upstream/vlm_nav")


@unittest.skipUnless((ROOT / "vlm_navigation.py").is_file(), "fetch upstream first")
class UpstreamParity(unittest.TestCase):
    def test_original_select_action_on_normal_and_forced_steps(self):
        # AirSim and cloud clients are initialized during upstream module imports.
        # Load just the unmodified method body, plus the original torch class and weights.
        source = (ROOT / "vlm_navigation.py").read_text()
        method = next(n for n in ast.walk(ast.parse(source))
                      if isinstance(n, ast.FunctionDef) and n.name == "selectActionFCN")
        context = {"torch": torch, "angle_tolerance": math.radians(25)}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "vlm_navigation.py", "exec"), context)
        model = runpy.run_path(str(ROOT / "navigator.py"))["Navigator"](
            checkpoint=ROOT / "checkpoints/navigator_model.pth")
        model.load_model()
        actor = SimpleNamespace(navigator=model.eval(), vlm=Mock())
        flight = json.loads(Path("results/episode.json").read_text())
        forced = json.loads(Path("results/actions.json").read_text())
        responses = json.loads(Path("results/comparison.json").read_text())["responses"]
        for step, row in zip(flight["steps"], forced["steps"], strict=True):
            frame = step["frame"]
            previous = ACTIONS.index(step["prev_action"])
            for mode in ("normal", "jev", "deepseek"):
                with self.subTest(frame=frame, mode=mode):
                    actor.vlm.reset_mock()
                    flags = dict(step["flags"])
                    if mode == "normal":
                        expected = step["prediction"]
                    else:
                        flags["fObjDetected"] = True
                        label = responses[f"log/{frame}"][mode]["direction"]
                        actor.vlm.get_vlm_feedback.return_value = {
                            side: label in (side, "both") for side in ("left", "right")
                        }
                        expected = row[mode]["action"]
                    action = context["selectActionFCN"](
                        actor, None, step["angle"], *(flags[k] for k in FLAGS), previous)
                    self.assertEqual(ACTIONS[action], expected)
                    self.assertEqual(actor.vlm.get_vlm_feedback.call_count, int(mode != "normal"))
