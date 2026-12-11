import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts import compare

ROOT = Path(".cache/upstream")


class CompareTests(unittest.TestCase):
    def test_both_models_see_identical_input_and_options(self):
        image = np.arange(128, dtype=np.uint8).reshape(8, 16)
        a, jev = compare.request("jev", image)
        b, deepseek = compare.request("deepseek", image)
        self.assertEqual((a, b), ("alpha/decisions", "v1/chat/completions"))
        self.assertEqual(jev["state"][0], deepseek["messages"][0]["content"][1])
        prompt = deepseek["messages"][0]["content"][0]["text"]
        self.assertIn(jev["questions"]["direction"]["instructions"], prompt)
        for k, v in jev["questions"]["direction"]["criteria"].items():
            self.assertIn(f"{k}: {v}", prompt)

    @unittest.skipUnless((ROOT / "config.ini").exists(), "fetch upstream first")
    def test_log_mirror_pairs_and_control_labels(self):
        images = dict(compare.cases(ROOT))
        self.assertEqual(len(images), 30)
        for i in range(12):
            self.assertEqual(images[f"log/{i}"].shape, (288, 512))
            np.testing.assert_array_equal(cv2.flip(images[f"log/{i}"], 1), images[f"mirror/{i}"])
        for key, image in images.items():
            if key.startswith("control/"):
                left, right = image[:, :256].mean(), image[:, 256:].mean()
                label = "both" if left == right else ("left" if left > right else "right")
                self.assertEqual(key.split("/")[-1], label)

    def test_offline_recount_and_mirror_failures(self):
        report = json.loads(Path("results/comparison.json").read_text())
        metrics = compare.summarize(report["responses"])
        self.assertEqual(metrics, report["summary"])
        self.assertEqual(metrics["agreement_on_originals"], 10)
        self.assertEqual(metrics["jev"]["mirror_consistent"], 9)
        self.assertEqual(metrics["deepseek"]["mirror_consistent"], 6)
        for name in compare.MODELS:
            self.assertEqual(metrics[name]["controls_correct"], 6)
            self.assertEqual(metrics[name]["calls"], 30)

    @patch("scripts.compare.ask", side_effect=AssertionError("must not make a paid request"))
    @patch("sys.argv", ["compare"])
    @patch("builtins.print")
    def test_default_mode_is_offline(self, output, ask):
        compare.main()
        ask.assert_not_called()
        output.assert_called_once()
