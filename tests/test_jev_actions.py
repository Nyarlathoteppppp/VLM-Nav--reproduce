import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import jev_actions as experiment
from scripts import navigator as nav

ROOT = Path(".cache/upstream")
ANSWERS = Path("results/jev_answers.json")


class JevActionTests(unittest.TestCase):
    def test_state_contains_observations_and_previous_action_only(self):
        bits = [1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        request = experiment.payload(bits)
        self.assertEqual(json.loads(request["state"]), {
            "goal_side": "right or straight ahead", "absolute_heading_error": "less than 25 degrees",
            "left_sensor": "obstacle", "front_left": "clear", "front_center": "obstacle",
            "front_right": "clear", "right_sensor": "clear", "visual_avoidance_advice": "left",
            "previous_action": "yaw_right",
        })
        self.assertEqual(tuple(request["questions"]["action"]["criteria"]), nav.ACTIONS)

    @patch("scripts.jev_actions.ask", return_value={"choice": "forward"})
    def test_duplicate_features_and_resuming_do_not_repeat_requests(self, ask):
        states = ["00000001000100", "00000001000100", "10000001000100"]
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "answers.json"
            first = experiment.collect(states, dest, "unused", workers=2)
            again = experiment.collect(states, dest, "unused", workers=2)
        self.assertEqual(first, again)
        self.assertEqual(ask.call_count, 2)

    @unittest.skipUnless((ROOT / "config.ini").exists(), "fetch upstream first")
    @patch("scripts.jev_actions.post_openrouter", side_effect=AssertionError("offline only"))
    def test_exported_scores_cover_every_input_and_original_row(self, remote):
        x, y, _ = nav.load_table(ROOT)
        keys = experiment.state_keys(x)
        report = json.loads(ANSWERS.read_text())
        self.assertEqual(report["setup"], experiment.SETUP)
        self.assertEqual(set(report["responses"]), set(keys))
        descriptions = {experiment.payload(list(map(int, k)))["state"] for k in set(keys)}
        self.assertEqual(len(descriptions), 746)
        result = experiment.score(x, y, report)
        published = json.loads(Path("results/jev_actions.json").read_text())
        self.assertEqual(result, published)
        self.assertEqual(result["rows"], 10000)
        self.assertEqual(result["jev"]["correct"], 4236)
        self.assertEqual(result["jev"]["confusion"],
                         [[2108, 2155, 1797], [185, 907, 903], [120, 604, 1221]])
        self.assertEqual(result["always_forward"]["correct"], 6060)
        self.assertEqual(sum(row["rows"] for row in result["by_recorded_feedback"].values()), 10000)
        remote.assert_not_called()
