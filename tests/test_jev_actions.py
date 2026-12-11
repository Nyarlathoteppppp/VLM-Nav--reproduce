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

    def test_prompts_are_paired_and_caches_are_separate(self):
        plain = json.loads(ANSWERS.read_text())
        guided = json.loads(Path("results/jev_rules_answers.json").read_text())
        self.assertEqual(guided["setup"], experiment.RULES)
        self.assertEqual(set(plain["responses"]), set(guided["responses"]))
        for key, answer in guided["responses"].items():
            bits = list(map(int, key))
            original = experiment.payload(bits)
            with_rules = experiment.payload(bits, experiment.RULES)
            self.assertEqual(original["state"], with_rules["state"])
            self.assertEqual(original["model"], with_rules["model"])
            self.assertEqual(answer["model"], plain["responses"][key]["model"])
            self.assertEqual(tuple(with_rules["questions"]["action"]["criteria"]), nav.ACTIONS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            path.write_text(json.dumps({"setup": experiment.SETUP, "responses": {}}))
            with self.assertRaisesRegex(ValueError, "different experiment"):
                experiment.collect([], path, "unused", workers=1, setup=experiment.RULES)

    @unittest.skipUnless((ROOT / "config.ini").exists(), "fetch upstream first")
    def test_rule_criteria_cover_the_same_states_as_author_code(self):
        import math
        x, _, yaw = nav.load_table(ROOT)
        for bits, row in zip(x.int().tolist(), nav.read_rows(ROOT), strict=True):
            # The text options are mutually exclusive. This check never supplies a prediction.
            right, large, l, fl, front, fr, r, _, left_only, right_only, both, _, pl, pr = bits
            left_turn = not pr and (
                (front and (left_only or (both and not right))) or
                (not front and large and not right and not l and not fl))
            right_turn = not pl and (
                (front and (right_only or (both and right))) or
                (not front and large and right and not r and not fr))
            self.assertFalse(left_turn and right_turn)
            self.assertEqual(1 if left_turn else 2 if right_turn else 0,
                             nav.rule_based(row, math.radians(yaw)))

    @unittest.skipUnless((ROOT / "config.ini").exists(), "fetch upstream first")
    @patch("scripts.jev_actions.post_openrouter", side_effect=AssertionError("offline only"))
    @patch("sys.argv", ["jev_actions", "--rules"])
    @patch("builtins.print")
    def test_saved_rule_run(self, output, remote):
        experiment.main()
        remote.assert_not_called()
        report = json.loads(output.call_args.args[0])
        self.assertEqual(report, json.loads(Path("results/jev_rules_actions.json").read_text()))
        self.assertEqual(report["jev"]["confusion"],
                         [[5941, 48, 71], [64, 1931, 0], [1, 0, 1944]])
        paired = report["paired"]
        self.assertEqual(4236 + paired["wrong_to_correct"] - paired["correct_to_wrong"], 9816)
        self.assertEqual(paired["disagreements_with_executable_rule"], 181)
        self.assertEqual(len(paired["disagreement_rows_by_state"]), 12)
