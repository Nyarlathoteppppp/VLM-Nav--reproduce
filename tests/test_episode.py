import json
import unittest
from pathlib import Path

from scripts import episode

ROOT = Path(".cache/upstream")


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def make_steps(middle=8.0):
    row = {"position": "[ 3.   4.]", "target": "[0. 0.]", "angle": "0.037",
           "left_distance": "6.0", "right_distance": "5.9", "collided": "False"}
    frames = [{"frame": 0, "patch_means": [9, 0, middle, 0, 8]}]
    return list(episode.observations([row], frames, tau=8, side_limit=6))


class EpisodeTests(unittest.TestCase):
    def test_distance_flags_and_strict_thresholds(self):
        step = make_steps()[0]
        self.assertEqual(step["distance_m"], 5)
        self.assertEqual(step["angle"], 0.04)
        self.assertEqual(list(step["flags"].values()), [False, True, False, False, True])

    def test_frame_alignment(self):
        with self.assertRaisesRegex(ValueError, "one depth frame"):
            list(episode.observations([{}], [{"frame": 1}], tau=8, side_limit=6))

    def test_missing_vlm_feedback_stops_instead_of_guessing(self):
        steps = make_steps(8.1)
        self.assertEqual(episode.predict_sequence(steps, None, 0.4), 0)
        self.assertNotIn("prediction", steps[0])

    def test_front_flag_controls_use_of_feedback(self):
        def model(x):
            # Select forward, left or right based solely on bits 7, 8 and 9.
            return x[:, 7:10]

        for mean, expected in [(8, "forward"), (9, "yaw_right")]:
            steps = make_steps(mean)
            stop = episode.predict_sequence(steps, model, 0.4, {0: "right"})
            self.assertIsNone(stop)
            self.assertEqual(steps[0]["prediction"], expected)

    @unittest.skipUnless((ROOT / "config.ini").exists(), "fetch upstream first")
    def test_published_trace_and_independent_forced_inputs(self):
        flight = episode.analyze(ROOT, read("depth"))
        self.assertEqual(flight, read("episode"))
        self.assertEqual(flight["vlm_trigger_frames"], [])
        self.assertEqual(flight["frames_inside_goal"], 0)
        self.assertAlmostEqual(flight["min_distance_m"], 88.6911, places=4)
        forced = episode.compare_actions(ROOT, flight, read("comparison"))
        self.assertEqual(forced, read("actions"))
        self.assertEqual(forced["changed_between_models"], [0, 11])
        self.assertEqual(flight, read("episode"))  # No edits to the normal trajectory.
        self.assertTrue(all(row[name]["input_in_training_table"]
                            for row in forced["steps"] for name in ("jev", "deepseek")))
