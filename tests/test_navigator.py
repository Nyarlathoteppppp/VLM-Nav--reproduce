import math
from pathlib import Path
import runpy
import unittest

import torch
from torch.utils.data import random_split

from scripts import navigator as nav


class NavigatorTests(unittest.TestCase):
    def test_feature_order_and_threshold(self):
        row = dict(zip(nav.FLAGS, [0, 1, 0, 1, 1]))
        row.update(angle=-0.5, prev_action=2, vlm_feedback="left")
        self.assertEqual(nav.encode(row, 0.5), [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1])
        row.update(angle=0, prev_action=0, vlm_feedback="none")
        self.assertEqual(nav.encode(row, 0.5), [1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0])

    def test_rule_uses_strict_threshold_and_prevents_immediate_reversal(self):
        row = dict.fromkeys(nav.FLAGS, 0)
        row.update(angle=0.5, prev_action=0, vlm_feedback="none")
        self.assertEqual(nav.rule_based(row, 0.5), 0)
        row.update(angle=0.6)
        self.assertEqual(nav.rule_based(row, 0.5), 2)
        row.update(fObjDetected=1, vlm_feedback="left")
        self.assertEqual(nav.rule_based(row, 0.5), 1)
        row.update(prev_action=2)
        self.assertEqual(nav.rule_based(row, 0.5), 0)

    def test_same_row_split_as_upstream_with_fixed_seed(self):
        rows = torch.arange(21)
        actual = nav.split(rows, "row", seed=7)
        expected = random_split(rows, [16, 5], generator=torch.Generator().manual_seed(7))
        self.assertEqual([part.tolist() for part in actual], [part.indices for part in expected])

    def test_groups_are_disjoint_but_masking_can_merge_states(self):
        x = torch.zeros(12, 14)
        x[torch.arange(12), 7 + torch.arange(12) % 4] = 1
        ids = nav.state_ids(x)
        train, val = nav.split(ids, "state", seed=42)
        self.assertEqual(sorted(train.tolist() + val.tolist()), list(range(12)))
        self.assertEqual(nav.overlap(ids, train, val)["seen_val_rows"], 0)
        x[:, 7:11] = 0
        self.assertEqual(nav.overlap(nav.state_ids(x), train, val)["seen_val_rows"], len(val))

    def test_state10_keeps_all_feedback_variations_in_one_partition(self):
        x = torch.zeros(20, 14)
        x[torch.arange(20), torch.arange(20) // 4] = 1
        x[torch.arange(20), 7 + torch.arange(20) % 4] = 1
        ids = nav.state_ids(x)
        train, val = nav.split(ids, "state10", seed=7)
        self.assertEqual((len(train), len(val)), (16, 4))
        self.assertEqual(nav.overlap(ids, train, val)["seen_val_rows"], 0)
        x[:, 7:11] = 0
        self.assertEqual(nav.overlap(nav.state_ids(x), train, val)["seen_val_rows"], 0)
        self.assertEqual(nav.state_ids(x)[val].unique().numel(), 1)

    def test_ceiling_uses_one_majority_vote_per_state(self):
        count, conflicts, ceiling = nav.label_summary(
            torch.tensor([5, 5, 5, 9, 9, 12]), torch.tensor([0, 0, 2, 1, 1, 0])
        )
        self.assertEqual((count, conflicts.tolist(), ceiling), (3, [5], 5))

    def test_per_row_metrics_include_partial_batch(self):
        y = torch.tensor([0] * 31 + [1, 2])
        pred = torch.tensor([0] * 31 + [2, 2])
        result = nav.metrics(y, pred)
        self.assertEqual(result["confusion"], [[31, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertEqual(result["accuracy"], 32 / 33)
        self.assertAlmostEqual(result["macro_f1"], (1 + 0 + 2 / 3) / 3)

    def test_small_training_run_is_repeatable(self):
        x = torch.randint(2, (43, 14), generator=torch.Generator().manual_seed(21)).float()
        y = torch.arange(43) % 3
        train, val = nav.split(nav.state_ids(x), "row", seed=42)
        first = nav.fit(x, y, train, val, seed=42, epochs=3)
        second = nav.fit(x, y, train, val, seed=42, epochs=3)
        self.assertEqual(first, second)
        self.assertLessEqual(first["best"]["loss"], first["final"]["loss"])
        self.assertEqual(first["final"]["epoch"], 3)


ROOT = Path(".cache/upstream")


@unittest.skipUnless((ROOT / "vlm_nav/navigator.py").is_file(), "fetch upstream first")
class PublicCheckpointTests(unittest.TestCase):
    @torch.no_grad()
    def test_matches_author_model_on_all_rows(self):
        x, y, yaw = nav.load_table(ROOT)
        self.assertEqual(yaw, 25)
        self.assertEqual(x.shape, (10000, 14))
        self.assertEqual(nav.state_ids(x).unique().numel(), 746)
        # Only import the pinned torch module. Its package initializer would load AirSim.
        cls = runpy.run_path(str(ROOT / "vlm_nav/navigator.py"))["Navigator"]
        reference = cls(checkpoint=ROOT / "vlm_nav/checkpoints/navigator_model.pth")
        reference.load_model()
        reference.eval()
        torch.testing.assert_close(reference(x), nav.load_checkpoint(ROOT)(x), rtol=0, atol=0)
        data, _, _ = nav.describe_inputs(x, y)
        self.assertEqual(data["states_with_conflicting_labels"], 3)
        self.assertEqual(data["max_correct_for_deterministic_14_bit_mapping"], 9997)
        self.assertEqual(data["states_without_feedback"], 384)
        self.assertEqual(data["states_with_conflicting_labels_without_feedback"], 188)
        self.assertEqual(data["max_correct_for_deterministic_10_bit_mapping"], 8400)
        tolerance = math.radians(yaw)
        rule = torch.tensor([nav.rule_based(r, tolerance) for r in nav.read_rows(ROOT)])
        replay = nav.replay(ROOT, x, y, rule)
        self.assertEqual(replay["disagreements_with_rule"], 0)
        self.assertEqual(replay["disagreement_row_indices"], [3291, 3808, 4694])
        self.assertEqual(replay["all_rows"]["correct"], 9997)
        self.assertEqual(replay["swap_left_right"]["paired_rows"], 3223)
        self.assertEqual(replay["swap_left_right"]["prediction_changes"], 3223)
