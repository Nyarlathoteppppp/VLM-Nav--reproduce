"""Offline checks for the logged-image replay, with no external weights or files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.depth import compare, log_gray, pair_frames, patch_means, predict


class DepthTests(unittest.TestCase):
    def test_pairs_use_frame_ids_and_numeric_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp)
            for folder in ("depth", "scene"):
                (episode / folder).mkdir()
                for name in ("10.jpg", "2.jpg", "0.jpg"):
                    (episode / folder / name).touch()
            self.assertEqual(pair_frames(episode), ["0.jpg", "2.jpg", "10.jpg"])
            # The two folders still have the same size, but one ID no longer matches.
            (episode / "scene/2.jpg").rename(episode / "scene/3.jpg")
            with self.assertRaisesRegex(ValueError, "unmatched"):
                pair_frames(episode)

    def test_raw_window_positions(self):
        y, x = np.indices((144, 256))
        values = patch_means(y * 1000 + x)
        self.assertEqual(values, [71524.5, 71584.5, 71627.5, 71669.5, 71730.5])

    def test_predict_keeps_logged_channels_and_restores_resolution(self):
        scene = np.zeros((2, 2, 3), dtype=np.uint8)
        scene[:, 1, 0] = 255
        result = predict(scene, model=lambda image: image[:, 0],
                         transform=lambda data: {"image": data["image"].transpose(2, 0, 1)})
        self.assertEqual(result.shape, (144, 256))
        self.assertEqual(result[0, 0], 0)
        self.assertEqual(result[0, -1], 1)
        self.assertAlmostEqual(result[0, 64], 1 / 256)

    def test_gray_normalization_and_metric_units(self):
        raw = np.array([1., 2., 3.])
        gray = log_gray(raw)
        np.testing.assert_allclose(gray, [255., 127.5, 0.])
        np.testing.assert_allclose(log_gray(raw * 4 + 6), gray)
        metrics = compare(gray, np.array([250, 125, 0], dtype=np.uint8))
        self.assertAlmostEqual(metrics["pearson"], 1.)
        self.assertAlmostEqual(metrics["mae_gray"], 2.5)

    def test_constant_images(self):
        with self.assertRaisesRegex(ValueError, "Constant"):
            log_gray(np.ones((2, 2)))
        self.assertEqual(compare(np.array([1, 3]), np.zeros(2)), {"pearson": None, "mae_gray": 2.0})

    def test_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            compare(np.zeros((2, 3)), np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
