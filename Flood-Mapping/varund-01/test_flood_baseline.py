"""Unit tests for flood_baseline.py; no STURM-Flood download is required."""

import unittest

import numpy as np
import pandas as pd

from flood_baseline import (
    balance_training_pixels,
    binary_metrics,
    combine_validity_masks,
    make_flood_target,
    sample_balanced_pixels,
    sentinel1_features,
    sentinel2_features,
    split_by_event,
)


class FloodTargetTests(unittest.TestCase):
    def test_only_flood_class_is_positive_and_nodata_is_invalid(self):
        mask = np.array([[0, 1, 2], [3, 4, 5], [99, np.nan, 1]], dtype=float)
        target, valid = make_flood_target(mask)

        np.testing.assert_array_equal(
            target,
            np.array([[0, 1, 0], [0, 0, 0], [0, 0, 1]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(
            valid,
            np.array([[1, 1, 1], [1, 1, 1], [0, 0, 1]], dtype=bool),
        )

    def test_unknown_mask_class_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "Unexpected mask classes"):
            make_flood_target(np.array([[0, 7]], dtype=np.uint8))


class FeatureTests(unittest.TestCase):
    def test_raster_validity_masks_are_combined(self):
        image_valid = np.array([[1, 1], [0, 1]], dtype=bool)
        mask_valid = np.array([[1, 0], [1, 1]], dtype=bool)
        combined = combine_validity_masks(image_valid, mask_valid)
        np.testing.assert_array_equal(
            combined, np.array([[1, 0], [0, 1]], dtype=bool)
        )

    def test_validity_mask_shapes_must_match(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            combine_validity_masks(np.ones((2, 2)), np.ones((2, 3)))

    def test_sentinel1_feature_channels(self):
        image = np.array([[[3, 4]], [[1, 2]]], dtype=np.float32)
        features = sentinel1_features(image)
        self.assertEqual(features.shape, (3, 1, 2))
        np.testing.assert_array_equal(features[2], np.array([[2, 2]], dtype=np.float32))

    def test_sentinel2_indices_are_appended(self):
        image = np.ones((9, 2, 2), dtype=np.float32)
        image[1] = 3.0  # B03 green
        image[6] = 1.0  # B08 NIR
        image[7] = 1.0  # B11 SWIR1
        features = sentinel2_features(image)
        self.assertEqual(features.shape, (11, 2, 2))
        np.testing.assert_allclose(features[9], 0.5)
        np.testing.assert_allclose(features[10], 0.5)

    def test_zero_denominator_indices_become_nan(self):
        image = np.zeros((9, 1, 1), dtype=np.float32)
        features = sentinel2_features(image)
        self.assertTrue(np.isnan(features[9, 0, 0]))
        self.assertTrue(np.isnan(features[10, 0, 0]))


class SamplingTests(unittest.TestCase):
    def test_sampling_is_balanced_and_excludes_invalid_features(self):
        features = np.array(
            [
                [[1, 2, 3, np.nan]],
                [[1, 2, 3, 4]],
            ],
            dtype=np.float32,
        )
        target = np.array([[0, 0, 1, 1]], dtype=np.uint8)
        valid = np.ones((1, 4), dtype=bool)
        x, y = sample_balanced_pixels(
            features, target, valid, max_samples_per_class=10, random_state=3
        )
        self.assertEqual(x.shape, (2, 2))
        self.assertEqual(int(np.count_nonzero(y == 0)), 1)
        self.assertEqual(int(np.count_nonzero(y == 1)), 1)
        self.assertTrue(np.isfinite(x).all())

    def test_single_class_tile_is_preserved_for_global_pooling(self):
        features = np.ones((1, 2, 2), dtype=np.float32)
        target = np.zeros((2, 2), dtype=np.uint8)
        valid = np.ones((2, 2), dtype=bool)
        x, y = sample_balanced_pixels(features, target, valid)
        self.assertEqual(x.shape, (4, 1))
        np.testing.assert_array_equal(y, np.zeros(4, dtype=np.uint8))

    def test_global_pooling_balances_across_tiles(self):
        features = np.arange(18, dtype=np.float32).reshape(9, 2)
        target = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.uint8)
        x, y = balance_training_pixels(features, target, max_samples_per_class=10)
        self.assertEqual(x.shape, (6, 2))
        self.assertEqual(int(np.count_nonzero(y == 0)), 3)
        self.assertEqual(int(np.count_nonzero(y == 1)), 3)


class SplitTests(unittest.TestCase):
    def test_event_groups_never_cross_splits(self):
        metadata = pd.DataFrame(
            {
                "ems_code": np.repeat([f"EMSR{i:03d}" for i in range(12)], 3),
                "tile_id": [f"tile-{i}" for i in range(36)],
            }
        )
        splits = split_by_event(metadata, random_state=7)
        group_sets = [
            set(metadata.iloc[splits[name]]["ems_code"])
            for name in ("train", "val", "test")
        ]
        self.assertEqual(set(np.concatenate(list(splits.values()))), set(range(36)))
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])

    def test_missing_group_values_fail(self):
        metadata = pd.DataFrame({"ems_code": ["A", "B", None]})
        with self.assertRaisesRegex(ValueError, "missing groups"):
            split_by_event(metadata)


class MetricTests(unittest.TestCase):
    def test_metrics_ignore_nodata_and_nonfinite_values(self):
        truth = np.array([[1, 1, 0, 0, 1]], dtype=float)
        prediction = np.array([[0.9, 0.2, 0.8, 0.1, np.nan]])
        valid = np.array([[1, 1, 1, 1, 0]], dtype=bool)
        metrics = binary_metrics(truth, prediction, valid_mask=valid)

        self.assertEqual(metrics["valid_pixels"], 4)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)

    def test_zero_division_returns_zero(self):
        metrics = binary_metrics(np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)
        self.assertEqual(metrics["iou"], 0.0)


if __name__ == "__main__":
    unittest.main()
