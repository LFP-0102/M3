import unittest

import numpy as np

from vq_order_model.training.data import EventLOBWindowDataset, compute_feature_clip_stats, validate_training_arrays


class TrainingDataTest(unittest.TestCase):
    def test_validates_and_windows_events_with_lob(self):
        events = np.zeros((6, 5), dtype=np.float32)
        lob = np.zeros((6, 2, 10, 2), dtype=np.float32)
        validate_training_arrays(events, lob)
        dataset = EventLOBWindowDataset(events, lob, window_size=4, stride=2)
        self.assertEqual(len(dataset), 2)
        item = dataset[0]
        self.assertEqual(tuple(item["events"].shape), (4, 5))
        self.assertEqual(tuple(item["lob"].shape), (2, 10, 2))

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            validate_training_arrays(np.zeros((4, 5)), np.zeros((3, 2, 10, 2)))

    def test_computes_and_applies_paper_percentile_clipping(self):
        events = np.zeros((100, 5), dtype=np.float32)
        events[:, 0] = np.arange(100, dtype=np.float32)
        stats = compute_feature_clip_stats(events)
        self.assertAlmostEqual(stats[0][0], 0.495, places=3)
        self.assertAlmostEqual(stats[1][0], 98.505, places=3)


if __name__ == "__main__":
    unittest.main()
