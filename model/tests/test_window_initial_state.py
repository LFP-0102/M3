import numpy as np
import unittest

from vq_order_model.training.data import EventLOBWindowDataset


def _arrays(n=6):
    events = np.zeros((n, 5), dtype=np.float32)
    lob = np.ones((n, 2, 10, 2), dtype=np.float32)
    return events, lob


class WindowInitialStateTest(unittest.TestCase):
    def test_window_aligned_initial_state_is_selected_at_window_start(self):
        events, lob = _arrays()
        states = np.arange(6 * 6, dtype=np.float32).reshape(6, 6)
        dataset = EventLOBWindowDataset(events, lob, window_size=3, stride=1, initial_state=states)
        self.assertEqual(dataset[0]["initial_state"].tolist(), states[0].tolist())
        self.assertEqual(dataset[2]["initial_state"].tolist(), states[2].tolist())


    def test_file_level_state_is_not_broadcast_by_default(self):
        events, lob = _arrays()
        with self.assertRaisesRegex(ValueError, "window-aligned"):
            EventLOBWindowDataset(events, lob, window_size=3, initial_state=np.ones(6, dtype=np.float32))


    def test_file_level_state_requires_explicit_proxy_mode(self):
        events, lob = _arrays()
        dataset = EventLOBWindowDataset(events, lob, window_size=3, initial_state=np.ones(6, dtype=np.float32), initial_state_mode="file_proxy")
        self.assertEqual(dataset[2]["initial_state"].tolist(), np.ones(6, dtype=np.float32).tolist())
