import unittest

import numpy as np

from vq_order_model.evaluation.matching_engine import MatchingEngine


def initial_lob():
    lob = np.zeros((2, 10, 2), dtype=np.float32)
    lob[0, 0] = (100.02, 5.0)
    lob[0, 1] = (100.03, 3.0)
    lob[1, 0] = (100.00, 4.0)
    lob[1, 1] = (99.99, 2.0)
    return lob


class MatchingEngineTest(unittest.TestCase):
    def test_buy_add_consumes_ask_with_partial_fill_and_posts_residual(self):
        engine = MatchingEngine(initial_lob(), np.array([100.01, 100.00, 100.02, 0.0, 100.01, 0.0]))
        result = engine.replay(np.array([[0.001, np.log1p(10.0), 0.1, 0.0, 0.0]], dtype=np.float32))
        self.assertAlmostEqual(result.filled_volume[0], 8.0)
        self.assertAlmostEqual(result.remaining_volume[0], 2.0)
        self.assertAlmostEqual(engine.bids[100.11], 2.0)

    def test_cancel_removes_only_requested_side_and_price(self):
        engine = MatchingEngine(initial_lob(), np.array([100.01, 100.00, 100.02, 0.0, 100.01, 0.0]))
        engine.replay(np.array([[-0.0001, np.log1p(2.0), 0.1, 1.0, 0.0]], dtype=np.float32))
        self.assertAlmostEqual(engine.bids.get(100.0, 0.0), 2.0)
        self.assertAlmostEqual(engine.asks[100.02], 5.0)


if __name__ == "__main__":
    unittest.main()
