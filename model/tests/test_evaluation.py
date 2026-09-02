import unittest

import numpy as np

from vq_order_model.evaluation.metrics import compare_distributions, stylized_facts


class EvaluationMetricsTest(unittest.TestCase):
    def test_identical_distributions_have_zero_distance(self):
        values = np.array([1.0, 2.0, 4.0, 8.0])
        result = compare_distributions(values, values)
        self.assertAlmostEqual(result["ks"], 0.0)
        self.assertAlmostEqual(result["wasserstein"], 0.0)

    def test_stylized_facts_returns_expected_keys(self):
        result = stylized_facts(np.exp(np.linspace(0.0, 0.1, 20)))
        for key in ("kurtosis", "return_autocorrelation", "absolute_return_autocorrelation"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main()
