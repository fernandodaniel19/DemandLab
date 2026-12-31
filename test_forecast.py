import unittest
import numpy as np
from forecast import evaluate, load


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.start, self.y = load("orders.csv")

    def test_future_cannot_change_first_forecast(self):
        original = evaluate(self.start, self.y)[0]
        self.y[-28:] += 20
        changed = evaluate(self.start, self.y)[0]
        self.assertAlmostEqual(original[0], changed[0])

    def test_weekly_reference(self):
        _, baseline, tomorrow = evaluate(self.start, self.y)
        np.testing.assert_array_equal(baseline, self.y[-35:-7])
        self.assertGreaterEqual(tomorrow, 0)
