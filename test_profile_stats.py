import math
import unittest
from profile_stats import summarize


class TestProfileStats(unittest.TestCase):
    def test_even(self):
        self.assertEqual(summarize([40, 10, 30, 20]),
                         {"median_ms": 25.0, "p95_ms": 40})

    def test_odd(self):
        self.assertEqual(summarize([5, 1, 3, 2, 4]),
                         {"median_ms": 3, "p95_ms": 5})

    def test_singleton(self):
        self.assertEqual(summarize([7]), {"median_ms": 7, "p95_ms": 7})

    def test_n20_nearest_rank(self):
        result = summarize(list(range(1, 21)))
        self.assertEqual(result["median_ms"], 10.5)
        self.assertEqual(result["p95_ms"], 19)

    def test_nonmutation(self):
        samples = [4.0, 1.0, 3.0, 2.0]
        original = list(samples)
        summarize(samples)
        self.assertEqual(samples, original)

    def test_invalid_raises_value_error(self):
        for value in [0, -1, 0.0, -0.5, math.nan, math.inf, -math.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize([1.0, value, 2.0])
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == "__main__":
    unittest.main()
