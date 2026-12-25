import unittest

from bench_tune import batch_sizes, input_cache_bytes


BATCH = 3
SIDE = 2048
FP32_ITEMSIZE = 4
INVALID_INT_VALUES = (True, False, 0, -1, -3, 1.0, 2.0, 2.5)


class TestBatchSizes(unittest.TestCase):
    def test_exact_sizes_with_batch_3(self):
        cases = (
            (1, [1]),
            (2, [2]),
            (3, [3]),
            (4, [3, 1]),
            (5, [3, 2]),
            (6, [3, 3]),
            (7, [3, 3, 1]),
            (8, [3, 3, 2]),
            (9, [3, 3, 3]),
            (10, [3, 3, 3, 1]),
        )
        for count, expected in cases:
            with self.subTest(count=count):
                self.assertEqual(batch_sizes(count, BATCH), expected)

    def test_properties_for_varied_counts_with_batch_3(self):
        for count in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
            with self.subTest(count=count):
                sizes = batch_sizes(count, BATCH)
                self.assertIsInstance(sizes, list)
                self.assertTrue(sizes)
                self.assertEqual(sum(sizes), count)
                self.assertEqual(len(sizes), (count + BATCH - 1) // BATCH)
                for size in sizes:
                    self.assertIsInstance(size, int)
                    self.assertNotIsInstance(size, bool)
                    self.assertGreater(size, 0)
                    self.assertLessEqual(size, BATCH)

    def test_batch_can_exceed_count(self):
        for count in (1, 2):
            with self.subTest(count=count):
                self.assertEqual(batch_sizes(count, BATCH), [count])

    def test_rejects_invalid_count_and_batch(self):
        for bad in INVALID_INT_VALUES:
            with self.subTest(arg="count", value=bad):
                with self.assertRaises(ValueError):
                    batch_sizes(bad, BATCH)
            with self.subTest(arg="batch", value=bad):
                with self.assertRaises(ValueError):
                    batch_sizes(4, bad)


class TestInputCacheBytes(unittest.TestCase):
    def test_fp32_side_2048_known_values(self):
        bytes_per_count = SIDE * SIDE * FP32_ITEMSIZE
        self.assertEqual(bytes_per_count, 16777216)
        for count in (1, 2, 3, 4, 8):
            with self.subTest(count=count):
                self.assertEqual(
                    input_cache_bytes(count, SIDE, FP32_ITEMSIZE),
                    count * 16777216,
                )

    def test_formula_for_varied_positive_inputs(self):
        for count in (1, 2, 5):
            for side in (1, 7, 16, SIDE):
                for itemsize in (1, FP32_ITEMSIZE):
                    with self.subTest(
                        count=count, side=side, itemsize=itemsize
                    ):
                        self.assertEqual(
                            input_cache_bytes(count, side, itemsize),
                            count * side * side * itemsize,
                        )

    def test_rejects_invalid_count(self):
        for bad in INVALID_INT_VALUES:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    input_cache_bytes(bad, SIDE, FP32_ITEMSIZE)

    def test_rejects_invalid_side_and_itemsize(self):
        for bad in INVALID_INT_VALUES:
            with self.subTest(arg="side", value=bad):
                with self.assertRaises(ValueError):
                    input_cache_bytes(2, bad, FP32_ITEMSIZE)
            with self.subTest(arg="itemsize", value=bad):
                with self.assertRaises(ValueError):
                    input_cache_bytes(2, SIDE, bad)


if __name__ == "__main__":
    unittest.main()
