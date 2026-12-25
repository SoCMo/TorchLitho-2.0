import unittest

from pylitho.tiling import spans


class TilePlanTest(unittest.TestCase):
    def test_smaller_and_equal(self):
        self.assertEqual(spans(3, 8), [(0, 3)])
        self.assertEqual(spans(8, 8), [(0, 8)])

    def test_nondivisible_has_short_tail(self):
        got = spans(10, 4)
        self.assertEqual(got, [(0, 4), (4, 8), (8, 10)])
        self.assertEqual(got[-1], (8, 10))

    def test_2048_by_512(self):
        got = spans(2048, 512)
        self.assertEqual(got, [(i, i + 512) for i in range(0, 2048, 512)])
        self.assertEqual(got[0][0], 0)
        self.assertEqual(got[-1], (1536, 2048))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(got, got[1:])))

    def test_invalid_inputs_raise_value_error(self):
        for bad in (0, -1, True, False, 1.5, "4", None):
            for args in ((bad, 4), (4, bad)):
                with self.subTest(args=args):
                    with self.assertRaises(ValueError):
                        spans(*args)


if __name__ == "__main__":
    unittest.main()
