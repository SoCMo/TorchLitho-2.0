import unittest

from offline_matrix import card_counts


class CardCountsTests(unittest.TestCase):
    def test_valid_visible_values(self):
        cases = {
            1: [1],
            3: [1, 2],
            4: [1, 2, 4],
            7: [1, 2, 4],
            8: [1, 2, 4, 8],
            12: [1, 2, 4, 8],
        }
        for visible, expected in cases.items():
            with self.subTest(visible=visible):
                self.assertEqual(card_counts(visible), expected)

    def test_invalid_values_raise_value_error(self):
        for bad in (True, False, 1.0, 8.5, 0, -1, -12):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    card_counts(bad)


if __name__ == "__main__":
    unittest.main()
