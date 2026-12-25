import unittest
from check_ilt import validate_curve


class TestIltCurve(unittest.TestCase):
    def row(self, value):
        return [float(value)] * 9

    def assert_invalid(self, curve, steps=2):
        with self.assertRaises(ValueError):
            validate_curve(curve, steps)

    def test_valid_allows_intermediate_increase(self):
        self.assertIsNone(validate_curve([self.row(1), self.row(2), self.row(0.5)], 2))

    def test_equal_final_average_rejected(self):
        self.assert_invalid([self.row(1), self.row(2), self.row(1)])

    def test_worse_final_average_rejected(self):
        self.assert_invalid([self.row(1), self.row(2), self.row(2)])

    def test_negative_rejected_even_if_average_improves(self):
        self.assert_invalid([self.row(1), self.row(-0.1), self.row(0.5)])

    def test_nan_rejected(self):
        self.assert_invalid([self.row(1), self.row(float("nan")), self.row(0.5)])

    def test_inf_rejected(self):
        self.assert_invalid([self.row(1), self.row(float("inf")), self.row(0.5)])

    def test_wrong_width_rejected(self):
        self.assert_invalid([self.row(1), self.row(2), self.row(0.5)[:-1]])

    def test_wrong_length_rejected(self):
        self.assert_invalid([self.row(1), self.row(2)], steps=2)


if __name__ == "__main__":
    unittest.main()
