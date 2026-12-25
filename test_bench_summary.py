import unittest
from bench_summary import format_summary

class SummaryTests(unittest.TestCase):
    def test_status(self):
        for value, status in [(True,"PASS"), (False,"FAIL"), (None,"UNTESTED")]:
            line = format_summary("abc","Abbe",2,10,4,123,value)
            self.assertEqual(line, f"commit=abc model=Abbe batch=2 old=10ms new=4ms speedup=2.50x peak=123MiB status={status}")

    def test_no_implicit_threshold(self):
        for value in [0.99, 1, "PASS"]:
            with self.assertRaises(ValueError):
                format_summary("abc","Abbe",2,10,4,123,value)

    def test_invalid_measurements_are_rejected(self):
        valid = {
            "commit": "abc",
            "model": "model",
            "batch": 1,
            "old_ms": 10.0,
            "new_ms": 5.0,
            "peak_mib": 12.0,
        }

        invalid_cases = [
            {"commit": ""},
            {"commit": "   "},
            {"commit": "a\nb"},
            {"commit": 123},
            {"model": ""},
            {"model": None},
            {"batch": 0},
            {"batch": -1},
            {"batch": 1.5},
            {"batch": True},
            {"batch": "1"},
            {"old_ms": 0},
            {"old_ms": -1},
            {"old_ms": float("nan")},
            {"old_ms": float("inf")},
            {"old_ms": True},
            {"old_ms": "10"},
            {"new_ms": 0},
            {"new_ms": -5},
            {"new_ms": float("-inf")},
            {"new_ms": None},
            {"peak_mib": 0},
            {"peak_mib": -1},
            {"peak_mib": float("nan")},
            {"peak_mib": float("inf")},
            {"peak_mib": False},
        ]

        for override in invalid_cases:
            values = dict(valid)
            values.update(override)
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    format_summary(**values)

