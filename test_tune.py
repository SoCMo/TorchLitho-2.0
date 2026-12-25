import unittest
from unittest.mock import Mock
import torch
from bench_tune import choose_chunk


class TuningTests(unittest.TestCase):
    def test_non_power_of_two(self):
        probe = Mock(side_effect=lambda k: (k, abs(k-4)))
        self.assertEqual(choose_chunk(9, 10, probe, Mock()), 4)
        self.assertEqual([c.args[0] for c in probe.call_args_list], [1,2,4,8,9])

    def test_budget(self):
        self.assertEqual(choose_chunk(8, 3, lambda k: (k, 1/k), Mock()), 2)
        with self.assertRaises(RuntimeError):
            choose_chunk(8, 1, lambda k: (2, 1), Mock())

    def test_oom(self):
        cleanup = Mock()
        probe = Mock(side_effect=[(1,2), (2,1), torch.cuda.OutOfMemoryError()])
        self.assertEqual(choose_chunk(4, 10, probe, cleanup), 2)
        cleanup.assert_called_once()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            choose_chunk(4, 10, Mock(side_effect=torch.cuda.OutOfMemoryError()), cleanup)

    def test_never_hide_bad_numerics(self):
        with self.assertRaises(AssertionError):
            choose_chunk(4, 10, Mock(side_effect=[(1,2), AssertionError()]), Mock())


class BatchGradientTests(unittest.TestCase):
    def test_partial_batch_preserves_per_mask_gradients(self):
        from bench_tune import batch_step
        data = torch.linspace(.1, .9, 8*16).reshape(8,1,4,4)
        singles = [batch_step(torch.square, x, True) for x in data.split(1)]
        grouped = [batch_step(torch.square, x, True) for x in data.split(3)]
        for i in (0,1):
            torch.testing.assert_close(torch.cat([v[i] for v in grouped]),
                                       torch.cat([v[i] for v in singles]))
        self.assertIsNone(batch_step(torch.square, data, False)[1])
