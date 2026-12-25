import multiprocessing
import unittest

from mask_queue import claim


class TestQueuePlan(unittest.TestCase):
    rounds = 2
    total = rounds * 8

    def collect(self, batches):
        cursor = multiprocessing.Value("i", 0)
        got = []
        for n in range(self.total + 5):
            batch = batches[n % len(batches)]
            result = claim(cursor, self.rounds, batch)
            if result is None:
                break
            start, size = result
            self.assertGreater(size, 0)
            self.assertLessEqual(size, batch)
            self.assertLessEqual(start + size, self.total)
            self.assertEqual(start // 8, (start + size - 1) // 8)
            got.append(result)
        else:
            self.fail("claim did not report exhaustion")
        return cursor, got

    def test_batch_3(self):
        cursor, got = self.collect((3,))
        self.assertEqual(got, [(0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)])
        for batch in (1, 3, 8):
            self.assertIsNone(claim(cursor, self.rounds, batch))

    def test_alternating_batches(self):
        cursor, got = self.collect((1, 5, 8))
        self.assertEqual(got, [(0, 1), (1, 5), (6, 2), (8, 1), (9, 5), (14, 2)])
        for batch in (1, 5, 8):
            self.assertIsNone(claim(cursor, self.rounds, batch))


if __name__ == "__main__":
    unittest.main()
