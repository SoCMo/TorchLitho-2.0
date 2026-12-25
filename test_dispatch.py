import multiprocessing as mp
import time
import unittest

from mask_queue import audit, dispatch


def consume(rank, cursor, barrier, row):
    barrier.wait(timeout=30)
    for offset, ids in dispatch(list(range(1,9)), 100, rank%3+1, cursor):
        if offset != ids[0] % 8:
            raise AssertionError("Wrong input offset")
        time.sleep(.0002 * (rank+1))
        for task in ids:
            row[task] += 1


class DispatchTests(unittest.TestCase):
    def test_concurrent(self):
        ctx = mp.get_context("spawn")
        cursor = ctx.Value("q", 0)
        barrier = ctx.Barrier(8)
        rows = [ctx.RawArray("i",800) for _ in range(8)]
        workers = [ctx.Process(target=consume, args=(i,cursor,barrier,row))
                   for i,row in enumerate(rows)]
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                worker.join(45)
                self.assertEqual(worker.exitcode,0)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        totals = audit(rows,100)
        print("CPU scheduler simulation:", totals)
        self.assertEqual(sum(totals),800)

    def test_static_and_audit(self):
        for n in (1,2,4,8):
            rows = [[0]*40 for _ in range(n)]
            for rank in range(n):
                cases = list(range(rank+1,9,n))
                for offset, ids in dispatch(cases,5,3):
                    self.assertEqual([i%8+1 for i in ids], cases[offset:offset+3])
                    for task in ids:
                        rows[rank][task] += 1
            self.assertEqual(audit(rows,5),[40//n]*n)
            rows[0][0] = 0
            rows[0][1] += 1
            with self.assertRaises(RuntimeError):
                audit(rows,5)
