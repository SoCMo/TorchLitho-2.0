import unittest
from gpu_topology import device_order, group_order, match_rows


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [5, 2, 0, 7, 3, 4, 1, 6]
        self.matrix = " ".join(f"GPU{i}" for i in range(8)) + " CPU Affinity\n"
        for i in reversed(range(8)):
            cells = ["X" if i == j else "SYS" if i%2 != j%2 else "PXB" for j in range(8)]
            self.matrix += f"GPU{i} " + " ".join(cells) + " 0-31\n"

    def test_interleaved_and_remapped(self):
        listing = "\n".join(f"{i}, 00000000:{i+10:02X}:00.0" for i in range(8))
        buses = [f"0000:{i+10:02x}:00.0" for i in self.rows]
        self.assertEqual(match_rows(buses, listing), self.rows)
        self.assertEqual(group_order(self.rows, self.matrix), [0,3,4,6,1,2,5,7])

    def test_reject_unverified(self):
        for matrix in ("", self.matrix.replace("SYS","PHB",1),
                       self.matrix.replace("PXB","N/A"), self.matrix.replace("GPU2","GPU9")):
            with self.assertRaises(ValueError):
                group_order(self.rows,matrix)
        for buses in (["0000:02:00.0"],["0000:01:00.0"]*2):
            with self.assertRaises(ValueError):
                match_rows(buses,"0, 00000000:01:00.0")

    def test_only_visible_devices(self):
        self.assertEqual(device_order("3,1",2,4),[3,1])
        for value in ("2,2","-1,1","0,4","1"):
            with self.assertRaises(ValueError):
                device_order(value,2,4)
