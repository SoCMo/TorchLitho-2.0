import unittest
from offline_matrix import validate


class OfflineAudit(unittest.TestCase):
    def setUp(self):
        self.row = dict(model="Abbe",schedule="dynamic",gpus=2,rounds=1,
                        completed=[3,5],seconds=[.1,.2],wall_seconds=.25,peak_mib=[200,300],resident=[1,1])

    def test_makespan(self):
        self.assertEqual(validate(self.row,"Abbe","dynamic",2,1),32)

    def test_no_partial_or_mixed_acceptance(self):
        for change in [dict(wall_seconds=.19),dict(wall_seconds=float("inf")),dict(model="Hopkins"),dict(gpus=4),dict(rounds=2),dict(completed=[2,5]),
                       dict(resident=[1,0]),dict(peak_mib=[1]),dict(seconds=[1,float("nan")]),
                       dict(completed=[-1,9]),dict(peak_mib=[200,0])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(self.row,**change),"Abbe","dynamic",2,1)
        with self.assertRaises(ValueError):
            validate(dict(self.row,schedule="static"),"Abbe","static",2,1)
