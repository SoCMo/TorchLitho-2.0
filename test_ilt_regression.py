import json
from pathlib import Path
import unittest
from copy import deepcopy
import torch
from check_ilt import objective
from compare_ilt_runs import compare


class IltTests(unittest.TestCase):
    def test_sequential_gradient(self):
        x = torch.rand(1,1,7,7,dtype=torch.float64,requires_grad=True)
        target = torch.ones_like(x)
        models = [lambda z: z, lambda z: z.square(), lambda z: 2*z]
        values, grad = objective(models,x,target,True)
        joint = torch.stack([(m(x)*d-target).square().sum()
                             for m in models for d in (.95,1.,1.05)])
        torch.testing.assert_close(values,joint/x.numel())
        torch.testing.assert_close(grad,torch.autograd.grad(joint.mean(),x)[0])

    def test_regression_flags(self):
        base = json.loads((Path(__file__).parent/"docs/handoff/baselines/ilt-4060.json").read_text())
        trial = deepcopy(base)
        self.assertEqual(compare(base,trial),[])
        run = trial["runs"]["1-Abbe"]
        run["step_ms"] = [2*x for x in run["step_ms"]]
        run["peak_mib"] *= 2
        run["curve"][3][0] *= 2
        self.assertEqual(compare(base,trial),["1-Abbe curve","1-Abbe time","1-Abbe memory"])
        trial["gpu"] = "different"
        with self.assertRaises(ValueError):
            compare(base,trial)
