import unittest
import numpy as np
import torch
from pylitho.sim.hopkins.func import HopkinsFunc


class HopkinsBatch(unittest.TestCase):
    def test_independent_masks(self):
        rng = np.random.default_rng(12)
        kernels = [rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8)) for _ in range(2)]
        weights = [0.8, 0.2]
        x = torch.tensor(rng.random((3, 1, 8, 8)), dtype=torch.float32, requires_grad=True)
        for planes in (False, True):
            with self.subTest(planes=planes):
                tcc = ([kernels, kernels], [weights, weights]) if planes else (kernels, weights)
                sim = HopkinsFunc(tcc, defocus=planes, device=x.device)
                y = sim(x)
                ref = torch.cat([sim(m) for m in x.split(1)])
                print("Hopkins batch=3 / individual intensity:", (y.sum()/ref.sum()).item())
                torch.testing.assert_close(y, ref, atol=1e-7, rtol=1e-5)
                upstream = torch.linspace(0, 1, y.numel()).reshape_as(y)
                torch.testing.assert_close(torch.autograd.grad(y,x,upstream)[0],
                                           torch.autograd.grad(ref,x,upstream)[0],
                                           atol=1e-7, rtol=1e-5)
