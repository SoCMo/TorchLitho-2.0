"""CPU regression checks for the Abbe mask derivative."""
import unittest
import torch
from pylitho import Abbe
from pylitho.sim.abbe.func import AbbeFunc


class MaskGradient(unittest.TestCase):
    def test_dc_only(self):
        # On this grid only DC passes. Every output equals mean(x)**2.
        x = torch.full((8, 8), 0.5, requires_grad=True)
        y = Abbe(canvas=8, pixel=1)(x)
        torch.testing.assert_close(y, torch.full_like(x, 0.25))
        y[0, 0].backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 1/64))

    def test_two_identical_planes_sum(self):
        x = torch.full((8, 8), 0.5, requires_grad=True)
        Abbe(canvas=8, pixel=1, defocus=[0, 0])(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))

    def test_directional_mse(self):
        torch.manual_seed(71)
        for batch in (False, True):
            for parallel in (False, True):
                for focus in (None, [0, 30]):
                    with self.subTest(batch=batch, parallel=parallel, focus=focus):
                        shape = (2, 32, 32) if batch else (32, 32)
                        x = torch.rand(shape, requires_grad=True)
                        # 32*16 nm, sigma .4 gives nine sampled sources.
                        def forward(z):
                            return AbbeFunc.apply(z, 16, .4, 1.35, 193, focus, parallel, batch)
                        y = forward(x)
                        target = torch.rand_like(y)
                        grad, = torch.autograd.grad((y-target).square().mean(), x)
                        direction = torch.rand_like(x)
                        with torch.no_grad():
                            def loss(z):
                                return (forward(z).double()-target).square().mean()
                            h = .01
                            fd = (loss(x+h*direction)-loss(x-h*direction))/(2*h)
                        torch.testing.assert_close((grad*direction).double().sum(), fd,
                                                   atol=2e-5, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
