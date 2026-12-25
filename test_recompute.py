import unittest
from unittest.mock import patch

import torch
from pylitho import Abbe, Hopkins


class RecomputeTests(unittest.TestCase):
    def test_blocks(self):
        torch.manual_seed(14)
        for cls, opts in [(Abbe, dict(source_chunk=2, batch=True)),
                          (Hopkins, dict(circular_source=True, mode_chunk=2))]:
            with self.subTest(model=cls.__name__):
                x = torch.rand(2,1,16,16, dtype=torch.float64, requires_grad=True)
                settings = dict(canvas=512, pixel=32, sigma=.3, defocus=[0,30], **opts)
                plain = cls(**settings)
                saved = cls(recompute=True, **settings)
                y = plain(x)
                z = saved(x)
                torch.testing.assert_close(z,y)
                g = torch.randn_like(y)
                ref, = torch.autograd.grad(y,x,g)
                got, = torch.autograd.grad(z,x,g)
                torch.testing.assert_close(got,ref,atol=1e-9,rtol=1e-9)
                with torch.no_grad(), patch("pylitho.sim.recompute.checkpoint",
                                            side_effect=AssertionError):
                    torch.testing.assert_close(saved(x),y)
                    v = torch.randn_like(x)
                    h = 1e-5
                    fd = ((saved(x+h*v)-saved(x-h*v))*g).sum()/(2*h)
                    torch.testing.assert_close(fd,(got*v).sum(),atol=1e-6,rtol=1e-6)

    def test_legacy_rejected(self):
        for model in (Hopkins, Abbe):
            with self.assertRaises(ValueError):
                model(512,32,recompute=True)
