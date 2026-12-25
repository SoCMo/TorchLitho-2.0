import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pylitho import Hopkins
from pylitho.sim.abbe.simulate import AbbeSim


class CircularSourceTests(unittest.TestCase):
    def test_cross_model(self):
        torch.manual_seed(42)
        x = torch.rand(2, 1, 32, 32, dtype=torch.float64, requires_grad=True)
        for sigma in (0, .3, .4):
            for chunk in (1, 4):
                with self.subTest(sigma=sigma, chunk=chunk):
                    model = Hopkins(512, 16, sigma=sigma, circular_source=True,
                                    mode_chunk=chunk, defocus=[0, 30])
                    y = model.circular(x)
                    ref = torch.cat([AbbeSim(pixel=16, sigma=sigma, defocus=d,
                                              source_chunk=3)(x) for d in (0, 30)], 1)
                    torch.testing.assert_close(y, ref, atol=1e-12, rtol=1e-11)
                    g = torch.randn_like(y)
                    torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],
                                               torch.autograd.grad(ref,x,g)[0],
                                               atol=1e-12, rtol=1e-11)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as root:
            def create(sigma=.4):
                return Hopkins(512,16,sigma=sigma,circular_source=True,tcc_dir=root)
            x = torch.rand(32,32)
            y = create()(x)
            with patch("pylitho.sim.hopkins.circular._factor", side_effect=AssertionError):
                torch.testing.assert_close(create()(x), y)
            next(Path(root).glob("*.npz")).write_bytes(b"truncated")
            torch.testing.assert_close(create()(x), y)
            self.assertFalse(torch.allclose(create(0)(x), y))
            self.assertEqual(len(list(Path(root).glob("*.npz"))),2)

    def test_public_shape(self):
        sim = Hopkins(32,1,circular_source=True)
        for shape in ((32,32),(2,1,32,32)):
            x = torch.full(shape,.5)
            torch.testing.assert_close(sim(x), x.square())
        with self.assertRaises(ValueError):
            sim(torch.ones(2,3,32,32))
