import unittest
import torch
from pylitho import Abbe, Hopkins


class CompactTests(unittest.TestCase):
    def test_abbe_shifted_sources(self):
        torch.manual_seed(91)
        for n,wavelength,sigma in [(32,193,.1),(65,16,.4),(64,16,1.),(16,2,.4)]:
            for recompute in (False, True):
                with self.subTest(n=n, recompute=recompute):
                    opts = dict(source_chunk=3, sigma=sigma, NA=1., wavelength=wavelength,
                                defocus=[0,30], recompute=recompute)
                    x = torch.randn(2,1,n,n,dtype=torch.float64,requires_grad=True)
                    y = Abbe(n,1,**opts)(x)
                    z = Abbe(n,1,compact_fft=True,**opts)(x)
                    g = torch.randn_like(y)
                    torch.testing.assert_close(y,z,atol=1e-12,rtol=1e-11)
                    torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],
                                               torch.autograd.grad(z,x,g)[0],
                                               atol=1e-12,rtol=1e-11)

    def test_full_grid_equivalence(self):
        torch.manual_seed(27)
        for n, wavelength, side in [(32,193,1),(65,16,32),(64,16,32),(16,2,16)]:
            for recompute in (False,True):
                with self.subTest(n=n,recompute=recompute):
                    params = dict(circular_source=True, mode_chunk=3, sigma=.4, NA=1.,
                                  wavelength=wavelength,defocus=[0,30],recompute=recompute)
                    full = Hopkins(n,1,**params)
                    compact = Hopkins(n,1,compact_fft=True,**params)
                    self.assertEqual(compact.circular.fft_side,side)
                    x = torch.randn(2,1,n,n,dtype=torch.float64,requires_grad=True)
                    y,z = full(x),compact(x)
                    g = torch.randn_like(y)
                    torch.testing.assert_close(y,z,atol=1e-12,rtol=1e-11)
                    torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],
                                               torch.autograd.grad(z,x,g)[0],
                                               atol=1e-12,rtol=1e-11)

    def test_no_intensity_alias(self):
        # Both +4 and -4 pass. Their interference creates a frequency at 8.
        n = 80
        sim = Hopkins(n,1,compact_fft=True,circular_source=True,
                      wavelength=16,NA=1.,sigma=0.)
        t = torch.arange(n,dtype=torch.float64)
        x = torch.cos(2*torch.pi*4*t/n).repeat(n,1)
        torch.testing.assert_close(sim(x),x.square(),atol=1e-12,rtol=0)
        abbe = Abbe(n,1,compact_fft=True,source_chunk=2,wavelength=16,NA=1.,sigma=0.)
        torch.testing.assert_close(abbe(x),x.square(),atol=1e-12,rtol=0)

    def test_reject_unsupported(self):
        for cls in (Abbe, Hopkins):
            with self.assertRaises(ValueError):
                cls(32,1,compact_fft=True)
