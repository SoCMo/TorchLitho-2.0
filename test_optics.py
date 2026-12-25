import unittest
from unittest.mock import patch

import numpy as np
import torch

from pylitho import Abbe, Hopkins
from pylitho.sim.abbe.simulate import AbbeSim


class OpticsTests(unittest.TestCase):
    def test_shifted_disks(self):
        # Grid spacing 1/512, pupil radius 3.58 bins, source radius 1.07.
        # Choose sigma=.3 so exactly five source points are lit.
        x = torch.rand(2, 1, 32, 32, dtype=torch.float64, requires_grad=True)
        f = np.arange(-16, 16)
        spectrum = np.fft.fftshift(np.fft.fft2(x.detach().numpy()), axes=(-2,-1))
        ref = 0
        for i,j in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
            disk = np.hypot(f[:,None]-i, f-j) < 512*1.35/193
            ref += abs(np.fft.ifft2(np.fft.ifftshift(spectrum*disk, axes=(-2,-1))))**2/5
        for k in (1, 2, 8):
            y = AbbeSim(pixel=16, sigma=.3, defocus=None, source_chunk=k)(x)
            torch.testing.assert_close(y, torch.from_numpy(ref), atol=1e-12, rtol=1e-12)

    def test_focus_gradient(self):
        x = torch.rand(2,1,16,16,dtype=torch.float64,requires_grad=True)
        sim = AbbeSim(pixel=32,sigma=.3,defocus=30,source_chunk=2)
        self.assertTrue(torch.autograd.gradcheck(sim, (x,), fast_mode=True))

    def test_single_source(self):
        x = torch.rand(1,1,256,256)
        torch.testing.assert_close(Abbe(256,1)(x), Abbe(256,1,source_chunk=1)(x))
        with self.assertRaises(ValueError):
            Abbe(256,1,source_chunk=0)(x)

    def test_tcc_key_and_isolation(self):
        Hopkins.clear_tcc_cache()
        self.addCleanup(Hopkins.clear_tcc_cache)
        with patch("pylitho.simulator.genTCC",return_value=([np.ones((8,8))],[1])) as gen:
            one = Hopkins(8,1,cache_tcc=True)
            one.tcc[0][0][:] = 0
            two = Hopkins(8,1,cache_tcc=True)
            self.assertEqual(two.tcc[0][0].sum(),64)
            self.assertEqual(gen.call_count,1)
            Hopkins(8,1,cache_tcc=True,defocus=[0,30])
            Hopkins(8,1,cache_tcc=True,defocus=[0,60])
            Hopkins(8,1,cache_tcc=True,defocus=[0,60], NA=1.3)
            self.assertEqual(gen.call_count,4)
