import unittest
import torch
from pylitho.tiling import tiled_abbe
from pylitho.sim.abbe.simulate import AbbeSim


class Tiles(unittest.TestCase):
    def test_full_period(self):
        torch.manual_seed(11)
        x = torch.rand(2,1,32,32,dtype=torch.float64,requires_grad=True)
        g = torch.randn_like(x)
        ref = AbbeSim(pixel=16, sigma=.4, source_chunk=2, defocus=30)(x)
        y = tiled_abbe(x,16,8,pixel=16,sigma=.4,chunk=2,defocus=30)
        torch.testing.assert_close(y,ref,atol=1e-12,rtol=1e-11)
        torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],
                                   torch.autograd.grad(ref,x,g)[0],atol=1e-12,rtol=1e-11)

    def test_ragged_gradient(self):
        torch.manual_seed(18)
        x = torch.rand(11,17,dtype=torch.float64,requires_grad=True)
        def run(z):
            return tiled_abbe(z,8,2,pixel=32,sigma=.4,chunk=2)
        self.assertEqual(run(x).shape,x.shape)
        self.assertTrue(torch.autograd.gradcheck(run,(x,),fast_mode=True))
        with torch.no_grad():
            torch.testing.assert_close(run(torch.ones_like(x)),torch.ones_like(x))
