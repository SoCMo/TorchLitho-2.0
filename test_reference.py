"""Small deterministic reference checks. No CUDA or external data required."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pylitho import Abbe, Hopkins
from reference.optics import evaluate


def patterns(n):
    y, x = np.indices((n,n))
    return np.array([(x == n//2) & (y == n//2),
                     (x == 2) | (x == n-3),
                     x % 4 < 2,
                     np.random.default_rng(13).random((n,n))], dtype=np.float64)


def interpolation(n, pixel):
    # Pixel centers, linear hats and edge replication. Transpose pulls weights back.
    centers = np.clip((np.arange(n*pixel)+.5)/pixel-.5, 0, n-1)
    return np.maximum(0, 1-np.abs(centers[:,None]-np.arange(n)))


class ReferenceTests(unittest.TestCase):
    def test_invalid_inputs(self):
        x = np.ones((8,8))
        for kwargs in (dict(sigma=-.01),dict(wavelength=0),dict(dose=-1),
                       dict(na=1.5),dict(backend="unknown"),dict(method="unknown")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate(x,x,**kwargs)
        with self.assertRaises(ValueError):
            evaluate(x,x[:1])
        with self.assertRaises(ValueError):
            evaluate(x.astype(complex),x)

    def test_dc_only(self):
        mask = np.full((8,8),.5)
        weights = np.zeros_like(mask)
        weights[0,0] = 1.
        for method in ("abbe","hopkins"):
            y,g = evaluate(mask, weights, method=method)
            np.testing.assert_allclose(y,.25,atol=1e-14)
            np.testing.assert_allclose(g,1/64,atol=1e-14)

    def test_source_and_pupil_edges(self):
        # At radius 1 only the pupil center passes. The inclusive source
        # has five points, but only one contributes for a constant mask.
        for method in ("abbe","hopkins"):
            x = np.ones((10,10))
            y,g = evaluate(x,x,method=method,na=1,wavelength=10,sigma=1)
            np.testing.assert_allclose(y,.2,atol=1e-14)
            np.testing.assert_allclose(g,.4,atol=1e-14)
            x = np.tile(.5+.5*np.cos(2*np.pi*33*np.arange(100)/100),(100,1))
            y,g = evaluate(x,np.ones_like(x),method=method,na=1.1,pixel=30,
                           sigma=0,wavelength=100)
            np.testing.assert_allclose(y,.25,atol=1e-12)
            np.testing.assert_allclose(g,1.,atol=1e-12)

    def test_defocused_grating(self):
        wave = np.cos(2*np.pi*np.arange(16)/16)
        mask = np.tile(.5+.25*wave,(16,1))
        phase = 2*math.pi*3/8*(1.44-math.sqrt(1.44**2-.5**2))
        target = np.tile(.25 + .25*wave*math.cos(phase) + .0625*wave**2,(16,1))
        for method in ("abbe","hopkins"):
            y,_ = evaluate(mask,mask,method=method,wavelength=8,focus=3,sigma=0,dose=.95)
            np.testing.assert_allclose(y,.95*target,rtol=0,atol=1e-14)

    def test_independent_gradient(self):
        rng = np.random.default_rng(4)
        mask, weights, direction = rng.standard_normal((3,9,9))
        for method in ("abbe","hopkins"):
            def run(x):
                return evaluate(x,weights,method=method,pixel=48,sigma=.55,
                                na=1.2,wavelength=193,focus=-60,dose=1.05)
            with patch("numpy.fft.fft2",side_effect=AssertionError), \
                 patch("numpy.fft.ifft2",side_effect=AssertionError):
                _,grad = run(mask)
                for d in (direction,np.eye(9),np.fliplr(np.eye(9))):
                    h = .0001
                    fd = np.sum(weights*(run(mask+h*d)[0]-run(mask-h*d)[0]))/(2*h)
                    self.assertAlmostEqual(fd,float(np.sum(d*grad)),delta=1e-9)

    def test_batch_focus_dose(self):
        for n,pixel,na,wavelength,sigma in [(15,32,1.2,193,.5),(16,16,1.,100,.4),
                                            (9,1,1.,2,.75)]:
            masks = patterns(n)
            W = interpolation(n,pixel)
            planes = (0,30,-60)
            rng = np.random.default_rng(n)
            weights = rng.standard_normal((4,3,n*pixel,n*pixel))
            images = np.empty_like(weights)
            grads = np.zeros_like(masks)
            doses = (.95,1.,1.05)
            for b,mask in enumerate(masks):
                for f,z in enumerate(planes):
                    native = W.T @ weights[b,f] @ W
                    opts = dict(pixel=pixel,sigma=sigma,focus=z,dose=doses[f],
                                na=na,wavelength=wavelength)
                    expected = evaluate(mask,native,**opts)
                    for method,backend in [("hopkins","dft"),("abbe","fft"),("hopkins","fft")]:
                        other = evaluate(mask,native,method=method,backend=backend,**opts)
                        for a,bref in zip(other,expected):
                            np.testing.assert_allclose(a,bref,rtol=1e-11,atol=1e-11)
                    images[b,f] = W @ expected[0] @ W.T
                    grads[b] += expected[1]
            for cls,params in [(Abbe,dict(source_chunk=2)),
                               (Hopkins,dict(circular_source=True,mode_chunk=2))]:
                x = torch.from_numpy(masks[:,None]).requires_grad_()
                sim = cls(n*pixel,pixel,NA=na,wavelength=wavelength,sigma=sigma,
                          defocus=list(planes),batch=True,**params)
                y = sim(x)*x.new_tensor(doses)[None,:,None,None]
                vjp, = torch.autograd.grad(y,x,torch.from_numpy(weights))
                np.testing.assert_allclose(y.detach().numpy(),images,rtol=1e-11,atol=1e-11)
                np.testing.assert_allclose(vjp[:,0].numpy(),grads,rtol=1e-10,atol=1e-10)
