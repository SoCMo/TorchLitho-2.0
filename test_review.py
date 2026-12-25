import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from pylitho import Abbe, Hopkins
import review_job
from bench_scale import timing
from pylitho.sim.grid import illumination, pupil_limit


class ReviewTests(unittest.TestCase):
    def check_models(self, x, canvas, pixel, **opts):
        a = Abbe(canvas,pixel,source_chunk=2,**opts)(x)
        b = Hopkins(canvas,pixel,circular_source=True,mode_chunk=2,**opts)(x)
        torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
        g = torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a,x,g)[0],
                                   torch.autograd.grad(b,x,g)[0],atol=3e-5,rtol=1e-4)

    def test_boundaries(self):
        torch.manual_seed(9)
        self.assertEqual(pupil_limit(40, 10, 1, 100), 16)
        for sigma, count in ((.279224537, 1), (.27922454, 5)):
            self.assertEqual(len(illumination(64,64,8,sigma,1.35,193)[0]),count)
            with self.subTest(sigma=sigma):
                self.check_models(torch.rand(64,64,requires_grad=True),512,8,sigma=sigma)
        self.check_models(torch.rand(40,40,requires_grad=True),400,10,NA=1,wavelength=100,sigma=1)

    def test_focus(self):
        for shape in [(32,32),(2,1,32,32)]:
            for batch in (False, True):
                with self.subTest(shape=shape,batch=batch):
                    self.check_models(torch.rand(shape,requires_grad=True),512,16,
                                      defocus=[0,30],batch=batch)

    def test_staggered_start(self):
        self.assertEqual(timing([10., 11.], [12., 13.]), (3., [2., 2.]))

    def test_atomic_submit(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"SOC-13-test"
            with patch.object(review_job,"record",side_effect=OSError), self.assertRaises(OSError):
                review_job.publish(folder,{"kind":"review"})
            self.assertEqual(list(Path(tmp).iterdir()),[])
            review_job.publish(folder,{"kind":"review"})
            for name in ("request.json","events.jsonl","state.json"):
                self.assertTrue((folder/name).is_file())
