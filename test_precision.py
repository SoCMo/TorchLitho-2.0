import unittest
from unittest.mock import patch
import torch
from pylitho import Abbe, Hopkins
from pylitho.sim.abbe.simulate import AbbeSim
from pylitho.sim.grid import illumination, pupil_limit
import bench_tune
import offline_matrix


class BoundaryTests(unittest.TestCase):
    def test_cutoff_wave(self):
        # The DC component alone survives. Each input derivative of sum(I) is 1.
        t = torch.arange(100, dtype=torch.float64)
        x = (.5 + .5*torch.cos(2*torch.pi*33*t/100)).repeat(100,1).requires_grad_()
        params = dict(pixel=30, NA=1.1, wavelength=100, sigma=0)
        for model in (AbbeSim(**params,source_chunk=2),
                      Hopkins(3000,**params,circular_source=True).circular):
            with self.subTest(model=type(model).__name__):
                y = model(x)
                torch.testing.assert_close(y, torch.full_like(x,.25), atol=1e-12,rtol=0)
                torch.testing.assert_close(torch.autograd.grad(y.sum(),x)[0],
                                           torch.ones_like(x),atol=1e-12,rtol=0)
        self.assertEqual(pupil_limit(100,30,1.1,100),1089)
        self.assertEqual(pupil_limit(100,30,1.1000000000000003,100),1090)

    def test_inclusive_source(self):
        sy,sx = illumination(193,193,25,.7,1.2,193)
        expected = {(i,j) for i in range(-21,22) for j in range(-21,22)
                    if i*i+j*j <= 441}
        self.assertEqual(set(zip(sy,sx)),expected)
        self.assertEqual(len(illumination(193,193,25,.6999999999999998,1.2,193)[0]),1369)

    def test_tuner(self):
        sim = Abbe(512,8,sigma=.279224537,source_chunk=2)
        self.assertEqual(bench_tune.chunk_limit(sim,64,64),1)

    def test_rectangular_grid(self):
        # At scale 67328 the corner squared distance exceeds signed int32.
        sy,sx = illumination(256, 263, 1, 1, 1, 1.6)
        expected = {(i,j) for i in range(-128,128) for j in range(-131,132)
                    if (i*263)**2 + (j*256)**2 <= (256*263*5//8)**2}
        self.assertEqual(set(zip(sy,sx)),expected)


class DeviceChecks(unittest.TestCase):
    @patch("offline_matrix.run", return_value=["PASS"])
    def test_all_cards(self, run):
        offline_matrix.verify_devices([5,1,3,7,0,2,4,6])
        self.assertEqual([int(c.args[-1]) for c in run.call_args_list],[5,1,3,7,0,2,4,6])

    @patch("offline_matrix.run", side_effect=[["PASS"],["missing"]])
    def test_second_device_failure(self, run):
        with self.assertRaisesRegex(RuntimeError,"cuda:3"):
            offline_matrix.verify_devices([5,3,0])
        self.assertEqual(run.call_count,2)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DeviceCacheTests(unittest.TestCase):
    def test_reuse_and_invalidation(self):
        self.check_cache(1)
        self.check_cache(16)

    def check_cache(self, pixel):
        torch.manual_seed(10)
        for cls,opts in [(Abbe,dict(source_chunk=2)),
                         (Hopkins,dict(circular_source=True,mode_chunk=2))]:
            params = dict(sigma=.3,defocus=[0,30],recompute=True,wavelength=193*pixel/16,**opts)
            cached = cls(32*pixel,pixel,cache_device=True,**params)
            direct = cls(32*pixel,pixel,**params)
            with torch.inference_mode():
                cached(torch.ones(32,32,device="cuda"))
            original = cached._device_cache.entry
            self.assertIsNotNone(original)
            for dtype in (torch.float32,torch.float64):
                x = torch.rand(32,32,device="cuda",dtype=dtype,requires_grad=True)
                a,b = cached(x),direct(x)
                g = torch.randn_like(a)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                actual, = torch.autograd.grad(a,x,g)
                expected, = torch.autograd.grad(b,x,g)
                # CUDA bilinear upsampling backward may accumulate in different orders.
                if pixel == 1:
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                else:
                    tol = 2e-5 if dtype == torch.float32 else 1e-12
                    torch.testing.assert_close(actual,expected,rtol=0,
                                               atol=tol*expected.abs().max().item())
                if dtype == torch.float32:
                    self.assertIs(original,cached._device_cache.entry)
                else:
                    self.assertIsNot(original,cached._device_cache.entry)
            cached.clear_device_cache()
            self.assertIsNone(cached._device_cache.entry)

    def test_changed_source_and_stream(self):
        model = Abbe(512,16,source_chunk=2,cache_device=True,sigma=0)
        x = torch.rand(32,32,device="cuda")
        old = model(x)
        model.sigma = .4
        ref = Abbe(512,16,source_chunk=2,sigma=.4)(x)
        torch.testing.assert_close(model(x),ref)
        self.assertFalse(torch.allclose(old,ref))
        entry = model._device_cache.entry
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.testing.assert_close(model(x),ref)
        stream.synchronize()
        self.assertIsNot(entry,model._device_cache.entry)
