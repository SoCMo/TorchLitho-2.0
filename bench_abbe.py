"""Run from repository root. Only for the default ICCAD Abbe example."""
import argparse
import os
import time
import torch
from pylitho import Abbe, Design


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--case", type=int, default=1)
    a = p.parse_args()
    if min(a.batch, a.steps) < 1:
        p.error("batch and steps must be positive")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    print(rank, torch.cuda.get_device_name(rank), torch.__version__, torch.version.cuda)
    img = Design(f"benchmark/ICCAD2013/M1_test{a.case}.glp").mat()
    x = torch.as_tensor(img, device="cuda", dtype=torch.float32).reshape(1,1,2048,2048)
    x = x.repeat(a.batch,1,1,1).requires_grad_()
    original = Abbe(canvas=2048, pixel=1)
    # sigma * NA / wavelength < 1/2048, so only DC contributes.
    f = torch.fft.fftfreq(2048, device="cuda")
    pupil = (torch.sqrt(f[:,None].square()+f.square()) < 1.35/193).float()

    def cached(mask):
        field = torch.fft.ifft2(torch.fft.fft2(mask) * pupil)
        return field.abs().square()

    upstream = torch.ones_like(x)
    def step(model):
        x.grad = None
        y = model(x)
        y.backward(upstream)
        return y.detach()

    ref = step(original)
    grad = x.grad
    torch.testing.assert_close(step(cached), ref, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(x.grad, grad, atol=2e-5, rtol=1e-4)
    del ref, grad
    for model, name in [(original,"original"), (cached,"cached")]:
        for _ in range(5):
            step(model)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(a.steps):
            step(model)
        torch.cuda.synchronize()
        dt = (time.perf_counter()-start)/a.steps
        print(f"gpu={rank} {name} batch={a.batch} ms/step={dt*1000:.3f} "
              f"masks/s={a.batch/dt:.2f} peak_alloc_MiB={torch.cuda.max_memory_allocated()/2**20:.1f}", flush=True)


if __name__ == "__main__":
    main()
