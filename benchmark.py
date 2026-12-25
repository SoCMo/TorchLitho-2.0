"""Run from repository root. Only for the default ICCAD example."""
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
    p.add_argument("--model",choices=["both","Abbe","Hopkins"],default="both")
    a = p.parse_args()
    if min(a.batch, a.steps) < 1:
        p.error("batch and steps must be positive")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    print(rank, torch.cuda.get_device_name(rank), torch.__version__, torch.version.cuda)
    img = Design(f"benchmark/ICCAD2013/M1_test{a.case}.glp").mat()
    x = torch.as_tensor(img, device="cuda", dtype=torch.float32).reshape(1,1,2048,2048)
    x = x.repeat(a.batch,1,1,1).requires_grad_()
    import subprocess
    try:
        rev = subprocess.check_output(["git","rev-parse","--short","HEAD"],text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    for name in (["Abbe","Hopkins"] if a.model == "both" else [a.model]):
        run(name,x,a,rank,rev)


def validate_weighted(name, x, original, cached):
    """Check a nonconstant loss separately from the timed sum loss."""
    from pylitho.sim.abbe.simulate import AbbeSim

    # Exercise distinct masks even when the throughput input repeats a case.
    probe = x.detach().clone()
    if len(probe) > 1:
        probe[1] = probe[1].roll(113, dims=-1)
    probe.requires_grad_()
    weights = torch.zeros_like(probe)
    weights[..., ::2, :] = 1
    weights[..., 1024:, :] *= 0.25

    def derivative(fn):
        return torch.autograd.grad(fn(probe), probe, weights)[0]

    # Differentiate the original optical forward without its hand-written VJP.
    reference = AbbeSim(pixel=1, defocus=None) if name == "Abbe" else original
    expected = derivative(reference)
    actual = derivative(cached)
    scale = expected.abs().max().item()
    if not 0 < scale < float("inf"):
        raise ValueError("Invalid weighted gradient")
    torch.testing.assert_close(actual, expected, atol=scale*2e-5, rtol=1e-4)
    if name == "Abbe":
        legacy = (derivative(original)-expected).abs().max().item()/scale
        print(f"Original Abbe custom VJP vs autograd relative peak error={legacy:.4g}")
        if legacy > 1.2e-4:
            print("WARNING: original VJP differs for weighted loss. PASS covers cached vs forward autograd.")

    with torch.no_grad():
        direction = actual / scale
        h = 0.01
        plus = original(probe + h*direction)
        minus = original(probe - h*direction)
        fd = ((plus-minus)*weights).sum(dtype=torch.float64)/(2*h)
        analytical = (actual*direction).sum(dtype=torch.float64)
        torch.testing.assert_close(fd, analytical, atol=0, rtol=0.002)
        print(f"Weighted gradient checked; directional FD relative error={abs(fd/analytical-1).item():.3g}")


def run(name,x,a,rank,rev):
    import numpy as np
    from pylitho import Hopkins
    from bench_summary import format_summary
    torch.cuda.synchronize()
    start = time.perf_counter()
    if name == "Hopkins":
        if a.batch != 1:
            raise ValueError("Use batch=1 for Hopkins because upstream normalizes by total numel")
        np.random.seed(0)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            original = Hopkins(canvas=2048, pixel=1)
    else:
        original = Abbe(canvas=2048, pixel=1)
    init = time.perf_counter()-start
    start = time.perf_counter()
    x.grad = None
    before = torch.cuda.memory_allocated()
    if name == "Hopkins":
        phis, weights = original.tcc
        if not len(phis) == len(weights) > 0:
            raise ValueError("Missing or inconsistent Hopkins kernels")
        kernels = []
        for phi, weight in zip(phis, weights):
            if phi.shape != (2048,2048):
                raise ValueError("Unexpected kernel shape")
            h = torch.as_tensor(phi,device=x.device,dtype=torch.complex64)
            kernels.append((torch.fft.fft2(h),float(weight)))
        del h

        def cached(mask):
            spectrum = torch.fft.fft2(mask)
            out = torch.zeros_like(mask)
            for kernel, weight in kernels:
                field = torch.fft.ifft2(spectrum * kernel)
                field = torch.fft.fftshift(field,dim=(-2,-1)) / field.numel()
                out += (weight * field * field.conj()).real
            return out
    else:
        # sigma * NA / wavelength < 1/2048, so only DC contributes.
        f = torch.fft.fftfreq(2048, device="cuda")
        pupil = (torch.sqrt(f[:,None].square()+f.square()) < 1.35/193).float()

        def cached(mask):
            field = torch.fft.ifft2(torch.fft.fft2(mask) * pupil)
            return field.abs().square()

    torch.cuda.synchronize()
    print(f"{name} init={init:.3f}s cache_build={time.perf_counter()-start:.3f}s")
    cache_bytes = torch.cuda.memory_allocated() - before
    validate_weighted(name, x, original, cached)
    upstream = torch.ones_like(x)
    def step(model):
        x.grad = None
        y = model(x)
        y.backward(upstream)
        return y.detach()

    ref = step(original)
    grad = x.grad
    actual = step(cached)
    for key, measured, expected in [("output",actual,ref), ("gradient",x.grad,grad)]:
        scale = expected.abs().max().item()
        if not scale or not np.isfinite(scale):
            raise ValueError(f"Invalid reference {key}")
        error = (measured-expected).abs().max().item()/scale
        print(f"{key} max_abs_error/ref_peak={error:.3g}")
        torch.testing.assert_close(measured, expected, atol=scale*2e-5, rtol=1e-4)
    del actual, measured, expected
    del ref, grad
    times = []
    for model, variant in [(original,"original"), (cached,"cached")]:
        for _ in range(5):
            step(model)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(a.steps):
            step(model)
        torch.cuda.synchronize()
        dt = (time.perf_counter()-start)/a.steps
        times.append(dt*1000)
        peak = (torch.cuda.max_memory_allocated() - (cache_bytes if variant=="original" else 0))/2**20
        print(f"gpu={rank} {name} {variant} batch={a.batch} ms/step={dt*1000:.3f} "
              f"masks/s={a.batch/dt:.2f} peak_alloc_MiB={peak:.1f}", flush=True)


    print(format_summary(rev,name,a.batch,*times,round(peak,2),True))


if __name__ == "__main__":
    main()
