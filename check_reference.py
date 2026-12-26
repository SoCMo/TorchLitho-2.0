"""Compare both production APIs with independent FP64 references on ICCAD masks."""
import argparse
import numpy as np
import torch

from pylitho import Abbe, Hopkins, Design
from reference.optics import evaluate


def compare(label, result, reference, tol):
    for name, got, expected in zip(("image", "gradient"), result, reference):
        peak = np.max(np.abs(expected))
        if not (np.isfinite(got).all() and np.isfinite(expected).all() and peak > 0):
            raise ValueError(f"{label}: invalid or degenerate {name}")
        error = np.max(np.abs(got-expected))/peak
        print(f"{label} {name} relative_peak={error:.4g}", flush=True)
        if error > tol:
            raise AssertionError(f"{label} {name}: {error} > {tol}")


def check(case, focus, dose, device, sigma=.1):
    print(f"M1_test{case} focus={focus} dose={dose} device={device} sigma={sigma}", flush=True)
    mask = np.asarray(Design(f"benchmark/ICCAD2013/M1_test{case}.glp").mat(),
                      dtype=np.float64).reshape(2048,2048)
    # Give both sides the very same representable, spatially varying weights.
    weights = np.random.default_rng(case).standard_normal(mask.shape).astype(np.float32)
    opts = dict(backend="fft", sigma=sigma, focus=focus, dose=dose)
    ref = evaluate(mask, weights, **opts)
    compare("FP64 direct TCC", evaluate(mask, weights, method="hopkins", **opts), ref, 1e-11)
    x = torch.tensor(mask, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.tensor(weights, device=device)
    for cls, params in [(Abbe, dict(source_chunk=2)),
                        (Abbe, dict(source_chunk=2,compact_fft=True)),
                        (Hopkins, dict(circular_source=True,mode_chunk=2)),
                        (Hopkins, dict(circular_source=True,mode_chunk=2,compact_fft=True))]:
        sim = cls(2048,1,sigma=sigma,defocus=[focus],**params)
        y = dose*sim(x)[0]
        grad, = torch.autograd.grad(y,x,g)
        label = cls.__name__ + (" compact" if params.get("compact_fft") else "")
        compare(label, (y.detach().cpu().numpy(),grad.cpu().numpy()), ref, 2e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, nargs="+", choices=range(1,9), default=[1,2])
    parser.add_argument("--focus", type=float, nargs="+", default=[0,30])
    parser.add_argument("--dose", type=float, default=1.)
    parser.add_argument("--sigma", type=float, default=.1)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    if not np.isfinite(args.dose) or args.dose <= 0:
        parser.error("Expected positive finite dose")
    for case in args.cases:
        for focus in args.focus:
            check(case, focus, args.dose, args.device, args.sigma)
    print("PASS")
