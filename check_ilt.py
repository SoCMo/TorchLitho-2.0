"""SOC-10 projected aerial-image optimization over a fixed process grid."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch
from pylitho import Abbe, Design, Hopkins

FOCUS = (0, 30, 60)
DOSE = (.95, 1., 1.05)


def validate_curve(curve, steps):
    if steps < 1 or len(curve) != steps+1:
        raise ValueError("Incomplete curve")
    for row in curve:
        if len(row) != 9 or not all(math.isfinite(v) and v >= 0 for v in row):
            raise ValueError("Invalid process losses")
    if sum(curve[-1]) >= sum(curve[0]):
        raise ValueError("Mean loss did not decrease")


def objective(models, x, target, backward):
    # Accumulate focus gradients sequentially to bound graph lifetime.
    losses = []
    update = torch.zeros_like(x)
    with torch.set_grad_enabled(backward):
        for model in models:
            intensity = model(x)
            mse = torch.stack([(dose*intensity-target).square().mean() for dose in DOSE])
            losses.append(mse.detach())
            if backward:
                grad, = torch.autograd.grad(mse.sum()*(target.numel()/9), x)
                update.add_(grad)
    return torch.cat(losses), update


def optimize(models, target, steps):
    x = target.clone().requires_grad_()
    objective(models,x,target,True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    curve, ms = [], []
    for _ in range(steps):
        start = time.perf_counter()
        values, grad = objective(models,x,target,True)
        with torch.no_grad():
            x.sub_(grad,alpha=.1).clamp_(0,1)
        torch.cuda.synchronize()
        ms.append((time.perf_counter()-start)*1000)
        curve.append(values.tolist())
        del grad
    peak = torch.cuda.max_memory_allocated()/2**20
    curve.append(objective(models,x,target,False)[0].tolist())
    validate_curve(curve, steps)
    return x.detach(), dict(curve=curve, step_ms=ms, median_ms=statistics.median(ms),
                            peak_mib=peak)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--compact-fft", action="store_true", help="Use compact FFTs for Hopkins only")
    p.add_argument("--abbe-compact-fft", action="store_true", help="Use compact FFTs for Abbe")
    args = p.parse_args()
    if args.steps < 1 or args.output.exists():
        p.error("Use positive steps and a new output file")
    torch.manual_seed(7)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, focus_nm=FOCUS, dose=DOSE, sigma=.1,
                  abbe_compact_fft=args.abbe_compact_fft, hopkins_compact_fft=args.compact_fft, steps=args.steps, seed=7, learning_rate=.1, runs={})
    for case in (1,2):
        target = torch.as_tensor(Design(f"benchmark/ICCAD2013/M1_test{case}.glp").mat(),
                                 dtype=torch.float32,device="cuda").reshape(1,1,2048,2048)
        for name, cls, opts in [("Abbe",Abbe,dict(source_chunk=2,batch=True,compact_fft=args.abbe_compact_fft)),
                                 ("Hopkins",Hopkins,dict(circular_source=True,mode_chunk=2,compact_fft=args.compact_fft))]:
            models = [cls(2048,1,sigma=.1,defocus=[d],**opts) for d in FOCUS]
            x, result = optimize(models,target,args.steps)
            report["runs"][f"{case}-{name}"] = result
            curve = torch.tensor(result["curve"])
            print(case,name,"initial/final",curve.mean(1)[[0,-1]].tolist(),
                  "ms",round(result["median_ms"],2),"MiB",round(result["peak_mib"]),flush=True)
            if name == "Abbe":
                ref, trajectory = x.cpu(), curve
            else:
                torch.testing.assert_close(curve,trajectory,rtol=1e-4,atol=1e-7)
                torch.testing.assert_close(x.cpu(),ref,rtol=1e-4,atol=2e-5)
                result["max_mask_delta"] = (x.cpu()-ref).abs().max().item()
            del x, models
    with args.output.open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2)
    print("PASS")


if __name__ == "__main__":
    main()
