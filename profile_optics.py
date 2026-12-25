"""Offline single-GPU stage timing and separate operator diagnostics."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from profile_stats import summarize
from pylitho import Abbe, Design, Hopkins


def measure(name, args):
    common = dict(recompute=args.recompute, canvas=2048, pixel=1, sigma=args.sigma)
    sim = (Abbe(**common, source_chunk=args.chunk) if name == "Abbe"
           else Hopkins(**common, circular_source=True, mode_chunk=args.chunk))
    host = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                           dtype=torch.float32).reshape(1,1,2048,2048).pin_memory()
    x = host.cuda().requires_grad_()

    def step(events=None):
        if events:
            events[0].record()
        y = sim(x)
        loss = (y-x.detach()).square().mean()
        if events:
            events[1].record()
        grad, = torch.autograd.grad(loss, x)
        if events:
            events[2].record()
        return loss.detach(), grad

    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for _ in range(5):
        step(events)
    loss, grad = step()
    if not torch.isfinite(loss) or not torch.isfinite(grad).all():
        raise ValueError("Nonfinite result")
    del loss, grad
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = {key: [] for key in ("forward_loss", "backward", "stream", "wall")}
    for _ in range(args.steps):
        start = time.perf_counter()
        step(events)
        events[2].synchronize()
        samples["wall"].append((time.perf_counter()-start)*1000)
        for key, i, j in [("forward_loss",0,1),("backward",1,2),("stream",0,2)]:
            samples[key].append(events[i].elapsed_time(events[j]))
    peak = torch.cuda.max_memory_allocated()/2**20

    # Transfer is isolated: the model timing above uses a resident input.
    samples["h2d"] = []
    staging = torch.empty_like(x)
    for _ in range(args.steps):
        events[0].record()
        staging.copy_(host, non_blocking=True)
        events[1].record()
        events[1].synchronize()
        samples["h2d"].append(events[0].elapsed_time(events[1]))
    stats = {k:summarize(v) for k,v in samples.items()}
    print(name, "peakMiB", round(peak), "median/p95 ms", flush=True)
    for key, row in stats.items():
        print(f"{key}: {row['median_ms']:.3f}/{row['p95_ms']:.3f}", flush=True)

    native = torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()
    with torch.autograd.profiler.profile(use_cuda=True, use_kineto=native) as prof:
        step()
        torch.cuda.synchronize()
    rows = []
    for op in prof.key_averages():
        device = getattr(op, "self_device_time_total", None)
        if device is None:
            device = getattr(op, "self_cuda_time_total", 0)
        rows.append(dict(op=op.key, calls=op.count, cpu_us=op.self_cpu_time_total,
                         device_us=device))
    rows.sort(key=lambda row: row["device_us"], reverse=True)
    kind = "kineto" if native else "event_estimate"
    print(kind, [(r["op"], round(r["device_us"])) for r in rows[:5]], flush=True)
    return dict(stats=stats, samples=samples, peak_mib=peak,
                operator_backend=kind, operators=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--sigma", type=float, default=.1)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.steps,args.chunk)<1 or not 0 <= args.sigma <= 1 or args.output.exists():
        p.error("Use positive steps/chunk, sigma in [0,1] and a new output path")
    try:
        rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        rev = "unknown"
    result = dict(recompute=args.recompute, base_commit=rev, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, steps=args.steps, sigma=args.sigma,
                  chunk=args.chunk, launch_blocking=os.getenv("CUDA_LAUNCH_BLOCKING"))
    for name in ("Abbe", "Hopkins"):
        result[name] = measure(name,args)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
