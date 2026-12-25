"""Single-node throughput with eight fixed ICCAD cases. No process group."""
import argparse
import time

import torch
import torch.multiprocessing as mp
from pylitho import Abbe, Design, Hopkins


def worker(rank, args, barrier, times):
    torch.cuda.set_device(rank)
    cases = list(range(rank + 1, 9, args.gpus))
    inputs = [torch.as_tensor(Design(f"benchmark/ICCAD2013/M1_test{i}.glp").mat(),
                              device="cuda", dtype=torch.float32).reshape(1,1,2048,2048)
              for i in cases]
    if args.model == "Abbe":
        sim = Abbe(2048, 1, sigma=args.sigma, source_chunk=1 if args.chunk == "auto" else args.chunk)
    else:
        sim = Hopkins(2048, 1, sigma=args.sigma, circular_source=True,
                      mode_chunk=1 if args.chunk == "auto" else args.chunk, tcc_dir=args.cache)

    def step(x):
        if args.backward:
            x.requires_grad_(True)
            x.grad = None
        y = sim(x)
        if args.backward:
            (y-x.detach()).square().mean().backward()
        return y.detach()

    if args.chunk == "auto":
        from bench_tune import tune
        tune(sim, inputs[0], step, args.memory_fraction, rank)

    for x in inputs:
        y = step(x)
        if not torch.isfinite(y).all() or (args.backward and not torch.isfinite(x.grad).all()):
            raise RuntimeError("Nonfinite warmup")
        x.grad = None
    del y
    for _ in range(3):
        step(inputs[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    barrier.wait(timeout=600)
    start = time.perf_counter()
    for _ in range(args.rounds):
        for x in inputs:
            step(x)
            x.grad = None
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    times[rank] = elapsed
    print(f"GPU={rank} cases={cases} seconds={elapsed:.4f} "
          f"peakMiB={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, choices=[1,2,4,8], default=1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--model", choices=["Abbe","Hopkins"], default="Hopkins")
    p.add_argument("--sigma", type=float, default=.1)
    p.add_argument("--chunk", default="2")
    p.add_argument("--memory-fraction", type=float, default=0.75)
    p.add_argument("--cache")
    p.add_argument("--backward", action="store_true")
    args = p.parse_args()
    if args.chunk != "auto":
        if not args.chunk.isdecimal() or int(args.chunk) < 1:
            p.error("--chunk must be auto or a positive integer")
        args.chunk = int(args.chunk)
    if args.gpus > torch.cuda.device_count() or args.rounds < 1 or not 0 < args.memory_fraction <= 1 or not 0<=args.sigma<=1:
        p.error("Check visible GPUs, rounds, chunk and sigma")
    ctx = mp.get_context("spawn")
    times = ctx.Array("d",args.gpus)
    mp.spawn(worker, args=(args,ctx.Barrier(args.gpus),times), nprocs=args.gpus)
    print(f"{args.model} GPUs={args.gpus} sigma={args.sigma} chunk={args.chunk} "
          f"backward={args.backward} masks/s={8*args.rounds/max(times):.2f}")


if __name__ == "__main__":
    main()
