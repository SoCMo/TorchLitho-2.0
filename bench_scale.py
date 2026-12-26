"""Single-node throughput with eight fixed ICCAD cases. No process group."""
import argparse
import json
import time

import torch
import torch.multiprocessing as mp
from bench_tune import batch_step, input_cache_bytes, tune, tune_batch
from mask_queue import audit, dispatch
from pylitho import Abbe, Design, Hopkins


def timing(starts, ends):
    # perf_counter uses the same clock for all workers on this host.
    return max(ends)-min(starts), [end-start for start,end in zip(starts,ends)]


def worker(rank, args, barrier, starts, ends, cursor, counts, peaks, resident):
    device = args.devices[rank]
    torch.cuda.set_device(device)
    cases = list(range(rank + 1, 9, args.gpus))
    if cursor is not None:
        cases = list(range(1, 9))
    count = len(cases)
    inputs = torch.stack([torch.as_tensor(Design(
        f"benchmark/ICCAD2013/M1_test{i}.glp").mat(), dtype=torch.float32)
        .reshape(1,2048,2048) for i in cases])
    needed = input_cache_bytes(count, 2048, inputs.element_size())
    cap = min(args.cache_mib*2**20, torch.cuda.mem_get_info()[0]//4)
    if needed <= cap:
        inputs = inputs.cuda()
    else:
        inputs = inputs.pin_memory()
    resident[rank] = inputs.is_cuda
    print(f"GPU={device} inputs={inputs.device} cacheMiB={needed//2**20 if inputs.is_cuda else 0}")
    if args.model == "Abbe":
        sim = Abbe(2048, 1, cache_device=args.cache_device, recompute=args.recompute, sigma=args.sigma, source_chunk=1 if args.chunk == "auto" else args.chunk)
    else:
        sim = Hopkins(2048, 1, compact_fft=args.compact_fft, cache_device=args.cache_device, recompute=args.recompute, sigma=args.sigma, circular_source=True,
                      mode_chunk=1 if args.chunk == "auto" else args.chunk, tcc_dir=args.cache)

    def run(i, n):
        return batch_step(sim, inputs[i:i+n].cuda(non_blocking=True), args.backward)

    if args.chunk == "auto":
        def step(x):
            y, x.grad = batch_step(sim, x, args.backward)
            return y
        tune(sim, inputs[:1].cuda(), step, args.memory_fraction, device)

    batch = (tune_batch(count, run, args.memory_fraction, device)
             if args.batch == "auto" else min(args.batch, count))
    print(f"GPU={device} selectedBatch={batch}", flush=True)
    for i in range(0, count, batch):
        y, grad = run(i, batch)
        if not torch.isfinite(y).all() or (grad is not None and not torch.isfinite(grad).all()):
            raise RuntimeError("Nonfinite warmup")
        del y, grad
    for _ in range(3):
        run(0, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    barrier.wait(timeout=600)
    start = time.perf_counter()
    completed = []
    previous = None
    for offset, ids in dispatch(cases, args.rounds, batch, cursor):
        run(offset, len(ids))
        completed.extend(ids)
        if cursor is not None:
            # Bound queued work so a fast host cannot reserve a slow GPU's backlog.
            current = torch.cuda.Event()
            current.record()
            if previous is not None:
                previous.synchronize()
            previous = current
    torch.cuda.synchronize()
    end = time.perf_counter()
    starts[rank], ends[rank] = start, end
    elapsed = end-start
    peaks[rank] = torch.cuda.max_memory_allocated()/2**20
    for task in completed:
        counts[rank][task] += 1
    print(f"GPU={device} completed={len(completed)} seconds={elapsed:.4f} "
          f"peakMiB={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-line", action="store_true")
    p.add_argument("--schedule", choices=["static","dynamic"], default="static")
    p.add_argument("--devices", help="Comma-separated visible CUDA ordinals, in worker order")
    p.add_argument("--gpus", type=int, choices=[1,2,4,8], default=1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--model", choices=["Abbe","Hopkins"], default="Hopkins")
    p.add_argument("--sigma", type=float, default=.1)
    p.add_argument("--chunk", default="2")
    p.add_argument("--memory-fraction", type=float, default=0.75)
    p.add_argument("--cache")
    p.add_argument("--compact-fft", action="store_true", help="Use compact circular Hopkins FFTs")
    p.add_argument("--cache-device", action="store_true")
    p.add_argument("--cache-mib", type=int, default=128)
    p.add_argument("--batch", default="1")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--backward", action="store_true")
    args = p.parse_args()
    if args.compact_fft and args.model != "Hopkins":
        p.error("--compact-fft requires Hopkins")
    if args.cache_mib < 0:
        p.error("--cache-mib must be nonnegative")
    if args.batch != "auto":
        if not args.batch.isdecimal() or int(args.batch) < 1:
            p.error("--batch must be auto or a positive integer")
        args.batch = int(args.batch)
    if args.chunk != "auto":
        if not args.chunk.isdecimal() or int(args.chunk) < 1:
            p.error("--chunk must be auto or a positive integer")
        args.chunk = int(args.chunk)
    if args.gpus > torch.cuda.device_count() or args.rounds < 1 or not 0 < args.memory_fraction <= 1 or not 0<=args.sigma<=1:
        p.error("Check visible GPUs, rounds, chunk and sigma")
    from gpu_topology import device_order
    args.devices = device_order(args.devices, args.gpus, torch.cuda.device_count())
    ctx = mp.get_context("spawn")
    starts = ctx.RawArray("d",args.gpus)
    ends = ctx.RawArray("d",args.gpus)
    cursor = ctx.Value("q", 0) if args.schedule == "dynamic" else None
    counts = [ctx.RawArray("i", args.rounds*8) for _ in range(args.gpus)]
    peaks = ctx.RawArray("d",args.gpus)
    resident = ctx.RawArray("i",args.gpus)
    mp.spawn(worker, args=(args,ctx.Barrier(args.gpus),starts,ends,cursor,counts,peaks,resident),
             nprocs=args.gpus)
    wall, times = timing(starts, ends)
    totals = audit(counts, args.rounds)
    if args.json_line:
        print("RESULT "+json.dumps(dict(model=args.model, schedule=args.schedule,
              compact_fft=args.compact_fft, cache_device=args.cache_device, gpus=args.gpus, devices=args.devices, rounds=args.rounds, completed=totals, seconds=times, wall_seconds=wall,
              peak_mib=list(peaks), resident=list(resident)), allow_nan=False))
    print(f"schedule={args.schedule} verified={sum(totals)} per_gpu={totals}")
    print(f"{args.model} GPUs={args.gpus} sigma={args.sigma} chunk={args.chunk} batch={args.batch} "
          f"compact_fft={args.compact_fft} cache_device={args.cache_device} recompute={args.recompute} backward={args.backward} masks/s={8*args.rounds/wall:.2f}")


if __name__ == "__main__":
    main()
