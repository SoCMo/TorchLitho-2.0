"""Opt-in per-device chunk selection for bench_scale."""
import statistics
import time

import torch


def choose_chunk(limit, budget, probe, recover):
    """Keep the fastest measured fit. Stop at the first memory limit."""
    if limit < 1 or budget <= 0:
        raise ValueError("Expected a positive mode count and memory budget")
    best = None
    size = 1
    while True:
        try:
            peak, seconds = probe(size)
        except torch.cuda.OutOfMemoryError:
            if best is None:
                raise
            break
        if peak > budget:
            break
        if best is None or seconds < best[0]:
            best = seconds, size
        if size == limit:
            return best[1]
        size = min(size*2, limit)
    recover()
    if best is None:
        raise RuntimeError("Chunk 1 exceeds the requested memory budget")
    return best[1]


def chunk_limit(sim, h, w):
    if hasattr(sim, "circular"):
        return len(sim.circular.factors[0][1])
    from pylitho.sim.grid import illumination
    return len(illumination(h, w, sim.pixel, sim.sigma, sim.NA, sim.wavelength)[0])


def tune(sim, x, step, fraction, rank):
    """Probe the actual forward or training step before timing."""
    hopkins = hasattr(sim, "circular")
    limit = chunk_limit(sim, *x.shape[-2:])

    def set_chunk(k):
        if hopkins:
            sim.circular.chunk = k
        else:
            sim.source_chunk = k

    def recover():
        x.grad = None
        torch.cuda.empty_cache()

    recover()
    base = torch.cuda.memory_allocated()
    free, _ = torch.cuda.mem_get_info()
    budget = int(free*fraction)
    reference = None

    def probe(k):
        nonlocal reference
        set_chunk(k)
        x.grad = None
        torch.cuda.reset_peak_memory_stats()
        y = step(x)
        values = [y.cpu()]
        if x.grad is not None:
            values.append(x.grad.detach().cpu())
        del y
        if reference is None:
            reference = values
        else:
            for actual, expected in zip(values, reference):
                scale = expected.abs().max().item()
                torch.testing.assert_close(actual, expected, atol=2e-5*scale, rtol=1e-4)
        samples = []
        torch.cuda.synchronize()
        for _ in range(3):
            start = time.perf_counter()
            step(x)
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        peak = torch.cuda.max_memory_allocated()-base
        seconds = statistics.median(samples)
        print(f"GPU={rank} probe={k} extraMiB={peak/2**20:.0f} ms={seconds*1000:.2f}",flush=True)
        return peak, seconds

    selected = choose_chunk(limit, budget, probe, recover)
    set_chunk(selected)
    x.grad = None
    print(f"GPU={rank} selected={selected} budgetMiB={budget/2**20:.0f}",flush=True)


def _positive(*args):
    if any(type(v) is not int or v < 1 for v in args):
        raise ValueError("Expected positive integers")


def batch_sizes(count, batch):
    _positive(count, batch)
    full, tail = divmod(count, batch)
    return [batch] * full + ([tail] if tail else [])


def input_cache_bytes(count, side, itemsize):
    _positive(count, side, itemsize)
    return count * side * side * itemsize


def batch_step(sim, x, backward):
    x = x.detach().requires_grad_(backward)
    y = sim(x)
    grad = None
    if backward:
        # Independent masks must receive the same gradient as separate runs.
        loss = (y-x.detach()).square().flatten(1).mean(1).sum()
        grad, = torch.autograd.grad(loss, x)
    return y.detach(), grad


def tune_batch(count, run, fraction, rank):
    """Compare complete local workloads including the tail and any H2D."""
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    budget = int(torch.cuda.mem_get_info()[0] * fraction)
    reference = []

    def probe(size):
        torch.cuda.reset_peak_memory_stats()
        offset = 0
        for n in batch_sizes(count, size):
            result = run(offset, n)
            values = [v.cpu() for v in result if v is not None]
            del result
            for j in range(n):
                if size == 1:
                    reference.append(values)
                else:
                    for actual, expected in zip(values, reference[offset+j]):
                        scale = expected.abs().max().item()
                        torch.testing.assert_close(actual[j:j+1], expected,
                                                   atol=scale*2e-5, rtol=1e-4)
            offset += n
        samples = []
        torch.cuda.synchronize()
        for _ in range(3):
            start = time.perf_counter()
            for i in range(0, count, size):
                run(i, min(size, count-i))
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        peak = torch.cuda.max_memory_allocated()-base
        elapsed = statistics.median(samples)
        print(f"GPU={rank} batchProbe={size} extraMiB={peak/2**20:.0f} "
              f"masks/s={count/elapsed:.2f}", flush=True)
        return peak, elapsed

    return choose_chunk(count, budget, probe, torch.cuda.empty_cache)
