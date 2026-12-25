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


def tune(sim, x, step, fraction, rank):
    """Probe the actual forward or training step before timing."""
    hopkins = hasattr(sim, "circular")
    if hopkins:
        limit = len(sim.circular.factors[0][1])
    else:
        f = torch.fft.fftfreq(x.size(-1), sim.pixel, device=x.device)
        cutoff = sim.sigma * sim.NA / sim.wavelength
        limit = int((f[:,None].square()+f.square() <= cutoff**2).sum().item())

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
