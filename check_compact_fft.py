"""Paired steady-state CUDA timings for full and compact circular Hopkins FFTs."""
import statistics
import time
import torch
from pylitho import Design, Hopkins
from bench_tune import batch_step


def measure(x, sigma):
    models = [Hopkins(2048, 1, sigma=sigma, circular_source=True, mode_chunk=2,
                      cache_device=True, compact_fft=compact) for compact in (False, True)]
    reference, candidate = [batch_step(model, x, True) for model in models]
    for a,b in zip(candidate,reference):
        torch.testing.assert_close(a,b,rtol=0,atol=2e-5*b.abs().max().item())
    del reference, candidate
    print("sigma", sigma, "modes", len(models[0].circular.factors[0][1]),
          "compact side", models[1].circular.fft_side, flush=True)
    for backward in (False, True):
        times = [[], []]
        peaks = [0, 0]
        for block in range(6):
            for i in ((0, 1) if block%2 == 0 else (1, 0)):
                models[1-i].clear_device_cache()
                for _ in range(3):
                    batch_step(models[i], x, backward)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(5):
                    start = time.perf_counter()
                    batch_step(models[i], x, backward)
                    torch.cuda.synchronize()
                    times[i].append((time.perf_counter()-start)*1000)
                peaks[i] = max(peaks[i], torch.cuda.max_memory_allocated()/2**20)
        full, compact = map(statistics.median,times)
        print(f"backward={backward} full={full:.3f}ms compact={compact:.3f}ms "
              f"speedup={full/compact:.2f} peakMiB={peaks}", flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(),torch.__version__)
    mask = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                           dtype=torch.float32,device="cuda").reshape(1,1,2048,2048)
    for sigma in (.05,.1,.2):
        measure(mask, sigma)
