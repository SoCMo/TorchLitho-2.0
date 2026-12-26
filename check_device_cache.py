"""Paired CUDA timings for optical constants. Run from the repository root."""
import statistics
import time
import torch
from pylitho import Abbe, Hopkins, Design
from bench_tune import batch_step


def main():
    print(torch.cuda.get_device_name(), torch.__version__)
    x = torch.as_tensor(Design("benchmark/ICCAD2013/M1_test1.glp").mat(),
                        device="cuda",dtype=torch.float32).reshape(1,1,2048,2048)
    for cls, opts in [(Abbe,dict(source_chunk=2)),(Hopkins,dict(circular_source=True,mode_chunk=2))]:
        models = [cls(2048,1,sigma=.1,cache_device=flag,**opts) for flag in (False,True)]
        expected = batch_step(models[0],x,True)
        actual = batch_step(models[1],x,True)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        del expected,actual
        times = [[],[]]
        peaks = [0,0]
        for block in range(6):
            for i in (range(2) if block%2==0 else (1,0)):
                models[1].clear_device_cache()
                for _ in range(3):
                    batch_step(models[i],x,True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(5):
                    start = time.perf_counter()
                    batch_step(models[i],x,True)
                    torch.cuda.synchronize()
                    times[i].append((time.perf_counter()-start)*1000)
                peaks[i] = max(peaks[i],torch.cuda.max_memory_allocated()/2**20)
        for i in range(2):
            print(cls.__name__, "cached", bool(i), "median ms",statistics.median(times[i]),
                  "peak MiB", peaks[i], flush=True)
        models[1].clear_device_cache()


if __name__ == "__main__":
    main()
