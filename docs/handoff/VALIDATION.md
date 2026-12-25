# Validation handoff

The fork uses native autograd for Abbe and normalizes Hopkins fields per spatial plane.
Cached implementations are confined to the [benchmark](../../BENCHMARK.md).
See the [Abbe report](../fixes/ABBE_VJP_REPORT.md) for known limitations.
Store future fix reports in docs/fixes/ and handoffs in docs/handoff/.

## Verified locally

On commit 49eea70, all seven CPU tests passed. Both models passed the default
ICCAD case 1 checks on an RTX 4060 Laptop with PyTorch 2.0.1+cu118.
The timings are steady-state measurements and exclude TCC initialization.

## Pending offline validation

With dependencies already installed, run from the repository root.

    python bench_info.py
    python -m unittest test_abbe_vjp test_hopkins_batch test_bench_summary
    python benchmark.py --steps 30
    python benchmark.py --model Hopkins --batch 2 --steps 10

Record GPU model, commit, case, batch, summary lines and any warnings.
No network or agent access is needed. A800 performance, multi-GPU scaling
and production ILT convergence remain unverified. Check peak memory before
increasing source count or adding focus planes.

[Optional source shifts and TCC cache checks](../fixes/OPTICS.md)

[Single-GPU profiler baseline](PROFILER.md)

[Checkpoint tradeoffs](RECOMPUTE.md)

[Experimental overlap and seam errors](../fixes/TILING.md)

[Multi-condition ILT regression](ILT.md)
