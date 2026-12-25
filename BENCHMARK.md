# Offline CUDA benchmark

Run from the repository root with CUDA PyTorch, scikit-learn and the packages
listed in requirements.txt already installed. No model or data download is needed.

    python bench_info.py
    python -m unittest test_bench_summary
    python benchmark.py --steps 30
    python bench_abbe.py --case 2 --batch 2 --steps 10

The benchmark uses ICCAD2013 masks, FP32, 2048 x 2048, pixel 1, default
illumination and no defocus. The cached Abbe pupil assumes only the DC source.
Hopkins reuses the original TCC. Both paths normalize each field by H*W.
For B single-channel masks the previous intensity was smaller by B squared. These are benchmark-local implementations.
On this branch pylitho.Abbe uses native autograd. The original timing label means uncached, with corrected gradients.

PASS requires agreement of output and sum-loss gradient with upstream,
and a weighted gradient check against autograd through the optical forward
(max absolute tolerance 2e-5 times reference peak, relative tolerance 1e-4).
A directional central difference of the original forward is also checked
(step 0.01, relative tolerance 0.002). The upstream Abbe custom backward failed weighted losses. See
[the investigation](docs/fixes/ABBE_VJP_REPORT.md) for the correction and limits.

Timings include forward and backward for a sum loss after five warmups.
Initialization, cache construction and validation are separate. Peak memory
is PyTorch allocated memory, excluding the unused cache from the original
estimate. The final summary shows cached peak MiB. Report the commit, case,
GPU, batch, both summary lines and any warnings. Run on a clean checkout.

## Batch and mask optimization checks

    python -m unittest -v test_abbe_vjp test_hopkins_batch test_bench_summary
    python benchmark.py --model Hopkins --batch 2 --steps 10
    python compare_ilt.py

The last command compares the old Abbe sum gradient multiplied by the
residual derivative against native autograd. Both start at the target mask,
minimize summed squared aerial-image residuals using step 0.1 and clamp
the mask to [0,1]. Reported MSE on RTX 4060 Laptop after 20 steps:

| ICCAD case | Initial | Legacy | Corrected |
|---|---:|---:|---:|
| 1 | 0.01633027 | 0.01727504 | 0.01140244 |
| 2 | 0.01271461 | 0.01346799 | 0.00850713 |

This is a controlled gradient experiment, without resist, process window
or mask manufacturability constraints. It does not measure production yield.
