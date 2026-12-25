# Offline CUDA benchmark

Run from the repository root with CUDA PyTorch, scikit-learn and the packages
listed in requirements.txt already installed. No model or data download is needed.

    python bench_info.py
    python -m unittest test_bench_summary
    python benchmark.py --steps 30
    python bench_abbe.py --case 2 --batch 2 --steps 10

The benchmark uses ICCAD2013 masks, FP32, 2048 x 2048, pixel 1, default
illumination and no defocus. The cached Abbe pupil assumes only the DC source.
Hopkins reuses the original TCC and is limited to batch 1 because the upstream
field normalization includes batch size. These are benchmark-local implementations.
Importing pylitho still uses the original code.

PASS requires agreement of output and sum-loss gradient with upstream,
and a weighted gradient check against autograd through the optical forward
(max absolute tolerance 2e-5 times reference peak, relative tolerance 1e-4).
A directional central difference of the original forward is also checked
(step 0.01, relative tolerance 0.002). The original Abbe custom backward
does not generally give the correct weighted gradient. Its discrepancy is
reported separately. Do not infer equivalence for arbitrary ILT objectives.

Timings include forward and backward for a sum loss after five warmups.
Initialization, cache construction and validation are separate. Peak memory
is PyTorch allocated memory, excluding the unused cache from the original
estimate. The final summary shows cached peak MiB. Report the commit, case,
GPU, batch, both summary lines and any warnings. Run on a clean checkout.
