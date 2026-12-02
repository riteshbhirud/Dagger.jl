# Bandwidth study (Step 4): kernel-time split on one GPU

**What this is, and what it is not.**
- These are Nsight Systems timelines of one Cholesky factorization on **one GPU**, split by kernel class.
- **There are no transfers in them.** The matrix is built on the device and the factorization never leaves it, so `nsys` recorded 0 MB of copies in every run. The copies shown in the table below are a few kilobytes of driver traffic. The study therefore says nothing yet about bandwidth between memory spaces.
- The transfer half of the study is the 2×H100 GEMM run (job 1412567, pass 4), which ran on Nov 13. Its results are in the section "Transfers between two GPUs" at the end.
- `ncu` hardware counters need privileges on both nodes (`ERR_NVGPUCTRPERM`), so there are no achieved-bandwidth or occupancy numbers from counters.

## Setup

| | A100 | H100 |
|---|---|---|
| job | 1421276 | 1412564 |
| node, GPU | gpu019, A100-SXM4-80GB | uri-gpu012, H100 80GB HBM3 |
| code | `42dbff79` (Step 3) | `42dbff79` |
| problem | n=32768, tile 4096 (8×8 tiles), Gaussian-kernel SPD matrix | same |
| lattice | Float64/BFloat16/Float16 | same |
| runs | Float64 (`cholesky!`); mixed (`cholesky_mp!`, `:storage`) at 1e-4 and 1e-6; kernel-only floor at 1e-4 | same |
| tools | nsys 2024.6.2 (`--capture-range=cudaProfilerApi`, one call per capture); ncu 2025.1.0 probe | same |
| raw data | `Dagger.jl-run-42dbff79/benchmark/results/gpu019-bandwidth-20261111-155006/` | `…/uri-gpu012-bandwidth-20261111-164935/` |

## Kernel time by class (one factorization)

The classes are assigned by kernel name (`benchmark/nsys_summarize.py`):
- **BLAS/LAPACK** is cuBLAS and cuSOLVER: gemm, syrk, trsm and potrf, the last appearing as `getrf_wo_pivot`.
- **Conversion** is broadcast kernels: `.=` between element types.
- **Other** is mostly the tile-norm reductions and the `:product` selector kernels.

| GPU | run | BLAS/LAPACK (ms) | conversion (ms, launches) | other (ms) | total kernel time (ms) | vs Float64 kernel time | copies |
|---|---|---|---|---|---|---|---|
| A100 | Float64 | 769.4 | 2.1 (9) | 14.3 | 785.8 | 1.00× | none (< 1 MB) |
| A100 | mixed, 1e-4 | 393.5 | 15.5 (93) | 11.5 | 420.4 | 1.87× | none |
| A100 | mixed, 1e-6 | 512.8 | 12.2 (76) | 10.7 | 535.6 | 1.47× | none |
| A100 | floor, 1e-4 | 393.3 | 15.5 (92) | 11.5 | 420.3 | 1.87× | none |
| H100 | Float64 | 281.4 | 1.3 (9) | 8.4 | 291.1 | 1.00× | none |
| H100 | mixed, 1e-4 | 152.9 | 10.2 (93) | 6.8 | 169.9 | 1.71× | none |
| H100 | mixed, 1e-6 | 190.6 | 8.0 (76) | 6.3 | 204.9 | 1.42× | none |
| H100 | floor, 1e-4 | 153.3 | 10.2 (92) | 6.8 | 170.4 | 1.71× | none |

The Float64 run is Dagger's `cholesky!`. Its kernels differ slightly from the Float64 floor's: upper `syrk` and a different gemm/trsm selection. So the "vs Float64 kernel time" column compares against Dagger's Float64 path, not the Float64 floor.

## Where Dagger's time goes, beyond the kernels

Wall times come from the Step 5 sweep (jobs 1412566 and 1412565), same cell, median of 3. They are not from the profiled runs (see the note below).

| GPU | run | wall (s) | kernel time (s) | GPU idle (wall − kernel) | busy |
|---|---|---|---|---|---|
| A100 | mixed, 1e-4 | 0.522 | 0.420 | 0.102 s | 80% |
| A100 | floor, 1e-4 | 0.425 | 0.420 | 0.005 s | 99% |
| H100 | mixed, 1e-4 | 0.271 | 0.170 | 0.101 s | 63% |
| H100 | floor, 1e-4 | 0.176 | 0.170 | 0.006 s | 97% |

Dagger runs exactly the floor's kernels: the kernel time matches to within 0.5 ms, and the conversion launches differ by one. The whole gap to the floor is time the GPU sits idle between kernels: about 0.10 s per factorization on both GPUs, for 124 tasks. The H100's kernels are 2.5× faster, so the same idle time costs it more: 63% busy, against 80% on the A100.

**Summary.** On one GPU, mixed precision cuts kernel time by 1.87× (A100) and 1.71× (H100) at 1e-4. Conversions cost 2–4% of kernel time: 93 launches, 10–16 ms. They are not where time is lost. Dagger reproduces the kernel-only floor's kernel sequence exactly, and its remaining gap to that floor (about 0.10 s per call) is idle time between tasks. That gap is a fixed per-task cost, which is why the H100 captures less of its ceiling than the A100. Nothing here measures data movement: no tile crosses a memory space on one GPU. The transfer side of the design (moving demoted tiles at their planned precision) is what job 1412567 measures (next section).

## Notes

- **The profiled runs' own wall times (`variant=… seconds=…` in the logs) are not measurements:** for example, 13.2 s for mixed at 1e-4 on the A100. The same call takes 0.52 s in the sweep, with the same kernel time, so the extra ~12.7 s is host time: almost certainly compilation. `benchmark/mp_bandwidth.jl` warms up on a 2×2-tile problem, which does not exercise every method the 8×8 run needs. I haven't confirmed which methods compiled inside the timed call. Kernel times are unaffected, since nsys records only GPU kernels. Fix for a rerun: warm up at the profiled size.
- **ncu probe:** `ERR_NVGPUCTRPERM`, "the user does not have permission to access NVIDIA GPU Performance Counters". Counters need an administrator to set `NVreg_RestrictProfilingToAdminUsers=0`, or root.

## Transfers between two GPUs (job 1412567)

| | |
|---|---|
| node | uri-gpu012, 2× H100 80GB HBM3 |
| code | `42dbff79` (Step 3, before the pool drain fix; the drain does not change what is moved) |
| problem | tiled GEMM C = AB, n=32768, lattice Float64/BFloat16/Float16, median of 3 |
| bytes | GPU→GPU copies counted by Dagger per element type |
| raw data | `Dagger.jl-run-42dbff79/benchmark/results/uri-gpu012-jobB2-20261113-213434/` |

| tile | accuracy | variant | wall (s) | vs Float64 | GPU→GPU MiB | Float64 / BFloat16 / Float16 MiB | if demoted tiles moved as Float64 (MiB) | saved by moving at planned precision |
|---|---|---|---|---|---|---|---|---|
| 2048 | — | Float64 | 4.812 | 1.00× | 126720 | 126720 / 0 / 0 | — | — |
| 2048 | 1e-4 | mixed | 2.108 | 2.28× | 26192 | 23488 / 2512 / 192 | 34304 | 24% |
| 2048 | 1e-6 | mixed | 2.612 | 1.84× | 40080 | 37952 / 2128 / 0 | 46464 | 14% |
| 2048 | 1e-8 | mixed | 2.733 | 1.76× | 43888 | 41920 / 1968 / 0 | 49792 | 12% |
| 4096 | — | Float64 | 1.798 | 1.00× | 64768 | 64768 / 0 / 0 | — | — |
| 4096 | 1e-4 | mixed | 1.015 | 1.77× | 24320 | 22016 / 2304 / 0 | 31232 | 22% |
| 4096 | 1e-6 | mixed | 1.189 | 1.51× | 30016 | 28160 / 1600 / 256 | 35584 | 16% |
| 4096 | 1e-8 | mixed | 1.202 | 1.50× | 31808 | 30208 / 1600 / 0 | 36608 | 13% |

The "if moved as Float64" column multiplies the BFloat16 and Float16 bytes by 4 (2 bytes per element against 8); it is arithmetic on the counts, not a run.

- **Corrected Nov 29.** An earlier version said the 12–24% was what the transfer design is responsible for, and that stock Float64 GEMM is a different driver. Neither holds. Job 2295310 ran `gemm_mp!` with nothing demoted: it moves the same bytes as stock. The last column is arithmetic on one run's counts, and in job 2295310 the same configurations moved twice the BFloat16/Float16 bytes and 7–11 GiB more Float64. See `gemm-driver-note.md`.
- **The `mp_cache` (version records) rows move about the same bytes as `mp`** (within 7%: −4% to +6%), and the wall times are within ±6%.
- Residuals are within the target in every mixed row (residual / accuracy 1.8e-5 to 4.4e-4).
