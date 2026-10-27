# How much of mixed precision's single-GPU slowdown is Dagger's overhead?

One A100-PCIE-40GB (ece-gpu001), n=16384, tile 2048 (NT=8), accuracy 1e-6,
lattice Float64/Float32/TF32/BFloat16/Float16, `DAGGER_CUDA_TASK_POOL=1`,
Julia 1.12.6 with 4 threads (the allocation's 4 cores), CUDA.jl 6.4.2.
Median of 7 runs, warmup excluded. The three Dagger variants are interleaved
rep by rep. Script: `benchmark/mp_overhead_floor.jl`; raw numbers:
`mp_overhead_floor.csv`, `run.log`.

| variant | wall (median) | runs (min–max) | vs Float64 | Dagger tasks | × its kernel floor |
|---|---|---|---|---|---|
| Float64 | 0.233 s | 0.192–0.285 | 1.00× | 123 | 1.77× |
| mixed, as-is | 0.341 s | 0.318–0.428 | 0.68× | 243 | 2.73× |
| mixed + gemmEx into Float64 C (item 3) | not possible: cuBLAS rejects it | — | — | — | — |
| mixed + fused demote (item 4) | 0.331 s | 0.301–0.392 | 0.70× | 215 | 2.65× |
| **kernel floor, Float64** | 0.132 s | 0.131–0.134 | — | — | 1.00× |
| **kernel floor, mixed** | 0.125 s | 0.124–0.126 | 1.06× faster than the Float64 floor | — | 1.00× |
| kernel floor, mixed, accumulate pass skipped (bound for item 3; not a correct result) | 0.123 s | 0.121–0.124 | — | — | — |

## 1. Kernel floor

The same per-tile device arrays and the same kernel methods are called in a
plain loop on one stream, with no Dagger tasks: cuSOLVER `potrf!`, cuBLAS
`trsm!`/`syrk!`/`gemm!`, and CUDAExt's `Dagger.mp_syrk!`/`mp_gemm!`. The
mixed floor also includes the 64 tile norms and `precision_map`, as
`cholesky_mp!` does inside its timing. Checks:
- the floor's precision map equals `cholesky_mp!`'s;
- both floors reproduce Dagger's factors exactly (max |ΔL| = 0.0).

**Mixed is 5.4% faster than Float64 when kernels are all that run.** So
cuBLAS on the A100 does give mixed precision a small win at this size. The
slowdown comes from Dagger.

## 2. Task count and per-task overhead

| | Float64 | mixed | mixed + fused |
|---|---|---|---|
| `:compute` tasks | 123 | 243 | 215 |
| extra tasks vs Float64 | — | +120 (64 tile norms, 28 shadow allocations, 28 demotes) | +92 (no separate demotes) |

Per-task overhead, calibrated on Float64: (0.233 − 0.132) s / 123 tasks =
**821 µs per task**.

| | gap vs Float64 | kernel floor gap | extra tasks × 821 µs | unexplained |
|---|---|---|---|---|
| mixed | +108 ms | −7 ms | +98.5 ms (**91%** of the gap) | +17 ms |
| mixed + fused | +98 ms | −7 ms | +75.5 ms (77%) | +29 ms |

The extra tasks explain about 90% of the slowdown. The remaining 17–29 ms is
smaller than the run-to-run spread (about ±50 ms). The gap itself is real: the
slowest Float64 run (0.285 s) is faster than the fastest mixed run (0.318 s).

821 µs per task is about 8× the 106 µs measured at n=16384, tile 1024 with the
pool on (`overhead-2026-10-25`). That run had 16 threads; this one has 4, on a
shared node with load average about 15. This number is an average cost over
the critical path, not a pure launch cost.

## 3. gemmEx with a Float64 output

`benchmark/gemmex_f64_output_probe.jl` calls the raw `cublasGemmEx` on this
GPU (cuBLAS 13.8.0). Every combination of 16-bit inputs (or Float32 inputs)
with a Float64 C returns `CUBLAS_STATUS_NOT_SUPPORTED`. That holds for
`CUBLAS_COMPUTE_64F`, `CUBLAS_COMPUTE_64F_PEDANTIC` and `CUBLAS_COMPUTE_32F`.
Only a Float32 C works, which is the current path (relative error 2–3e-6 for
2048² products).

So the Float32 product buffer and the accumulate-into-Float64 pass cannot be
removed through gemmEx. Skipping that pass entirely, an incorrect result used
only as a bound, saves 2.0 ms of 125 ms (1.6%). Even if cuBLAS supported it,
it would not matter at this size.

## 4. Demotion fused into the producing trsm

New option `fuse_demote=true` (`DAGGER_MP_FUSE_DEMOTE=1`) runs the existing
`trsm_demote!` without cast-before-transfer's change to the cast-up rule.
- **Correctness:** results are bit-identical to the unfused version, both on
  the GPU at n=16384 and in a new CPU test.
- **Tasks:** it removes 28 tasks.
- **Timing:** the median is 10 ms (3%) lower, inside the run-to-run noise.
  Expected: 28 × 821 µs ≈ 23 ms at best.

## What this says

- **Almost all of the gap is ours.** The kernels favor mixed by 5%, and
  Dagger's extra tasks turn that into a 32% loss.
- **The extra tasks, by size:**
  - 64 tile-norm tasks, which run and are fetched before the factorization starts;
  - 28 shadow allocations;
  - 28 demotes (removable with `fuse_demote`).
- **The ceiling is low.** With zero per-task overhead, mixed would reach
  about 1.06× Float64 here. Larger n or tiles with more demoted work are
  needed before mixed precision can pay off on one A100.

An earlier attempt ran the variants one after another instead of interleaved.
It was taken while the node was busy, gave Float64 runs of 0.44–0.92 s, and
is discarded (`run1-sequential-noisy.log`). Its correctness checks (all exact)
are the ones quoted above.
