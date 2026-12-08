# Mixed-precision Cholesky benchmarks

These scripts time `Dagger.cholesky_mp!` (mixed precision), `cholesky_mp!(; recheck_on_factor=true)`, `cholesky_mp_static!` (static layout), and plain Float64/Float32 `_chol!`. They run unattended. Each run writes a CSV, plus a markdown table where the harness supports it. The CSV header records the device, driver, runtime, backend package, Julia version and Dagger commit.

| Script | What it does |
|---|---|
| `mp_env_setup.jl` | Creates the Julia environment non-interactively (`cpu`, `cuda` or `rocm`) |
| `mp_cholesky.jl` | Single-device harness, configured by environment variables (below) |
| `mp_run.sbatch` | Unattended batch wrapper for `mp_cholesky.jl`: sets up the env if missing, then writes results to `benchmark/results/<host>-<device>-<date>/` |
| `mp_multigpu.jl`, `mp_multigpu.sbatch` | All GPUs of one process, with Datadeps transfer accounting |
| `chol_tile_sweep.jl`, `chol_overhead_profile.jl`, `repro_*.jl` | Overhead analysis; see `overhead-report.md` |

Commands are run from the repository root. **Inside `sbatch --export=...`, separate list items with `:` rather than `,`** (`DAGGER_MP_TILES=1024:2048:4096`). `--export` splits on commas, and both `.sbatch` scripts translate `:` back to `,`. `julia` must be on `PATH`, or set `DAGGER_MP_JULIA=/path/to/julia`. Julia 1.11 or later is needed for `DAGGER_CUDA_TASK_POOL`, and 1.12 is what these were validated with.

## One-time setup

Run this on a node that can reach the package servers (a login node is fine). It installs packages and precompiles, which takes a few minutes. It does not need a GPU, but the final smoke check reports whether the backend sees one.

```bash
julia benchmark/mp_env_setup.jl ../envs/mp_cuda cuda    # NVIDIA (A100, H100)
julia benchmark/mp_env_setup.jl ../envs/mp_rocm rocm    # AMD (MI300A)
julia benchmark/mp_env_setup.jl ../envs/mp_cpu  cpu
```

`mp_run.sbatch` also runs this step itself if `$DAGGER_MP_ENV/Manifest.toml` does not exist. On compute nodes without network access, run it once beforehand as above.

## Job A: H100 single-GPU Cholesky against the kernel-only floor

`jobA_cholesky.sbatch` is self-contained. It creates a worktree pinned at `DAGGER_MP_COMMIT` (`../Dagger.jl-run-<commit>`), builds `../envs/mp_cuda_<commit>` if missing, runs with the pool on, and writes `jobA_cholesky.csv`, `_busy.csv`, `.md` and `_speedup.pdf`/`_wall.pdf` to `<worktree>/benchmark/results/<host>-jobA-<date>/`. Submit from the repository root on Unity:

```bash
sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
  --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobA_cholesky.sbatch
```

- **Grid:** n ∈ {16384, 32768}, tiles {1024, 2048, 4096}, accuracy {1e-4, 1e-6, 1e-8}. Override with `DAGGER_MP_NS` / `DAGGER_MP_TILES` / `DAGGER_MP_ACCS` (`:`-separated).
- **Pass 1:** lattice Float64/Float32/TF32/BFloat16/Float16 with variants f64, f32, mp, mp_recheck, static.
- **Pass 2:** lattice Float64/Float16 with the mixed variants only.
- **Pass 3:** `f64_emulated`, plain Float64 with cuBLAS fixed-point FP64 emulation (cuBLAS ≥ 13.1), in its own process. The CSV header records a DGEMM probe saying whether emulation actually changed the result on this GPU.
- **Each row records:**
  - 3 reps (median);
  - the residual, once, outside the timing;
  - the kernel-only floor (`mp_floor_lib.jl`) for f64, f64_emulated and mp;
  - Dagger task count, per-task overhead, conversions and tiles per precision;
  - GPU busy, from a final profiling pass.
- **The report** (`jobA_report.jl`) adds:
  - each row's speedup over Float64 next to its floor's, and the share of the floor's speedup Dagger achieves;
  - speedup at matched residual, against the fastest uniform-precision run whose residual is no worse.

## Job A2: Job A's mixed rows after the review fixes

This job reruns Job A's mixed rows after the review fixes:
- the GPU default lattice (Float64, BFloat16, Float16, with BFloat16 × Float16 pairs at Float16);
- both precision criteria: `mp` is `:storage`, and `mp_product` is `:product`, whose floor uses the run's runtime map;
- the Float64 baseline and the floors.

Grid: n=32768, tiles 2048 and 4096, all three accuracies. A small smoke run goes first and stops the job if any variant fails.

```bash
sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
  --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobA2_cholesky.sbatch
```

## Job B: H100 tiled GEMM (`Dagger.gemm_mp!`)

`DAGGER_MP_PASSES` (default `1:2:3`) selects passes. For example, rerun only B1's Float64 + Float16 and emulation passes; pass 2 now includes its own `f64` baseline:

```bash
sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
  --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD),DAGGER_MP_PASSES=2:3 benchmark/jobB_gemm.sbatch
```

`jobB_gemm.sbatch` is self-contained in the same way as Job A, with results in `<worktree>/benchmark/results/<host>-jobB<ngpu>-<date>/`.

```bash
# B1: one GPU, against kernel-only floors (same grid and lattice passes as Job A)
sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
  --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobB_gemm.sbatch
# B2: two GPUs, bytes moved between them by element type
sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:2 \
  --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD),DAGGER_MP_NGPU=2,DAGGER_MP_NS=32768,DAGGER_MP_TILES=1024:2048 \
  benchmark/jobB_gemm.sbatch
```

- **Variants:**
  - f64 and f32: Dagger's `mul!`.
  - mp: `gemm_mp!` with defaults.
  - (mp_cbt, every demoted operand read from its shadow, was a separate variant until Nov 2026; it is now what mp does.)
  - mp_cache: adds the precision-copy cache.
  - f64_emulated: B1 only.
  - There is no recheck variant, because GEMM has no factor to re-check.
- **B2** records Datadeps' GPU-to-GPU bytes per element type (`gpu_gpu_by_type_MiB`). It has no floor column, since the floor is single-GPU.

## H100 (CUDA)

Replace `<partition>` (and add `--account=...`) for your site:

```bash
sbatch -p <partition> --gpus=1 --cpus-per-task=16 --mem=64G \
  --export=ALL,DAGGER_MP_DEVICE=cuda,DAGGER_MP_ENV=$PWD/../envs/mp_cuda,DAGGER_MP_NS=16384,DAGGER_MP_TILES=1024:2048:4096 \
  benchmark/mp_run.sbatch
```

In an interactive allocation, the equivalent without Slurm is:

```bash
DAGGER_MP_DEVICE=cuda DAGGER_CUDA_TASK_POOL=1 DAGGER_MP_NS=16384 DAGGER_MP_TILES=1024,2048,4096 \
  julia -t 16 --project=../envs/mp_cuda benchmark/mp_cholesky.jl results-h100.csv
```

## Sapphire Rapids hosts (Unity's A100 nodes): run the tests with `-C x86-64-v4`

**Symptom.** On hosts whose CPU has AVX512-FP16 and AVX512-BF16 (the Xeon 8480 in gpu018–gpu020, the Xeon 6730P CPU nodes), the test matrix aborts in `cholesky_mp.jl`:

```
LLVM ERROR: Do not know how to soft promote this operator's operand!
```

**Cause.** Julia 1.12.6 uses LLVM 18, whose x86 backend fails to lower some BFloat16/Float16 host code when those CPU features are enabled. It is a Julia/LLVM issue, not a Dagger one: the failing code is host broadcasts over BFloat16 arrays, and the same tests pass on AMD EPYC and Ice Lake CPUs. The benchmarks are unaffected: the sweeps, memory runs and nsys runs all completed natively on these nodes. Only the tests compile the code that aborts.

**Fix: start Julia with `-C x86-64-v4`** (AVX-512 without FP16/BF16). The test semantics are unchanged; only host codegen differs. Results (job 1563679 on a Xeon 6730P, CPU only, `cholesky_mp.jl` alone; job 1563678 on gpu019's Xeon 8480, full matrix):

| `-C` target | Xeon 6730P | Xeon 8480 (A100 node) |
|---|---|---|
| (native) | abort: soft promote | abort: soft promote (jobs 1421272, 1421274) |
| `sapphirerapids,-avx512fp16` | pass (and full matrix: 1291 pass, 1 broken) | **abort**: `Cannot select: v16bf16 = insert_subvector` |
| `x86-64-v4` | pass | **pass** (1291 pass, 1 broken; that run's CUDA tests were skipped by the issue below, rerun in job 1641253) |
| `sapphirerapids,-avx512bf16` | abort: `Cannot select: f16 = fp_to_fp16` (BFloat16s.jl `bfloat16.jl:265`) | not tried |
| `sapphirerapids,-avx512fp16,-avx512bf16` | pass | not tried |

`benchmark/gpu_validate.sbatch` applies `x86-64-v4` to the test matrix on such hosts automatically (`DAGGER_MP_JULIA_CPU_TARGET` overrides it). The first run at a new target recompiles every package for it (5–10 minutes).

**Related: keep CPU-only runs out of the GPU environment.** A process on a node without an NVIDIA driver that precompiles CUDA.jl in the shared depot can leave images that later GPU processes load, and CUDA is then not functional there ("CUDA.jl's JLLs were precompiled without an NVIDIA driver present"; job 1563678). Use a separate environment without CUDA for CPU-only jobs (`envs/mp_cpu_<sha>`). Never load a GPU environment on a node without a driver; the GPU job scripts stop when a step runs without a functional GPU.

**Do not pin the CUDA runtime version.** I tried it on Nov 13: `[CUDA_Runtime_jll] version = "13.4"` in `LocalPreferences.toml`, with `CUDA_Runtime_jll` under `[extras]` in `Project.toml`. `CUDA_Compiler_jll` reads that same preference and then selects its own 13.4 artifact. That artifact is lazy and was not in the depot, so CUDA failed to load with `libcusolver.so: libnvJitLink.so.13: cannot open shared object file` (jobs 1805697 and 1806737, Nov 16). Without the pin, the runtime resolves to 13.4 and the compiler to 13.5, and both are installed. The pin was removed on Nov 25 (the old file is kept as `LocalPreferences.toml.disabled-2026-11-25`).

## MI300A (ROCm)

```bash
sbatch -p <partition> --gpus=1 --cpus-per-task=16 --mem=64G \
  --export=ALL,DAGGER_MP_DEVICE=rocm,DAGGER_MP_ENV=$PWD/../envs/mp_rocm,DAGGER_MP_NS=16384,DAGGER_MP_TILES=1024:2048:4096 \
  benchmark/mp_run.sbatch
```

**This has not been run on AMD hardware.** Expect three differences from the CUDA path:
- **ROCm kernels.** ROCExt defines `mp_gemm!` and `mp_syrk!` for 16-bit tiles: `rocblas_gemm_ex_64` with 16-bit inputs and Float32 output (`ext/ROCExt.jl`). Other types run the generic methods, and `trsm` goes through AMDGPU's triangular `rdiv!`. ROCm has no kernel table, pool watermark, retained-copy budget or default-lattice method of its own, so the pool frees each released buffer at once and `shadow_cache` retains nothing. The same generic device path was checked on CUDA arrays (`invoke`d past the CUDA methods) against the CPU kernels.
- **The default lattice is `f64,f32,f16`.** Add BF16 with `DAGGER_MP_LATTICE=f64,f32,bf16,f16`. TF32 is NVIDIA-only.
- **`DAGGER_CUDA_TASK_POOL` has no ROCm counterpart.** `ROCExt.execute!` also runs each task on a fresh Julia task, so library handle churn may cost time there too.

## Multi-GPU (Datadeps transfer accounting)

```bash
sbatch -p gpu-preempt --gres=gpu:a100:4 benchmark/mp_multigpu.sbatch     # Unity, 4x A100
```

This runs n=16384 and 32768, tiles 1024 and 2048, for Float64, mixed, mixed with cast-before-transfer (`mp_cbt`), mixed + recheck and static. For every row a separate logged run counts the bytes Datadeps copies, split by direction (`gpu_gpu`, `host_gpu`, ...) and element type. The counts come from the payloads of `:datadeps_copy` events, so they cover Datadeps copies, not argument moves of tasks outside Datadeps regions.

Residuals are computed outside all timings: per row for n ≤ 16384 (`DAGGER_MP_RESIDUAL_MAX_N`), and once per (tile, variant) for larger n. `DAGGER_MP_PLACE=host` starts the tiles in host memory instead, which exercises the accounting on a single GPU.

## Environment variables (`mp_cholesky.jl`)

| Variable | Default | Meaning |
|---|---|---|
| `DAGGER_MP_DEVICE` | `cpu` | `cpu`, `cuda` or `rocm` |
| `DAGGER_MP_GPU` | `1` | device index |
| `DAGGER_MP_NS` | `4096,8192,16384,32768` | matrix sizes |
| `DAGGER_MP_TILES` | `256,512,1024` | tile sizes (sizes that don't divide n are skipped) |
| `DAGGER_MP_ACCS` | `1e-4,1e-6,1e-8` | accuracy targets |
| `DAGGER_MP_VARIANTS` | `f64,f32,mp,mp_recheck,static` | which factorizations |
| `DAGGER_MP_REPS` | `3` | timed repetitions (median reported; one warmup excluded) |
| `DAGGER_MP_RESIDUAL` | `1` | `0` skips the residual and the device copy of A |
| `DAGGER_MP_RESIDUAL_MAX_N` | none | skip the residual above this n |
| `DAGGER_MP_LATTICE` | per device | from `f64,f32,tf32,bf16,f16` |
| `DAGGER_MP_WORKERS` | `0` | extra Distributed workers (CPU runs) |
| `DAGGER_CUDA_TASK_POOL` | `0` (`1` in `mp_run.sbatch`) | run CUDA kernels on long-lived per-device tasks |
| `DAGGER_CUDA_TASK_POOL_SIZE` | `4` | workers per device |

`mp_run.sbatch` also reads `DAGGER_MP_REPO`, `DAGGER_MP_ENV`, `DAGGER_MP_OUT`, `DAGGER_MP_THREADS` and `DAGGER_MP_JULIA`.

## Reading the results

- **Use tile sizes that keep the device busy.** At small tiles, per-task runtime overhead dominates and the timing says nothing about precision; see `overhead-report.md`. On an A100 at n=16384, tile 2048 was the smallest with the GPU at least 50% busy without the task pool, and 1024 with it.
- **`speedup_vs_f64`** is relative to Float64 at the same (n, tile).
- **`residual_over_accuracy`** must be ≤ 1 for the accuracy target to hold.
- **`hist_lower`** counts the lower-triangle tiles (diagonal included) at each lattice precision, in the header's lattice order. For `mp_recheck` it is the runtime map after promotions.
