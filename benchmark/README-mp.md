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

## MI300A (ROCm)

```bash
sbatch -p <partition> --gpus=1 --cpus-per-task=16 --mem=64G \
  --export=ALL,DAGGER_MP_DEVICE=rocm,DAGGER_MP_ENV=$PWD/../envs/mp_rocm,DAGGER_MP_NS=16384,DAGGER_MP_TILES=1024:2048:4096 \
  benchmark/mp_run.sbatch
```

**This has not been run on AMD hardware.** Expect three differences from the CUDA path:
- **No tensor-core path yet.** ROCExt has no mixed-precision kernels, so the generic ones run on `ROCArray`s. 16-bit products are computed as Float32 rocBLAS GEMMs, since there is no `gemm_ex` mapping yet, and `trsm` goes through AMDGPU's triangular `rdiv!`. The same generic device path was checked on CUDA arrays (`invoke`d past the CUDA methods) against the CPU kernels.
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
