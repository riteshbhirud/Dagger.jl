# Tiled Cholesky on one GPU: where the time goes

Measured 2026-10-25 on `ece-gpu002` (Unity): one **NVIDIA A100-PCIE-40GB**, driver 580.178.04, CUDA runtime 13.4 (artifact, forward-compatible), CUDA.jl 6.4.2 / cuBLAS 13.8, Julia 1.12.6. The job had 16 CPU cores and 64 GB, with the Julia driver at `-t 8` unless noted. Dagger 0.22.6 at branch `rb/mp-cholesky-v1` (base `jps/dev` `eff8dd5c`); measurements ran at commit `60e75d5b`. The scheduler, planner and `queue.jl` were not changed.

The test matrix is a Gaussian kernel on sorted 1-D points plus a 0.1 diagonal shift. Except in §5, everything is plain Float64 `LinearAlgebra._chol!(D, LowerTriangular)` on a device-resident DArray (`CuArray` tiles) under `Dagger.scope(worker=1, cuda_gpu=1)`. Raw data is in `benchmark/results/overhead-2026-10-25/`.

**The earlier anomalies were measured on a different machine** (`gpu019`, A100-SXM4-80GB, 64 cores). There, n=16384 with 512 tiles took 48–65 s, and 256-tile runs slowed from 31 to 185 to 315 s. They do not reproduce on this machine as numbers. The mechanism below does reproduce here, and it explains why such numbers can swing that much.

## Summary

1. **Per-task GPU execution is dominated by forced garbage collection and cuBLAS handle churn, not by Dagger's scheduling logic.**
   - `Dagger.execute!(::CuArrayDeviceProc, ...)` (`ext/CUDAExt.jl:763`) runs every Dagger task on a fresh `Threads.@spawn` task.
   - CUDA.jl's cuBLAS and cuSOLVER handles are task-local. A finished task's handle only returns to CUDACore's `HandleCache` when GC finalizes that task.
   - `HandleCache` (`max_entries = 32`) calls `GC.gc(false)` whenever a handle is requested while more than 32 are active (`CUDACore/src/utils/cache.jl:39-41`). If the GC frees nothing, a new handle gets created.
   - Without Dagger, 6,000 512×512 `CUBLAS.gemm!` calls take **0.18 s on one task and 27.9 s with a fresh task per call** (4,712 GC pauses). See §1.
2. **At n=16384 with 512 tiles, GC is 49–67% of wall time and the GPU is busy only 6.5–10.6% of it.**
   - Per-task overhead is 390–660 µs, for 1,400–2,300 tasks/s.
   - Scheduler choice (RoundRobin vs Greedy AOT), hierarchical on/off, `sync` true/false and driver `-t 1` vs `-t 8` each move wall time by at most about 1.6×.
   - None of them touches the GC share. See §3.
3. **A finalizer bug is exposed by those forced GCs.** At 45,760 tasks (n=16384, 256 tiles), a forced GC inside `cuBLAS.handle()` ran `ReusableTaskCache`'s finalizer (`src/utils/reuse.jl:596-603`). That finalizer `close`s a `Channel`, which can yield, and yielding is illegal in a finalizer. The process died with "task switch not allowed from inside gc finalizer" followed by `SchedulerHaltedException`. See §2.
4. **The smallest tile that keeps the GPU at least 50% busy at n=16384 is 2048:** 120 tasks, 72% busy, 8.6 TFLOP/s. Tile 512 runs at 362 GFLOP/s, **24× slower**. See §4.
5. **Once overhead stops dominating, mixed precision does not beat Float64 or Float32 on this A100.**
   - At tiles 2048 and 4096, the best case is 1.10× over Float64, and at matched accuracy it is no faster than Float32.
   - Float32 itself is only 1.04–1.07× faster than Float64, because A100 FP64 tensor cores and non-tensor FP32 both peak at about 19.5 TFLOP/s.
   - At these tile counts only 6–28 off-diagonal tiles exist, and every tile conversion and accumulate-into-Float64 pass costs time.
   - See §5.

## 1. Minimal reproducer (CUDA.jl only, no Dagger)

`benchmark/repro_cublas_handle_gc.jl`:

```julia
using CUDA, LinearAlgebra
A = CUDA.rand(Float64, 512, 512); B = CUDA.rand(Float64, 512, 512); C = CUDA.zeros(Float64, 512, 512)
kernel!() = CUDA.CUBLAS.gemm!('N', 'T', -1.0, A, B, 1.0, C)
# one task:        foreach(_ -> kernel!(), 1:6000)
# fresh task each: foreach(_ -> fetch(Threads.@spawn kernel!()), 1:6000)
```

```
CUDA.jl 6.4.2, NVIDIA A100-PCIE-40GB, threads=8, 6000 gemms of 512x512
same Julia task for every gemm               wall=  0.18s  gc= 0.00s  gc_pauses=    0  allocd=    2.8 MB
fresh Threads.@spawn task per gemm (serial)  wall= 27.86s  gc= 2.97s  gc_pauses= 4712  allocd=   15.7 MB
fresh task per gemm, 8 in flight             wall=  4.19s  gc= 1.19s  gc_pauses=  916  allocd=   15.9 MB
```

Run it with `julia -t 8 --project=<env with CUDA> benchmark/repro_cublas_handle_gc.jl [ntasks] [tile]`. The extra wall time beyond GC (about 25 s in the serial case) is spent creating new cuBLAS handles when a forced GC returns none to the cache. How much that costs depends on when finalizers happen to run. That plausibly explains baselines that differ several-fold between machines and between consecutive calls.

**Possible fixes (none made here).** Ideally, run device tasks on a small pool of long-lived worker tasks per device, so each worker keeps its cuBLAS and cuSOLVER handles. Failing that, acquire and release library handles explicitly per task through the task-local state API, so they don't wait for GC. Raising `max_entries` would hide the forced GCs but leave the handle churn.

## 2. Reproducing the slowdown in Dagger

`benchmark/repro_chol_slowdown.jl 16384 512 6`: six consecutive `_chol!` calls in one fresh process. After each call it reports driver GC, CUDA memory, and the sizes of the scheduler and MemPool state carried between calls.

Default settings:
```
call   wall_s    gc_s   gc_n   full   alloc_MB  cuda_live cuda_free    thunks   equiv  strong    del  mempool
1       15.56    1.71    197      0     1364.7      6.00G    30.75G      8036   10083    8035      0    18120
2        2.98    1.79    192      0      128.0      8.00G    30.69G      8036   15046    8035      0    23083
3        3.13    1.91    199      0      127.9      8.00G    28.69G      8036   15046    8035      0    23083
4        3.15    1.91    189      0      129.3      8.03G    28.69G      8036   15046    8035      0    23083
5        3.04    1.83    192      0      129.4      8.03G    28.66G      8036   15046    8035      0    23083
6        3.09    1.85    186      0      138.5      8.02G    28.66G      8036   15046    8035      0    23083
```

With `JULIA_CUDA_GC_EARLY=false` (CUDA.jl's allocation-triggered GC off):
```
call   wall_s    gc_s   gc_n   full   alloc_MB  cuda_live cuda_free    thunks   equiv  strong    del  mempool
1       15.82    1.93    196      0     1363.0      6.00G    30.76G      8036   10083    8035      0    18120
2        3.17    1.92    192      0      128.6      8.00G    30.70G      8036   15046    8035      0    23083
3        3.25    1.98    189      0      133.4      8.00G    28.70G      8036   15046    8035      0    23083
4        2.94    1.79    189      0      136.2      8.02G    28.70G      8036   15046    8035      0    23083
5        2.85    1.74    185      0      140.9      8.02G    28.70G      8036   15046    8035      0    23083
6        3.09    1.86    183      0      150.9      8.02G    28.70G      8036   15046    8035      0    23083
```

- **About 190 GC pauses per call while only about 130 MB is allocated on the driver**, so these are not normal allocation-triggered collections. They are all incremental (`full=0`).
- **Turning off CUDA.jl's early GC changes nothing**, which rules out `maybe_collect`.
- **MemPool's reservation GC is off** (`MEM_RESERVED = 0` returns early in `ensure_memory_reserved`).
- The remaining source of explicit `GC.gc(false)` calls on this path is the library `HandleCache`.
- **Retained state is not the cause.** Thunks (8,036), strong thunks (8,035), `equiv_chunks` (15,046), MemPool refs (23,083) and CUDA live memory (8 GB) all plateau after call 2 and do not grow per call. That 8,035 thunks are still strongly held after `_chol!` returns is worth a separate look, but it does not grow.
- **A fresh process does not "reset" anything here**, because nothing degrades. Call 1 is 15.6 s with compilation, and calls 2–6 are 2.9–3.2 s.

**The 256-tile degradation could not be measured.** At n=16384 with 256 tiles (45,760 tasks per call), the first call crashed:
```
error in running finalizer: ErrorException("task switch not allowed from inside gc finalizer")
  ...
  close at ./channels.jl:199
  #34 at src/utils/reuse.jl:601          <- ReusableTaskCache finalizer
  run_finalizers / ijl_gc_collect
  pop! at CUDACore/src/utils/cache.jl:40 <- HandleCache forcing GC.gc(false)
  handle at cuBLAS/src/cuBLAS.jl:134
  gemm! ...
  #57 at ext/CUDAExt.jl:769              <- per-task Threads.@spawn in execute!
fatal: error thrown and no exception handler available.
ErrorException("attempt to switch to exited task")
...
Root Exception Type: Dagger.Sch.SchedulerHaltedException
```

`ReusableTaskCache`'s finalizer calls `close(::Channel)`, which takes the channel's lock and can yield. AGENTS.md lesson 73 says finalizers must never block. The more GCs run during a factorization, the more likely one of these finalizers meets a contended lock. Two things would lead from here to the 31→185→315 s pattern seen on `gpu019`:
- each crashed or lost internal task strands its work (lesson 9);
- GC pauses lengthen as the heap fills with retained thunks.

That connection is a hypothesis, not something measured here. Full trace: `results/overhead-2026-10-25/repro_256_finalizer_crash.txt`.

## 3. Overhead profile: plain Float64 `_chol!`, tile 512

Script: `benchmark/chol_overhead_profile.jl <n> 512`. Per configuration there is one warmup and then three separate runs:
1. **Timed run.** Wall time and driver GC come from `@timed`.
2. **Logged run** (`enable_logging!`). Category times are interval unions, so overlapping spans count once:
   - submission is `:add_thunk`;
   - scheduler is `:schedule`, `:fire`, `:enqueue` and `:take`;
   - data movement is `:move` and `:datadeps_copy`;
   - execution is the host side of `:compute`.

   Plan+submit is the time from the call to the last `:add_thunk` finish.
3. **Profiled run** (`CUDA.@profile`) for GPU busy time.

Categories overlap one another and GC, so they don't sum to wall time. Host-side `:compute` covers the per-task `Threads.@spawn`, handle acquisition and the forced GCs, which is why it is close to wall time. Per-task overhead is (wall − GPU busy) / kernel tasks.

| n | -t | scheduler | hier | sync | wall (s) | GC (s) | GC % | plan+submit (s) | submission (s) | scheduler (s) | data movement (s) | execution, host (s) | GPU busy (s) | GPU busy % | tasks/s | overhead µs/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 8 | RoundRobin | t | t | 0.108 | 0.030 | 28% | 0.278 | 0.002 | 0.038 | 0.303 | 0.299 | 0.011 | 10.2% | 1107 | 811 |
| 4096 | 8 | RoundRobin | t | f | 0.047 | 0.012 | 26% | 0.007 | 0.002 | 0.006 | 0.004 | 0.035 | 0.011 | 23.2% | 2549 | 301 |
| 4096 | 8 | RoundRobin | f | t | 0.045 | 0.011 | 24% | 0.007 | 0.002 | 0.007 | 0.004 | 0.038 | 0.011 | 24.1% | 2655 | 286 |
| 4096 | 8 | RoundRobin | f | f | 0.048 | 0.012 | 25% | 0.006 | 0.002 | 0.008 | 0.004 | 0.042 | 0.011 | 23.0% | 2526 | 305 |
| 4096 | 8 | Greedy | t | t | 0.076 | 0.018 | 24% | 0.008 | 0.002 | 0.007 | 0.004 | 0.040 | 0.011 | 14.5% | 1580 | 541 |
| 4096 | 8 | Greedy | t | f | 0.051 | 0.013 | 25% | 0.008 | 0.002 | 0.013 | 0.004 | 0.040 | 0.011 | 21.3% | 2341 | 336 |
| 4096 | 8 | Greedy | f | t | 0.052 | 0.014 | 27% | 0.008 | 0.002 | 0.007 | 0.004 | 0.046 | 0.011 | 21.2% | 2327 | 339 |
| 4096 | 8 | Greedy | f | f | 0.049 | 0.011 | 22% | 0.008 | 0.002 | 0.007 | 0.004 | 0.037 | 0.011 | 22.3% | 2460 | 316 |
| 4096 | 1 | RoundRobin | t | t | 0.082 | 0.021 | 26% | 0.222 | 0.002 | 0.010 | 0.242 | 0.241 | 0.011 | 13.4% | 1455 | 595 |
| 4096 | 1 | RoundRobin | t | f | 0.043 | 0.007 | 16% | 0.006 | 0.001 | 0.004 | 0.004 | 0.027 | 0.011 | 25.5% | 2779 | 268 |
| 4096 | 1 | RoundRobin | f | t | 0.043 | 0.007 | 16% | 0.006 | 0.001 | 0.004 | 0.004 | 0.027 | 0.011 | 25.9% | 2818 | 263 |
| 4096 | 1 | RoundRobin | f | f | 0.042 | 0.007 | 17% | 0.005 | 0.001 | 0.004 | 0.004 | 0.027 | 0.011 | 26.1% | 2839 | 260 |
| 4096 | 1 | Greedy | t | t | 0.072 | 0.018 | 25% | 0.007 | 0.001 | 0.005 | 0.004 | 0.029 | 0.011 | 15.2% | 1659 | 511 |
| 4096 | 1 | Greedy | t | f | 0.045 | 0.008 | 18% | 0.007 | 0.001 | 0.004 | 0.004 | 0.028 | 0.011 | 24.4% | 2659 | 284 |
| 4096 | 1 | Greedy | f | t | 0.045 | 0.008 | 18% | 0.007 | 0.001 | 0.004 | 0.004 | 0.029 | 0.011 | 24.3% | 2647 | 286 |
| 4096 | 1 | Greedy | f | f | 0.045 | 0.007 | 16% | 0.007 | 0.001 | 0.004 | 0.003 | 0.029 | 0.011 | 24.7% | 2696 | 279 |
| 16384 | 8 | RoundRobin | t | t | 3.312 | 2.061 | 62% | 0.509 | 0.059 | 0.440 | 0.467 | 2.757 | 0.278 | 8.4% | 1807 | 507 |
| 16384 | 8 | RoundRobin | t | f | 3.044 | 1.818 | 60% | 0.701 | 0.268 | 0.373 | 0.175 | 2.717 | 0.277 | 9.1% | 1966 | 462 |
| 16384 | 8 | RoundRobin | f | t | 3.247 | 1.997 | 62% | 0.871 | 0.306 | 0.401 | 0.185 | 2.856 | 0.277 | 8.5% | 1843 | 496 |
| 16384 | 8 | RoundRobin | f | f | 3.224 | 1.967 | 61% | 0.868 | 0.366 | 0.469 | 0.200 | 2.978 | 0.277 | 8.6% | 1856 | 492 |
| 16384 | 8 | Greedy | t | t | 3.596 | 2.128 | 59% | 1.179 | 0.353 | 0.479 | 0.201 | 3.097 | 0.277 | 7.7% | 1664 | 555 |
| 16384 | 8 | Greedy | t | f | 3.507 | 2.107 | 60% | 0.991 | 0.349 | 0.584 | 0.175 | 3.089 | 0.277 | 7.9% | 1706 | 540 |
| 16384 | 8 | Greedy | f | t | 3.447 | 2.078 | 60% | 1.470 | 0.582 | 0.575 | 0.180 | 3.056 | 0.277 | 8.0% | 1736 | 530 |
| 16384 | 8 | Greedy | f | f | 3.490 | 2.087 | 60% | 1.217 | 0.364 | 0.391 | 0.210 | 3.019 | 0.277 | 7.9% | 1715 | 537 |
| 16384 | 1 | RoundRobin | t | t | 2.633 | 1.297 | 49% | 0.439 | 0.057 | 0.226 | 0.394 | 2.410 | 0.278 | 10.5% | 2272 | 394 |
| 16384 | 1 | RoundRobin | t | f | 2.910 | 1.459 | 50% | 0.212 | 0.056 | 0.215 | 0.150 | 2.351 | 0.278 | 9.5% | 2056 | 440 |
| 16384 | 1 | RoundRobin | f | t | 3.510 | 2.067 | 59% | 0.211 | 0.055 | 0.217 | 0.150 | 2.977 | 0.277 | 7.9% | 1705 | 540 |
| 16384 | 1 | RoundRobin | f | f | 3.574 | 2.136 | 60% | 0.210 | 0.055 | 0.218 | 0.149 | 3.063 | 0.277 | 7.8% | 1674 | 551 |
| 16384 | 1 | Greedy | t | t | 3.911 | 2.272 | 58% | 0.328 | 0.058 | 0.220 | 0.147 | 3.066 | 0.278 | 7.1% | 1530 | 607 |
| 16384 | 1 | Greedy | t | f | 3.871 | 2.303 | 59% | 0.326 | 0.056 | 0.220 | 0.147 | 3.140 | 0.278 | 7.2% | 1546 | 600 |
| 16384 | 1 | Greedy | f | t | 4.115 | 2.535 | 62% | 0.324 | 0.055 | 0.220 | 0.148 | 3.429 | 0.278 | 6.7% | 1454 | 641 |
| 16384 | 1 | Greedy | f | f | 4.234 | 2.643 | 62% | 0.340 | 0.060 | 0.225 | 0.150 | 3.510 | 0.277 | 6.6% | 1413 | 661 |

Reading the table:
- **n=4096** (120 tasks) has about 11 ms of GPU work against 42–108 ms of wall time, or 260–810 µs per task.
- **n=16384** (5,984 tasks) has 0.28 s of GPU work against 2.6–4.2 s. GC is 1.3–2.6 s of that.
- **Greedy's AOT planning adds 0.3–0.7 s to plan+submit at `-t 8`** and about 0.1 s at `-t 1` (one `-t 1` pair is reversed). It never pays for itself at this granularity.
- **`-t 1` and `-t 8` are within noise** at n=4096. At n=16384, `-t 1` with hierarchical on is the fastest configuration (2.6 s), and planning is faster single-threaded (0.21–0.44 s against 0.5–1.5 s at `-t 8`). That is consistent with the serial `add_thunk` path (lesson 99) plus contention.
- The first configuration at n=4096 (RoundRobin, hierarchical, sync, 0.108 s) still carries first-call effects despite its warmup. Its logged run (0.81 s) also includes logging warmup.

## 4. Tile-size sweep: n=16384, plain Float64

Script: `benchmark/chol_tile_sweep.jl 16384 512 1024 2048 4096`. Median of 3 timed runs; GPU busy time from a separate profiled run.

| tile | NT | kernel tasks | median wall (s) | GC (s) | GPU busy (s) | GPU busy % | GFLOP/s | tasks/s | overhead µs/task |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 32 | 5984 | 4.047 | 2.700 | 0.278 | 7% | 362 | 1479 | 630 |
| 1024 | 16 | 816 | 0.474 | 0.218 | 0.160 | 34% | 3095 | 1723 | 384 |
| 2048 | 8 | 120 | 0.170 | 0.028 | 0.123 | 72% | 8630 | 706 | 393 |
| 4096 | 4 | 20 | 0.117 | 0.000 | 0.106 | 90% | 12505 | 171 | 569 |

**The smallest tile with the GPU at least 50% busy is 2048.** Wall time tracks task count until the per-task overhead (about 400–630 µs) drops below the per-task GPU time. Tile 4096 reaches 12.5 TFLOP/s, 90% busy, from only 20 tasks.

## 5. Mixed precision at the busy tile sizes (n=16384)

Harness: `benchmark/mp_cholesky.jl` with `DAGGER_MP_DEVICE=cuda`, lattice Float64 / Float32 / TF32 / BFloat16 / Float16, 3 reps, median, warmup excluded. Timings run from a materialized device DArray to a synchronized result, and include the norm pass, the precision map and every conversion. For mixed + recheck, the tile column is the *planned* map; runtime maps are in §6.

| tile | accuracy | variant | median (s) | min–max (s) | speedup vs Float64 | residual | residual / accuracy | lower tiles F64/F32/TF32/BF16/F16 |
|---|---|---|---|---|---|---|---|---|
| 2048 | 1e-04 | Float64 | 0.181 | 0.173–0.202 | 1.000 | 1.087e-15 | — | — |
| 2048 | 1e-04 | Float32 | 0.175 | 0.162–0.178 | 1.037 | 4.530e-07 | — | — |
| 2048 | 1e-04 | mixed | 0.172 | 0.169–0.173 | 1.053 | 5.799e-07 | 5.799e-03 | 8/7/0/15/6 |
| 2048 | 1e-04 | mixed + recheck | 0.215 | 0.214–0.224 | 0.841 | 3.609e-07 | 3.609e-03 | 8/7/0/15/6 |
| 2048 | 1e-04 | static layout | 0.181 | 0.175–0.185 | 1.002 | 9.775e-06 | 9.775e-02 | 8/7/0/15/6 |
| 2048 | 1e-06 | Float64 | 0.181 | 0.173–0.202 | 1.000 | 1.087e-15 | — | — |
| 2048 | 1e-06 | Float32 | 0.175 | 0.162–0.178 | 1.037 | 4.530e-07 | — | — |
| 2048 | 1e-06 | mixed | 0.190 | 0.187–0.200 | 0.954 | 3.609e-07 | 3.609e-01 | 8/13/0/10/5 |
| 2048 | 1e-06 | mixed + recheck | 0.221 | 0.220–0.230 | 0.819 | 3.610e-07 | 3.610e-01 | 8/13/0/10/5 |
| 2048 | 1e-06 | static layout | 0.195 | 0.186–0.201 | 0.931 | 3.954e-07 | 3.954e-01 | 8/13/0/10/5 |
| 2048 | 1e-08 | Float64 | 0.181 | 0.173–0.202 | 1.000 | 1.087e-15 | — | — |
| 2048 | 1e-08 | Float32 | 0.175 | 0.162–0.178 | 1.037 | 4.530e-07 | — | — |
| 2048 | 1e-08 | mixed | 0.182 | 0.175–0.187 | 0.995 | 8.253e-09 | 8.253e-01 | 17/9/0/10/0 |
| 2048 | 1e-08 | mixed + recheck | 0.213 | 0.211–0.217 | 0.851 | 1.087e-12 | 1.087e-04 | 17/9/0/10/0 |
| 2048 | 1e-08 | static layout | 0.198 | 0.196–0.216 | 0.917 | 9.365e-09 | 9.365e-01 | 17/9/0/10/0 |
| 4096 | 1e-04 | Float64 | 0.122 | 0.122–0.129 | 1.000 | 8.327e-16 | — | — |
| 4096 | 1e-04 | Float32 | 0.115 | 0.114–0.122 | 1.068 | 5.602e-07 | — | — |
| 4096 | 1e-04 | mixed | 0.111 | 0.111–0.118 | 1.098 | 2.491e-07 | 2.491e-03 | 4/3/0/3/0 |
| 4096 | 1e-04 | mixed + recheck | 0.125 | 0.121–0.130 | 0.978 | 2.491e-07 | 2.491e-03 | 4/3/0/3/0 |
| 4096 | 1e-04 | static layout | 0.119 | 0.110–0.133 | 1.030 | 3.174e-07 | 3.174e-03 | 4/3/0/3/0 |
| 4096 | 1e-06 | Float64 | 0.122 | 0.122–0.129 | 1.000 | 8.327e-16 | — | — |
| 4096 | 1e-06 | Float32 | 0.115 | 0.114–0.122 | 1.068 | 5.602e-07 | — | — |
| 4096 | 1e-06 | mixed | 0.123 | 0.121–0.126 | 0.997 | 2.491e-07 | 2.491e-01 | 4/3/0/1/2 |
| 4096 | 1e-06 | mixed + recheck | 0.135 | 0.131–0.145 | 0.905 | 2.491e-07 | 2.491e-01 | 4/3/0/1/2 |
| 4096 | 1e-06 | static layout | 0.116 | 0.109–0.122 | 1.056 | 2.539e-07 | 2.539e-01 | 4/3/0/1/2 |
| 4096 | 1e-08 | Float64 | 0.122 | 0.122–0.129 | 1.000 | 8.327e-16 | — | — |
| 4096 | 1e-08 | Float32 | 0.115 | 0.114–0.122 | 1.068 | 5.602e-07 | — | — |
| 4096 | 1e-08 | mixed | 0.126 | 0.124–0.127 | 0.969 | 8.408e-13 | 8.408e-05 | 7/2/0/1/0 |
| 4096 | 1e-08 | mixed + recheck | 0.127 | 0.126–0.143 | 0.963 | 8.408e-13 | 8.408e-05 | 7/2/0/1/0 |
| 4096 | 1e-08 | static layout | 0.128 | 0.128–0.134 | 0.957 | 1.541e-11 | 1.541e-03 | 7/2/0/1/0 |

**Conclusion: mixed precision does not beat Float64 or Float32 on this hardware at these sizes.**
- **Against Float64:** 0.95–1.10× for mixed and 0.92–1.06× for the static layout.
- **Recheck costs time:** 0.82–0.98×, from the selector read in each consumer and the extra candidate shadows.
- **At matched accuracy:** Float32 reaches residuals of 4.5–5.6e-7 at 1.04–1.07× over Float64. Mixed precision at 1e-6 reaches 2.5–3.6e-7 at 0.95–1.00×, so it is no faster than Float32.
- **Where only Float64 meets the target (1e-8):** mixed reaches 8.3e-9 at tile 2048 and 8.4e-13 at tile 4096, at 0.97–1.00× of Float64's time. It meets the target but gains nothing.

**Why there is no win:**
- **Few tiles to demote.** At NT=4 and NT=8 there are only 6 and 28 off-diagonal lower tiles, and the diagonal trailing updates stay Float64.
- **Float32 has no compute advantage on the A100,** since FP64 tensor cores and SIMT FP32 both peak at about 19.5 TFLOP/s. A gain could only come from 16-bit or TF32 tensor cores.
- **Each demoted kernel adds two memory passes:** a conversion, and an accumulate-into-Float64 pass. At these sizes those cost as much as the arithmetic they save.

A real speedup likely needs larger n at the same busy tile size, where there are more demotable tiles. On this 40 GB card, n=32768 does not fit with the residual check. It might also need fusing the Float64 accumulation into the GEMM epilogue.

## 6. Mixed-precision correctness (items 1 and 2)

**TF32 as a lattice entry.** `Dagger.TF32` uses Float32 storage, machine epsilon 2^-10 and Float32's range. Its unit roundoff of 2^-11 equals Float16's, so the order is Float64 > Float32 > TF32 > Float16 > BFloat16, with ties broken by range. All of these are the cases that broke the bound under the old `tf32=true` keyword, by up to 21.8×.

With the full GPU lattice, TF32 is never chosen: Float16 wins every tie, and these entries (≤ 1.1) never fail Float16's range check. All `mp` and `recheck` cases are within the bound. The static layout exceeds it at 1e-8 (1.77×), because it accumulates updates into low-precision tiles.

| n | tile | accuracy | variant | residual | residual / accuracy | lower tiles F64/F32/TF32/BF16/F16 |
|---|---|---|---|---|---|---|
| 2048 | 256 | 1e-06 | mp | 1.136e-07 | 1.136e-01 | 8/13/0/10/5 |
| 2048 | 256 | 1e-06 | static | 1.401e-07 | 1.401e-01 | 8/13/0/10/5 |
| 2048 | 256 | 1e-06 | recheck | 1.137e-07 | 1.137e-01 | 8/18/0/10/0 |
| 4096 | 512 | 1e-06 | mp | 1.668e-07 | 1.668e-01 | 8/13/0/10/5 |
| 4096 | 512 | 1e-06 | static | 1.843e-07 | 1.843e-01 | 8/13/0/10/5 |
| 4096 | 512 | 1e-06 | recheck | 1.670e-07 | 1.670e-01 | 8/18/0/10/0 |
| 8192 | 256 | 1e-06 | mp | 7.477e-08 | 7.477e-02 | 32/243/0/231/22 |
| 8192 | 256 | 1e-06 | static | 1.006e-07 | 1.006e-01 | 32/243/0/231/22 |
| 8192 | 256 | 1e-06 | recheck | 7.478e-08 | 7.478e-02 | 34/265/0/207/22 |
| 8192 | 256 | 1e-08 | mp | 2.460e-10 | 2.460e-02 | 203/115/0/190/20 |
| 8192 | 256 | 1e-08 | static | 1.771e-08 | 1.771e+00 **(over bound)** | 203/115/0/190/20 |
| 8192 | 256 | 1e-08 | recheck | 7.277e-12 | 7.277e-04 | 257/93/0/168/10 |
| 8192 | 512 | 1e-06 | mp | 1.578e-07 | 1.578e-01 | 16/56/0/55/9 |
| 8192 | 512 | 1e-06 | static | 1.801e-07 | 1.801e-01 | 16/56/0/55/9 |
| 8192 | 512 | 1e-06 | recheck | 1.577e-07 | 1.577e-01 | 16/65/0/45/10 |
| 8192 | 1024 | 1e-06 | mp | 2.491e-07 | 2.491e-01 | 8/13/0/10/5 |
| 8192 | 1024 | 1e-06 | static | 2.600e-07 | 2.600e-01 | 8/13/0/10/5 |
| 8192 | 1024 | 1e-06 | recheck | 2.489e-07 | 2.489e-01 | 8/18/0/10/0 |
| 16384 | 512 | 1e-06 | mp | 1.062e-07 | 1.062e-01 | 32/243/0/231/22 |
| 16384 | 512 | 1e-06 | static | 1.249e-07 | 1.249e-01 | 32/243/0/231/22 |
| 16384 | 512 | 1e-06 | recheck | 1.062e-07 | 1.062e-01 | 32/265/0/210/21 |
| 16384 | 512 | 1e-08 | mp | 3.787e-10 | 3.787e-02 | 203/115/0/190/20 |
| 16384 | 512 | 1e-08 | static | 1.774e-08 | 1.774e+00 **(over bound)** | 203/115/0/190/20 |
| 16384 | 512 | 1e-08 | recheck | 7.119e-12 | 7.119e-04 | 262/89/0/171/6 |
| 16384 | 1024 | 1e-06 | mp | 2.459e-07 | 2.459e-01 | 16/54/0/55/11 |
| 16384 | 1024 | 1e-06 | static | 2.648e-07 | 2.648e-01 | 16/54/0/55/11 |
| 16384 | 1024 | 1e-06 | recheck | 2.459e-07 | 2.459e-01 | 16/65/0/45/10 |

With lattice (Float64, Float32, TF32), TF32 tiles are actually used (up to 253 of them). **Every case is within the bound** (residual/accuracy ≤ 0.25), including the static layout:

| n | tile | accuracy | variant | residual | residual / accuracy | lower tiles F64/F32/TF32 |
|---|---|---|---|---|---|---|
| 2048 | 256 | 1e-06 | mp | 1.138e-07 | 1.138e-01 | 8/13/15 |
| 2048 | 256 | 1e-06 | static | 1.168e-07 | 1.168e-01 | 8/13/15 |
| 2048 | 256 | 1e-06 | recheck | 1.137e-07 | 1.137e-01 | 8/18/10 |
| 4096 | 512 | 1e-06 | mp | 1.669e-07 | 1.669e-01 | 8/13/15 |
| 4096 | 512 | 1e-06 | static | 1.696e-07 | 1.696e-01 | 8/13/15 |
| 4096 | 512 | 1e-06 | recheck | 1.670e-07 | 1.670e-01 | 8/18/10 |
| 8192 | 256 | 1e-06 | mp | 7.476e-08 | 7.476e-02 | 32/243/253 |
| 8192 | 256 | 1e-06 | static | 9.104e-08 | 9.104e-02 | 32/243/253 |
| 8192 | 256 | 1e-06 | recheck | 7.471e-08 | 7.471e-02 | 32/267/229 |
| 8192 | 256 | 1e-08 | mp | 2.460e-10 | 2.460e-02 | 203/115/210 |
| 8192 | 256 | 1e-08 | static | 5.407e-10 | 5.407e-02 | 203/115/210 |
| 8192 | 256 | 1e-08 | recheck | 7.277e-12 | 7.277e-04 | 245/105/178 |
| 8192 | 512 | 1e-06 | mp | 1.578e-07 | 1.578e-01 | 16/56/64 |
| 8192 | 512 | 1e-06 | static | 1.626e-07 | 1.626e-01 | 16/56/64 |
| 8192 | 512 | 1e-06 | recheck | 1.577e-07 | 1.577e-01 | 16/65/55 |
| 8192 | 1024 | 1e-06 | mp | 2.490e-07 | 2.490e-01 | 8/13/15 |
| 8192 | 1024 | 1e-06 | static | 2.534e-07 | 2.534e-01 | 8/13/15 |
| 8192 | 1024 | 1e-06 | recheck | 2.489e-07 | 2.489e-01 | 8/18/10 |
| 16384 | 512 | 1e-06 | mp | 1.062e-07 | 1.062e-01 | 32/243/253 |
| 16384 | 512 | 1e-06 | static | 1.190e-07 | 1.190e-01 | 32/243/253 |
| 16384 | 512 | 1e-06 | recheck | 1.063e-07 | 1.063e-01 | 32/265/231 |
| 16384 | 512 | 1e-08 | mp | 3.787e-10 | 3.787e-02 | 203/115/210 |
| 16384 | 512 | 1e-08 | static | 5.982e-10 | 5.982e-02 | 203/115/210 |
| 16384 | 512 | 1e-08 | recheck | 7.119e-12 | 7.119e-04 | 249/102/177 |
| 16384 | 1024 | 1e-06 | mp | 2.459e-07 | 2.459e-01 | 16/54/66 |
| 16384 | 1024 | 1e-06 | static | 2.518e-07 | 2.518e-01 | 16/54/66 |
| 16384 | 1024 | 1e-06 | recheck | 2.458e-07 | 2.458e-01 | 16/65/55 |

**`recheck_on_factor` on GPU vs CPU** (tile 256). It applies the criterion to L_mk against ‖L‖_F = √tr(A), as noted in the code. **GPU and CPU agree on every runtime map and every promotion count.**

| n | accuracy | device | residual, recheck off | residual, recheck on | planned F64/F32/TF32/BF16/F16 | runtime (recheck on) | promotions |
|---|---|---|---|---|---|---|---|
| 2048 | 1e-04 | GPU | 6.720e-07 | 1.139e-07 | 8/8/0/15/5 | 8/13/0/15/0 | 5 |
| 2048 | 1e-04 | CPU | 6.755e-07 | 1.149e-07 | 8/8/0/15/5 | 8/13/0/15/0 | 5 |
| 2048 | 1e-06 | GPU | 1.136e-07 | 1.137e-07 | 8/13/0/10/5 | 8/18/0/10/0 | 5 |
| 2048 | 1e-06 | CPU | 1.153e-07 | 1.148e-07 | 8/13/0/10/5 | 8/18/0/10/0 | 5 |
| 2048 | 1e-08 | GPU | 1.047e-09 | 3.740e-13 | 19/7/0/10/0 | 21/5/0/6/4 | 6 |
| 2048 | 1e-08 | CPU | 1.047e-09 | 3.740e-13 | 19/7/0/10/0 | 21/5/0/6/4 | 6 |
| 4096 | 1e-04 | GPU | 1.242e-07 | 1.117e-07 | 16/42/0/68/10 | 17/52/0/62/5 | 16 |
| 4096 | 1e-04 | CPU | 1.553e-07 | 1.454e-07 | 16/42/0/68/10 | 17/52/0/62/5 | 16 |
| 4096 | 1e-06 | GPU | 1.118e-07 | 1.117e-07 | 16/59/0/55/6 | 16/65/0/45/10 | 16 |
| 4096 | 1e-06 | CPU | 1.454e-07 | 1.453e-07 | 16/59/0/55/6 | 16/65/0/45/10 | 16 |
| 4096 | 1e-08 | GPU | 1.449e-10 | 7.394e-13 | 58/33/0/45/0 | 70/21/0/36/9 | 21 |
| 4096 | 1e-08 | CPU | 1.453e-10 | 7.396e-13 | 58/33/0/45/0 | 70/21/0/36/9 | 21 |
| 8192 | 1e-04 | GPU | 1.477e-07 | 7.481e-08 | 32/158/0/300/38 | 36/196/0/253/43 | 85 |
| 8192 | 1e-04 | CPU | 1.793e-07 | 1.281e-07 | 32/158/0/300/38 | 36/196/0/253/43 | 85 |
| 8192 | 1e-06 | GPU | 7.477e-08 | 7.478e-08 | 32/243/0/231/22 | 34/265/0/207/22 | 46 |
| 8192 | 1e-06 | CPU | 1.281e-07 | 1.280e-07 | 32/243/0/231/22 | 34/265/0/207/22 | 46 |
| 8192 | 1e-08 | GPU | 2.460e-10 | 7.277e-12 | 203/115/0/190/20 | 257/93/0/168/10 | 84 |
| 8192 | 1e-08 | CPU | 2.637e-10 | 7.577e-12 | 203/115/0/190/20 | 257/93/0/168/10 | 84 |

## Files

| File | What it is |
|---|---|
| `benchmark/repro_cublas_handle_gc.jl` | CUDA-only reproducer (§1) |
| `benchmark/repro_chol_slowdown.jl` | Dagger reproducer: per-call GC, CUDA memory and retained state (§2) |
| `benchmark/chol_overhead_profile.jl` | Overhead split across the configuration grid (§3) |
| `benchmark/chol_tile_sweep.jl` | Tile sweep (§4) |
| `benchmark/mp_cholesky.jl` | Mixed-precision timing harness (§5) |
| `benchmark/results/overhead-2026-10-25/` | Raw CSVs and logs for every table above |
