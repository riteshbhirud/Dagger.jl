# Device memory growth across repeated Cholesky calls (I5)

Allocated device memory after each call, one A100 80GB (gpu017), n = 4096, tile 512, 60 calls per series, one fresh process per series. Read after `GC.gc(true)` and `CUDA.reclaim()` and after waiting until allocated bytes stop falling (MemPool queues the release of dropped arrays). Job 2447342, code 2e98b199.

| series | CUDA task pool | slope over 60 calls (MiB/call) | slope over calls 31-60 (MiB/call) | largest rise over call 2 (MiB) | 30 s after the last call (MiB) |
|---|---|---|---|---|---|
| Dagger `LinearAlgebra._chol!(D, LowerTriangular)`, Float64 | on | 0.72 | 0.55 | 45 | +46 |
| Dagger `LinearAlgebra._chol!(D, LowerTriangular)`, Float64 | off | 0.72 | 0.97 | 49 | +49 |
| `cholesky_mp!`, lattice FP64/FP32/TF32/BF16/FP16, accuracy 1e-6 | on | 0.23 | 0.14 | 30 | +28 |
| `cholesky_mp!`, lattice FP64/FP32/TF32/BF16/FP16, accuracy 1e-6 | off | 0.15 | -0.09 | 58 | +15.5 |

The growth is in allocated bytes (CUDA's `USED_MEM_CURRENT`, equal to CUDA.jl's `memory_stats().live`), not in memory the CUDA pool has reserved but left free; reserved-but-free memory stayed between 170 and 350 MiB and is not counted. The mixed-precision buffer pool held zero buffers in use after every call, and MemPool's datastore changed by at most 7 entries over a series. What holds the memory has not been found. Heap snapshots of the Float64 and mixed processes after their 60th call are on the cluster (`job_snapshots/i5diag-2x2-wip20261129/heap/`, 770 MB each) and have not been analysed.

An earlier mixed-only run of the same diagnostic (job 2387231, 60 calls) had a slope of 0.88 MiB/call. At n = 32768, tile 4096, mixed grew 1.3 to 2.0 GiB from call 2 to call 20 (job 2388198); Float64 was not run at that size. With one run per configuration, the slopes of the two series cannot be ranked.

The GPU test `I5: no device memory growth over 20 calls` (`test/array/linalg/cholesky_mp_gpu.jl`) keeps its bound of one tile (2,097,152 bytes) and fails: 8,398,148 bytes in job 2388198.

Reproducer, on a node with one GPU, from the repository root's parent directory:

```bash
DAGGER_I5_SERIES=float64 DAGGER_I5_CALLS=60 DAGGER_CUDA_TASK_POOL=0 \
  julia -t 8 --project=<environment with Dagger, CUDA, BFloat16s> Dagger.jl/benchmark/mp_gpu_i5_diag.jl
```

`DAGGER_I5_SERIES=mixed` runs the `cholesky_mp!` series. Each call prints allocated and reserved bytes after one GC and after settling.
