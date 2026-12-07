# Device memory growth across repeated Cholesky calls (I5)

Allocated device memory after each call, one A100 80GB (gpu017), n = 4096, tile 512, 60 calls per series, one fresh process per series. Read after `GC.gc(true)` and `CUDA.reclaim()` and after waiting until allocated bytes stop falling (MemPool queues the release of dropped arrays). Job 2447342, code 2e98b199.

| series | CUDA task pool | slope over 60 calls (MiB/call) | slope over calls 31-60 (MiB/call) | largest rise over call 2 (MiB) | 30 s after the last call (MiB) |
|---|---|---|---|---|---|
| Dagger `LinearAlgebra._chol!(D, LowerTriangular)`, Float64 | on | 0.72 | 0.55 | 45 | +46 |
| Dagger `LinearAlgebra._chol!(D, LowerTriangular)`, Float64 | off | 0.72 | 0.97 | 49 | +49 |
| `cholesky_mp!`, lattice FP64/FP32/TF32/BF16/FP16, accuracy 1e-6 | on | 0.23 | 0.14 | 30 | +28 |
| `cholesky_mp!`, lattice FP64/FP32/TF32/BF16/FP16, accuracy 1e-6 | off | 0.15 | -0.09 | 58 | +15.5 |

The growth is in allocated bytes (CUDA's `USED_MEM_CURRENT`, equal to CUDA.jl's `memory_stats().live`), not in memory the CUDA pool has reserved but left free; reserved-but-free memory stayed between 76 and 414 MiB and is not counted. The mixed-precision buffer pool held zero buffers in use after every call, and MemPool's datastore changed by at most 7 entries over a series.

## What holds the memory (heap snapshots, Dec 7)

Each task-pool-on process wrote one heap snapshot after its 60th call and a further 30 s wait (`job_snapshots/i5diag-2x2-wip20261129/heap/`, 770 MB each; job 2415657 failed before measuring and wrote none). Julia's snapshot stores each object's type in the node's name string; its `type` field is truncated to 8 bits and is not used. Paths are the shortest reference chains from the GC roots, computed with the finalizer list excluded so that only references that keep an object alive are counted (`benchmark/heap-analysis/`).

| | Float64 `_chol!` process | `cholesky_mp!` process |
|---|---|---|
| live device buffers (`CUDACore.Managed{DeviceMemory}`) | 49 | 34 |
| live `CuArray{Float64, 2, DeviceMemory}` (one 512 x 512 tile is 2 MiB) | 36 | 22 |
| of those, held through `Dagger.Sch.ERRORMONITOR_TRACKED` | 32 (from 21 tasks) | 18 (from 14 tasks) |
| of those, held by a `FireTaskSpec` / a `DoTaskSpec` | 25 / 7 | 14 / 4 |
| held from stack frames of CUDAExt's device-pool worker tasks (arguments of a running BLAS call) | 3 | 3 |
| live `FireTaskSpec` / `DoTaskSpec` objects, almost all held the same way | 119 / 91 | 105 / 99 |
| `Dagger.Thunk` objects (823 in the global Thunk pool; none reach a device array) | 825 | 825 |

The holder is the set of long-lived Dagger tasks registered in `Sch.ERRORMONITOR_TRACKED` (`src/sch/util.jl:68`). The reference path for 32 of the 36 Float64 tiles in the Float64 process, and 18 of the 22 in the mixed process, is:

`GC roots -> Sch.ERRORMONITOR_TRACKED (LockedObject{Vector{Pair{String, Task}}}) -> Task -> stack frames -> local variable holding a Sch.FireTaskSpec or Sch.DoTaskSpec -> TaskSpec.data::Vector{Argument} -> Argument.value -> CuArray -> GPUArrays.DataRef -> CUDACore.Managed{DeviceMemory}`

So an idle task keeps the payload of the last task it ran in a stack frame while it waits for the next one. The snapshot does not name the function owning each frame. The likely variable is `f` in `reusable_task_loop` (`src/utils/reuse.jl`), which holds the last payload while the loop blocks in `take!(chan)`; this is inferred from the code, not read from the snapshot. 32 tiles are 64 MiB and 18 tiles are 36 MiB, the same order as the measured growth (+46 MiB and +28 MiB). With one snapshot per process, these snapshots do not show how the number of holding tasks changes from call to call; that would need a snapshot at two call counts. Ruled out as holders: the mixed-precision buffer pool, MemPool's datastore (it references three small 1-D device arrays), and the Thunk pool. No fix is made here.

An earlier mixed-only run of the same diagnostic (job 2387231, 60 calls) had a slope of 0.88 MiB/call. At n = 32768, tile 4096, mixed grew 1.3 to 2.0 GiB from call 2 to call 20 (job 2388198); Float64 was not run at that size. With one run per configuration, the slopes of the two series cannot be ranked.

The GPU test `I5: no device memory growth over 20 calls` (`test/array/linalg/cholesky_mp_gpu.jl`) keeps its bound of one tile (2,097,152 bytes) and fails: 8,398,148 bytes in job 2388198.

Reproducer, on a node with one GPU, from the repository root's parent directory:

```bash
DAGGER_I5_SERIES=float64 DAGGER_I5_CALLS=60 DAGGER_CUDA_TASK_POOL=0 \
  julia -t 8 --project=<environment with Dagger, CUDA, BFloat16s> Dagger.jl/benchmark/mp_gpu_i5_diag.jl
```

`DAGGER_I5_SERIES=mixed` runs the `cholesky_mp!` series. Each call prints allocated and reserved bytes after one GC and after settling.
