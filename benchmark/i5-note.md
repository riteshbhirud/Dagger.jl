# I5 (no device memory growth over repeated calls): status, Dec 2

**Verdict: the growth is Dagger's, not the mixed-precision code's.** Dagger's own Float64 Cholesky (`LinearAlgebra._chol!(D, LowerTriangular)`) grows at least as fast as `cholesky_mp!`, with the buffer pool and the CUDA task pool ruled out.

Reproducer: `benchmark/mp_gpu_i5_diag.jl` with `DAGGER_I5_SERIES=float64 DAGGER_I5_CALLS=60` (one A100, n=4096, tile 512, one fresh process per series). Memory is allocated bytes (CUDA's `USED_MEM_CURRENT`, equal to CUDA.jl's `live`), read after GC and after waiting for MemPool's queued releases. Job 2447342, gpu017.

| series | CUDA task pool | slope, 60 calls (MiB/call) | slope, calls 31–60 | rise over call 2, max (MiB) | after 30 s more (MiB) |
|---|---|---|---|---|---|
| Dagger Float64 `_chol!` | on | 0.72 | 0.55 | 45 | +46 |
| Dagger Float64 `_chol!` | off | 0.72 | 0.97 | 49 | +49 |
| mixed `cholesky_mp!` | on | 0.23 | 0.14 | 30 | +28 |
| mixed `cholesky_mp!` | off | 0.15 | −0.09 | 58 | +15.5 |

- **Allocated, not reserved.** The growth is in allocated bytes. Memory CUDA's pool reserved but left free stays at 170–350 MiB and is not what the test measures.
- **Not the CUDA task pool:** Float64 grows the same with it on and off.
- **Not our buffer pool:** 0 buffers in use after every call. MemPool's datastore changes by at most 7 entries over a series.
- **Mixed levels off after about 20 calls in this job.** An earlier mixed-only run (job 2387231, same diagnostic, code without the error-path fix) had a slope of 0.88 MiB/call over 60 calls. Run-to-run variation is that large, and one run per configuration cannot rank them.
- **At n=32768** (job 2388198, 20 calls, mixed): +1.3 to +2.0 GiB from call 2 to call 20. No Float64 series was run at that size.

**What holds the memory is not identified.** Heap snapshots of the Float64 and mixed processes after their 60th call are in `job_snapshots/i5diag-2x2-wip20261129/heap/` (770 MB each, not yet analysed).

**The test.** I5 keeps its one-tile bound and fails (8.4 MB against 2.1 MB, job 2388198). It is left failing with a note pointing here.
