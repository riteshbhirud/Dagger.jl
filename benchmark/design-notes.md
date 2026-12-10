# Design notes: mixed-precision Cholesky and GEMM in Dagger

Source material for the paper's Design section. Read from branch `rb/mp-cholesky-v1` at commit 8a4a5bc9 (HEAD; `src/` and `ext/` as in a0bb4caa). The Dec 2 table and the Dec 8 measurements ran 2e98b199, which differs in the recheck path, the CUDA Float32 products and comments (flags 2, 3, 12 and the cleanup below); the results page marks each row's commit. File paths are relative to the repository root; line numbers are for HEAD.

Main files: `src/array/cholesky.jl` (Cholesky drivers, precision map, kernel wrapper, version records), `src/array/gemm_mp.jl` (GEMM driver), `src/array/mp_pool.jl` (buffer pool), `src/array/linalg.jl` (tile norms), `src/memory-spaces.jl` and `src/datadeps/remainders.jl` (the copy hook), `ext/CUDAExt.jl` and `ext/ROCExt.jl` (device kernels).

## 1. Entry points

`cholesky_mp!(A::DArray{Float64,2}; accuracy, lattice, recheck_on_factor, cast_before_transfer, shadow_cache, criterion)` at `src/array/cholesky.jl:847`. It returns `(Cholesky(A, 'L', info), pmap, (; promotions, runtime_map))`. It factors the lower triangle of `A` in place. `pmap` is the planned precision of every tile; `runtime_map` is the precision each tile was read at.

| keyword | default | controls |
|---|---|---|
| `accuracy::Float64` | required | target `u_high` passed to `precision_map` |
| `lattice` | `_mp_default_lattice(A)` (`cholesky.jl:407`) | the candidate storage types; on CUDA sm_80/sm_90 with `Core.BFloat16` it is (Float64, BFloat16, Float16), otherwise (Float64, Float32, Float16) |
| `recheck_on_factor::Bool` | `false` | re-test each demoted tile after its `trsm` (section 8) |
| `cast_before_transfer::Bool` | `true` | must be `true`; `false` throws `ArgumentError` (`_mp_check_cast_before_transfer`, `cholesky.jl:667`) |
| `shadow_cache::Bool` | `shadow_cache_default()`, i.e. `DAGGER_MP_SHADOW_CACHE == "1"` (`cholesky.jl:624`); off unless set | per-buffer version records for conversions (section 5) |
| `criterion::Symbol` | `:storage` | `:storage` or `:product`; `:product` takes the recheck path |

Dispatch (`cholesky.jl:857-871`): every call runs inside `_mp_pool_balanced` (section 6). With `recheck_on_factor` or `criterion === :product` it calls `_cholesky_mp_recheck!` (`cholesky.jl:1009`), otherwise `_cholesky_mp!` (`cholesky.jl:873`). With `shadow_cache`, the version records are cleared on every process when the call returns (`_mp_versions_clear_everywhere!`, `cholesky.jl:617`).

`gemm_mp!(C, A, B; accuracy, lattice, cast_before_transfer, shadow_cache)` at `src/array/gemm_mp.jl:35`, all `DArray{Float64,2}`, returns `(C, pmapA, pmapB)` and computes `C = A * B` (C's prior contents are not read: the first `k` step uses `beta = 0`, `gemm_mp.jl:101`). Keywords and defaults are the same as `cholesky_mp!`'s, without `recheck_on_factor` and `criterion`. It runs inside `_mp_pool_balanced` and clears version records when `shadow_cache` is on (`gemm_mp.jl:40-46`).

`cholesky_mp_static!(A; accuracy, lattice)` at `cholesky.jl:1189` is the comparison baseline: every demoted tile is converted before the factorization and the factorization runs on the stored tiles.

On by default: the pool drain after each call and the pool balance check; demotion at the producing task (no keyword turns it off). Off by default: `shadow_cache`, `recheck_on_factor`, `criterion=:product`, and the CUDA task pool (`DAGGER_CUDA_TASK_POOL`).

## 2. Precision map

Norms. `tile_frobenius_norms(A)` (`src/array/linalg.jl:47`) returns `(sqrt(sum(sq)), sqrt.(sq))` from `_tile_norms_sq(A)` (`linalg.jl:8`). `_tile_norms_sq` groups the tiles by the processor of their `Chunk` and spawns one `_tiles_norm_sq` task per processor with `ExactScope(proc)` (`linalg.jl:20-22`). That task launches each tile's reduction back to back and gathers the results once (`linalg.jl:31-34`). Tiles held by an `OSProc` get one unscoped task each (`linalg.jl:14-18`). These tasks are spawned outside any Datadeps region and fetched by the driver. GEMM calls `_tile_norms_sq` on `A` and `B` directly (`gemm_mp.jl:62`).

Rule. `precision_map(tile_norms, global_norm, u_high; lattice, NT, check_range, pin_diagonal, tile_elems)` at `cholesky.jl:189`. For each tile it sets `budget = u_high * global_norm / NT` and, for each lattice type `S`, `err = min(norm_ij, eps(S) * norm_ij + eta(S) * sqrt(tile_elems))`, where `eta(S)` is `S`'s smallest subnormal (`_mp_eta`, `cholesky.jl:141`). `S` qualifies if `err < budget` and, with `check_range` (default `true`), `norm_ij < floatmax(S)` (the overflow guard, `cholesky.jl:205-207`). The lowest qualifying type is kept; a tile with none stays Float64.

`:storage` is this rule, applied before the factorization. Cholesky passes `u_high = accuracy` and `tile_elems = mb * nb` (`cholesky.jl:891`); GEMM passes `u_high = accuracy / 2` for each operand, `pin_diagonal=false`, and `NT = max(Amt, Ant, Bnt)` (`gemm_mp.jl:59-66`).

`:product` is applied after each `trsm` to the factored tile, in `_cholesky_mp_recheck!` (`cholesky.jl:1077-1079`): `||L_mk||_F < accuracy * ||A||_F / (NT * (eps(S)/2 + sqrt(min_bs) * eps_C(S)/2) * ||L||_F)`, with `||L||_F = sqrt(tr A)` (`cholesky.jl:1038-1040`). `eps_C(S)` is TF32's for TF32 tiles and Float32's for all others (`_mp_compute_eps`, `cholesky.jl:1007`). The planned map from the `:storage` rule still decides which tiles are candidates (section 8).

Diagonal pinning: with `pin_diagonal=true` (Cholesky's default) tiles with `i == j` are Float64 and the grid must be square (`cholesky.jl:194, 201`). GEMM passes `false`.

`NT` defaults to the number of tile rows (`cholesky.jl:191`). Cholesky uses the default. With it, each tile's rounding error is below `u_high * ||A||_F / NT`, so the `NT^2` tiles sum to at most `u_high * ||A||_F` in Frobenius norm (docstring, `cholesky.jl:171-173`).

Order in the lattice: `_mp_key(T) = (eps(T), -sizeof(storage(T)))` (`cholesky.jl:148`). The types are sorted by it, highest precision first (`cholesky.jl:197`), and the loop overwrites `T` with every type that qualifies, so the last one, the lowest precision, is kept. At equal `eps` the wider storage ranks higher, which puts TF32 (eps 2^-10, Float32 storage) above Float16 (eps 2^-10, 2 bytes). The full order is Float64 > Float32 > TF32 > Float16 > BFloat16. `_mp_higher(A, B)` (`cholesky.jl:415`) uses the same key.

GPU default lattice: `Dagger._mp_default_lattice(::CuArrayDeviceProc)` (`ext/CUDAExt.jl:1261`) returns (Float64, BFloat16, Float16) when the device's compute capability is exactly 8.0 or 9.0 and `Core.BFloat16` exists, and (Float64, Float32, Float16) otherwise. The code comment (`CUDAExt.jl:1254-1259`) gives the reason for excluding Float32: on A100 and H100, FP64 runs on tensor cores and Float32 GEMM on CUDA cores at the same peak, so a Float32 tile is slower than a Float64 one, and Float32 tiles caused the accuracy misses recorded in `benchmark/review.md` (S1/S3). CPU and other backends use `(Float64, Float32, Float16)` (`cholesky.jl:406`). TF32 is never in a default lattice.

## 3. Task graph

### Cholesky, `_cholesky_mp!` (`cholesky.jl:873-953`)

Before the region, the driver computes `pmap` and allocates one shadow per demoted tile `(m, k)`, `m > k`, at its planned storage type. The allocation runs outside the task graph, in one `remotecall` per worker holding tiles (`_mp_alloc_shadows`, `cholesky.jl:676`; buffers from the pool, `_mp_pool_shadow`, `cholesky.jl:694`). The shadows are `Chunk`s, tracked by Datadeps like any argument.

Spawns in the region (`spawn_datadeps`, `cholesky.jl:911`), for each `k`:

| task | function | annotations |
|---|---|---|
| diagonal factor | `potrf_checked!` (`cholesky.jl:4`) | `InOut(A[k,k])`, `Out(info)` |
| panel, demoted tile | `trsm_demote!` (`cholesky.jl:746`) | `In(A[k,k])`, `InOut(A[m,k])`, `Out(shadow[m,k])` |
| panel, Float64 tile | `BLAS.trsm!` | `In(A[k,k])`, `InOut(A[m,k])` |
| diagonal update, Float64 input | `BLAS.syrk!` | `In(A[n,k])`, `InOut(A[n,n])` |
| diagonal update, demoted input | `mp_syrk_task!` (`cholesky.jl:379`) | `In(shadow[n,k])`, `InOut(A[n,n])`, plus the planned type as a value |
| off-diagonal update, both inputs Float64 | `BLAS.gemm!` | `In(A[m,k])`, `In(A[n,k])`, `InOut(A[m,n])` |
| off-diagonal update, any input demoted | `mp_gemm_task!` (`cholesky.jl:358`) | `In(a)`, `In(b)`, `InOut(A[m,n])`, plus both planned types, `shadow_cache`, and `fits16` as values |

The low-precision copy is written by the task that runs the panel `trsm`: `trsm_demote!` runs `BLAS.trsm!` on the Float64 tile (through `move(task_processor(), ...)`, so device tiles use device BLAS), then `S .= B` into the shadow, in the same task (`cholesky.jl:746-751`). The conversion therefore runs on the processor that produced the Float64 tile, and only the shadow is an input to later tasks.

Which version a consumer reads is decided by the driver, not at run time: `src(m, k)` (`cholesky.jl:907-908`) returns the shadow and its planned type for a demoted tile and the Float64 tile otherwise, and that chunk is the task's `In` argument. Every `potrf`, every `InOut` target and the returned factor are Float64.

Placement: no scope is set on the Cholesky tasks. The demotion is not a separate task, so it runs wherever the scheduler places the `trsm`.

Panel `k` for one demoted tile `(m, k)` and one Float64 tile `(m', k)`:

```
             A[k,k] (F64)
                 |
        potrf_checked!   InOut A[k,k]
           /                     \
 trsm_demote!                     BLAS.trsm!
 In A[k,k], InOut A[m,k],         In A[k,k], InOut A[m',k]
 Out S[m,k] (BF16/F16)
       |                                  |
       S[m,k] -- In --> mp_gemm_task! <-- In -- A[m',k]
                         InOut A[m,m'] (F64)
       S[m,k] -- In --> mp_syrk_task!  InOut A[m,m] (F64)
```

### GEMM, `_gemm_mp!` (`gemm_mp.jl:49-115`)

The driver computes `pmapA` and `pmapB`, allocates one shadow per demoted tile of `A` and of `B` (`gemm_mp.jl:71-77`), and groups the demotions by the processor of the source tile's `Chunk` (`gemm_mp.jl:82-85`).

| task | function | annotations |
|---|---|---|
| demotion, one per source processor | `_mp_demote_all!` (`gemm_mp.jl:127`) | `Out(shadow_i)`, `In(source_i)` for every tile in the group; scope `_mp_source_scope(proc)` |
| update, both inputs Float64 | `matmatmul!` | `InOut(C[m,n])`, `In(A[m,k])`, `In(B[k,n])` |
| update, any input demoted | `mp_gemm_task!` | `In(a)`, `In(b)`, `InOut(C[m,n])`, planned types, `shadow_cache`, `fits16` |

The low-precision copy is written by the demotion task, before any update that reads it (Datadeps orders the reads after the `Out`). The demotions are pinned: `_mp_source_scope(proc)` (`gemm_mp.jl:120-125`) is the union of `ExactScope`s of the processors in the memory space of the source tile's processor, constrained by the caller's scope; when the caller's scope excludes that space, the caller's scope is used alone. The comment at `gemm_mp.jl:89-92` gives the reason: the demotions are the region's first tasks, so Datadeps has no location for their arguments and would place them by rotation.

Update order: diagonals of C (`m = mod(n - 1 + d, Cmt) + 1`), each C tile's `k` loop in order (`gemm_mp.jl:98-111`), as in `gemm_dagger!`. Consumers read the shadow when the tile is demoted and the original otherwise (`srcA`, `srcB`, `gemm_mp.jl:78-79`).

## 4. Kernel wrapper

`mp_gemm_task!(transA, transB, alpha, A, B, beta, C, pa, pb, cache=false, fits16=true)` (`cholesky.jl:358-372`) and `mp_syrk_task!` (`cholesky.jl:379-390`):

1. `Tin = _mp_kernel_inputs(_mp_kernel_table(A), pa, pb, fits16)` (`cholesky.jl:320-328`). The pair is used as is when the backend's table has it. A mixed 16-bit pair whose larger tile norm is not below `floatmax(Float16)/4` (`_mp_fits16`, `cholesky.jl:319`) goes to Float32. Otherwise both inputs go to `_mp_higher(pa, pb)` if the table has that pair, else to Float64.
2. Each input not already stored as `storage(Tin)` is converted into a scratch buffer: from the pool (`_mp_pool_convert`, `cholesky.jl:476`) or, with `cache=true`, through the version records (`_mp_versioned_read`, `cholesky.jl:527`) (`_mp_scratch`, `cholesky.jl:333`).
3. The kernel (`mp_gemm!` / `mp_syrk!`) updates `C` at `C`'s own type; then `_mp_note_write!(C)` marks other versions of `C` stale.
4. In `finally`, scratch buffers go back to the pool unless they are retained version copies (`_mp_unscratch!`, `cholesky.jl:335-340`).

`A` and `B` are not modified; `C` is the only output.

Supported combinations:

| backend | table (`_mp_kernel_table`) | kernels |
|---|---|---|
| CPU and backends without a table | `_MP_KERNEL_TABLE_DEFAULT`, `cholesky.jl:307-310`: (F64,F64) `:gemm64`; (F32,F32) `:gemm32`; (TF32,TF32) `:gemm32_tf32`; (F16,F16) and (BF16,BF16) `:gemm16_acc32` | generic `mp_gemm!` (`cholesky.jl:632`): compute type `_mp_compute_type(_mp_higher(...))`, which is Float32 for 2-byte types (`cholesky.jl:225`); TF32 inputs are rounded to 10 mantissa bits (`_mp_tf32_round`, `cholesky.jl:231`); the product is accumulated into C (`_mp_accumulate!`, `cholesky.jl:628`). `mp_syrk!` (`cholesky.jl:260`) uses host `BLAS.syrk!` for `Matrix`, else a full product, then `_mp_tri_update!` writes one triangle (`cholesky.jl:247`) |
| CUDA | `_MP_CUDA_KERNELS`, `ext/CUDAExt.jl:1275-1279`: (F64,F64) `:dgemm`; (F32,F32) `:sgemm`; (TF32,TF32) `:sgemm_tf32`; (F16,F16) `:gemmEx_f16_acc32`; (BF16,BF16) `:gemmEx_bf16_acc32` | `mp_gemm!` (`CUDAExt.jl:1330-1356`), `mp_syrk!` (`CUDAExt.jl:1377-1392`); section 7 |
| ROCm | none (default table) | `mp_gemm!` and `mp_syrk!` for 16-bit inputs use `rocblas_gemm_ex_64` with Float32 output (`ext/ROCExt.jl:1150-1197`); other types `invoke` the generic methods |

Promotion and demotion in the update: the lower input of a mixed pair is converted up to the pair's kernel type in scratch. `C` is never demoted: it is Float64 in both drivers' dynamic paths. 16-bit and TF32 products are computed into a Float32 buffer and accumulated into the Float64 target.

Scratch buffers for input conversions come from the pool (section 6). The Float32 product buffer `P` in the CUDA and ROCm kernels is allocated per call (`CuMatrix{Float32}(undef, ...)`, `CUDAExt.jl:1351, 1385`; `ROCMatrix{Float32}`, `ROCExt.jl:1179, 1192`), not from the pool.

Datadeps contract: each wrapper task declares its target `InOut` and its inputs `In`; it writes only the target (in place, at its type) and returns after the kernels are enqueued, as other Datadeps tasks do. Writes to the target are recorded with `_mp_note_write!`. Datadeps copies into an existing replica are recorded by the hook `datadeps_copied_into!(to)` (`src/memory-spaces.jl:182`), which calls `_mp_note_write!`. It is called by the generic `move!` (`memory-spaces.jl:192`) and the three write paths of the remainder `move!` (`src/datadeps/remainders.jl:577, 588, 629`).

## 5. Version records (`shadow_cache=true`)

Data structure (`cholesky.jl:484-498`): `_MPVersions` per buffer, with a lock, the buffer's own element type (`native`), a tile-wide `counter`, `written` (the version of the latest write), and `entries::Dict{DataType,_MPEntry}`. Each entry holds a buffer (or `nothing`) and a version. The records live in a process-wide `IdDict` keyed by buffer identity (`_MP_VERSIONS`), guarded by `_MP_VERSIONS_LOCK`, with retained bytes per memory space in `_MP_VERSIONS_BYTES`.

Stale: `_mp_note_write!(X)` (`cholesky.jl:592-600`) increments `counter`, sets `written = counter` and the native entry's version to `written`; every other entry then has a version below `written`. It is called by `mp_gemm_task!`, `mp_syrk_task!`, `trsm_demote!` (on both the tile and the shadow), `mp_demote_recheck!` (on the chosen shadow), and `datadeps_copied_into!`. It returns immediately when no record exists on the process (`_MP_NRECORDS[] == 0`).

Read (`_mp_versioned_read(S, X)`, `cholesky.jl:527-561`): returns `X` when it is already type `S`. Otherwise, under the record's lock, it returns the `S` entry's buffer when that entry's version is at least `written` (a hit). If the entry is stale, it refreshes the existing buffer in place from the newest current entry (`_mp_newest`, `cholesky.jl:565`; the native buffer when current). If there is no entry, it converts into a pool buffer and retains it when the memory space's retained bytes stay within `_mp_cache_budget` (host: min(total/4, free); CUDA: min(device total/4, free), `CUDAExt.jl:1294`; other device backends: 0). A conversion that does not fit is used as scratch and released by the task.

Locking (comment at `cholesky.jl:437-448`): readers hold the record's lock, so concurrent readers of one buffer serialize on a stale or missing entry. Writers take no lock on the record; the code relies on Datadeps running a writer of a buffer only after all earlier readers and writers of it have finished and before any later one starts. Creating or finding a record takes the registry lock.

Lifetime: records and retained copies are cleared and the copies returned to the pool when the call returns, on every process (`_mp_versions_clear!`, `cholesky.jl:605`). Test hooks: `MP_VERSION_CHECK[]` re-converts on every hit and counts differences in `MP_VERSION_MISMATCHES`; counters `MP_CONVERSIONS`, `MP_CACHE_HITS`, `MP_STALE_REFRESHES` (`cholesky.jl:463-467`).

## 6. Buffer pool (`src/array/mp_pool.jl`)

One pool per process, keyed by `_MPPoolKey(memory space, element type, dims)` (`mp_pool.jl:24-28`), with free lists per key (oldest first), an in-use `IdDict`, and idle bytes per memory space, all under `_MP_POOL_LOCK`.

`mp_acquire(T, like, dims=size(like))` (`mp_pool.jl:84-112`) takes the first free buffer of the key or allocates one with `_mp_pool_alloc` (`similar`; on CUDA, on the device of `like`, `CUDAExt.jl:1285`), records it as in use, and counts reuses and allocations. `mp_release!(buf)` (`mp_pool.jl:127-157`) moves it from in use to the end of its key's free list and adds its bytes to the space's idle bytes.

Growth and shrink: a released buffer is kept while the space's idle bytes stay at or below the watermark `_mp_pool_watermark`: a quarter of free host memory, capped by the job's cgroup limits (`_mp_host_free`, `mp_pool.jl:46-65, 71`), or a quarter of the device's free memory on CUDA (`CUDAExt.jl:1287`), or 0 for other array types (`mp_pool.jl:70`). Above it, free buffers of that space are released one at a time (`mp_pool.jl:142-152`): the first non-empty free list of that space in `Dict` iteration order, oldest buffer of that list first. Released buffers go to `_mp_cache_free!`: on CUDA, a synchronize of Dagger's stream for the device and `unsafe_free!` (`CUDAExt.jl:1296-1303`); on the host and other backends, nothing (left to the GC). When a call returns, every free buffer is released (`mp_pool_drain!`, `mp_pool.jl:253-261`) on every process unless `DAGGER_MP_POOL_KEEP=1`.

In-use assertion: `mp_acquire` errors if a buffer from the free list or a new allocation is already marked in use (`mp_pool.jl:91, 106`); `mp_release!` errors on a buffer that is not in use (`mp_pool.jl:131`). `_mp_pool_balanced(f)` (`mp_pool.jl:234-250`) records the in-use count on every process before the call and errors if it differs after the call, on both the normal and the error path (on the error path the leak is reported with the original error named).

## 7. GPU path (CUDA)

`Dagger.mp_gemm!` for `StridedCuMatrix` (`ext/CUDAExt.jl:1330-1356`): both inputs are converted to `Th = _mp_higher(TA, TB)` (a no-op when the wrapper already converted them). For `Th === Float64` it calls `CUBLAS.gemm!` into a Float64 `C`, or `CUBLAS.gemm` and accumulates into a lower-type `C`. Otherwise it allocates a Float32 `P` and calls `_mp_gemm_explicit!` (`CUDAExt.jl:1313-1328`), which calls `cublasGemmEx` with an explicit compute type: `CUBLAS_COMPUTE_32F` for Float16 or BFloat16 inputs (16-bit GEMM, Float32 accumulation), `CUBLAS_COMPUTE_32F_FAST_TF32` for TF32 tiles, and `CUBLAS_COMPUTE_32F_PEDANTIC` for Float32 tiles. The compute type therefore does not depend on the calling task's math mode (cuBLAS.jl's `gemmEx!` would take it from `gemmExComputeType`, `cuBLAS/src/wrappers.jl:1178-1253`, cuBLAS.jl 6.4.2). `P` is then accumulated into `C`.

`Dagger.mp_syrk!` (`CUDAExt.jl:1377-1392`): Float64 calls `CUBLAS.syrk!`. Other inputs compute the full product `op(A) op(A)'` into a per-call Float32 `P` through `_mp_gemm_explicit!` (cuBLAS has no 16-bit syrk, and `cublasSsyrk` takes the handle's math mode), with the same compute types as `mp_gemm!`. The result goes into one triangle of the Float64 `C` through `_mp_tri_update!`. Before a0bb4caa, Float32 and TF32 inputs called `CUBLAS.syrk!`, which ignored the TF32 request.

`trsm`: in the dynamic paths `trsm` is always Float64 (`BLAS.trsm!` through `move`, `cholesky.jl:747, 753`, which maps to cuBLAS for device tiles); the low-precision copy is made after it. `Dagger.mp_trsm!` (`CUDAExt.jl:1360-1375`) is used only by `cholesky_mp_static!`: it solves in `_mp_compute_type(TB)` (Float32 for 16-bit tiles) with cuBLAS `trsm!` and writes back into the tile's type. It is the one kernel that still sets TF32 through the task's math mode (`_mp_with_tf32`, `CUDAExt.jl:1243-1252`).

CUDA task pool (`CUDAExt.jl:777-898`), enabled by `DAGGER_CUDA_TASK_POOL=1` on Julia 1.11 and later (`CUDAExt.jl:1212-1213`): each device gets `DAGGER_CUDA_TASK_POOL_SIZE` (default 4) long-lived worker tasks (`_device_pool`, `CUDAExt.jl:844`). `Dagger.execute!` for a `CuArrayDeviceProc` (`CUDAExt.jl:869`) hands the kernel to an idle worker, which runs it under the caller's dynamic scope; with no idle worker it uses a fresh `Threads.@spawn` task, as without the pool. The comment (`CUDAExt.jl:779-785`) gives the reason: cuBLAS/cuSOLVER handles are task-local, a fresh task's handle is returned to CUDA.jl's cache only when the task is finalized, and with more than 32 active handles each request runs `GC.gc(false)`. The pool keeps handles on the workers. Hits and misses are counted in `TASK_POOL_HITS` / `TASK_POOL_MISSES`.

## 8. Recheck (`recheck_on_factor=true` or `criterion=:product`)

`_cholesky_mp_recheck!` (`cholesky.jl:1009-1169`). Before the first region, each tile planned below Float64 becomes a candidate tile with a list of candidate types: every non-Float64 lattice type from the lowest up to its planned type (`cholesky.jl:1045-1051`). The driver allocates one shadow per candidate type and a one-byte selector per tile (`_MPSel`, `_mp_alloc_sel`, `cholesky.jl:959`), all outside the task graph (`cholesky.jl:1054-1069`). It also computes `||L||_F = sqrt(tr A)` from the diagonal tiles (`cholesky.jl:1038-1040`); a non-positive trace makes every tile Float64.

The factorization runs as one Datadeps region per panel (`cholesky.jl:1104-1146`), because the recheck decides a tile's type when its `trsm` runs and Datadeps fixes a task's arguments when it is spawned. Region `k` holds the updates that read panel `k-1` and panel `k`'s `potrf` and `trsm` tasks. For a candidate tile, `trsm_demote_recheck!` (`cholesky.jl:752-756`) runs the Float64 `trsm`, records the write to the tile (`_mp_note_write!`), and calls `mp_demote_recheck!` (`cholesky.jl:970-984`), which computes `norm(L_mk)` and stores the tile into the first candidate (lowest precision first) whose bound it meets (the `:storage` or `:product` bound, `cholesky.jl:1077-1079`) and whose `floatmax` it is below. It writes the candidate's index into the selector, or 0 when none passes. Annotations: `In(A[k,k])`, `InOut(A[m,k])`, `Out(sel)`, `Out(s1)`, `Out(s2)`, `Out(s3)`; the task is scoped to the tile's memory space (`_mp_source_scope`), where its shadows are (`cholesky.jl:1133-1135`).

After region `k` the driver fetches panel `k`'s selectors into `chosen` (`cholesky.jl:1141-1145`). A tile is promoted at run time when its selector points to a higher type than the plan, or to 0 (Float64). The updates of panel `k` are spawned in region `k+1`, and `pick(m, k)` (`cholesky.jl:1098-1101`) gives each one the version that was chosen: the chosen shadow and its type, or the Float64 tile. An update with both inputs Float64 calls `BLAS.syrk!` / `BLAS.gemm!`; otherwise `mp_syrk_task!` / `mp_gemm_task!` (`cholesky.jl:1108-1125`). So only the chosen version of a rechecked tile is an argument of a consumer and moves between memory spaces; the other candidate shadows stay where they were allocated. The cost is one region barrier per panel. The driver builds `runtime_map` and counts `promotions` from `chosen` (`cholesky.jl:1149-1153`); the test hook `MP_RECHECK_LOG[]` records, per tile, its original, shadows, candidate types and choice (`cholesky.jl:1154`). `mp_syrk_recheck!`, `mp_gemm_recheck!` and `_mp_pick` (`cholesky.jl:964-1000`) are no longer called by the driver.

## 9. Outside Datadeps

Taking the step-two boundary as the line between what Datadeps tracks (task arguments, their annotations and their replicas) and the state this work keeps beside it, starting with Step 2's version records. Each item below runs outside a Datadeps region or outside Datadeps' dependency tracking.

| item | where | reason given in the code |
|---|---|---|
| tile norms | `_tile_norms_sq`, eager tasks fetched by the driver (`linalg.jl:8-28`) | the map must exist before the graph is built; one task per processor (`linalg.jl:1-7`) |
| precision map and decision matrix | `precision_map` on the driver | planned types are passed to tasks as plain values, "nothing is fetched remotely" (`cholesky.jl:893-895`) |
| trace of A (recheck) | eager `@spawn _mp_trace` and `fetch` (`cholesky.jl:1038`) | needed for the bound before the graph |
| shadow and selector allocation | `_mp_alloc_shadows`, one `remotecall` per worker (`cholesky.jl:676-687`) | "outside the task graph", "no allocation tasks in the graph" (`cholesky.jl:672-675, 1052-1053`); the results are `Chunk`s, which Datadeps then tracks |
| shadow release | `_mp_release_shadows!` after the region, also on a throw from a synchronous region (`cholesky.jl:706-733`) | the buffers are pool buffers; the region has finished every task (`cholesky.jl:700-705, 716-719`) |
| selector read (recheck) | `fetch(sel)` after each panel's region (`cholesky.jl:1141-1145`) | builds `runtime_map` |
| version records | process-local registry (`cholesky.jl:495`); invalidated by the wrappers and by `datadeps_copied_into!` | Datadeps tracks a buffer's location and its writers, not other-type copies of it; the hook (`memory-spaces.jl:177-182`) is the only change in Datadeps' copy code, and the scheduler files are unchanged (`benchmark/blockers.md`) |
| buffer pool | `mp_acquire` / `mp_release!` inside tasks; drain and balance check after the call (`mp_pool.jl`) | reuse of scratch buffers within a call; ordering on a GPU comes from the single per-device stream (`mp_pool.jl:15-19`) |
| CUDA task pool | `Dagger.execute!` (`CUDAExt.jl:869`) | handle reuse (section 7) |
| static layout's conversions | separate regions before and after the factorization (`cholesky.jl:1217-1221, 1257-1261`) | baseline only |

## 10. Environment variables and keywords

Library environment variables:
- `DAGGER_MP_SHADOW_CACHE=1`: default `shadow_cache=true` for `cholesky_mp!` and `gemm_mp!` (`cholesky.jl:624`).
- `DAGGER_MP_POOL_KEEP=1`: keep free pool buffers across calls instead of draining them (`mp_pool.jl:227`).
- `DAGGER_CUDA_TASK_POOL=1`: per-device CUDA task pool, Julia 1.11+ (`CUDAExt.jl:1212`; the same variable in `ROCExt.jl:1106`).
- `DAGGER_CUDA_TASK_POOL_SIZE` (default 4): workers per device (`CUDAExt.jl:1213`, `ROCExt.jl:1107`).

Library globals (set from Julia, not the environment):
- `Dagger.MP_VERSION_CHECK[]`: re-convert on every version hit and count mismatches.
- `Dagger.MP_CACHE_BUDGET_OVERRIDE[]`: fixed retained-copy budget in bytes when >= 0.
- `Dagger.MP_POOL_WATERMARK_OVERRIDE[]`: fixed pool watermark in bytes when >= 0.
- `Dagger.MP_READ_LOG[]`: when a vector, records `(tag, i, j, T)` for each update input spawned.
- `Dagger.DATADEPS_LOCALITY_BIAS[]` (default 0.5): Datadeps locality weight; the GEMM benchmarks set it for the `_bias` variants.
- `Dagger.DATADEPS_SYNC[]`: synchronous regions by default; decides whether shadows are released after a region that throws.

Keywords:
- `cholesky_mp!`: `accuracy` (required), `lattice`, `recheck_on_factor=false`, `cast_before_transfer=true`, `shadow_cache=shadow_cache_default()`, `criterion=:storage`.
- `gemm_mp!`: `accuracy` (required), `lattice`, `cast_before_transfer=true`, `shadow_cache=shadow_cache_default()`.
- `cholesky_mp_static!`: `accuracy` (required), `lattice`.
- `precision_map`: `lattice=(Float64, Float32, Float16)`, `NT=size(tile_norms, 1)`, `check_range=true`, `pin_diagonal=true`, `tile_elems=0`.

Benchmark and job-script environment variables (`benchmark/`):
- `DAGGER_MP_NS`, `DAGGER_MP_TILES`, `DAGGER_MP_ACCS`: grid of sizes, tile sizes and accuracy targets (`jobA_cholesky.jl`, `jobB_gemm.jl`).
- `DAGGER_MP_LATTICE`: lattice from f64, f32, tf32, bf16, f16.
- `DAGGER_MP_VARIANTS`: variants to run (f64, f32, mp, mp_f64, mp_product, mp_recheck, static, mp_cache, `_bias` forms, f64_emulated).
- `DAGGER_MP_PASS`: label written into every row.
- `DAGGER_MP_REPS`: timed runs per row (median reported).
- `DAGGER_MP_PROFILE`: GPU busy time per row in a final pass.
- `DAGGER_MP_NGPU`: number of GPUs for `jobB_gemm.jl`.
- `DAGGER_MP_TRACE=1`: per-row task and copy trace (`jobB_gemm.jl`).
- `DAGGER_MP_LOCALITY_BIAS` (default 0.75): bias for `_bias` variants.
- `DAGGER_MP_PASSES`: passes run by `jobB_gemm.sbatch`.
- `DAGGER_MP_COMMIT`, `DAGGER_MP_REPO`, `DAGGER_MP_WT`, `DAGGER_MP_ENV`, `DAGGER_MP_SCRIPTS`: commit under test, repository, worktree, Julia environment, snapshot of driver scripts (job scripts).
- `DAGGER_MP_JULIA`, `DAGGER_MP_THREADS`, `DAGGER_MP_OUT`, `DAGGER_MP_PLOTS_ENV`: Julia binary, thread count, output path, plotting environment.
- `DAGGER_MP_JULIA_CPU_TARGET`: `-C` target for the test matrix on Sapphire Rapids hosts (`gpu_validate.sbatch`).
- `DAGGER_MP_DRYRUN=1`: shell logic only at small sizes (`gpu_validate.sbatch`).
- `DAGGER_MP_MEM_TILE256=1`: adds the 256-tile memory run (`gpu_validate.sbatch`).
- `DAGGER_MP_NSYS`, `DAGGER_MP_NCU`: profiler binaries.
- `DAGGER_MP_DEVICE`, `DAGGER_MP_GPU`, `DAGGER_MP_WORKERS`: device kind, device index, extra Distributed workers (`mp_cholesky.jl`).
- `DAGGER_MP_N`, `DAGGER_MP_TILE`, `DAGGER_MP_ACC`: single-run size, tile and accuracy (older single-run scripts).
- `DAGGER_MP_PLACE`, `DAGGER_MP_ACCT_REPS`: tile placement and logged runs per row (`mp_multigpu.jl`).
- `DAGGER_MP_RESIDUAL`, `DAGGER_MP_RESIDUAL_MAX_N`: residual computation and its size limit (`mp_multigpu.jl`, `mp_cholesky.jl`).
- `DAGGER_MP_CHECK`: check in `mp_overhead_floor.jl`.
- `DAGGER_I5_SERIES`, `DAGGER_I5_CALLS`, `DAGGER_I5_SNAPDIR`: series, call count and heap-snapshot directory (`mp_gpu_i5_diag.jl`).
- `TABLE_NS`, `TABLE_TILES`, `TABLE_ACCS`, `TABLE_VARIANTS`: grid subset for `table_cholesky.sbatch`.
- `PROFILE_N`, `PROFILE_TILE`, `PROFILE_ACC`: size, tile and accuracy for `profile_h100.sbatch`.
- `DAGGER_TEST_FILES`: subset of test files for `run_test_matrix.jl`.

## Items to flag

Status at HEAD: flags 2, 3 and 12 are fixed in their own commits; flags 1, 4, 5, 6, 8, 9, 10 and 11 are fixed or documented in a0bb4caa; 7 and 13 are kept as documented limitations.

1. Fixed (a0bb4caa). The pool comment said the balance check is not run when the call throws; it now says the check also runs then (`src/array/mp_pool.jl:193-198`, `_mp_pool_balanced`, `mp_pool.jl:234`).
2. Fixed (f19df0d8). An `if dyn(m, k)` inside the `else` branch of `if dyn(m, k)` could not be true; the unreachable `mp_demote_recheck!` spawn was removed.
3. Fixed (e267a919). The recheck consumers used to take the Float64 tile, the selector and every candidate shadow as `In` arguments, so Datadeps moved all of them whichever one was read. The recheck path now runs one region per panel and passes each consumer only the chosen version (section 8). The docstring states what moves (`cholesky.jl:817-825`). Test: `test/array/linalg/cholesky_mp.jl:195`, "recheck: only the chosen version of a tile moves" (2 workers): every cross-space copy of a first-panel tile is its chosen version, at that type's size; on the pre-fix code it fails 26 checks.
4. Fixed (a0bb4caa). `trsm_demote_recheck!` now records the write to the Float64 tile (`cholesky.jl:754`) as well as the chosen shadow (`cholesky.jl:977`).
5. Documented (a0bb4caa). Pool shrink (`mp_pool.jl:142-152`) frees the free lists in `Dict` iteration order, oldest buffer of each list first; the docstring (`mp_pool.jl:121-124`) and header (`mp_pool.jl:7-11`) now say so.
6. Documented (a0bb4caa). The CUDA and ROCm kernels allocate the Float32 product `P` per call outside the pool (`CUDAExt.jl:1351, 1385`; `ROCExt.jl:1179, 1192`); comments now say so.
7. Limitation. ROCm has no `_mp_pool_watermark`, `_mp_cache_budget` or `_mp_cache_free!` methods: the watermark is 0, so a released buffer is freed at once (no reuse), no copies are retained under `shadow_cache`, and freed buffers are left to the GC.
8. Fixed (a0bb4caa). `benchmark/README-mp.md` now describes the `rocblas_gemm_ex_64` path for 16-bit GEMM and syrk (`ext/ROCExt.jl:1150-1197`).
9. Fixed (a0bb4caa). `cholesky_mp_static!`'s docstring gives the 3-tuple return value (`cholesky.jl:1172-1173`, returned at `cholesky.jl:1270`).
10. Documented (a0bb4caa). The CUDA default lattice tests for capability exactly 8.0 or 9.0 (`CUDAExt.jl:1264`); other devices with FP64 tensor cores fall back to (Float64, Float32, Float16). The `cholesky_mp!` docstring now says so (`cholesky.jl:784-786`).
11. Documented (a0bb4caa). With `DATADEPS_SYNC[] == false`, a region that throws keeps its shadows in use (`cholesky.jl:731`), and `_mp_pool_balanced` then reports a pool leak naming the original error instead of rethrowing it; the comment in `_mp_with_shadows` (`cholesky.jl:716-723`) says so.
12. Fixed (e87acbf5). Float32 and TF32 products used cuBLAS.jl's `gemmEx!` / `syrk!`, whose compute type follows the calling task's math mode. They now go through `_mp_gemm_explicit!` with an explicit compute type (section 7). Test: `test/array/linalg/cholesky_mp_gpu.jl`, "Float32 products ignore the task's math mode": under `FAST_MATH` with TensorFloat32 the Float32 GEMM and syrk results are bit-identical to default math mode (fails on the pre-fix code, passes on a0bb4caa, job 2846862).
13. Limitation. The retained idle tiles reported in `benchmark/i5-note.md` are held through `Sch.ERRORMONITOR_TRACKED` tasks and the CUDA task pool's workers (`CUDAExt.jl:825-842`, stack frames of the last kernel). The I5 GPU test still fails on HEAD.
