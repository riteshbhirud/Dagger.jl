# Design notes: mixed-precision Cholesky and GEMM in Dagger

Source material for the paper's Design section. Read from branch `rb/mp-cholesky-v1` at commit 464bcf9e (the same `src/` and `ext/` as 2e98b199, the code the Dec 2 results used). File paths are relative to the repository root; line numbers are for that commit.

Main files: `src/array/cholesky.jl` (Cholesky drivers, precision map, kernel wrapper, version records), `src/array/gemm_mp.jl` (GEMM driver), `src/array/mp_pool.jl` (buffer pool), `src/array/linalg.jl` (tile norms), `src/memory-spaces.jl` and `src/datadeps/remainders.jl` (the copy hook), `ext/CUDAExt.jl` and `ext/ROCExt.jl` (device kernels).

## 1. Entry points

`cholesky_mp!(A::DArray{Float64,2}; accuracy, lattice, recheck_on_factor, cast_before_transfer, shadow_cache, criterion)` at `src/array/cholesky.jl:827`. It returns `(Cholesky(A, 'L', info), pmap, (; promotions, runtime_map))`. It factors the lower triangle of `A` in place. `pmap` is the planned precision of every tile; `runtime_map` is the precision each tile was read at.

| keyword | default | controls |
|---|---|---|
| `accuracy::Float64` | required | target `u_high` passed to `precision_map` |
| `lattice` | `_mp_default_lattice(A)` (`cholesky.jl:403`) | the candidate storage types; on CUDA sm_80/sm_90 with `Core.BFloat16` it is (Float64, BFloat16, Float16), otherwise (Float64, Float32, Float16) |
| `recheck_on_factor::Bool` | `false` | re-test each demoted tile after its `trsm` (section 8) |
| `cast_before_transfer::Bool` | `true` | must be `true`; `false` throws `ArgumentError` (`_mp_check_cast_before_transfer`, `cholesky.jl:663`) |
| `shadow_cache::Bool` | `shadow_cache_default()`, i.e. `DAGGER_MP_SHADOW_CACHE == "1"` (`cholesky.jl:620`); off unless set | per-buffer version records for conversions (section 5) |
| `criterion::Symbol` | `:storage` | `:storage` or `:product`; `:product` takes the recheck path |

Dispatch (`cholesky.jl:837-851`): every call runs inside `_mp_pool_balanced` (section 6). With `recheck_on_factor` or `criterion === :product` it calls `_cholesky_mp_recheck!` (`cholesky.jl:989`), otherwise `_cholesky_mp!` (`cholesky.jl:853`). With `shadow_cache`, the version records are cleared on every process when the call returns (`_mp_versions_clear_everywhere!`, `cholesky.jl:613`).

`gemm_mp!(C, A, B; accuracy, lattice, cast_before_transfer, shadow_cache)` at `src/array/gemm_mp.jl:35`, all `DArray{Float64,2}`, returns `(C, pmapA, pmapB)` and computes `C = A * B` (C's prior contents are not read: the first `k` step uses `beta = 0`, `gemm_mp.jl:101`). Keywords and defaults are the same as `cholesky_mp!`'s, without `recheck_on_factor` and `criterion`. It runs inside `_mp_pool_balanced` and clears version records when `shadow_cache` is on (`gemm_mp.jl:40-46`).

`cholesky_mp_static!(A; accuracy, lattice)` at `cholesky.jl:1147` is the comparison baseline: every demoted tile is converted before the factorization and the factorization runs on the stored tiles.

On by default: the pool drain after each call and the pool balance check; demotion at the producing task (no keyword turns it off). Off by default: `shadow_cache`, `recheck_on_factor`, `criterion=:product`, and the CUDA task pool (`DAGGER_CUDA_TASK_POOL`).

## 2. Precision map

Norms. `tile_frobenius_norms(A)` (`src/array/linalg.jl:47`) returns `(sqrt(sum(sq)), sqrt.(sq))` from `_tile_norms_sq(A)` (`linalg.jl:8`). `_tile_norms_sq` groups the tiles by the processor of their `Chunk` and spawns one `_tiles_norm_sq` task per processor with `ExactScope(proc)` (`linalg.jl:20-22`). That task launches each tile's reduction back to back and gathers the results once (`linalg.jl:31-34`). Tiles held by an `OSProc` get one unscoped task each (`linalg.jl:14-18`). These tasks are spawned outside any Datadeps region and fetched by the driver. GEMM calls `_tile_norms_sq` on `A` and `B` directly (`gemm_mp.jl:62`).

Rule. `precision_map(tile_norms, global_norm, u_high; lattice, NT, check_range, pin_diagonal, tile_elems)` at `cholesky.jl:189`. For each tile it sets `budget = u_high * global_norm / NT` and, for each lattice type `S`, `err = min(norm_ij, eps(S) * norm_ij + eta(S) * sqrt(tile_elems))`, where `eta(S)` is `S`'s smallest subnormal (`_mp_eta`, `cholesky.jl:141`). `S` qualifies if `err < budget` and, with `check_range` (default `true`), `norm_ij < floatmax(S)` (the overflow guard, `cholesky.jl:205-207`). The lowest qualifying type is kept; a tile with none stays Float64.

`:storage` is this rule, applied before the factorization. Cholesky passes `u_high = accuracy` and `tile_elems = mb * nb` (`cholesky.jl:871`); GEMM passes `u_high = accuracy / 2` for each operand, `pin_diagonal=false`, and `NT = max(Amt, Ant, Bnt)` (`gemm_mp.jl:59-66`).

`:product` is applied after each `trsm` to the factored tile, in `_cholesky_mp_recheck!` (`cholesky.jl:1057-1059`): `||L_mk||_F < accuracy * ||A||_F / (NT * (eps(S)/2 + sqrt(min_bs) * eps_C(S)/2) * ||L||_F)`, with `||L||_F = sqrt(tr A)` (`cholesky.jl:1018-1020`). `eps_C(S)` is TF32's for TF32 tiles and Float32's for all others (`_mp_compute_eps`, `cholesky.jl:987`). The planned map from the `:storage` rule still decides which tiles are candidates (section 8).

Diagonal pinning: with `pin_diagonal=true` (Cholesky's default) tiles with `i == j` are Float64 and the grid must be square (`cholesky.jl:194, 201`). GEMM passes `false`.

`NT` defaults to the number of tile rows (`cholesky.jl:191`). Cholesky uses the default. With it, each tile's rounding error is below `u_high * ||A||_F / NT`, so the `NT^2` tiles sum to at most `u_high * ||A||_F` in Frobenius norm (docstring, `cholesky.jl:171-173`).

Order in the lattice: `_mp_key(T) = (eps(T), -sizeof(storage(T)))` (`cholesky.jl:148`). The types are sorted by it, highest precision first (`cholesky.jl:197`), and the loop overwrites `T` with every type that qualifies, so the last one, the lowest precision, is kept. At equal `eps` the wider storage ranks higher, which puts TF32 (eps 2^-10, Float32 storage) above Float16 (eps 2^-10, 2 bytes). The full order is Float64 > Float32 > TF32 > Float16 > BFloat16. `_mp_higher(A, B)` (`cholesky.jl:411`) uses the same key.

GPU default lattice: `Dagger._mp_default_lattice(::CuArrayDeviceProc)` (`ext/CUDAExt.jl:1261`) returns (Float64, BFloat16, Float16) when the device's compute capability is exactly 8.0 or 9.0 and `Core.BFloat16` exists, and (Float64, Float32, Float16) otherwise. The code comment (`CUDAExt.jl:1254-1259`) gives the reason for excluding Float32: on A100 and H100, FP64 runs on tensor cores and Float32 GEMM on CUDA cores at the same peak, so a Float32 tile is slower than a Float64 one, and Float32 tiles caused the accuracy misses recorded in `benchmark/review.md` (S1/S3). CPU and other backends use `(Float64, Float32, Float16)` (`cholesky.jl:402`). TF32 is never in a default lattice.

## 3. Task graph

### Cholesky, `_cholesky_mp!` (`cholesky.jl:853-933`)

Before the region, the driver computes `pmap` and allocates one shadow per demoted tile `(m, k)`, `m > k`, at its planned storage type. The allocation runs outside the task graph, in one `remotecall` per worker holding tiles (`_mp_alloc_shadows`, `cholesky.jl:672`; buffers from the pool, `_mp_pool_shadow`, `cholesky.jl:690`). The shadows are `Chunk`s, tracked by Datadeps like any argument.

Spawns in the region (`spawn_datadeps`, `cholesky.jl:891`), for each `k`:

| task | function | annotations |
|---|---|---|
| diagonal factor | `potrf_checked!` (`cholesky.jl:4`) | `InOut(A[k,k])`, `Out(info)` |
| panel, demoted tile | `trsm_demote!` (`cholesky.jl:741`) | `In(A[k,k])`, `InOut(A[m,k])`, `Out(shadow[m,k])` |
| panel, Float64 tile | `BLAS.trsm!` | `In(A[k,k])`, `InOut(A[m,k])` |
| diagonal update, Float64 input | `BLAS.syrk!` | `In(A[n,k])`, `InOut(A[n,n])` |
| diagonal update, demoted input | `mp_syrk_task!` (`cholesky.jl:379`) | `In(shadow[n,k])`, `InOut(A[n,n])`, plus the planned type as a value |
| off-diagonal update, both inputs Float64 | `BLAS.gemm!` | `In(A[m,k])`, `In(A[n,k])`, `InOut(A[m,n])` |
| off-diagonal update, any input demoted | `mp_gemm_task!` (`cholesky.jl:358`) | `In(a)`, `In(b)`, `InOut(A[m,n])`, plus both planned types, `shadow_cache`, and `fits16` as values |

The low-precision copy is written by the task that runs the panel `trsm`: `trsm_demote!` runs `BLAS.trsm!` on the Float64 tile (through `move(task_processor(), ...)`, so device tiles use device BLAS), then `S .= B` into the shadow, in the same task (`cholesky.jl:741-746`). The conversion therefore runs on the processor that produced the Float64 tile, and only the shadow is an input to later tasks.

Which version a consumer reads is decided by the driver, not at run time: `src(m, k)` (`cholesky.jl:887-888`) returns the shadow and its planned type for a demoted tile and the Float64 tile otherwise, and that chunk is the task's `In` argument. Every `potrf`, every `InOut` target and the returned factor are Float64.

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
2. Each input not already stored as `storage(Tin)` is converted into a scratch buffer: from the pool (`_mp_pool_convert`, `cholesky.jl:472`) or, with `cache=true`, through the version records (`_mp_versioned_read`, `cholesky.jl:523`) (`_mp_scratch`, `cholesky.jl:333`).
3. The kernel (`mp_gemm!` / `mp_syrk!`) updates `C` at `C`'s own type; then `_mp_note_write!(C)` marks other versions of `C` stale.
4. In `finally`, scratch buffers go back to the pool unless they are retained version copies (`_mp_unscratch!`, `cholesky.jl:335-340`).

`A` and `B` are not modified; `C` is the only output.

Supported combinations:

| backend | table (`_mp_kernel_table`) | kernels |
|---|---|---|
| CPU and backends without a table | `_MP_KERNEL_TABLE_DEFAULT`, `cholesky.jl:307-310`: (F64,F64) `:gemm64`; (F32,F32) `:gemm32`; (TF32,TF32) `:gemm32_tf32`; (F16,F16) and (BF16,BF16) `:gemm16_acc32` | generic `mp_gemm!` (`cholesky.jl:628`): compute type `_mp_compute_type(_mp_higher(...))`, which is Float32 for 2-byte types (`cholesky.jl:225`); TF32 inputs are rounded to 10 mantissa bits (`_mp_tf32_round`, `cholesky.jl:231`); the product is accumulated into C (`_mp_accumulate!`, `cholesky.jl:624`). `mp_syrk!` (`cholesky.jl:260`) uses host `BLAS.syrk!` for `Matrix`, else a full product, then `_mp_tri_update!` writes one triangle (`cholesky.jl:247`) |
| CUDA | `_MP_CUDA_KERNELS`, `ext/CUDAExt.jl:1275-1279`: (F64,F64) `:dgemm`; (F32,F32) `:sgemm`; (TF32,TF32) `:sgemm_tf32`; (F16,F16) `:gemmEx_f16_acc32`; (BF16,BF16) `:gemmEx_bf16_acc32` | `mp_gemm!` (`CUDAExt.jl:1305-1331`), `mp_syrk!` (`CUDAExt.jl:1352-1371`); section 7 |
| ROCm | none (default table) | `mp_gemm!` and `mp_syrk!` for 16-bit inputs use `rocblas_gemm_ex_64` with Float32 output (`ext/ROCExt.jl:1150-1196`); other types `invoke` the generic methods |

Promotion and demotion in the update: the lower input of a mixed pair is converted up to the pair's kernel type in scratch. `C` is never demoted: it is Float64 in both drivers' dynamic paths. 16-bit and TF32 products are computed into a Float32 buffer and accumulated into the Float64 target.

Scratch buffers for input conversions come from the pool (section 6). The Float32 product buffer `P` in the CUDA and ROCm kernels is allocated per call (`CuMatrix{Float32}(undef, ...)`, `CUDAExt.jl:1324, 1360`; `ROCMatrix{Float32}`, `ROCExt.jl:1178, 1191`), not from the pool.

Datadeps contract: each wrapper task declares its target `InOut` and its inputs `In`; it writes only the target (in place, at its type) and returns after the kernels are enqueued, as other Datadeps tasks do. Writes to the target are recorded with `_mp_note_write!`. Datadeps copies into an existing replica are recorded by the hook `datadeps_copied_into!(to)` (`src/memory-spaces.jl:182`), which calls `_mp_note_write!`. It is called by the generic `move!` (`memory-spaces.jl:192`) and the three write paths of the remainder `move!` (`src/datadeps/remainders.jl:577, 588, 629`).

## 5. Version records (`shadow_cache=true`)

Data structure (`cholesky.jl:480-494`): `_MPVersions` per buffer, with a lock, the buffer's own element type (`native`), a tile-wide `counter`, `written` (the version of the latest write), and `entries::Dict{DataType,_MPEntry}`. Each entry holds a buffer (or `nothing`) and a version. The records live in a process-wide `IdDict` keyed by buffer identity (`_MP_VERSIONS`), guarded by `_MP_VERSIONS_LOCK`, with retained bytes per memory space in `_MP_VERSIONS_BYTES`.

Stale: `_mp_note_write!(X)` (`cholesky.jl:588-596`) increments `counter`, sets `written = counter` and the native entry's version to `written`; every other entry then has a version below `written`. It is called by `mp_gemm_task!`, `mp_syrk_task!`, `trsm_demote!` (on both the tile and the shadow), `mp_demote_recheck!` (on the chosen shadow), and `datadeps_copied_into!`. It returns immediately when no record exists on the process (`_MP_NRECORDS[] == 0`).

Read (`_mp_versioned_read(S, X)`, `cholesky.jl:523-557`): returns `X` when it is already type `S`. Otherwise, under the record's lock, it returns the `S` entry's buffer when that entry's version is at least `written` (a hit). If the entry is stale, it refreshes the existing buffer in place from the newest current entry (`_mp_newest`, `cholesky.jl:561`; the native buffer when current). If there is no entry, it converts into a pool buffer and retains it when the memory space's retained bytes stay within `_mp_cache_budget` (host: min(total/4, free); CUDA: min(device total/4, free), `CUDAExt.jl:1294`; other device backends: 0). A conversion that does not fit is used as scratch and released by the task.

Locking (comment at `cholesky.jl:433-444`): readers hold the record's lock, so concurrent readers of one buffer serialize on a stale or missing entry. Writers take no lock on the record; the code relies on Datadeps running a writer of a buffer only after all earlier readers and writers of it have finished and before any later one starts. Creating or finding a record takes the registry lock.

Lifetime: records and retained copies are cleared and the copies returned to the pool when the call returns, on every process (`_mp_versions_clear!`, `cholesky.jl:601`). Test hooks: `MP_VERSION_CHECK[]` re-converts on every hit and counts differences in `MP_VERSION_MISMATCHES`; counters `MP_CONVERSIONS`, `MP_CACHE_HITS`, `MP_STALE_REFRESHES` (`cholesky.jl:459-463`).

## 6. Buffer pool (`src/array/mp_pool.jl`)

One pool per process, keyed by `_MPPoolKey(memory space, element type, dims)` (`mp_pool.jl:23-27`), with free lists per key (oldest first), an in-use `IdDict`, and idle bytes per memory space, all under `_MP_POOL_LOCK`.

`mp_acquire(T, like, dims=size(like))` (`mp_pool.jl:83-111`) takes the first free buffer of the key or allocates one with `_mp_pool_alloc` (`similar`; on CUDA, on the device of `like`, `CUDAExt.jl:1285`), records it as in use, and counts reuses and allocations. `mp_release!(buf)` (`mp_pool.jl:125-154`) moves it from in use to the end of its key's free list and adds its bytes to the space's idle bytes.

Growth and shrink: a released buffer is kept while the space's idle bytes stay at or below the watermark `_mp_pool_watermark`: a quarter of free host memory, capped by the job's cgroup limits (`_mp_host_free`, `mp_pool.jl:45-64, 70`), or a quarter of the device's free memory on CUDA (`CUDAExt.jl:1287`), or 0 for other array types (`mp_pool.jl:69`). Above it, free buffers of that space are released one at a time (`mp_pool.jl:139-149`): the first non-empty free list of that space in `Dict` iteration order, oldest buffer of that list first. Released buffers go to `_mp_cache_free!`: on CUDA, a synchronize of Dagger's stream for the device and `unsafe_free!` (`CUDAExt.jl:1296-1303`); on the host and other backends, nothing (left to the GC). When a call returns, every free buffer is released (`mp_pool_drain!`, `mp_pool.jl:248-256`) on every process unless `DAGGER_MP_POOL_KEEP=1`.

In-use assertion: `mp_acquire` errors if a buffer from the free list or a new allocation is already marked in use (`mp_pool.jl:90, 105`); `mp_release!` errors on a buffer that is not in use (`mp_pool.jl:129`). `_mp_pool_balanced(f)` (`mp_pool.jl:229-245`) records the in-use count on every process before the call and errors if it differs after the call, on both the normal and the error path (on the error path the leak is reported with the original error named).

## 7. GPU path (CUDA)

`Dagger.mp_gemm!` for `StridedCuMatrix` (`ext/CUDAExt.jl:1305-1331`): both inputs are converted to `Th = _mp_higher(TA, TB)` (a no-op when the wrapper already converted them). For `Th === Float64` it calls `CUBLAS.gemm!` into a Float64 `C`, or `CUBLAS.gemm` and accumulates into a lower-type `C`. Otherwise it allocates a Float32 `P` and calls `CUBLAS.gemmEx!(transA, transB, 1f0, Ah, Bh, 0f0, P)` (`CUDAExt.jl:1326`): for Float16 or BFloat16 inputs this is a 16-bit GEMM with Float32 output; cuBLAS.jl 6.4.2 (`gemmExComputeType`, `cuBLAS/src/wrappers.jl:1178-1253`) selects `CUBLAS_COMPUTE_32F` for these types, or `CUBLAS_COMPUTE_32F_PEDANTIC` under pedantic math; for Float32 inputs it runs under TF32 math mode when the tile's type is TF32 (`_mp_with_tf32`, `CUDAExt.jl:1243-1252`, which sets `CUDA.math_mode!(FAST_MATH; precision=:TensorFloat32)` and restores it). `P` is then accumulated into `C`.

`Dagger.mp_syrk!` (`CUDAExt.jl:1352-1371`): Float64 calls `CUBLAS.syrk!`. 16-bit inputs call `gemmEx!(trans, opposite trans, 1f0, A, A, 0f0, P)` for the full product, since cuBLAS has no 16-bit syrk; Float32 or TF32 inputs call `CUBLAS.syrk!` in Float32 (TF32 math if requested). The result goes into one triangle of the Float64 `C` through `_mp_tri_update!`.

`trsm`: in the dynamic paths `trsm` is always Float64 (`BLAS.trsm!` through `move`, `cholesky.jl:742, 748`, which maps to cuBLAS for device tiles); the low-precision copy is made after it. `Dagger.mp_trsm!` (`CUDAExt.jl:1335-1350`) is used only by `cholesky_mp_static!`: it solves in `_mp_compute_type(TB)` (Float32 for 16-bit tiles) with cuBLAS `trsm!` and writes back into the tile's type.

CUDA task pool (`CUDAExt.jl:777-898`), enabled by `DAGGER_CUDA_TASK_POOL=1` on Julia 1.11 and later (`CUDAExt.jl:1212-1213`): each device gets `DAGGER_CUDA_TASK_POOL_SIZE` (default 4) long-lived worker tasks (`_device_pool`, `CUDAExt.jl:844`). `Dagger.execute!` for a `CuArrayDeviceProc` (`CUDAExt.jl:869`) hands the kernel to an idle worker, which runs it under the caller's dynamic scope; with no idle worker it uses a fresh `Threads.@spawn` task, as without the pool. The comment (`CUDAExt.jl:779-785`) gives the reason: cuBLAS/cuSOLVER handles are task-local, a fresh task's handle is returned to CUDA.jl's cache only when the task is finalized, and with more than 32 active handles each request runs `GC.gc(false)`. The pool keeps handles on the workers. Hits and misses are counted in `TASK_POOL_HITS` / `TASK_POOL_MISSES`.

## 8. Recheck (`recheck_on_factor=true` or `criterion=:product`)

`_cholesky_mp_recheck!` (`cholesky.jl:989-1127`). Before the region, each tile planned below Float64 becomes a candidate tile with a list of candidate types: every non-Float64 lattice type from the lowest up to its planned type (`cholesky.jl:1025-1031`). The driver allocates one shadow per candidate type and a one-byte selector per tile (`_MPSel`, `_mp_alloc_sel`, `cholesky.jl:939`), all outside the task graph (`cholesky.jl:1034-1049`). It also computes `||L||_F = sqrt(tr A)` from the diagonal tiles (`cholesky.jl:1018-1020`); a non-positive trace makes every tile Float64.

After `trsm`: `trsm_demote_recheck!` (`cholesky.jl:747-750`) runs the Float64 `trsm` and then `mp_demote_recheck!` (`cholesky.jl:950-964`), which computes `norm(L_mk)` and stores the tile into the first candidate (lowest precision first) whose bound it meets (the `:storage` or `:product` bound, `cholesky.jl:1057-1059`) and whose `floatmax` it is below. It writes the candidate's index into the selector, or 0 when none passes. Annotations: `In(A[k,k])`, `InOut(A[m,k])`, `Out(sel)`, `Out(s1)`, `Out(s2)`, `Out(s3)` (`cholesky.jl:1073-1076`).

A tile is promoted at run time when its selector points to a higher type than the plan, or to 0 (Float64). Consumers choose when they run: `mp_syrk_recheck!` and `mp_gemm_recheck!` (`cholesky.jl:966-980`) take the Float64 tile, the selector and every candidate shadow as `In` arguments (`cholesky.jl:1089-1100`), read the selector, and pass the chosen buffer and its type to `mp_syrk_task!` / `mp_gemm_task!` (`_mp_pick`, `cholesky.jl:944`). An update whose other input is planned Float64 reads both Float64 tiles with `BLAS.gemm!` (`cholesky.jl:1101-1104`). After the region, the driver fetches each selector to build `runtime_map` and count `promotions` (`cholesky.jl:1112-1117`).

## 9. Outside Datadeps

Taking the step-two boundary as the line between what Datadeps tracks (task arguments, their annotations and their replicas) and the state this work keeps beside it, starting with Step 2's version records. Each item below runs outside a Datadeps region or outside Datadeps' dependency tracking.

| item | where | reason given in the code |
|---|---|---|
| tile norms | `_tile_norms_sq`, eager tasks fetched by the driver (`linalg.jl:8-28`) | the map must exist before the graph is built; one task per processor (`linalg.jl:1-7`) |
| precision map and decision matrix | `precision_map` on the driver | planned types are passed to tasks as plain values, "nothing is fetched remotely" (`cholesky.jl:873-875`) |
| trace of A (recheck) | eager `@spawn _mp_trace` and `fetch` (`cholesky.jl:1018`) | needed for the bound before the graph |
| shadow and selector allocation | `_mp_alloc_shadows`, one `remotecall` per worker (`cholesky.jl:672-683`) | "outside the task graph", "no allocation tasks in the graph" (`cholesky.jl:668-671, 1032-1033`); the results are `Chunk`s, which Datadeps then tracks |
| shadow release | `_mp_release_shadows!` after the region, also on a throw from a synchronous region (`cholesky.jl:702-728`) | the buffers are pool buffers; the region has finished every task (`cholesky.jl:696-701, 712-718`) |
| selector read (recheck) | `fetch(sel)` after the region (`cholesky.jl:1112-1117`) | builds `runtime_map` |
| version records | process-local registry (`cholesky.jl:491`); invalidated by the wrappers and by `datadeps_copied_into!` | Datadeps tracks a buffer's location and its writers, not other-type copies of it; the hook (`memory-spaces.jl:177-182`) is the only change in Datadeps' copy code, and the scheduler files are unchanged (`benchmark/blockers.md`) |
| buffer pool | `mp_acquire` / `mp_release!` inside tasks; drain and balance check after the call (`mp_pool.jl`) | reuse of scratch buffers within a call; ordering on a GPU comes from the single per-device stream (`mp_pool.jl:14-18`) |
| CUDA task pool | `Dagger.execute!` (`CUDAExt.jl:869`) | handle reuse (section 7) |
| static layout's conversions | separate regions before and after the factorization (`cholesky.jl:1175-1179, 1215-1219`) | baseline only |

## 10. Environment variables and keywords

Library environment variables:
- `DAGGER_MP_SHADOW_CACHE=1`: default `shadow_cache=true` for `cholesky_mp!` and `gemm_mp!` (`cholesky.jl:620`).
- `DAGGER_MP_POOL_KEEP=1`: keep free pool buffers across calls instead of draining them (`mp_pool.jl:222`).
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

1. `src/array/mp_pool.jl:190-196`: the comment says the balance check is "Not checked when the call throws"; `_mp_pool_balanced` (`mp_pool.jl:229-245`) checks it on the error path too.
2. `src/array/cholesky.jl:1079-1084`: `if dyn(m, k)` inside the `else` branch of `if dyn(m, k)` (`cholesky.jl:1071`) cannot be true, so the `mp_demote_recheck!` spawn there never runs.
3. The `cholesky_mp!` docstring (`cholesky.jl:764-768`) says a demoted tile's Float64 original is never read again. In the recheck path, an update with one Float64-planned input reads both inputs' Float64 tiles (`cholesky.jl:1101-1104`), and every recheck consumer takes the Float64 tile, the selector and all candidate shadows as `In` arguments (`cholesky.jl:1089-1100`), so Datadeps moves all of them to the consumer's memory space whichever one is read.
4. `trsm_demote!` records writes to both the tile and the shadow (`cholesky.jl:744`); `trsm_demote_recheck!` / `mp_demote_recheck!` record only the chosen shadow (`cholesky.jl:957`), not the Float64 tile written by the `trsm`.
5. Pool shrink (`mp_pool.jl:139-149`) frees the first non-empty free list of the space in `Dict` iteration order, oldest buffer of that list first; the docstring (`mp_pool.jl:121-123`) and header (`mp_pool.jl:7-9`) say "the oldest free buffers".
6. The CUDA and ROCm kernels allocate the Float32 product `P` per call outside the pool (`CUDAExt.jl:1324, 1360`; `ROCExt.jl:1178, 1191`).
7. ROCm has no `_mp_pool_watermark`, `_mp_cache_budget` or `_mp_cache_free!` methods: the watermark is 0, so a released buffer is freed at once (no reuse), no copies are retained under `shadow_cache`, and freed buffers are left to the GC.
8. `benchmark/README-mp.md:146` says ROCExt has no mixed-precision kernels and 16-bit products run as Float32 rocBLAS GEMMs; `ext/ROCExt.jl:1150-1196` has a `rocblas_gemm_ex_64` path for 16-bit GEMM and syrk.
9. `cholesky_mp_static!`'s docstring (`cholesky.jl:1130-1131`) gives the return value as `(C, pmap)`; it returns a 3-tuple (`cholesky.jl:1228`).
10. The CUDA default lattice tests for capability exactly 8.0 or 9.0 (`CUDAExt.jl:1264`); other devices with FP64 tensor cores fall back to (Float64, Float32, Float16). The `cholesky_mp!` docstring (`cholesky.jl:778-782`) says "A100/H100-class GPUs".
11. With `DATADEPS_SYNC[] == false`, a region that throws keeps its shadows in use (`cholesky.jl:726`), and `_mp_pool_balanced` then reports a pool leak naming the original error instead of rethrowing the original error.
12. Plain Float32 inputs (a lattice with Float32) also go through `gemmEx!` (`CUDAExt.jl:1326`), whose compute type follows the calling task's math mode and precision (`gemmExComputeType`, cuBLAS.jl 6.4.2): under `FAST_MATH` with a reduced precision set by other code, a Float32 tile's product would run in that reduced mode. `_mp_with_tf32` sets the mode only for TF32 tiles.
13. The retained idle tiles reported in `benchmark/i5-note.md` are held through `Sch.ERRORMONITOR_TRACKED` tasks and the CUDA task pool's workers (`CUDAExt.jl:825-842`, stack frames of the last kernel).
