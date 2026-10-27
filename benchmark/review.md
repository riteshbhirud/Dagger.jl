# Review of `rb/mp-cholesky-v1` against `jps/dev`

Reviewed 2026-10-27, at HEAD `615a7cd1` against merge base `eff8dd5c` (35 commits; 1,706 lines added in `src/`, `ext/` and `test/`). It is written as a skeptical maintainer would, with nothing fixed in this pass. Every claim below either names its evidence (a command, a log, or a measured number) or is marked as an inference.

**Provenance.**
- **Kept, in `benchmark/results/review-2026-10-27/`:** scripts and logs from the CPU node:
  - `review_numerics.jl`/`.log`: findings 2 and 6;
  - `review_f32.jl`: the lattice ablation, output quoted in S1;
  - `orig_chol.log`;
  - `base_norm.log`: the `jps/dev` check.
- **Lost:** the A100 measurements, which ran on ece-gpu001:
  - the kernel profile (`review_gpu.log`);
  - the 20-call memory check;
  - host allocations;
  - the headline re-run;
  - the CPU coverage probes (`review_cpu.log`).

  Their scripts and logs were in that node's local `/tmp` and were lost when the allocation ended. The numbers quoted from them below were copied from the session's output at the time. They can be regenerated on any A100 in about 10 minutes.

## Summary

- **Blockers: 1.**
  - `_tile_norms_sq` (commit `fd67490c`) broke `norm` and `≈` on DArrays whose tiles are not on a compute processor, which includes `view(A, Blocks(...))`.
  - The existing `test/array/linalg/cholesky.jl` now has 4 errors, one per element type. It passed on `jps/dev`.
- **Serious: 6.**
- **Minor: 10.**
- **Nits: 6.**

**Is it safe to show as-is?** The Job A *results* can be shown to Julian and Rabab now, under the framing in `status-2026-10-28.md` §2a. The *branch* cannot: it breaks an existing test file. Fix the blocker before anyone runs the test suite on it.

The Job A numbers are unaffected by every finding below:
- Their tiles are device arrays, so the blocker's code path is not involved.
- No row used a TF32 tile, so the math-mode race (S4) never ran.
- No row used the shadow cache.

**The three most important fixes:**
1. **B1:** restore `norm`/`≈` on non-device DArrays, with a regression test. About 10 lines.
2. **S1 + S3: drop Float32 from the lattice on A100/H100.** Float32 tiles cause the *entire* accuracy miss, and they are also the slow tiles.
   - **Accuracy:** with Float64 + Float32 alone, the residual is identical to the full lattice's, while the 16-bit tiles contribute about 10⁻⁶ of it. (This holds for plain mixed and cast-before-transfer. Static also misses with Float64 + Float16, from its 16-bit accumulation, M2.) The criterion admits large tiles at Float32 and does not count the error of computing their products in Float32 against large partner tiles. That error grows with the tile size, which is why the 1.55× miss appears at tile 4096 on both GPUs.
   - **Speed:** Float32 tiles run on CUDA cores, slower than Float64's tensor cores.
   - The corrected criterion is in S1, for Rabab.
3. **S2: pairs of differently demoted tiles are silently computed in Float64.** That is 30–48% of the full lattice's low-precision products. But do not "fix" it toward Float32: the Float64 fallback is currently protecting accuracy, and cast-before-transfer, which computes those pairs in Float32, misses by 3.13×. After S3 the only remaining mixed pairs are BFloat16 × Float16. Compute those at Float16.

Before resubmitting B1 passes 2/3 and B2: fix B1. Then either bound or drop the shadow cache (S5), or keep `mp_cache` out of B2. Fixing S1, S2 or S3 changes mixed-precision timings, so Job A's mixed rows would need a rerun to reflect them. The current Job A rows stay valid as a measurement of the code they ran.

## Findings, ranked

| # | severity | where | one line |
|---|---|---|---|
| B1 | **blocker** | `src/array/linalg.jl:5-17` | `norm`/`≈` throw for DArrays whose tiles are on `OSProc` (views); breaks `test/array/linalg/cholesky.jl` |
| S1 | serious | `src/array/cholesky.jl:172-197`, `:498-500` | criterion counts one-time storage rounding only; Float32-admitted large tiles' products (Float32 computation, partner norm, √bs) break the target (measured 1.55×, 1.79–1.98×, 3.13×; all from Float32 tiles) |
| S2 | serious | `src/array/cholesky.jl` `use_shadow`/`src` (`:503-512`); `ext/CUDAExt.jl:1258-1262` | a product of two *differently* demoted tiles runs in Float64, undoing both demotions |
| S3 | serious | lattice default, `cholesky.jl:424` | Float32 tiles are slower than Float64 on A100/H100 (FP64 tensor cores vs FP32 CUDA cores) |
| S4 | serious | `ext/CUDAExt.jl:1243-1252` (`_mp_with_tf32`) | `CUDA.math_mode!` also sets the process-wide default, so concurrently created CUDA tasks can silently run Float32 products in TF32 |
| S5 | serious | `src/array/cholesky.jl:274-316` (shadow cache) | unbounded: OOM on 80 GB at n=32768 (Job B1), and the GC it forces triggers the `ReusableTaskCache` finalizer crash |
| S6 | serious (pre-existing, not ours) | `src/utils/reuse.jl:597-603` | finalizer `close`s a Channel and can yield: deterministic repro in `benchmark/repro_reusable_task_cache_finalizer.jl`; killed Job B1 |
| M1 | minor | `cholesky_mp!` keyword `accuracy` | no validation: values below `eps(Float64)` are accepted and still demote tiles (1e-17 → residual 22.7× the target) |
| M2 | minor | `cholesky.jl:801-806` (static) | static layout accumulates trailing updates in 16-bit storage (by its design, but contrary to "no 16-bit accumulation") |
| M3 | minor | `cholesky.jl:640-658` (recheck) | `sqrt(tr A)` reference is scale-correct but not a rigorous bound vs `‖A‖_F`; per-gemm device→host read of the selector |
| M4 | minor | `ext/CUDAExt.jl:821-861` (pool) | a worker that dies mid-work strands its caller; pool size is fixed; misses bring back the handle-cache GC |
| M5 | minor | `src/array/linalg.jl:13` | `ExactScope(proc)` in the norm task overrides the caller's scope |
| M6 | minor | `cholesky.jl:307,356,361`; `ext/ROCExt.jl:1106` | library behavior read from environment variables on every call; ROCm pool keyed on `DAGGER_CUDA_TASK_POOL` |
| M7 | minor | profiling | the tile-norm reduction is invisible to `CUDA.@profile`, so GPU-busy figures leave it out |
| M8 | minor | `cholesky.jl:186` | criterion uses `eps(T)` (= 2u) where Rabab's formula has the unit roundoff `u_low`: 2× conservative, undocumented |
| M9 | minor | `ext/CUDAExt.jl:1275`, `mp_syrk!` | a Float32 product buffer is allocated per call (+0.8 MiB host allocation per `cholesky_mp!` call) |
| M10 | minor | ROCm | the ROCm pool and `gemm_ex` paths are compile-checked only, never run on AMD hardware |
| N1–N6 | nit | various | see below |

---

## B1 (blocker): `norm` and `≈` fail on view-backed DArrays

**Where:** `src/array/linalg.jl:5-17`, introduced by commit `fd67490c`. It runs in every `norm(::DArray)` call, so it affects users who never touch mixed precision.

**What's wrong:** `_tile_norms_sq` groups tiles by `chunk.processor` and spawns one task per group with `scope=ExactScope(proc)`.
- The tiles of `view(A, Blocks(...))` (and any DArray built without tasks) are Chunks owned by `OSProc()`.
- `ExactScope(OSProc())` contains no compute processor, so the task fails with `SchedulingException (No processors available, try widening scope)`.

**Reproduction:**
- **HEAD:** `norm(view(rand(64,64), Blocks(16,16)))` throws.
- **`jps/dev` base** (`eff8dd5c`, separate env `envs/review_base`): `36.78881159552192`, equal to `norm(X)`.
- **Test suite:** `test/array/linalg/cholesky.jl` at HEAD gives 78 pass, 4 errors (`orig_chol.log`). All 4 are at line 25, `@test A ≈ DA ≈ B`, because `isapprox` calls `norm` on the DArray difference.

**Why it slipped through:** after this commit I ran only the mixed-precision test files.

**Failing test to add** (`test/array/linalg/norm.jl` or next to the Cholesky tests):
```julia
@testset "norm of DArrays not built by tasks" begin
    X = rand(64, 64)
    @test norm(view(X, Blocks(16, 16))) ≈ norm(X)
    @test view(X, Blocks(16, 16)) ≈ X
    @test norm(distribute(X, Blocks(16, 16))) ≈ norm(X)
end
```

**Proposed fix (~10 lines):**
- Group only tiles whose processor can run tasks. For any other tile, spawn its reduction without a scope, as `jps/dev` did.
- Alternatively, scope each group by its memory space instead of its exact processor.

Either keeps the one-task-per-GPU behavior that Step 1 needed.

---

## S1 (serious): the precision criterion misses the error that actually breaks the target

This explains every accuracy miss measured so far. It is the item for Rabab.

### What the criterion assumes

`precision_map` admits tile (i, j) at type T when

    ‖A_ij‖_F < u_high · ‖A‖_F / (NT · eps(T))          (NT = tiles per dimension)

The argument in its docstring:
- Storing tile A_ij at precision T perturbs it by ‖ΔA_ij‖_F ≤ u_T ‖A_ij‖_F, with u_T = eps(T)/2.
- So each tile's perturbation is below u_high‖A‖_F/(2NT).
- Summed in Frobenius norm over at most NT² tiles, that gives ‖ΔA‖_F ≤ u_high‖A‖_F/2.

This counts exactly one error: the **storage rounding of A's tiles, once**. That is the static (KAUST) layout's model.

### What v1 actually does

v1 never rounds A.
1. It factors in Float64.
2. After the `trsm` that produces **L_mk**, it rounds L_mk to T.
3. Every trailing update `A_mn -= L_mk L_nkᵀ` that reads L_mk at precision T **computes that product in T's compute precision**: Float32 for Float32 and for 16-bit tiles (Float32 accumulation), TF32 for TF32 tiles.

Each such product adds two errors that the criterion does not count:

    storage:      u_T   · ‖L_mk‖_F · ‖L_nk‖_F
    computation:  ≈ √bs · u_C(T) · ‖L_mk‖_F · ‖L_nk‖_F      (typical; worst case bs · u_C)

**Both scale with the partner tile's norm ‖L_nk‖_F, and the computation term also with √bs.** The criterion compares u_T‖A_mk‖ against u_high‖A‖_F/NT with no partner factor and no compute-precision term. For 16-bit tiles that is harmless: they are admitted only when tiny. For **Float32**, the criterion admits large tiles next to the diagonal, because eps(Float32) is tiny. Their products are then computed in Float32 against large partners, and the computation term dominates.

### Evidence: Float32 tiles cause the entire miss

Same matrix family as Job A, 1e-8, NT=8, CPU (`review_f32.jl`):

| lattice | n=8192, tile 1024 | n=16384, tile 2048 |
|---|---|---|
| Float64 + Float32 | **0.227** of the target (18 Float32 tiles) | **0.315** (19) |
| Float64 + BFloat16 | 2.4e-8 (10 BFloat16) | 2.3e-8 (10) |
| Float64 + Float16 | 6.1e-6 (10 Float16) | 8.3e-6 (10) |
| full lattice | **0.227** (8 Float32, 10 BFloat16) | **0.315** (9 Float32, 10 BFloat16) |

- **The full lattice's residual equals the Float64 + Float32 residual exactly,** to three digits. The 16-bit tiles contribute about one millionth of it.
- **It grows with the tile size** at fixed NT: 0.23 → 0.32 here, and **1.55 at tile 4096 on both the A100 and the H100**. That is the √bs computation term.
- **Every other miss fits:**
  - **Float64 + Float16 never misses** in Job A: 1.4e-5 at the configuration where the full lattice misses.
  - **Static (1.79–1.98×)** computes *every* product, and its 16-bit accumulations (M2), in the tile's precision.
  - **Cast-before-transfer (3.13×)** computes the mixed Float32/16-bit pairs in Float32, where plain v1 computes them in Float64 (S2).
- **`recheck_on_factor` fixes the miss** (1.9e-4 of the target) because it re-tests ‖L_mk‖ and promotes those large Float32 tiles to Float64.
- **The A-vs-L norm difference is not the cause.** For this matrix ‖L_mk‖/‖A_mk‖ ≤ 1.29 for every demoted tile (`review_numerics.jl`).
- **A first-order storage-only bound** (2‖E‖_F‖L‖_F/‖A‖_F, `review_numerics.jl`) is pessimistic by up to 10⁷: 136× the target where 1.4e-5 is measured. So it neither predicts the misses nor explains them. The missing piece is the computation term.

### Is it a bug, looseness, or the formula?

**The formula:** it is implemented as documented, and it is correct for one-time storage rounding. For v1 it omits the partner norm and the compute precision.

**Proposed corrected rule** (a sufficient condition, to discuss with Rabab). Demote L_mk to T only if

    (u_T + √bs · u_C(T)) · ‖L_mk‖_F · √tr(A)  <  u_high · ‖A‖_F / NT

- ‖L_{:,k}‖ is bounded by ‖L‖_F = √tr(A).
- u_C(T) is the unit roundoff of the precision the product is computed in.

The rule needs ‖L_mk‖, so it belongs in the fused `trsm_demote!` task, where the recheck path already decides. The offline map keeps only the candidate types.

**Immediate, measured fix for the GPUs:** remove Float32 from the lattice (S3). That removes every miss of the dynamic paths we have seen: all of plain mixed's and cast-before-transfer's misses involve Float32 tiles. And Float32 tiles are slower than Float64 on these GPUs anyway.

**The static layout is the exception.** It also misses *without* Float32: 1.98× with Float64 + Float16 at n=32768, tile 1024, 1e-8 (Job A). That comes from its 16-bit accumulation (M2), so dropping Float32 does not fix static.

**Two more points for Rabab:**
- **`eps` vs `u`** in the formula (M8).
- **NT** = tiles per dimension (status §5 Q1).

---

## S2 (serious): mixed 16-bit/32-bit pairs are computed in Float64

**Where:** `use_shadow`/`src` in `_cholesky_mp!` (`src/array/cholesky.jl:503-512`), and `mp_gemm!` (`ext/CUDAExt.jl:1258-1262`, `src/array/cholesky.jl:317-323`).

**What's wrong:** for a `gemm` whose inputs were planned at two *different* lower precisions (e.g. Float32 and BFloat16):
1. The lower one is read from its Float64 original.
2. The higher one is read from its shadow.
3. `mp_gemm!` then takes `Th = _mp_higher(Float64, Float32) = Float64`, casts the Float32 shadow up to Float64, and runs a DGEMM.

So the product runs in Float64 plus an extra conversion. Neither tile's demotion is used. The agreed rule, "cast up only when the kernel inputs differ", means computing at the higher of the two *planned* precisions. Here, that is Float32.

**Measured (A100 profile, n=16384, tile 2048, 1e-6, `review_gpu.log`):** of 56 `gemm` products, 12 are such pairs. Each shows up as one `broadcast` conversion plus one FP64 `d884gemm`.

**How much it undoes** (Job A precision maps, `review_numerics.jl`):

Products with two demoted inputs (syrk + gemm) that run in Float64 because the two inputs were demoted to different types. The Job A maps are deterministic; `review_numerics.jl`.

| n | tile | lattice | products, two demoted inputs | mixed pairs run in Float64 | share |
|---|---|---|---|---|---|
| 32768 | 1024 | full, 1e-4 / 1e-6 / 1e-8 | 5456 / 5456 / 2925 | 2306 / 2508 / 1240 | 42% / 46% / 42% |
| 32768 | 2048 | full, 1e-4 / 1e-6 / 1e-8 | 680 / 680 / 364 | 300 / 319 / 135 | 44% / 47% / 37% |
| 32768 | 4096 | full, 1e-4 / 1e-6 / 1e-8 | 84 / 84 / 51 | 36 / 40 / 17 | 43% / 48% / 33% |
| 16384 | 1024–4096 | full | same pattern | | 25–48% |
| any | any | Float64 + Float16 | — | 0 | 0% |

No demoted tile is *entirely* undone: every one is still read at low precision by at least one product. But **30–48% of the low-precision products the full lattice plans run in Float64,** each with an extra cast-up kernel. The Float64 + Float16 lattice cannot produce such pairs.

**The H100 effect.** On the H100, a pair that includes a Float32 tile would run no faster in Float32 than in Float64 (S3). Fixing S2 pays off only together with S3:
- drop Float32 from the lattice;
- compute BFloat16×Float16 pairs at Float16 on tensor cores.

The measured proxy for "S2 and S3 fixed" is the Float64 + Float16 pass. It has no Float32 tiles and no mixed low pairs. At n=32768, tile 4096, its floor is 1.54× / 1.26× / 1.12× at 1e-4 / 1e-6 / 1e-8, against 1.26× / 1.09× / 1.09× for the full lattice. Dagger captured 86–98% of either. That gap, up to ~0.28×, is the most these two fixes can be worth at that size. Which part comes from S2 and which from S3 needs the fixed run to separate.

**Proposed fix, with an accuracy caveat:** pass the intended compute type explicitly. `src` would return `(array, planned_type)`, and the call would be `mp_gemm!(…, compute = _mp_higher(pa, pb))`, reading the lower tile's shadow cast up.

**But S1 shows that computing these pairs in Float32 makes the accuracy misses worse.** Cast-before-transfer does exactly that, and it misses by 3.13× where plain mixed passes. So S2's Float64 fallback is currently, by accident, protecting accuracy. Do S3 first, removing Float32 from the GPU lattice. Then the only remaining mixed pairs are BFloat16 × Float16, which can safely be computed at Float16 on tensor cores.

---

## S3 (serious): Float32 tiles are slower than Float64 on A100 and H100

**Evidence:**
- **A100 profile** (`review_gpu.log`, n=16384, tile 2048). Every FP64 product runs on FP64 tensor cores: `cutlass_80_tensorop_d884gemm`, 0.46 ms per 2048² product. The Float32 products run on CUDA cores (`ampere_sgemm_64x32`, no `tensorop`), 0.94 ms per product: **2× slower than Float64.** The Float32 `syrk` is `ampere_sgemm_128x64_lower` at 0.77 ms, against `d884syrk` at 0.54 ms.
- **H100, Job A, uniform Float32 vs Float64 Cholesky:** 0.93–1.15×. At n=32768, tile 4096 Float32 is *slower* (0.93×). FP64 tensor cores (67 TF) and FP32 CUDA cores (67 TF) have the same peak on the H100 SXM, and cuBLAS's FP64 tensor-core path reaches more of it.

**Consequence:** a tile demoted to Float32 costs a conversion and a slower kernel for no gain. The A100 floor's 1.07× edge comes entirely from the BFloat16/Float16 tiles.

**Recommendation:** on A100/H100 (and any GPU with FP64 tensor cores), use the lattice Float64, BFloat16, Float16 (and TF32 only if an FP32-range type is needed). Say so in the paper. Float32 stays in the CPU lattice, where SGEMM is 2× DGEMM.

---

## S4 (serious, latent): the TF32 math-mode switch leaks to other tasks

**Where:** `ext/CUDAExt.jl:1243-1252`.

**What's wrong:** `_mp_with_tf32` calls `CUDA.math_mode!(FAST_MATH; precision=:TensorFloat32)` around a TF32 product. In CUDACore (`lib/cudadrv/state.jl:264-276`), `math_mode!` also writes the process-wide `default_math_mode[]` and `default_math_precision[]`. A new task's CUDA state is created from those defaults. With the pool off (the default), every kernel runs on a fresh task. So any Float32 product whose task starts while another thread is inside `_mp_with_tf32` silently runs in TF32 (2⁻¹¹ instead of 2⁻²⁴). With the pool on, pool misses take the same path.

**Is any reported Float32 result actually TF32?**
- **No row of Job A or Job B1:** every row's TF32 tile count is 0. With this matrix, Float16 wins the TF32/Float16 tie, so `_mp_with_tf32` never switched the mode.
- **Only runs whose maps contained TF32 tiles could be affected:**
  - the GPU TF32 tests in `cholesky_mp_gpu.jl` (lattice with TF32);
  - the earlier A100 TF32-lattice timings (`overhead-report.md`, TF32 section; status §5 Q6).
- **What contamination would do:** make products less accurate and faster. So "meets the bound" results stay valid as passes. Timings from those runs should not be quoted.

**Proposed fix:** do not use `CUDA.math_mode!` for this. Call `gemmEx!` with an explicit `CUBLAS_COMPUTE_32F_FAST_TF32` compute type for TF32 tiles, which needs no mode change. Or save and restore `CUDACore.default_math_mode[]` under a lock.

---

## S5 (serious): the shadow cache is unbounded

**Where:** `src/array/cholesky.jl:274-316`. The cache is used by `mp_gemm_cached!`.

**What's wrong:** the cache keeps a converted copy of every cast-up input for the whole call. On a GPU these are device arrays: up to one Float64 copy per demoted tile (8 bytes × bs² each), never freed before the call returns.
- **Job B1** (`mp_cache`, n=32768, tile 4096, 1e-6) ran an H100 out of memory: 79.1 of 79.2 GiB in use.
- **At tile 1024**, the allocator's forced GC (`CUDACore.maybe_collect`, inside `mp_gemm!` on a pool worker) ran the S6 finalizer and aborted the process. Passes 2 and 3 were lost.

**Proposed fix:** a bounded LRU per memory space.
- **Size:** keep total cached bytes ≤ min(a fixed fraction of device memory, say 25% of `CUDA.total_memory()`, the current free headroom). Read `CUDA.CUDACore.memory_stats().live` before inserting.
- **Eviction:** least recently used. Evicted arrays are released explicitly with `unsafe_free!`, not left to GC.
- **Key:** by `objectid` of the replica, with the entry's byte size, as now.
- **On a miss with no room:** convert without caching.

This removes the OOM and the GC pressure that triggers S6. B2 must not run `mp_cache` until this is in.

---

## S6 (serious, pre-existing on `jps/dev`): the `ReusableTaskCache` finalizer can yield

**Where:** `src/utils/reuse.jl:597-603`. This code is unchanged from `jps/dev`; we were asked not to touch it.

**Why it matters now:** it is what turned S5's memory pressure into a hard crash of Job B1.

**What's wrong:** the finalizer `close`s each slot's Channel. `close` takes the channel's lock. If the lock is held by another task at that moment, the finalizer tries to yield, which Julia forbids. The result is `error in running finalizer: ErrorException("task switch not allowed from inside gc finalizer")`. The channel is never closed, so the slot's task leaks.

**Repro for Julian:** `benchmark/repro_reusable_task_cache_finalizer.jl task`. It holds a slot channel's lock from one task while a GC runs from another. It reproduces deterministically:
- **`task` mode** (the GC runs inside a spawned task, as `CUDACore.maybe_collect` does): prints the error, and `isopen(chan) == true` afterwards.
- **`main` mode** (the GC runs on the main task): closes cleanly.

In Job B1 the same error was followed by `signal 6` in `jl_finish_task`.

**Proposed fix (for Julian):** do not `close` from the finalizer. Either `trylock` and re-arm the finalizer on contention (as `pin_buffer!` does, AGENTS.md lesson 73), or `Threads.@spawn close(ch)` from the finalizer.

---

## Minor

- **M1. Accuracy is not validated** (`cholesky_mp!`, `gemm_mp!`).
  - 0 and negative values raise `ArgumentError` from `precision_map`: good.
  - **Below eps(Float64):** `1e-17` silently demotes 6 tiles, and the residual is 22.7× the target. `1e-300` behaves the same way.
  - **Above 0.5:** every off-diagonal tile is demoted.
  - **Fix:** throw for `accuracy < eps(Float64)` (no tile can be demoted below Float64's own rounding), and document that `accuracy ≥ 1` demotes everything.
- **M2. The static layout accumulates in 16-bit** (`cholesky.jl:801-806`). Trailing updates are written into tiles stored in Float16/BFloat16 (`C .= β C + α P` with a Float16 `C`), so the running sums are rounded to 16 bits at every step. This is the KAUST design, but it breaks "no path accumulates in 16-bit". **Fix:** document it on `cholesky_mp_static!`. Every other path accumulates in Float32 (gemmEx `CUBLAS_COMPUTE_32F`, verified rel. error 3e-6 against Float64 in `gemmex_f64_output_probe.jl`) and then Float64.
- **M3. Recheck.**
  - **The reference:** √tr A = ‖L‖_F is exact and scale-correct. But the test is against √tr A, not ‖A‖_F/√tr A (see S1). It is looser than the corrected rule by tr(A)/(√2‖A‖_F), about 1.6 for the Job A matrix.
  - **A host sync per gemm:** `mp_gemm_recheck!` reads its selector with `Array(sel)[1]`, a device→host read per `gemm` on GPU.
- **M4. Pool robustness** (`ext/CUDAExt.jl:821-861`).
  - **A dying worker strands its caller.** If a worker loop dies outside a work item, it is never re-added. If it dies mid-item, its caller waits forever on `outbox`. This is unreachable in practice (only `put!` can throw there), but it is unguarded.
  - **The size is fixed** at 4. Kernels beyond 4 concurrent ones fall back to fresh tasks, which bring back the handle-cache GC.
  - **Checked and fine:**
    - Errors are wrapped as `CapturedException`, which `unwrap_nested_exception` handles, so `PosDefException` still surfaces.
    - Multiple Julia threads share the pool through a Channel, which is safe.
    - Separate Distributed processes have separate pools and handles.
- **M5. `ExactScope(proc)` in the norm task** ignores the caller's `with_options(scope=...)`. That is harmless when the tile's processor is in scope, but it is a silent override. See B1 for the fix.
- **M6. Environment variables as library API.** `cast_before_transfer`, `shadow_cache` and `fuse_demote` default to `ENV` lookups on every call (`cholesky.jl:307,356,361`). Julian will want plain keyword defaults, with the environment read only in the benchmark scripts. ROCExt's pool switch reads `DAGGER_CUDA_TASK_POOL` (`ROCExt.jl:1106`).
- **M7. Profiler blind spot.** `CUDA.@profile` records no activity at all for the tile-norm task. That's the case even though the call takes 4.9 ms for 2 GiB of device tiles and the values are exact (`tile_frobenius_norms` vs `norm`: relative difference 0.0). GPU-busy fractions in Jobs A/B therefore leave out the norm reduction, about 1–2% of a call. The cause is not established.
- **M8. `eps` vs `u`.** `precision_map` uses eps(T) where Rabab's formula has the unit roundoff u_low = eps/2. That is 2× more conservative than the agreed formula and is not documented. Rabab should confirm which she intends (together with NT, status §5 Q1).
- **M9. Per-call allocations.**
  - **Device side:** `mp_gemm!` and `mp_syrk!` allocate their Float32 product buffer on every call, and `Dagger._mp_convert` allocates a converted copy. These come from CUDA's pool allocator, so they are cheap.
  - **Host side:** `cholesky_mp!` allocates 3.2 MiB per call, against 2.4 MiB for `_chol!` (`review_gpu.log`).
  - **Fix (optional):** a per-device workspace keyed by (eltype, size).
- **M10. ROCm** (task pool, `rocblas_gemm_ex` path) is compile-checked only.

## Nits

- **N1.** `src/array/linalg.jl:1` keeps the old comment line above the new one.
- **N2.** The `cholesky_mp!` and `cholesky_mp_static!` docstrings say they return `(C, pmap)`; they return `(C, pmap, (; promotions, runtime_map))`.
- **N3.** `_mp_f64` in `ext/CUDAExt.jl` is unused.
- **N4. Duplication.** `_cholesky_mp!`, `_cholesky_mp_recheck!` and `cholesky_mp_static!` each repeat `_chol!`'s skeleton: `maybe_copy_buffered`, the `try`/`PosDefException` unwrap, and the loop. The `use_shadow`/`used`/`src` logic is repeated in `gemm_mp.jl` and `benchmark/mp_floor_lib.jl`. One loop with a per-tile kernel-choice function would remove about 300 lines.
- **N5.** Complex element types raise a `MethodError` (the signature is `DArray{Float64,2}`). That is clean, but not documented.
- **N6.** `norm2`'s per-tile reduction now uses `mapreduce(...; dims=all)`, so `norm` may differ from `jps/dev` in the last bits.

---

## 1. Design conformance

The agreed v1 design is listed below with what the code does. "Deliberate" means introduced on purpose, as an option or a requested change.

| agreed v1 | code | status |
|---|---|---|
| opt-in function with user accuracy | `cholesky_mp!(A; accuracy, …)`; plain `cholesky`/`_chol!` untouched apart from `info` | conforms |
| inline tile norms | computed inside `cholesky_mp!` before the region | conforms; implementation changed in Step 1 to one task per processor, and that change caused B1 |
| criterion ‖A_ij‖ < u_high‖A‖/(NT·u_low) | uses eps(T) = 2u (M8); NT = tiles per dimension (status Q1) | departs (undocumented 2×); and see S1 |
| diagonal pinned to Float64 | yes; `pin_diagonal=false` only for GEMM operands | conforms (GEMM deliberate) |
| demote as explicit tasks writing `Out(shadow)` | default is now `fuse_demote=true`: demote runs inside the `trsm` task (`trsm_demote!`, still `Out(shadow)`); shadows preallocated outside the graph | deliberate (Step 1, requested), bit-identical |
| cast-up only when kernel inputs differ | differing *low* pairs compute in Float64, not at the higher of the two | **departs: accidental (S2)** |
| scheduler untouched | no file under `src/sch`, `src/datadeps`, `src/queue.jl` changed (`git diff --stat eff8dd5c HEAD`) | conforms |

Deliberate options, all off by default unless noted:
- `recheck_on_factor`, with the √trace scaling (M3);
- `cast_before_transfer`, which changes numerics: 3.13× miss (S1);
- `shadow_cache` (S5);
- `fuse_demote`, on by default;
- the TF32 lattice entry (S4);
- GEMM's accuracy/2 per operand (valid; see §2);
- the CUDA/ROCm task pool (env opt-in).

**Behavior changed with every mixed-precision option off:**
1. **`norm(::DArray)`**: new implementation, which is broken for views (B1).
2. **`potrf_checked!`'s `info`**: now the global failing column, as LAPACK reports it. That is a deliberate fix, with tests.
3. **`mp_gemm!` with β = 0**: no longer reads C. Mixed precision only.
4. **`CUDAExt.execute!`/`ROCExt.execute!`**: the kernel body moved into `_execute_body`. The behavior is identical when the pool is off.

No scheduler, planner or queue behavior changed.

## 2. Numerics, line by line

- **NT.** `size(tile_norms, 1)`, tiles per dimension (keyword). GEMM uses max(tiles of A, of B) per side.
- **u_high.** u_high = `accuracy` (Cholesky) and `accuracy/2` per operand (GEMM).
- **Roundoff.** `eps(T)`, not u = eps/2 (M8). TF32: eps 2⁻¹⁰, u 2⁻¹¹, which is correct for 10 explicit mantissa bits. The CPU emulation rounds to nearest even at 13 dropped bits (`_mp_tf32_round`), which is correct.
- **Overflow guard.** ‖A_ij‖_F < floatmax(T) bounds every entry: correct.
- **No underflow guard.** It isn't needed in practice. Float16 subnormals give *absolute* errors ≤ 2⁻²⁵ per entry, which the relative model doesn't capture. But probes with Float64 + Float16 at 1e-8 (n=2048, l=0.1 and 0.03) gave residuals 1.3e-7 to 2.9e-6 *of the target*: the tiles admitted there are tiny relative to the budget.
- **Tie-break order.** By (eps, −storage bytes): Float64 > Float32 > TF32 > Float16 > BFloat16. As documented, and TF32 vs Float16 is decided by range.
- **Error composition.** Valid for A storage (sum over NT² tiles ≤ u_high‖A‖_F/2). It misses the computation-precision term of v1's products (S1).
- **GEMM accuracy/2.** With ‖ΔA‖_F ≤ (acc/2)(1/2)‖A‖_F (eps = 2u) and the same for B:

      ‖ÃB̃ − AB‖_F ≤ ‖ΔA‖_F‖B‖_2 + ‖A‖_2‖ΔB‖_F + ‖ΔA‖‖ΔB‖ ≤ (acc/2)‖A‖_F‖B‖_F + O(acc²)

  So the split is valid for ‖C − AB‖/(‖A‖‖B‖). GEMM operands are rounded once and never updated, so S1 does not apply to GEMM. Product rounding (Float32 accumulation within a tile) is not counted. Measured: 0.02–0.05 of the target (CPU tests, A100 validation).
- **Recheck.** √tr A = ‖L‖_F exactly: justified as a scale-correct reference. As a bound it is looser by tr(A)/(√2‖A‖_F) (M3).
- **The two observed misses.** Explained in S1:
  - **Plain mixed, 1.55×** (n=32768, tile 4096, 1e-8): Float32-admitted tiles whose products are computed in Float32. The error scales with the partner tile's norm and with √bs, and the criterion does not count it. That's a missing term in the *model*, not a coding bug. Measured: Float32 tiles account for the whole residual.
  - **Cast-before-transfer, 3.13×** (n=32768, tile 1024, 1e-8): the same, plus the mixed Float32/16-bit pairs computed in Float32 instead of Float64.
  - **Static, 1.79–1.98×:** the same, plus 16-bit accumulation (M2).
- **Accumulation precision:**
  - 16-bit products accumulate in Float32 everywhere: CUDA gemmEx `CUBLAS_COMPUTE_32F` (verified against Float64: 3.4e-6 rel. error for Float16, 2.4e-6 for BFloat16), CPU and ROCm via Float32 BLAS / `rocblas_gemm_ex` with f32 compute.
  - The syrk path with 16-bit inputs uses gemmEx into Float32, then a Float64 triangle update.
  - **The only 16-bit accumulation is the static layout's target tiles (M2).**

## 3. Data hazards

Datadeps does not link a shadow to its Float64 source, so the argument must be that the source is never written after its demote.

**Plain mixed** (`_cholesky_mp!`): the shadow of L_mk is written once:
- by `demote!(Out(shadow), In(Ac[m,k]))` after `trsm!(…, InOut(Ac[m,k]))` at step k;
- or, fused, by `trsm_demote!(…, InOut(Ac[m,k]), Out(shadow))`.

Every write to `Ac[m,k]` happens at steps j < k (`gemm`/`syrk` with `InOut(Ac[m,k])`) or in that `trsm` itself. Datadeps orders all of them before the demote through `Ac[m,k]`'s own dependencies. After step k, no task names `Ac[m,k]` as `Out`/`InOut`. Every read of the shadow (`In(shadow)` in step-k `syrk`/`gemm`) is ordered after the demote through the shadow's own `Out` → `In` dependency. So no write to the source can fall between the demote and any read, under any scheduler that respects Datadeps' dependencies:
- flat, hierarchical and AOT plans change *placement and order among independent tasks*, never these edges;
- with 2 Distributed workers, replicas of the shadow are created by Datadeps copies of a written-once object.

**Checked:** the full mixed-precision suite passes with 2 workers (216/216, including the 2-worker byte-count test), and the floors reproduce Dagger's factors bit for bit on the GPU.

**Recheck:**
- Selectors and candidate shadows are written by one task (`Out` on all slots). Unused slots are `Out` but never written, and never read, because the selector names only the written slot.
- Readers take `In` on the original, the selector and all slots.
- The ordering argument is the same as above.

**Static:**
- The stored tiles are written by `mp_trsm!`/`mp_gemm!` with `InOut(tile(m,n))`: they *are* the state, not shadows.
- The final `demote!(Out(Ac[m,k]), In(L))` runs in a separate region after the factorization.

**GEMM:** operands are never written. Demotes run once per processor group (`Out(s_i), In(x_i)` pairs), before any product.

**Shadow cache:**
- Keys are replicas of shadows, or Float64 tiles read in cast-ups. Within a call none of them is written after the demote (above).
- The cache is cleared in `finally` on every process when the call returns.
- Concurrent `cholesky_mp!` calls share the global cache. One call's `finally` can clear entries another call is using: that only causes misses, never stale hits.
- An `IdDict` key keeps its object alive, so no address reuse is possible.
- **Hazard: none found. Resource problem: S5.**

**Annotations:**
- `trsm_demote!`: `In(Akk), InOut(Amk), Out(shadow)`. Correct and minimal.
- `demote!`: `Out, In`.
- `mp_syrk!`/`mp_gemm!`: `In` inputs, `InOut` target.
- `_mp_demote_all!` (GEMM): `Out`/`In` pairs.

The annotations are minimal, with one exception: the recheck's unused `Out` slots force copies of unused buffers in multi-space runs.

## 4. Concurrency and resources

- **Task pool.** See M4 (pool) and S4 (math mode).
  - **Handle lifetime:** handles live as long as their worker tasks, which last for the process.
  - **Worker exit:** not handled (M4).
  - **Fallback:** the fresh-task path cannot deadlock, because acquiring a worker never blocks.
  - **Multiple threads and multiple processes:** safe.
  - **Interaction with the finalizer bug:** the pool removes the forced handle-cache GCs, but *not* GCs forced by the CUDA allocator (S5 → S6).
- **Shadow preallocation footprint** (n=32768, from the Job A precision maps; each tile's bytes are bs² × storage bytes):

  | tile | accuracy | lattice | shadows | footprint |
  |---|---|---|---|---|
  | 1024 | 1e-6 | full | 243 Float32 + 253 16-bit | **1.44 GiB** |
  | 1024 | 1e-4 | full | 157 Float32 + 339 16-bit | 1.28 GiB |
  | 2048 | 1e-6 | full | 54 Float32 + 66 16-bit | 1.36 GiB |
  | 1024 | 1e-4 | Float64 + Float16 | 339 Float16 | 0.66 GiB |

  The factor itself is 8 GiB. The shadows are dropped when the call returns and freed by GC; there is no `unsafe_free!` (M9).
- **Repeated calls** (20 × `cholesky_mp!`, n=16384, tile 2048, A100, GC between calls): device memory stays flat at 4,680 then 4,424 MiB live. **No leak.**
- **Shadow cache footprint:** unbounded (S5).

## 5. Coverage probes (`review_cpu.jl`, CPU, single process)

| probe | result |
|---|---|
| complex eltype | `MethodError` (unsupported, clean) |
| n=1000 with tile 128 (not divisible) | **pass**, residual/target 0.077 |
| non-square blocks 128×64 | **pass** (re-tiled to 64×64), residual/target 0.069 |
| accuracy 0 / −1 | `ArgumentError` (clean) |
| accuracy 1e-17 / 1e-300 | **fail**: accepted, still demotes, residual 22.7× (M1) |
| accuracy 0.5, 1, 10 | pass: all 28 off-diagonal tiles Float16, residual 1.7e-5 |
| every tile demotable (1e-2, Float64+Float16) | pass: 28/28, residual/target 0.0017 |
| none demotable (1e-300) | pass: bit-identical to `_chol!` (existing test) |
| SPD that demotion makes indefinite (λ_min 1e-14, 1e-1, Float64+Float16) | **pass**: `PosDefException(info=176)`, clean |
| Float16 underflow (Float64+Float16 and Float64+BFloat16, 1e-8, two length scales) | pass: residual/target 1.6e-8 to 2.9e-6 |
| `norm(view(X, Blocks))` | **fail**: B1 |
| `gemm_mp!` rectangular tile grid (8×6 · 6×4) | pass (existing test) |
| `gemm_mp!` non-square blocks (64×32 · 32×32) | pass, relerr/target 0.021 |
| original `test/array/linalg/cholesky.jl` | **fail**: 78 pass, 4 errors (B1) |
| mixed-precision suite, 0 and 2 workers | pass: 215 (+1 skip) and 216/216 |
| MPI | **not run** (no MPI launch configured on these nodes in this session) |

## 6. Performance, kernel by kernel

A100, n=16384, tile 2048, 1e-6, pool on. One profiled call each (`review_gpu.log`, aggregated by kernel name).

| kernel | Float64: launches, ms | mixed: launches, ms | note |
|---|---|---|---|
| FP64 tensor-core gemm (`d884gemm_64x64`) | 140, 64.7 | 124, 49.4 | 12 of mixed's are S2 pairs |
| trsm (FP64) | 896, 21.8 | 896, 21.9 | unchanged |
| potrf (`getrf_wo_pivot`) | 8, 9.5 | 8, 9.6 | unchanged |
| FP64 syrk (`d884syrk`) | 28, 15.0 | 0 | replaced by: |
| FP32 SIMT gemm/syrk (`sgemm_*`) | 0 | 19, 15.7 | **slower than FP64 (S3)** |
| BF16 / FP16 tensor-core gemm | 0 | 25, 2.7 | the actual win |
| `broadcast` (demote 28 + accumulate 44 + cast-up 12) | 0 | 84, 3.9 | demote is needed; cast-ups avoidable (S2); accumulate unavoidable (cuBLAS has no 16-bit→Float64 output, `gemmex_f64_output_probe.jl`) |
| triangle update (`_mp_tri_update`) | 0 | 28, 1.1 | needed (no 16-bit syrk) |
| tile-norm reduction | — | not visible (M7) | one task, one sync; 4.9 ms wall for 2 GiB |
| **device total** | 2202, 120.4 | 2314, 113.6 | mixed 5.6% less device time |

- **The norm reduction** is one task per GPU. Inside it, one reduction kernel per tile is launched back to back, with a single synchronization. That is not a fused kernel, but it is not a per-tile task loop either. It costs about 5 ms for 64 tiles.
- **`mp_gemm!` allocations:** M9.
- **Host allocations per call:** 3.2 MiB (mixed) vs 2.4 MiB (Float64).

## 7. Code quality

- **Duplication and options:** N4, M6.
- **Dead code and naming:** N1, N3.
- **Docstrings:** N2.
- **CUDAExt gating:**
  - mixed-precision methods dispatch on `StridedCuMatrix`, so they are correctly scoped;
  - `_MP_16BIT` includes BFloat16 only when `Core.BFloat16` exists (Julia ≥ 1.11);
  - the pool is gated on Julia ≥ 1.11 and the environment variable.
- **Type stability:**
  - `@code_warntype precision_map(...)` infers `Matrix{DataType}`;
  - `mp_gemm!` (CPU, Float16 inputs) infers `Matrix{Float64}`;
  - the pool dispatch is `@nospecialize` by design (`execute!` takes `f, args...` untyped, as before).

  No instability in a hot path was found.

## 8. Headline numbers from a clean process at HEAD

- **A100 1e-6 table** (n=16384, tile 2048, 7 interleaved reps):

  | | wall | tasks |
  |---|---|---|
  | Float64 | 0.231 s | 123 |
  | mixed | 0.250 s | 124 |
  | floor, Float64 | 0.133 s | — |
  | floor, mixed | 0.121 s (1.10×) | — |

  This matches Step 1 (0.246 / 0.261 s, floors 0.132 / 0.123 s). No regression.
- **The mixed-precision suite:** passes, 0 and 2 workers (§5).
- **The original Cholesky test file:** fails, because of B1. That is the one regression across the last ten commits.

## What the queued jobs need

| job | state | before rerunning |
|---|---|---|
| A | done, valid | none required. If S2/S3 are fixed, rerun its mixed rows to report the fixed numbers. |
| B1 passes 2–3 | lost (crash) | fix B1. Bound the cache (S5) or drop `mp_cache` from the variants. |
| B2 | held | same as B1. The bytes question it answers does not depend on S1–S3. |
