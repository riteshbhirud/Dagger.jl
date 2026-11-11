# Paper outline: WAMTA 2027

**Format.** LNCS, 10–12 pages including references; double-blind.

**Working title.** *Planned-precision tiles in a task-based runtime: mixed-precision Cholesky and GEMM on GPUs*

**Status legend.**
- **exists:** in the repo now, at the commit given.
- **queued:** a submitted job produces it (job ID given).
- **missing:** nothing produces it yet.

Numbers produced before Step 1 (commit `df47c3ed`) used different semantics: demoted tiles were read from their Float64 originals, and there was no underflow guard. They can motivate the work, but they are not final results.

## Sections

| # | section | pages | content | figure / table | status |
|---|---|---|---|---|---|
| — | Abstract | 0.2 | Problem; approach (planned precision decided per tile, stored and moved at that precision inside a dynamic task runtime); headline speedup and accuracy on H100 | — | the headline number is **queued** (1412565) |
| 1 | Introduction | 1.0 | Tensor-core FP16/BF16 versus FP64 throughput. Tile mixed precision is usually implemented with static layouts in specialized runtimes. Contributions: (a) a precision rule with underflow, applied per tile at run time; (b) storage and transfer at planned precision, with conversion local to the kernel; (c) correctness of converted copies under a dynamic runtime (version records, post-copy hook); (d) an evaluation against a kernel-only floor | — | — |
| 2 | Background and related work | 1.0 | Mixed-precision Cholesky for geostatistics (static tile layouts in PaRSEC/StarPU-based codes); error analysis of mixed-precision factorizations; task runtimes (StarPU, PaRSEC, Legion, Dagger) | Table 1: feature comparison (decision time, storage precision, transfer precision, runtime) | **missing** (literature: to write) |
| 3 | Choosing tile precisions | 1.5 | `:storage` rule ‖A_ij‖ < u‖A‖/(NT·eps(T)) plus the underflow term min(‖A_ij‖, eps·‖A_ij‖ + η·√b) (found in Step 1). `:product` rule with recheck on the factor. Why Float32 is excluded on A100/H100 | Fig. 1: precision map of the test matrix at 3 accuracies; Table 2: residual/accuracy, before and after the underflow term (CPU, n=512) | Fig. 1 **missing** (data exists, plotting needed); Table 2 **exists** (`status-2026-11.md`, Step 1) |
| 4 | Implementation in a task runtime | 2.0 | **(a)** Shadows at planned precision, written by the fused trsm+demote. **(b)** Update wrappers with a per-backend kernel table: inputs converted in scratch, outputs at their declared type. **(c)** Version records: stale copies refreshed after writes, including Datadeps replica refreshes through the `move!` hook. **(d)** Buffer pool with a free-memory watermark. Invariants I1–I6 and how each is tested | Fig. 2: dataflow of one demoted tile (trsm → shadow → replicas → conversions); Table 3: invariants and their tests | Fig. 2 **missing** (diagram to draw); Table 3 **exists** (`plan-2026-11.md` and test files) |
| 5.1 | Setup | 0.4 | A100 80 GB, H100; Julia 1.12, CUDA.jl 6.4; Gaussian-kernel SPD matrix; n 16384 and 32768; tiles 2048 and 4096; accuracies 1e-4, 1e-6, 1e-8; 3 reps (median); residual measured outside the timed region | Table 4: hardware and software | **queued** (job logs record versions) |
| 5.2 | Single-GPU Cholesky: speed | 1.2 | Speedup over Float64 by accuracy and tile, both criteria, against the kernel-only floor | Fig. 3: speedup vs accuracy (H100, A100), floor as dashed | **queued** (1412565 H100, 1412566 A100) |
| 5.3 | Accuracy | 0.6 | residual/accuracy for every row; worst case; `:storage` vs `:product` | Table 5: residual/accuracy and tile histogram | **queued** (1412565, 1412566) |
| 5.4 | Where the time goes | 1.0 | Copy traffic, conversion vs GEMM-family kernel time, achieved bandwidth, gap to floor (nsys) | Table 6: per-run breakdown (Float64, mixed 1e-4 and 1e-6, floor) on A100 and H100 | **queued** (1412563 A100, 1412564 H100). Whether ncu works without sudo is decided by the same jobs |
| 5.5 | Memory | 0.5 | Peak device memory and pool size, preallocated vs pooled; no growth over 20 calls (I5); the 256-tile case | Table 7: peak MiB, pool MiB, growth | **queued** (1406086 before, 1412562 after) |
| 5.6 | GEMM and two GPUs | 0.8 | Single-GPU GEMM speedup; bytes moved between 2 GPUs by element type (Float64 bytes of demoted tiles → 0) | Fig. 4: bytes by type, 2×H100; Table 8: GEMM speedup | Fig. 4 **queued** (1412567). Table 8 **exists only at old code** (B1 rerun, `2217b6fe`); a single-GPU GEMM rerun at the new code is **missing** |
| 5.7 | Multi-GPU Cholesky (optional) | 0.4 | 4×A100 result: mixed was slower and moved more data before Steps 1–3 | Fig. 5: wall time and bytes, 4×A100 | **exists only at old code** (`multigpu-4xA100-2026-10-26`); no rerun planned (no 4×A100 runs allowed). Keep as motivation only or drop |
| 6 | Discussion and limitations | 0.7 | Float32 slower than FP64 tensor cores. The criterion uses A's tile norms as a stand-in for L's. Shadows are held for the whole region (Datadeps limit). The replica hook needs maintainer review. The scheduler kept all tasks on one worker in the bytes test | — | text only; sources: `blockers.md`, `status-2026-11.md` |
| 7 | Conclusion | 0.3 | — | — | — |
| — | References | 1.0 | ~20 entries | — | **missing** |

**Pages:** about 12.6 in total, including references. To reach 12, drop 5.7, which also removes the only old-code figure.

## Figures and tables to produce

| item | source | status |
|---|---|---|
| Fig. 1 precision map | `precision_map` on the test matrix (CPU, available now) | **missing**: plotting script |
| Fig. 2 dataflow diagram | — | **missing**: drawing |
| Fig. 3 Cholesky speedup | Step 5 CSVs (`jobA_figures.jl` makes the speedup plot) | **queued** |
| Fig. 4 bytes by type, 2 GPUs | Step 5 GEMM CSV (`jobB_figures.jl`) | **queued** |
| Fig. 5 4×A100 | `multigpu-4xA100-2026-10-26/fig_wall.pdf`, `fig_bytes.pdf` | **exists** (old code) |
| Table 1 related work | literature | **missing** |
| Table 2 underflow fix | `status-2026-11.md`, Step 1 | **exists** |
| Table 3 invariants | `plan-2026-11.md`, tests | **exists** |
| Table 4 setup | job logs | **queued** |
| Table 5 accuracy | Step 5 CSVs | **queued** |
| Table 6 nsys breakdown | Step 4 `summary.md` | **queued** |
| Table 7 memory | Step 3 jobs `summary.txt` and CSVs | **queued** |
| Table 8 GEMM speedup | B1 rerun (old code) | **exists (old code)**; **missing** at new code |

## Double-blind checklist

| item | action |
|---|---|
| Repository links | Anonymized mirror (e.g. anonymous.4open.science), or "available on acceptance" |
| Commit hashes and paths in figures | Strip `rb/`, user names and host names from captions and plot titles |
| Self-citations | In third person |
| Acknowledgements and funding | Omitted until camera-ready |
| Dagger itself | A public package; naming it is fine. Do not say "our runtime" if any author maintains it |
