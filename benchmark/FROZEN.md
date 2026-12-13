# Frozen results for the WAMTA 2027 submission

Code: branch `rb/mp-cholesky-v1` at HEAD 42500197; this file is committed on top of it. `src/`, `ext/` and `test/` at 42500197 are the same as at a0bb4caa. Each row of the results page names the commit it ran:

- 2e98b199: the Dec 2 table (a worktree of b6342cd5 plus the Step 5 patch, identical in `src/` and `ext/` to 2e98b199; the CSV headers say b6342cd5), the Dec 8 target-1e-3 rows for Cholesky with the storage criterion and for GEMM, and the H100 tile-2048 profile.
- a0bb4caa: the Cholesky product-criterion rows (the recheck path after the flag 3 fix in `design-notes.md`) and the static column.

Results page: https://riteshbhirud.github.io/Dagger.jl/ (source `benchmark/results-page/`, built with `python3 build.py`). Every number on it comes from these files in `benchmark/results-page/data/`, copies of the outputs of the Slurm jobs named in them:

| page element | files |
|---|---|
| Results table: Cholesky, targets 1e-4, 1e-6, 1e-8 | `cholesky_a100_job2415819.csv`, `cholesky_a100_job2447351.csv`, `cholesky_h100_job2415820.csv`, `cholesky_h100_job2415825.csv` |
| Results table: one-GPU GEMM, targets 1e-4, 1e-6, 1e-8 | `gemm1_a100_job2415822.csv`, `gemm1_a100_job2447354.csv`, `gemm1_h100_job2415823.csv`, `gemm1_h100_job2415828.csv` |
| Results table: two-GPU GEMM | `gemm2_a100_job2447352.csv`, `gemm2_a100_job2447353.csv`, `gemm2_h100_job2388197_p1.csv`, `gemm2_h100_job2388197_p2.csv`, and their `_trace.csv` |
| Results table: Cholesky, storage criterion, target 1e-3 | `chol1e3_a100_job2842787.csv`, `chol1e3_a100_job2842789.csv`, `chol1e3_h100_job2842788.csv`, `chol1e3_h100_job2842790.csv` |
| Results table: GEMM, target 1e-3 | `gemm1e3_a100_job2842778.csv`, `gemm1e3_a100_job2842782.csv`, `gemm1e3_h100_job2842779.csv`, `gemm1e3_h100_job2842783.csv` |
| Results table: Cholesky, product criterion, target 1e-3 | `recheck1e3_a100_job2923680.csv`, `recheck1e3_a100_job2923682.csv`, `recheck1e3_h100_job2923681.csv`, `recheck1e3_h100_job2923683.csv` |
| Results table: static column | `static_a100_job3004007.csv`, `static_a100_job3004009.csv`, `static_h100_job3004008.csv`, `static_h100_job3004010.csv` |
| Figure: speed vs tile size | the one-GPU Cholesky and GEMM files for targets 1e-4, 1e-6, 1e-8 above |
| H100 tile 2048 table | `profile2048_h100_job2842775_split.md` (from `benchmark/nsys_trace_split.py` on job 2842775's traces) |
| Bias sweep table and figure | `sweep_bias{0.5,0.6,0.75,0.9,1.0}_job2388197.csv` and their `_trace.csv` |
| Device memory table and figure | `i5diag_job2447342.log` (`i5_memory_per_call.csv` is derived from it by `build.py`) |
| Memory holder paragraph | `benchmark/i5-note.md` and `benchmark/heap-analysis/` |

No further measurements for the WAMTA 2027 submission.
