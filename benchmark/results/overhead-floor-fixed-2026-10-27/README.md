# Mixed precision with the non-kernel tasks removed

Same comparison as `../overhead-floor-2026-10-27/`. One A100-PCIE-40GB
(ece-gpu001), n=16384, tile 2048 (NT=8), accuracy 1e-6, lattice
Float64/Float32/TF32/BFloat16/Float16, pool on, 4 Julia threads. Median of 7
runs, variants interleaved rep by rep. Raw: `run.log`, `mp_overhead_floor.csv`.
CPU tests: `tests.log`.

Changes:
- **Tile norms:** one task per processor holding tiles. Each task launches
  its tiles' reductions back to back and synchronizes once (64 tasks → 1 on
  one GPU).
- **Shadows:** allocated up front, outside the task graph (28 tasks → 0).
- **Fused demote:** `fuse_demote` is now on by default (28 tasks → 0).

| variant | wall (median) | runs (min–max) | vs Float64 | tasks |
|---|---|---|---|---|
| Float64 | 0.246 s | 0.200–0.289 | 1.00× | 123 |
| mixed (default: all three changes) | 0.261 s | 0.217–0.293 | 0.94× | **124** |
| mixed with `fuse_demote=false` | 0.237 s | 0.209–0.261 | 1.04× | 152 |
| kernel floor, Float64 | 0.132 s | 0.132–0.134 | — | — |
| kernel floor, mixed | 0.123 s | 0.120–0.123 | 1.07× faster than the Float64 floor | — |

Before these changes (`../overhead-floor-2026-10-27/`): mixed 0.341 s against
Float64's 0.233 s (0.68×), with 243 tasks.

- **Task count is at the target.** Mixed runs 124 tasks against Float64's 123:
  the one extra is the batched tile-norm task. Every convert-up happens inside
  a gemm or syrk kernel, so none needs a task of its own.
- **Mixed is now at Float64's speed within noise** (0.94–1.04× depending on
  the variant). The run ranges overlap almost completely, so the A100's 1.07×
  kernel-level edge is not resolved at this size.
- **What remains is Dagger's fixed cost per task, not mixed precision.**
  Float64 itself runs at 1.87× its kernel floor (931 µs per task, calibrated
  on Float64, 4 threads). Mixed now pays the same per-task cost on the same
  number of tasks.

Checks in this run: fused and unfused are bit-identical; both kernel floors
reproduce Dagger's factors exactly (max |ΔL| = 0.0); the precision maps are
equal. CPU tests: 196 pass, plus 1 skip (the byte-count test needs
Distributed workers).
