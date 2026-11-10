<!-- date=2026-10-28T18:05:07.614 host=uri-gpu009 gpu=NVIDIA H100 80GB HBM3 driver=13.3.0 runtime=13.4.0 cuBLAS=13.8.0 -->
<!-- julia=1.12.6 threads=16 CUDA.jl=6.4.2 dagger_commit=2217b6fe DAGGER_CUDA_TASK_POOL=1 -->
<!-- pass=f64+bf16+f16 lattice=Float64/BFloat16/Float16 reps=3 (median; warmup excluded); hist_lower counts lower-triangle tiles per lattice entry -->
<!-- floor = same kernels and precision map in a plain CUDA.jl loop, no Dagger (benchmark/mp_floor_lib.jl) -->
## Every row against its kernel-only floor

Speedups are against Float64 at the same (n, tile). *Floor speedup* is the Float64 floor over this row's floor: what the hardware allows for this precision map. *Share* is Dagger's speedup over the floor's.

| pass | n | tile | accuracy | variant | wall (s) | vs f64 | floor (s) | floor speedup | share | floor / wall | GPU busy | tasks | overhead/task (µs) | conversions | residual / accuracy | tiles per precision | matched-residual baseline | speedup at matched residual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f64+bf16+f16 | 32768 | 2048 | any | f64 | 0.431 | 1.00× | 0.318 | 1.00× | 100% | 0.74 | 71% | 819 | 138.1 | 0 | 1.893e-15 |  | — | — |
| f64+bf16+f16 | 32768 | 2048 | 0.0001 | mp | 0.374 | 1.15× | 0.248 | 1.28× | 90% | 0.66 | 62% | 820 | 154.2 | 66 | 2.030e-04 | 58/66/12 | f64 | 1.15× |
| f64+bf16+f16 | 32768 | 2048 | 1.0e-6 | mp | 0.458 | 0.94× | 0.264 | 1.20× | 78% | 0.58 | 54% | 820 | 237.0 | 55 | 5.013e-04 | 70/55/11 | f64 | 0.94× |
| f64+bf16+f16 | 32768 | 2048 | 1.0e-8 | mp | 0.430 | 1.00× | 0.290 | 1.10× | 92% | 0.68 | 64% | 820 | 170.1 | 0 | 1.903e-07 | 91/45/0 | f64 | 1.00× |
| f64+bf16+f16 | 32768 | 2048 | 0.0001 | mp_product | 0.750 | 0.57× | 0.264 | 1.20× | 48% | 0.35 | 36% | 836 | 580.6 | 55 | 1.079e-06 | 70/55/11 | f64 | 0.57× |
| f64+bf16+f16 | 32768 | 2048 | 1.0e-6 | mp_product | 0.685 | 0.63× | 0.278 | 1.14× | 55% | 0.41 | 41% | 836 | 486.5 | 45 | 3.257e-06 | 81/45/10 | f64 | 0.63× |
| f64+bf16+f16 | 32768 | 2048 | 1.0e-8 | mp_product | 0.611 | 0.71× | 0.295 | 1.08× | 66% | 0.48 | 47% | 836 | 377.0 | 19 | 1.437e-05 | 95/36/5 | f64 | 0.71× |
| f64+bf16+f16 | 32768 | 4096 | any | f64 | 0.321 | 1.00× | 0.273 | 1.00× | 100% | 0.85 | 81% | 123 | 387.2 | 0 | 1.562e-15 |  | — | — |
| f64+bf16+f16 | 32768 | 4096 | 0.0001 | mp | 0.247 | 1.30× | 0.181 | 1.51× | 86% | 0.73 | 68% | 124 | 532.8 | 15 | 4.045e-03 | 15/15/6 | f64 | 1.30× |
| f64+bf16+f16 | 32768 | 4096 | 1.0e-6 | mp | 0.280 | 1.14× | 0.220 | 1.24× | 92% | 0.79 | 73% | 124 | 484.1 | 10 | 3.300e-04 | 21/10/5 | f64 | 1.14× |
| f64+bf16+f16 | 32768 | 4096 | 1.0e-8 | mp | 0.297 | 1.08× | 0.248 | 1.10× | 98% | 0.83 | 77% | 124 | 400.3 | 0 | 1.566e-07 | 26/10/0 | f64 | 1.08× |
| f64+bf16+f16 | 32768 | 4096 | 0.0001 | mp_product | 0.339 | 0.95× | 0.217 | 1.26× | 75% | 0.64 | 62% | 132 | 921.2 | 3 | 4.220e-06 | 21/14/1 | f64 | 0.95× |
| f64+bf16+f16 | 32768 | 4096 | 1.0e-6 | mp_product | 0.362 | 0.88× | 0.247 | 1.10× | 80% | 0.68 | 64% | 132 | 873.0 | 0 | 1.566e-09 | 26/10/0 | f64 | 0.88× |
| f64+bf16+f16 | 32768 | 4096 | 1.0e-8 | mp_product | 0.356 | 0.90× | 0.249 | 1.10× | 82% | 0.70 | 68% | 132 | 810.9 | 6 | 1.351e-05 | 26/6/4 | f64 | 0.90× |

For uniform-precision rows the residual column is ‖A − LLᵀ‖_F/‖A‖_F itself; for mixed rows it is that over the accuracy target. `share` multiplies out as 100 × (vs f64) / (floor speedup).
