# RoundRobinScheduler: locality score ties at the default bias on two GPUs

`datadeps_schedule_task(::RoundRobinScheduler, ...)` scores each candidate as `score = bias * locality - (1 - bias) * staleness` (`src/datadeps/scheduling.jl:679`), where `locality` is the candidate's resident argument bytes over the maximum and `staleness = offset / n`, and it keeps a candidate only `if score > best_score` (line 680), scanning from the rotation's pick. With `DATADEPS_LOCALITY_BIAS = 0.5` (line 414), two GPUs, and a GEMM update whose A and B tiles are resident on both GPUs, C's GPU scores `0.5 * 1.0 - 0.5 * 0.5 = 0.25` and the other GPU scores `0.5 * 0.5 - 0 = 0.25` (C is written, so it counts twice: 128 against 64 MiB at tile 2048), so the tie goes to the rotation's pick and C is copied to the other GPU and back on about every second update.

Reproduction: `benchmark/jobB_gemm.jl`, variant `mp_f64_bias` (`gemm_mp!` with `lattice=(Float64,)`, nothing demoted), 2x H100 80GB HBM3 (uri-gpu009), n = 32768, tile 2048, one process per bias value, `DAGGER_MP_LOCALITY_BIAS` set from the benchmark around the call. Job 2388197, code 2e98b199 (scheduler unchanged).

| bias | wall (s) | C moved between GPUs (MiB) | C copies | all GPU-to-GPU bytes (MiB) |
|---|---|---|---|---|
| 0.5 (default) | 5.050 | 110720 | 3460 | 127104 |
| 0.6 | 1.852 | 8256 | 258 | 20480 |
| 0.75 | 1.802 | 8384 | 262 | 20608 |
| 0.9 | 1.961 | 8320 | 260 | 20576 |
| 1.0 | 1.980 | 8384 | 262 | 20608 |

![bias sweep](figures/bias_sweep.svg)

The remaining ~260 C copies are about one per C tile (256 tiles); they are consistent with the first update of each tile being placed before C has a location, which was not checked separately. A second tie predicted at bias 0.6 (A on both GPUs, B only on the other) did not show in the measurements.

Proposed change, `src/datadeps/scheduling.jl:414`:

```julia
const DATADEPS_LOCALITY_BIAS = Ref{Float64}(0.75)
```

This was measured only for this GEMM on two GPUs; its effect on other workloads and on more than two processors has not been measured. A narrower alternative, also not measured, is to break equal scores toward the higher `locality` in the comparison at line 680.
