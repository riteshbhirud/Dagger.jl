# Why 2-GPU Float64 GEMM moves so many bytes

Job 2295310: 2× H100 80GB, uri-gpu012, code `b6342cd5`, n=32768, median of 3. Lattice Float64/BFloat16/Float16. "Same driver" is `gemm_mp!` with `lattice=(Float64,)`. Copies and tasks come from one logged run per row. Raw data: `Dagger.jl-run-b6342cd5/benchmark/results/uri-gpu012-jobB2-20261126-053603/` (`jobB_gemm.csv`, `jobB_gemm_trace.csv`).

## Finding

Stock `mul!` and our driver behave the same when nothing is demoted: not a driver difference, and not the broadcast pattern. 87% (tile 2048) and 73% (tile 4096) of the Float64 bytes are **copies of C**, which moves back and forth between the GPUs.

| tile | variant | accuracy | wall (s) | tasks | copies A / B / C / demoted | GiB A+B / C / demoted | total MiB |
|---|---|---|---|---|---|---|---|
| 2048 | stock Float64 | — | 4.799 | 8858 | 256 / 256 / 3486 / 0 | 16.0 / 108.9 / 0 | 127936 |
| 2048 | same driver, Float64 | 1e-4 | 4.712 | 8857 | 256 / 256 / 3480 / 0 | 16.0 / 108.8 / 0 | 127744 |
| 2048 | mixed | 1e-4 | 2.590 | 6899 | 256 / 256 / 572 / 676 | 16.0 / 17.9 / 5.3 | 40096 |
| 2048 | mixed | 1e-6 | 2.820 | 7068 | 256 / 256 / 926 / 532 | 16.0 / 28.9 / 4.2 | 50272 |
| 2048 | mixed | 1e-8 | 2.979 | 7135 | 256 / 256 / 1046 / 492 | 16.0 / 32.7 / 3.8 | 53792 |
| 4096 | stock Float64 | — | 1.725 | 1146 | 64 / 59 / 330 / 0 | 15.4 / 41.3 / 0 | 57984 |
| 4096 | same driver, Float64 | 1e-4 | 1.664 | 1145 | 64 / 59 / 326 / 0 | 15.4 / 40.8 / 0 | 57472 |
| 4096 | mixed | 1e-4 | 1.343 | 1148 | 64 / 64 / 112 / 144 | 16.0 / 14.0 / 4.5 | 35328 |
| 4096 | mixed | 1e-6 | 1.489 | 1151 | 64 / 64 / 152 / 116 | 16.0 / 19.0 / 3.6 | 39552 |
| 4096 | mixed | 1e-8 | 1.463 | 1161 | 64 / 64 / 182 / 100 | 16.0 / 22.8 / 3.1 | 42880 |

Mixed against the same driver: 1.82 / 1.69 / 1.59× (tile 2048) and 1.24 / 1.14 / 1.17× (tile 4096) at 1e-4 / 1e-6 / 1e-8, with 0.31 / 0.39 / 0.42× and 0.61 / 0.68 / 0.74× the bytes.

## Mechanism (read from the code; not confirmed by an experiment)

**C bounces on an exact tie.** `RoundRobinScheduler` scores a GPU as `bias*locality - (1-bias)*staleness`, with `DATADEPS_LOCALITY_BIAS = 0.5` and a written argument counted twice. With A and B present on both GPUs and C on one, an all-Float64 product weighs 128 against 64 MiB (tile 2048). Locality is 1.0 against 0.5, and on two GPUs that gap (0.25) equals the staleness penalty (0.25). The comparison is strict, so the rotation's pick wins and C moves. A demoted input shrinks A or B, the tie breaks toward C's GPU, and C stays. This agrees with the trace: C leaves home in 42% of the Float64 products, and about once per two all-Float64 products in mixed at 1e-6 and 1e-8 (463 of 942, 523 of 1070; 286 of 474 at 1e-4).

**Consequence for our numbers.** Much of mixed's advantage here may be this tie-break rather than precision. The Float64 baseline is slow for a reason that has nothing to do with precision.

**The demotion tasks landed on the wrong GPU in this run.** They are the first tasks of the region, so their arguments are untracked, locality is skipped, and they are placed by rotation against a `Dict` iteration order. All 256 A and 256 B tiles crossed the link at Float64, although at 1e-4 only 100 and 74 are planned Float64, and each demoted copy crossed twice (676 = 2 × 338). So operand traffic (A, B and demoted copies) was 21792 MiB against 16384 MiB for Float64: **1.33×, not a saving.** This breaks the design rule that a demoted tile's Float64 original does not leave its memory space. Where the two demotion tasks ran was not recorded; it is inferred from these counts.

On Nov 13 (job 1412567, `42dbff79`) the same configuration moved exactly half the demoted bytes (2512 + 192 MiB) and ran in 2.108 s against 2.590 s here; Float64 times agree within 5%. The code between the two commits changes only the pool (plus the leak check), so the pool drain's cost in the timing is not ruled out either.

## To settle

1. Pin each demotion task to the GPU that holds its sources (`gemm_mp.jl`).
2. Rerun with `DATADEPS_LOCALITY_BIAS[]` at 0.6 for every variant, set from the benchmark, to remove the tie. This is the experiment that separates placement from precision.
3. The tie in the default scheduler is a scheduler matter (`blockers.md`): not changed here.

Separate observation: Dagger's Float64 `_chol!` gained 54 MiB of live device memory over 20 calls (n=4096, one A100, job 2247756). One run; cause unknown.

## Predictions for the bias sweep (written Nov 29, before the run)

Same-driver Float64, n=32768, tile 2048, two GPUs. C's GPU keeps the task when `b - (1-b)/2 > b*r`, with `r` the other GPU's resident weight over C's (written arguments count twice).

| A and B present on | r | C stays for |
|---|---|---|
| both GPUs, both | 1/2 | b > 0.5 (exact tie at 0.5) |
| both GPUs; only the other GPU | 2/3 | b > 0.6 (exact tie at 0.6) |
| only the other GPU, both | 1 | never below b = 1; a tie at 1.0, which goes to the rotation |

So: C's bytes should drop between 0.5 and 0.6, drop again (smaller) between 0.6 and 0.75, and be flat from 0.75 to 1.0. A smooth decline, or no drop by 0.75, would contradict the tie explanation. At exactly 0.6 the two scores are equal only in exact arithmetic, so rounding may settle that case either way.

## The rerun's setup

Bias "off" is the shipped default (0.5); "on" is 0.75, chosen from the table above before any run. Every variant runs in two separate processes. Demotions are pinned to their source's memory space. A row is flagged OFF_SOURCE if any demoted tile's Float64 original crossed GPUs.

## Result of the bias sweep (job 2388197, uri-gpu009, Nov 30)

![bias sweep](figures/bias_sweep.svg)

| bias | wall (s) | C moved (MiB) | C copies | total GPU→GPU (MiB) |
|---|---|---|---|---|
| 0.5 (default) | 5.050 | 110720 | 3460 | 127104 |
| 0.6 | 1.852 | 8256 | 258 | 20480 |
| 0.75 | 1.802 | 8384 | 262 | 20608 |
| 0.9 | 1.961 | 8320 | 260 | 20576 |
| 1.0 | 1.980 | 8384 | 262 | 20608 |

**Against the predictions:**
- The step at 0.5 is there, and it is a step: C traffic drops 13× between 0.5 and 0.6, then stays flat.
- The second, smaller drop predicted between 0.6 and 0.75 did not appear: 0.6 already sits at the floor. The note above flagged that the case tying exactly at 0.6 could go either way by rounding, and that is the likely reason. Not checked.
- The remaining ~260 C copies are about one per C tile. That is consistent with first touch: the first product of each C tile, placed before C has a location. Not checked separately.

**Finding, for Julian.** With `DATADEPS_LOCALITY_BIAS = 0.5` and two GPUs, an all-Float64 GEMM update scores its C tile's GPU and the rotation's pick exactly equal (locality 1.0 vs 0.5, against a staleness penalty of 0.5). The strict `>` hands the tie to the rotation, so C moves on about every second product. Any bias above 0.5 removes it. At 0.75, stock-equivalent Float64 GEMM on 2×H100 goes from 5.05 s to 1.80 s (2.8×) and moves 6.2× fewer bytes (127104 to 20608 MiB), with no change to the scheduler code. The fix belongs in the scheduler (`blockers.md`); this work changes nothing there.
