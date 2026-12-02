# Blockers: things needed from the scheduler or Datadeps that this work routes around

- **Datadeps copies are invisible to the precision-version records (Step 2).** When Datadeps refreshes an existing replica by copying into it, nothing in the task wrappers sees that write, so a converted copy derived from the replica goes stale.
  - **Observed (Step 2):** with 2 workers, a Float16 tile updated in place three times and read on another worker returned the first iteration's value on every iteration. Datadeps refreshed the reader's replica in place; same object, new contents.
  - **Resolved locally, not in the scheduler:** a hook `datadeps_copied_into!(to)` in `src/memory-spaces.jl` (default: `_mp_note_write!`). It is called after every `move!` that writes into an existing chunk: the generic `move!(dep_mod, …, ::Chunk, ::Chunk)` in `memory-spaces.jl`, and the three write paths of the `RemainderAliasing` `move!` in `src/datadeps/remainders.jl`. `queue.jl`, `hierarchical.jl`, `scheduling.jl` and the AOT scheduler are untouched.
  - **Evidence:** with the hook, the 2-worker test passes (I3/I4, hierarchical and flat). With the hook disabled, `MP_VERSION_CHECK` counts 4 mismatches in the same program.
  - **Needs review by Julian:** whether every replica write goes through these `move!` methods. A copy path that bypasses them would be invisible again; the check mode in the tests is the guard. A general post-copy event would be cleaner than calling into mixed-precision code from `move!`.

## Task placement in tests (Step 1)

**What happened.** In the 2-worker test matrix, the scheduler placed every task of the bytes testset on the driver after the earlier testsets had run, so no tile crossed memory spaces and the check had nothing to measure. Run alone in a fresh process (`benchmark/mp_bytes_by_type.jl`), the same call moves tiles between workers.

**Needed.** A per-region placement option, such as round-robin or a fixed processor per tile, so a test can force data movement.

**Workaround.** The bytes check in the test runs only when copies happened. The deterministic invariant (no update reads a demoted tile's Float64 original) is checked through `MP_READ_LOG`, and the bytes are measured by the benchmark script.

## Shadows allocated inside the producing task (Step 3)

**Asked for.** Remove the up-front shadow preallocation: the `trsm` task that produces a demoted tile acquires its planned-precision copy, and the copy is released after its last reader.

**Why it is not done.** A shadow is a Datadeps argument (`Out` in the `trsm`, `In` in the updates), so it must be a chunk when the region is planned, and Datadeps owns it until the region returns.
- **Releasing early is unsafe.** At region end Datadeps writes back to the original buffer of any argument written on another memory space, and it may reuse slots across regions. So a buffer released before the region returns could be written into after another tile has acquired it.
- **A holder object doesn't work.** Datadeps copies an argument by the memory spans of the object itself. For a struct pointing to a buffer, that would copy the pointer, not the data.
- **Task results don't work either.** Returning the shadow as the `trsm` task's result (a `DTask` consumers read) moves it outside Datadeps: there is no replica reuse across devices, and none of the `:datadeps_copy` accounting that the Step 1 bytes measurement uses.

**Done instead.**
- Shadows come from the buffer pool (`mp_acquire`) when the region is set up and go back to it when the region returns (`_mp_release_shadows!`). Repeated calls reuse them, so memory doesn't grow (I5).
- Scratch conversions and retained precision copies are acquired inside the task that uses them and released right after.
- Peak memory within one call is unchanged by this; the Step 3 GPU job measures it against the preallocated version.

**Needed from Datadeps.** A way to declare an argument that is allocated by its first writer, and a callback when its last reader in the region has finished. That would let a shadow's buffer go back to the pool after its column's updates. In right-looking Cholesky, column k's shadows are read only in step k.

## Datadeps locality tie on two GPUs (found Dec 2)

`RoundRobinScheduler`'s locality score ties exactly at the default `DATADEPS_LOCALITY_BIAS = 0.5` for a GEMM update whose A and B are on both GPUs, and the strict comparison sends the task to the rotation's GPU, moving C. Same-driver Float64 GEMM, 2×H100, n=32768, tile 2048: 5.05 s and 127 GB moved at 0.5; 1.80 s and 20.6 GB at 0.75 (bias sweep 0.5–1.0, `gemm-driver-note.md`). Needs a scheduler change, not made here.

## Device memory growth across repeated Datadeps Cholesky calls (found Dec 2)

Dagger's Float64 `_chol!` keeps ~0.7 MiB more allocated device memory per call (n=4096, one A100), with or without the CUDA task pool. `i5-note.md`.
