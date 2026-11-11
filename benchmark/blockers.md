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
