# Blockers: things needed from the scheduler or Datadeps that this work routes around

- **Datadeps copies are invisible to the precision-version records (Step 2).** When Datadeps refreshes an existing replica by copying into it, nothing in the task wrappers sees that write, so a converted copy derived from the replica could go stale.
  - **Workaround:** versions are kept only for buffers the mixed-precision code writes exactly once (planned-precision shadows and GEMM operand shadows). A test asserts no version record ever sees a second write without a wrapper write.
  - **Needed from Datadeps:** a hook called after `move!` into a replica, so derived copies can be invalidated.

## Task placement in tests (Step 1)

**What happened.** In the 2-worker test matrix, the scheduler placed every task of the bytes testset on the driver after the earlier testsets had run, so no tile crossed memory spaces and the check had nothing to measure. Run alone in a fresh process (`benchmark/mp_bytes_by_type.jl`), the same call moves tiles between workers.

**Needed.** A per-region placement option, such as round-robin or a fixed processor per tile, so a test can force data movement.

**Workaround.** The bytes check in the test runs only when copies happened. The deterministic invariant (no update reads a demoted tile's Float64 original) is checked through `MP_READ_LOG`, and the bytes are measured by the benchmark script.
