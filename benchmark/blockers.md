# Blockers: things needed from the scheduler or Datadeps that this work routes around

- **Datadeps copies are invisible to the precision-version records (Step 2).** When Datadeps refreshes an existing replica by copying into it, nothing in the task wrappers sees that write, so a converted copy derived from the replica could go stale.
  - **Workaround:** versions are kept only for buffers the mixed-precision code writes exactly once (planned-precision shadows and GEMM operand shadows). A test asserts no version record ever sees a second write without a wrapper write.
  - **Needed from Datadeps:** a hook called after `move!` into a replica, so derived copies can be invalidated.
