# ReusableTaskCache's finalizer (src/utils/reuse.jl) `close`s each slot's
# Channel. `close` takes the channel's lock; if that lock is held by another
# task at that moment, the finalizer tries to yield, which Julia forbids:
#
#   error in running finalizer: ErrorException("task switch not allowed from inside gc finalizer")
#
# The channel is then never closed, so the slot's task leaks. When the GC that
# runs the finalizer was triggered from inside a running task, as CUDA's
# allocator does under memory pressure (`maybe_collect` -> `GC.gc`), the same
# failure was followed by a fatal `signal 6` in `jl_finish_task` in Job B1
# (66191903). This script makes the contention deterministic by holding the
# channel lock from another task while a GC runs the finalizer.
#
#   julia -t 4 --project=<env with Dagger> benchmark/repro_reusable_task_cache_finalizer.jl [mode]
#   mode = main (default): GC from the main task
#          task: GC from inside a spawned task (as in the B1 crash)
using Dagger

mode = get(ARGS, 1, "main")

function make_cache()
    cache = Dagger.ReusableTaskCache(1)
    Dagger.reusable_task_cache_init!(t -> nothing, cache)
    ran = Threads.Event()
    cache(() -> notify(ran), "repro")   # creates slot 1; its task then blocks in take!(chan)
    wait(ran)
    return cache.chans[1]
end

chan = make_cache()   # the cache itself is now unreachable; only its channel is held here
held = Threads.Event()
holder = Threads.@spawn begin
    lock(chan)        # contend the lock close(chan) will need
    notify(held)
    sleep(3)
    unlock(chan)
end
wait(held)

println("GC with the channel lock held (mode=$mode)...")
if mode == "task"
    wait(Threads.@spawn GC.gc(true))
else
    GC.gc(true)
end
wait(holder)
println("channel still open after the cache was finalized: ", isopen(chan),
        isopen(chan) ? "  (finalizer failed; the slot task leaks)" : "")
