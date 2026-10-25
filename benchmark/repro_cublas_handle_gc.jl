# Minimal reproducer, no Dagger involved: CUDA.jl library handles are
# task-local, and CUDACore's HandleCache forces `GC.gc(false)` whenever a
# handle is requested while more than `max_entries` (32) handles are active.
# A runtime that runs every GPU kernel on a fresh Julia Task, as Dagger's
# `execute!(::CuArrayDeviceProc, ...)` does, therefore triggers a GC every
# few tasks.
#
#   julia -t 8 --project=<env with CUDA> benchmark/repro_cublas_handle_gc.jl [ntasks] [tile]
using CUDA, LinearAlgebra, Printf

ntasks = parse(Int, get(ARGS, 1, "6000"))
bs = parse(Int, get(ARGS, 2, "512"))
A = CUDA.rand(Float64, bs, bs); B = CUDA.rand(Float64, bs, bs); C = CUDA.zeros(Float64, bs, bs)
kernel!() = CUDA.CUBLAS.gemm!('N', 'T', -1.0, A, B, 1.0, C)

function measure(label, f)
    f(); CUDA.synchronize(); GC.gc()            # warmup
    g0 = Base.gc_num()
    t = @elapsed (f(); CUDA.synchronize())
    g = Base.GC_Diff(Base.gc_num(), g0)
    @printf("%-44s wall=%6.2fs  gc=%5.2fs  gc_pauses=%5d  allocd=%7.1f MB\n",
            label, t, g.total_time / 1e9, g.pause, g.allocd / 2^20)
end

println("CUDA.jl $(pkgversion(CUDA)), $(CUDA.name(CUDA.device())), threads=$(Threads.nthreads()), $ntasks gemms of $(bs)x$bs")
measure("same Julia task for every gemm", () -> foreach(_ -> kernel!(), 1:ntasks))
measure("fresh Threads.@spawn task per gemm (serial)", () -> foreach(_ -> fetch(Threads.@spawn kernel!()), 1:ntasks))
measure("fresh task per gemm, 8 in flight", () -> begin
    for chunk in Iterators.partition(1:ntasks, 8)
        foreach(fetch, [Threads.@spawn kernel!() for _ in chunk])
    end
end)
