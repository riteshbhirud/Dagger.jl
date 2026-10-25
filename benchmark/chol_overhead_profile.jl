# Where does the wall time of a tiled Float64 Cholesky go on one CUDA GPU?
#
#   julia -t <T> --project=<env with Dagger + CUDA> benchmark/chol_overhead_profile.jl <n> <tile> [out.csv]
#
# Plain `_chol!(D, LowerTriangular)` on a device-resident DArray, for every
# combination of scheduler (RoundRobin, Greedy AOT), hierarchical (on/off)
# and sync (true/false). Per configuration:
#   1. warmup (untimed)
#   2. timed run: wall time, Julia GC time and bytes allocated on the driver
#   3. logged run (`enable_logging!`): host time per timespan category, as
#      interval unions so overlapping spans count once. Planning+submission
#      is the time from the call to the last `:add_thunk` finish.
#   4. profiled run (`CUDA.@profile`): GPU busy time
# Logging and the profiler add overhead, so wall time comes from run 2 only.
using Dagger, CUDA, LinearAlgebra, Random, Printf
import Base.ScopedValues: with

n = parse(Int, ARGS[1]); bs = parse(Int, ARGS[2])
out = get(ARGS, 3, "chol_overhead_$(n)_$(bs)_t$(Threads.nthreads()).csv")
scope = Dagger.scope(worker=1, cuda_gpu=1)

function spd(n)
    x = sort(rand(MersenneTwister(1234), n))
    A = Matrix{Float64}(undef, n, n)
    Threads.@threads for j in 1:n
        for i in 1:n
            A[i, j] = exp(-(x[i] - x[j])^2 / 0.01)
        end
    end
    A[diagind(A)] .+= 0.1
    return A
end
A = spd(n)
DG = Dagger.with_options(; scope) do
    D = zeros(Blocks(bs, bs), Float64, n, n)
    copyto!(D, distribute(A, Blocks(bs, bs)))
    wait.(D.chunks)
    D
end
fresh() = (D = Dagger.with_options(() -> copy(DG); scope); wait.(D.chunks); CUDA.synchronize(); D)

function factor!(D, sched, hier, sync)
    pairs = Pair[Dagger.DATADEPS_HIERARCHICAL => hier, Dagger.DATADEPS_SYNC => sync]
    sched === nothing || push!(pairs, Dagger.DATADEPS_SCHEDULER => sched)
    with(pairs...) do
        Dagger.with_options(; scope) do
            L, info = LinearAlgebra._chol!(D, LowerTriangular)
            sync || Dagger.synchronize()
            wait.(parent(L).chunks)
        end
    end
    CUDA.synchronize()
end

# Union length of a set of [s, f] intervals
function union_ns(iv::Vector{Tuple{UInt64,UInt64}})
    isempty(iv) && return UInt64(0)
    sort!(iv)
    total = UInt64(0); cs, cf = iv[1]
    for (s, f) in @view iv[2:end]
        if s > cf
            total += cf - cs; cs, cf = s, f
        else
            cf = max(cf, f)
        end
    end
    return total + (cf - cs)
end
function intervals(logs)
    out = Dict{Symbol,Vector{Tuple{UInt64,UInt64}}}()
    for (_, wl) in logs
        core, ids = wl[:core], wl[:id]
        open = Dict{Tuple{Symbol,Any},UInt64}()
        for i in eachindex(core)
            e = core[i]; key = (e.category, ids[i])
            if e.kind === :start
                open[key] = UInt64(e.timestamp)
            elseif e.kind === :finish
                s = pop!(open, key, UInt64(0))
                s == 0 && continue
                push!(get!(Vector{Tuple{UInt64,UInt64}}, out, e.category), (s, UInt64(e.timestamp)))
            end
        end
    end
    return out
end
function gpu_busy_s(prof)
    m = match(r"GPU was busy for ([0-9.]+) (s|ms|µs)", sprint(show, prof))
    m === nothing && return NaN
    v = parse(Float64, m[1])
    return m[2] == "s" ? v : m[2] == "ms" ? v / 1e3 : v / 1e6
end

nt = n ÷ bs
kernel_tasks = nt + nt * (nt - 1) + (nt * (nt - 1) * (nt - 2)) ÷ 6
groups = (; submission=(:add_thunk,), scheduler=(:schedule, :fire, :enqueue, :take),
            data_movement=(:move, :datadeps_copy, :datadeps_copy_skip), execution=(:compute,))
header = "n,tile,threads,scheduler,hierarchical,sync,kernel_tasks,wall_s,gc_s,alloc_MB," *
         "plan_submit_s,submission_s,scheduler_s,data_movement_s,execution_s,gpu_busy_s,gpu_busy_frac," *
         "tasks_per_s,overhead_us_per_task,logged_wall_s,compute_events"
open(io -> println(io, "# host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) julia=$(VERSION) Dagger=$(pkgversion(Dagger)) CUDA.jl=$(pkgversion(CUDA))\n" * header), out, "w")
println(header)
for sched in (nothing, Dagger.GreedyScheduler()), hier in (true, false), sync in (true, false)
    sname = sched === nothing ? "RoundRobin" : "Greedy"
    factor!(fresh(), sched, hier, sync)                              # 1. warmup
    D = fresh(); GC.gc()                                             # 2. timed
    tm = @timed factor!(D, sched, hier, sync)
    D = fresh(); GC.gc()                                             # 3. logged
    Dagger.enable_logging!(; all_task_deps=false, tasknames=false)
    t0 = time_ns()
    tl = @elapsed factor!(D, sched, hier, sync)
    logs = Dagger.fetch_logs!(); Dagger.disable_logging!()
    iv = intervals(logs)
    cat_s(cats) = union_ns(reduce(vcat, (get(iv, c, Tuple{UInt64,UInt64}[]) for c in cats); init=Tuple{UInt64,UInt64}[])) / 1e9
    add = get(iv, :add_thunk, Tuple{UInt64,UInt64}[])
    plan_submit = isempty(add) ? NaN : (maximum(last, add) - t0) / 1e9
    ncompute = length(get(iv, :compute, ()))
    D = fresh()                                                      # 4. profiled
    prof = CUDA.@profile trace=false factor!(D, sched, hier, sync)
    busy = gpu_busy_s(prof)
    row = @sprintf("%d,%d,%d,%s,%s,%s,%d,%.3f,%.3f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.1f,%.1f,%.3f,%d",
                   n, bs, Threads.nthreads(), sname, hier, sync, kernel_tasks, tm.time, tm.gctime, tm.bytes / 2^20,
                   plan_submit, cat_s(groups.submission), cat_s(groups.scheduler),
                   cat_s(groups.data_movement), cat_s(groups.execution), busy, busy / tm.time,
                   kernel_tasks / tm.time, (tm.time - busy) / kernel_tasks * 1e6, tl, ncompute)
    println(row); flush(stdout)
    open(io -> println(io, row), out, "a")
    D = nothing; GC.gc(); CUDA.reclaim()
end
