# Tile-size sweep for plain Float64 tiled Cholesky (`_chol!`, lower) on one
# CUDA GPU: wall time, GPU busy fraction and task count per tile size.
#
#   julia -t 8 --project=<env with Dagger + CUDA> benchmark/chol_tile_sweep.jl [n] [tiles...]
using Dagger, CUDA, LinearAlgebra, Random, Printf, Statistics

n = parse(Int, get(ARGS, 1, "16384"))
tiles = length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [512, 1024, 2048, 4096]
scope = Dagger.scope(worker=1, cuda_gpu=1)

x = sort(rand(MersenneTwister(1234), n)); A = Matrix{Float64}(undef, n, n)
Threads.@threads for j in 1:n
    for i in 1:n
        A[i, j] = exp(-(x[i] - x[j])^2 / 0.01)
    end
end
A[diagind(A)] .+= 0.1

gpu_busy_s(prof) = (m = match(r"GPU was busy for ([0-9.]+) (s|ms|µs)", sprint(show, prof));
                    m === nothing ? NaN : parse(Float64, m[1]) / (m[2] == "s" ? 1 : m[2] == "ms" ? 1e3 : 1e6))
flops = n^3 / 3
# Task pool counters (ext/CUDAExt.jl), when the extension defines them
const EXT = Base.get_extension(Dagger, :CUDAExt)
pool_on() = EXT !== nothing && isdefined(EXT, :TASK_POOL_ENABLED) && EXT.TASK_POOL_ENABLED[]
pool_counts() = EXT !== nothing && isdefined(EXT, :TASK_POOL_HITS) ? (EXT.TASK_POOL_HITS[], EXT.TASK_POOL_MISSES[]) : (0, 0)
println("host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) threads=$(Threads.nthreads()) Dagger=$(pkgversion(Dagger)) CUDA.jl=$(pkgversion(CUDA)) task_pool=$(pool_on())")
println("n,tile,NT,kernel_tasks,median_wall_s,min_wall_s,gc_s,gc_frac,gpu_busy_s,gpu_busy_frac,gflops,tasks_per_s,overhead_us_per_task,pool_hits,pool_misses")
for bs in tiles
    nt = n ÷ bs
    ntasks = nt + nt * (nt - 1) + (nt * (nt - 1) * (nt - 2)) ÷ 6
    DG = Dagger.with_options(; scope) do
        D = zeros(Blocks(bs, bs), Float64, n, n); copyto!(D, distribute(A, Blocks(bs, bs))); wait.(D.chunks); D
    end
    fresh() = (D = Dagger.with_options(() -> copy(DG); scope); wait.(D.chunks); CUDA.synchronize(); D)
    function run!(D)
        L, _ = Dagger.with_options(() -> LinearAlgebra._chol!(D, LowerTriangular); scope)
        wait.(parent(L).chunks)
        CUDA.synchronize()
    end
    run!(fresh())                                        # warmup
    walls = Float64[]; gcs = Float64[]
    h0, m0 = pool_counts()
    for _ in 1:3
        D = fresh(); GC.gc()
        tm = @timed run!(D)
        push!(walls, tm.time); push!(gcs, tm.gctime)
    end
    h1, m1 = pool_counts()
    D = fresh()
    busy = gpu_busy_s(CUDA.@profile trace=false run!(D))
    w = median(walls)
    @printf("%d,%d,%d,%d,%.3f,%.3f,%.3f,%.2f,%.3f,%.3f,%.0f,%.1f,%.1f,%d,%d\n", n, bs, nt, ntasks, w, minimum(walls),
            median(gcs), median(gcs) / w, busy, busy / w, flops / w / 1e9, ntasks / w, (w - busy) / ntasks * 1e6,
            h1 - h0, m1 - m0)
    flush(stdout)
    DG = D = nothing; GC.gc(); CUDA.reclaim()
end
