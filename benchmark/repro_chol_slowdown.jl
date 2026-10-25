# Reproducer: plain Float64 tiled Cholesky (`_chol!`, lower) on one CUDA GPU,
# called repeatedly in one process. Prints per-call wall time next to Julia GC
# activity, CUDA memory, and the sizes of scheduler/MemPool state that could
# carry over between calls.
#
#   julia -t 8 --project=<env with Dagger + CUDA> benchmark/repro_chol_slowdown.jl [n] [tile] [calls]
#
# Defaults: n=16384, tile=512, calls=6. Set JULIA_CUDA_GC_EARLY=false to
# disable CUDA.jl's allocation-triggered GC for comparison.
using Dagger, CUDA, LinearAlgebra, Random, Printf

n = parse(Int, get(ARGS, 1, "16384"))
bs = parse(Int, get(ARGS, 2, "512"))
calls = parse(Int, get(ARGS, 3, "6"))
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

function state_sizes()
    st = Dagger.Sch.EAGER_STATE[]
    sch = st === nothing ? (0, 0, 0, 0) :
        (length(st.thunk_dict.payload), length(st.equiv_chunks.payload),
         length(st.strong_thunks), length(st.thunks_to_delete))
    return (; thunks=sch[1], equiv_chunks=sch[2], strong=sch[3], to_delete=sch[4],
              mempool=length(Dagger.MemPool.datastore))
end

nt = n ÷ bs
ntasks = nt + nt * (nt - 1) ÷ 2 * 2 + (nt * (nt - 1) * (nt - 2)) ÷ 6   # potrf + trsm + syrk + gemm
println("host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) julia=$(VERSION) threads=$(Threads.nthreads())")
println("Dagger=$(pkgversion(Dagger)) CUDA.jl=$(pkgversion(CUDA)) JULIA_CUDA_GC_EARLY=$(get(ENV, "JULIA_CUDA_GC_EARLY", "unset"))")
println("n=$n tile=$bs NT=$nt kernel tasks/call=$ntasks")
@printf("%-4s %8s %7s %6s %6s %10s %10s %9s %9s %7s %7s %6s %8s\n",
        "call", "wall_s", "gc_s", "gc_n", "full", "alloc_MB", "cuda_live", "cuda_free", "thunks", "equiv", "strong", "del", "mempool")
for call in 1:calls
    D = fresh()
    GC.gc(); CUDA.synchronize()
    g0 = Base.gc_num()
    t = @elapsed begin
        L, info = Dagger.with_options(() -> LinearAlgebra._chol!(D, LowerTriangular); scope)
        wait.(parent(L).chunks)
        CUDA.synchronize()
    end
    g = Base.GC_Diff(Base.gc_num(), g0)
    s = state_sizes()
    ms = CUDA.CUDACore.memory_stats()
    @printf("%-4d %8.2f %7.2f %6d %6d %10.1f %9.2fG %8.2fG %9d %7d %7d %6d %8d\n",
            call, t, g.total_time / 1e9, g.pause, g.full_sweep, g.allocd / 2^20,
            ms.live / 2^30, CUDA.free_memory() / 2^30,
            s.thunks, s.equiv_chunks, s.strong, s.to_delete, s.mempool)
    flush(stdout)
    D = L = nothing
end
