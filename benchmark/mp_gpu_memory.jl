# Device memory across repeated cholesky_mp! calls (invariant I5: no growth
# over the calls) and the factor's residual, on one GPU. With no functional
# GPU it runs on host tiles, for a dry run of the script itself.
#
#   julia -t <n> --project=<env with Dagger, CUDA, BFloat16s> benchmark/mp_gpu_memory.jl \
#       <out.csv> [n=32768] [tile=4096] [calls=20] [accuracy=1e-6] [kw=value ...]
#
# kw values are passed to cholesky_mp! (shadow_cache=true|false). One CSV row
# per call: call, seconds, used/cached/free device bytes after the call (after
# GC), and the residual of the last call. Peak memory is sampled outside this
# script (nvidia-smi in the job).
using Dagger, LinearAlgebra, Random, Printf, Dates
try; @eval using BFloat16s; catch; end
const HAVE_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

out = ARGS[1]
n = parse(Int, get(ARGS, 2, "32768")); bs = parse(Int, get(ARGS, 3, "4096"))
calls = parse(Int, get(ARGS, 4, "20")); acc = parse(Float64, get(ARGS, 5, "1e-6"))
kws = Dict{Symbol,Any}()
for a in ARGS[6:end]
    k, v = split(a, '='; limit=2)
    kws[Symbol(k)] = v == "true" ? true : v == "false" ? false : v
end
nt = n ÷ bs
scope = HAVE_CUDA ? Dagger.scope(worker=1, cuda_gpu=1) : Dagger.scope(worker=1)
println("host=$(gethostname()) cuda=$HAVE_CUDA n=$n tile=$bs calls=$calls accuracy=$acc kws=$kws ",
        "DAGGER_MP_POOL_KEEP=$(get(ENV, "DAGGER_MP_POOL_KEEP", "0"))")
HAVE_CUDA && println(CUDA.name(CUDA.device()), ", ", CUDA.total_memory() ÷ 2^20, " MiB")

# Gaussian kernel tiles, built on the device tile by tile (no dense host copy)
const X = sort(rand(MersenneTwister(1234), n))
function kernel_tile!(T, i, j, x, bs)
    h = Matrix{Float64}(undef, bs, bs)
    for c in 1:bs, r in 1:bs
        gi, gj = (i - 1) * bs + r, (j - 1) * bs + c
        h[r, c] = exp(-(x[gi] - x[gj])^2 / 0.01) + (gi == gj ? 0.1 : 0.0)
    end
    copyto!(T, h)
    return nothing
end
# The task reads the points `X` as a global on the host: passed as a task
# argument, Dagger would move it to the task's GPU, where indexing it entry
# by entry is disallowed. Only the tile and integers are arguments.
fill_tile!(T, i, j, bs) = kernel_tile!(T, i, j, X, bs)
function kernel_darray(n, bs)
    Dagger.with_options(; scope) do
        D = zeros(Blocks(bs, bs), Float64, n, n)
        m = n ÷ bs
        Dagger.spawn_datadeps() do
            for j in 1:m, i in 1:m
                Dagger.@spawn fill_tile!(InOut(D.chunks[i, j]), i, j, bs)
            end
        end
        D
    end
end
device_mem() = HAVE_CUDA ? (CUDA.used_memory(), CUDA.cached_memory(), CUDA.free_memory()) :
                           (0, 0, Int(Sys.free_memory()))
# The buffer pool's state on this process (Step 3 code; zeros before it):
# buffers in use and held free, bytes held free, and the lifetime counters
const HAVE_POOL = isdefined(Dagger, :mp_pool_stats)
const HAVE_RELEASES = isdefined(Dagger, :MP_POOL_RELEASES)
function pool_state()
    HAVE_POOL || return (ninuse=0, nfree=0, idle=0, allocs=0, reuses=0, releases=0, shrinks=0)
    s = Dagger.mp_pool_stats()
    return (ninuse=s.ninuse, nfree=s.nfree, idle=sum(values(s.idle); init=0),
            allocs=Dagger.MP_POOL_ALLOCS[], reuses=Dagger.MP_POOL_REUSES[],
            releases=HAVE_RELEASES ? Dagger.MP_POOL_RELEASES[] : -1, shrinks=Dagger.MP_POOL_SHRINKS[])
end
pool_by_type() = isdefined(Dagger, :mp_pool_stats_by_type) ?
    join(("$(nameof(T))$(join(d, 'x')):$(s.inuse)u/$(s.free)f/" *
          (hasproperty(s, :acquired) ? "$(s.acquired)a/$(s.released)r" : "") for ((T, d), s) in
          sort!(collect(Dagger.mp_pool_stats_by_type()); by=x -> string(x[1]))), " ") : ""
function settle!()
    # Until live bytes stop falling: dropping a DArray only queues its release
    # in MemPool (AGENTS.md lesson 77)
    prev = typemax(Int)
    for _ in 1:10
        GC.gc(true)
        HAVE_CUDA && (CUDA.synchronize(); CUDA.reclaim())
        HAVE_CUDA || break
        sleep(0.5)
        cur = CUDA.used_memory()
        cur >= prev && break
        prev = cur
    end
    return nothing
end
# ‖A - LLᵀ‖_F / ‖A‖_F, tile by tile on the host (L tiles fetched one at a time)
function residual(C, n, bs)
    m = n ÷ bs
    Lt = [i >= j ? Array(fetch(C.factors.chunks[i, j])) : nothing for i in 1:m, j in 1:m]
    num = 0.0; den = 0.0
    for j in 1:m, i in j:m
        Aij = Matrix{Float64}(undef, bs, bs); kernel_tile!(Aij, i, j, X, bs)
        S = zeros(bs, bs)
        for k in 1:j
            Li = i == k ? LowerTriangular(Lt[i, k]) : Lt[i, k]
            Lj = j == k ? LowerTriangular(Lt[j, k]) : Lt[j, k]
            S .+= Li * Lj'
        end
        w = i == j ? 1 : 2   # off-diagonal tiles count twice (symmetry)
        i == j && (Aij = tril(Aij); S = tril(S))
        num += w * norm(Aij - S)^2; den += w * norm(Aij)^2
    end
    # the diagonal tiles' strict upper triangle mirrors the lower
    return sqrt(num) / sqrt(den)
end

# Warm-up on a 2x2-tile problem (compilation), then settle
let D = kernel_darray(2bs, bs)
    Dagger.with_options(() -> Dagger.cholesky_mp!(D; accuracy=acc, kws...); scope)
end
settle!()
base = device_mem()
const POOL_COLS = "pool_inuse,pool_free,pool_idle_bytes,pool_allocs,pool_reuses,pool_releases,pool_shrinks"
pool_row(p) = join((p.ninuse, p.nfree, p.idle, p.allocs, p.reuses, p.releases, p.shrinks), ',')
open(out, "w") do io
    println(io, "call,seconds,used_bytes,cached_bytes,free_bytes,residual_over_acc,$POOL_COLS")
    println(io, "0,0,$(base[1]),$(base[2]),$(base[3]),,$(pool_row(pool_state()))")
end
println("before: used=$(base[1] ÷ 2^20) MiB cached=$(base[2] ÷ 2^20) MiB free=$(base[3] ÷ 2^20) MiB")
for c in 1:calls
    D = kernel_darray(n, bs)
    t = @elapsed begin
        C, pmap = Dagger.with_options(() -> Dagger.cholesky_mp!(D; accuracy=acc, kws...); scope)
    end
    r = c == calls ? residual(C, n, bs) / acc : NaN
    C = nothing; D = nothing
    settle!()
    u, k, f = device_mem()
    p = pool_state()
    open(io -> println(io, "$c,$t,$u,$k,$f,$(isnan(r) ? "" : r),$(pool_row(p))"), out, "a")
    @printf("call %2d  %.2f s  used=%d MiB cached=%d MiB free=%d MiB  pool: %d in use, %d free (%d MiB), acq=%d rel=%d shrinks=%d  %s%s\n",
            c, t, u ÷ 2^20, k ÷ 2^20, f ÷ 2^20, p.ninuse, p.nfree, p.idle ÷ 2^20, p.allocs + p.reuses, p.releases,
            p.shrinks, pool_by_type(), isnan(r) ? "" : @sprintf("  residual/acc=%.3g", r))
end
last = device_mem()
@printf("growth over %d calls: used %+d MiB, cached %+d MiB\n", calls, (last[1] - base[1]) ÷ 2^20, (last[2] - base[2]) ÷ 2^20)
