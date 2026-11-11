# Conversions performed, avoided (current version reused) and refreshed after a
# write, for cholesky_mp! with the version records on (shadow_cache=true) and
# off. One process, so the per-process counters see every task. The counts
# depend only on the task graph and the precision map, not on timing or
# hardware. Built tile by tile so it fits a 16 GB allocation at n=16384.
#
#   julia -t 4 --project=<env> benchmark/mp_versions_count.jl [n] [tile]
using Dagger, LinearAlgebra, Random, Printf
try; @eval using BFloat16s; catch; end
n = parse(Int, get(ARGS, 1, "16384")); bs = parse(Int, get(ARGS, 2, "2048"))
nt = n ÷ bs
const X = sort(rand(MersenneTwister(1234), n))   # Gaussian kernel points, as in the tests
function kernel_tile!(T, i, j, x, bs)
    for c in 1:bs, r in 1:bs
        gi, gj = (i - 1) * bs + r, (j - 1) * bs + c
        T[r, c] = exp(-(x[gi] - x[gj])^2 / 0.01) + (gi == gj ? 0.1 : 0.0)
    end
    return nothing
end
function kernel_darray(n, bs)
    D = zeros(Blocks(bs, bs), Float64, n, n)
    Dagger.spawn_datadeps() do
        m = n ÷ bs
        for j in 1:m, i in 1:m
            Dagger.@spawn kernel_tile!(InOut(D.chunks[i, j]), i, j, X, bs)
        end
    end
    return D
end
tile_hashes(D) = [fetch(Dagger.@spawn hash(c)) for c in D.chunks]
counters() = (Dagger.MP_CONVERSIONS[], Dagger.MP_CACHE_HITS[], Dagger.MP_STALE_REFRESHES[])

Dagger.cholesky_mp!(kernel_darray(2bs, bs); accuracy=1e-6, shadow_cache=true)  # compile (top-left 2x2 tiles)
GC.gc()
@printf("n=%d tile=%d  NT=%d\n", n, bs, nt)
println("| lattice | accuracy | demoted tiles | conversions, off | conversions, on | avoided, on | refreshed, on | factor identical |")
println("|---|---|---|---|---|---|---|---|")
flush(stdout)
for lat in ((Float64, Float32, Float16), (Float64, Core.BFloat16, Float16)), acc in (1e-4, 1e-6, 1e-8)
    c0 = counters()
    C, p = Dagger.cholesky_mp!(kernel_darray(n, bs); accuracy=acc, lattice=lat, shadow_cache=false)
    h0 = tile_hashes(C.factors); C = nothing; GC.gc()
    c1 = counters()
    C, _ = Dagger.cholesky_mp!(kernel_darray(n, bs); accuracy=acc, lattice=lat, shadow_cache=true)
    h1 = tile_hashes(C.factors); C = nothing; GC.gc()
    c2 = counters()
    nd = count(p[i, j] !== Float64 for j in 1:nt for i in j+1:nt)
    @printf("| %s | %.0e | %d | %d | %d | %d | %d | %s |\n", join(nameof.(lat), "/"), acc, nd,
            c1[1] - c0[1], c2[1] - c1[1], c2[2] - c1[2], c2[3] - c1[3], h0 == h1)
    flush(stdout)
end
