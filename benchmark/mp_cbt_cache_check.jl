# Item 1: cast-before-transfer with two memory spaces on one node (A100 VRAM +
# host RAM, via a scope over the GPU and two CPU threads of this process).
# Item 2: precision-copy cache, conversions counted at n=16384, tile 1024.
#   julia -t 8 --project=<env with Dagger + CUDA + BFloat16s> benchmark/mp_cbt_cache_check.jl [item1|item2|both]
using Dagger, CUDA, BFloat16s, LinearAlgebra, Random, Printf
what = get(ARGS, 1, "both")
const LAT = (Float64, Float32, Dagger.TF32, BFloat16, Float16)
gpu = Dagger.scope(worker=1, cuda_gpu=1)
function kmat(n)
    x = sort(rand(MersenneTwister(1234), n)); A = Matrix{Float64}(undef, n, n)
    Threads.@threads for j in 1:n; for i in 1:n; A[i,j] = exp(-(x[i]-x[j])^2/0.01); end; end
    A[diagind(A)] .+= 0.1; A
end
ongpu(A, bs) = Dagger.with_options(; scope=gpu) do
    D = zeros(Blocks(bs, bs), Float64, size(A)...); copyto!(D, distribute(A, Blocks(bs, bs))); wait.(D.chunks); D
end
space_kind(s) = s isa Dagger.CPURAMMemorySpace ? :host : occursin("CUDAVRAM", string(typeof(s))) ? :gpu : :other
nelem(a) = a isa Dagger.ChunkView ? prod(length, a.slices) : prod(size(a.domain))
# Per (direction, eltype): copies and bytes from the accounting; and how many
# copies' accounted bytes disagree with the actual size of the copied array
function account(logs)
    acc = Dict{Tuple{Symbol,Any},Vector{Int}}(); mismatches = 0; checked = 0
    for (_, wl) in logs
        haskey(wl, :timeline) || continue
        for i in eachindex(wl[:core])
            e = wl[:core][i]
            (e.category === :datadeps_copy && e.kind === :finish) || continue
            p = wl[:timeline][i]
            src, dst = space_kind(p.from_space), space_kind(p.to_space)
            dir = src === dst ? (p.from_space == p.to_space ? :same : Symbol(src, :_, dst)) : Symbol(src, :_, dst)
            dir === :same && continue
            a = p.from_arg; T = eltype(Dagger.chunktype(a)); b = nelem(a) * sizeof(T)
            v = get!(() -> [0, 0], acc, (dir, T)); v[1] += 1; v[2] += b
            if a isa Dagger.Chunk
                actual = try sizeof(fetch(a; raw=true)) catch; -1 end
                checked += 1; actual == b || (mismatches += 1)
            end
        end
    end
    return acc, checked, mismatches
end
fmt(acc) = join(("$(d) $(nameof(T)): $(v[1])x $(round(v[2]/2^20; digits=2)) MiB" for ((d, T), v) in sort(collect(acc); by=x->(string(x[1][1]), string(x[1][2])))), "; ")
resid(A, C) = (L = tril(collect(C.factors)); norm(A - L * L') / norm(A))
hist(p) = (c = Dict{DataType,Int}(); for j in 1:size(p,2), i in j:size(p,1); c[p[i,j]] = get(c,p[i,j],0)+1; end; join((get(c,T,0) for T in LAT), "/"))

if what in ("item1", "both")
    println("## Item 1: cast before transfer, GPU + host memory spaces (n=4096, tile 512)")
    cpu_threads = Dagger.scope(worker=1, threads=[2, 3])
    mixed = Dagger.UnionScope(gpu, cpu_threads)
    A = kmat(4096)
    for acc in (1e-4, 1e-6), cbt in (false, true)
        D = ongpu(A, 512)
        Dagger.with_options(; scope=mixed) do                     # warmup
            Dagger.cholesky_mp!(copy(D); accuracy=acc, lattice=LAT, cast_before_transfer=true)
        end
        Dagger.enable_logging!(; timeline=true, all_task_deps=false, tasknames=false)
        C, pmap, _ = Dagger.with_options(; scope=mixed) do
            Dagger.cholesky_mp!(D; accuracy=acc, lattice=LAT, cast_before_transfer=true)
        end
        wait.(C.factors.chunks); CUDA.synchronize()
        acct, checked, bad = account(Dagger.fetch_logs!()); Dagger.disable_logging!()
        tot = sum(v[2] for v in values(acct); init=0) / 2^20
        f64 = sum((v[2] for ((d, T), v) in acct if T === Float64); init=0) / 2^20
        r = resid(A, C)
        @printf("acc=%.0e cbt=%-5s | moved %.2f MiB (Float64 %.2f) | %s | accounting checked %d copies, %d size mismatches | resid %.3e (%.3f of acc) | tiles %s\n",
                acc, cbt, tot, f64, fmt(acct), checked, bad, r, r / acc, hist(pmap))
        flush(stdout)
    end
end

if what in ("item2", "both")
    println("\n## Item 2: precision-copy cache (n=16384, tile 1024, one GPU)")
    A = kmat(16384); D0 = ongpu(A, 1024)
    for cbt in (false, true), cache in (false, true)
        D = Dagger.with_options(() -> copy(D0); scope=gpu); wait.(D.chunks)
        c0, h0 = Dagger.MP_CONVERSIONS[], Dagger.MP_CACHE_HITS[]
        t = @elapsed begin
            C, pmap, _ = Dagger.with_options(; scope=gpu) do
                Dagger.cholesky_mp!(D; accuracy=1e-6, lattice=LAT, cast_before_transfer=true, shadow_cache=cache)
            end
            wait.(C.factors.chunks); CUDA.synchronize()
        end
        conv, hits = Dagger.MP_CONVERSIONS[] - c0, Dagger.MP_CACHE_HITS[] - h0
        demoted = count(I -> I[1] > I[2] && pmap[I] !== Float64, CartesianIndices(pmap))
        r = resid(A, C)
        @printf("cbt=%-5s cache=%-5s | demotions %d | kernel cast-up conversions %d | cache hits %d | %.2f s (1 run, not a timing) | resid %.3e\n",
                cbt, cache, demoted, conv, hits, t, r)
        flush(stdout)
    end
end
