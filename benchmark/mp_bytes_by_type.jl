# Bytes Datadeps copies between memory spaces during cholesky_mp!, by element
# type, with 2 Distributed workers (CPU). Used to report Step 1's before/after.
#
#   julia -t 2 --project=<env with Dagger> benchmark/mp_bytes_by_type.jl [label] [kw=value ...]
# kw: cast_before_transfer=true|false (passed through when given)
using Distributed
addprocs(2; lazy=false, exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger, LinearAlgebra, Random
using Printf

label = get(ARGS, 1, "run")
kws = Dict{Symbol,Any}()
for a in ARGS[2:end]
    k, v = split(a, '=')
    kws[Symbol(k)] = v == "true" ? true : v == "false" ? false : v
end

# Float64 bytes are split: `:F64_demoted` counts copies of the Float64
# originals of demoted tiles (identified by chunk handle), `Float64` the rest.
function bytes_by_type(logs, demoted_handles=Set())
    out = Dict{Any,Int}()
    for (_, wl) in logs
        haskey(wl, :timeline) || continue
        for i in eachindex(wl[:core])
            e = wl[:core][i]
            (e.category === :datadeps_copy && e.kind === :finish) || continue
            p = wl[:timeline][i]
            p.from_space == p.to_space && continue
            a = p.from_arg
            T = eltype(Dagger.chunktype(a))
            c = a isa Dagger.ChunkView ? a.chunk : a
            key = T === Float64 && c isa Dagger.Chunk && c.handle in demoted_handles ? :F64_demoted : T
            out[key] = get(out, key, 0) + (a isa Dagger.ChunkView ? prod(length, a.slices) : prod(size(a.domain))) * sizeof(T)
        end
    end
    return out
end

x = sort(rand(MersenneTwister(1234), 1024))
A = [exp(-(x[i] - x[j])^2 / 0.01) for i in 1:1024, j in 1:1024]; A[diagind(A)] .+= 0.1
DA = distribute(A, Blocks(128, 128))
for acc in (1e-4, 1e-6)
    Dagger.cholesky_mp!(copy(DA); accuracy=acc, kws...)          # warmup
    D = copy(DA)
    Dagger.enable_logging!(; timeline=true, all_task_deps=false, tasknames=false)
    C, pmap = Dagger.cholesky_mp!(D; accuracy=acc, kws...)
    raw(x) = x isa Dagger.DTask ? fetch(x; raw=true) : x
    dem = Set(raw(D.chunks[i, j]).handle for j in 1:8 for i in j+1:8 if pmap[i, j] !== Float64)
    b = bytes_by_type(Dagger.fetch_logs!(), dem)
    Dagger.disable_logging!()
    L = tril(collect(C.factors)); r = norm(A - L * L') / norm(A)
    nd = count(pmap[i, j] !== Float64 for j in 1:8 for i in j+1:8)
    @printf("%s acc=%.0e demoted=%d residual/acc=%.3g  bytes: %s\n", label, acc, nd, r / acc,
            join(("$(T isa Symbol ? T : nameof(T))=$(round(v / 2^20; digits=2)) MiB" for (T, v) in sort(collect(b); by=x -> string(x[1]))), "  "))
end
