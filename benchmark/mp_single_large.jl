# Large single-GPU runs (n=32768 and up) of Float64 / mixed / mixed+recheck,
# with the residual computed once per configuration, outside the timing, in a
# memory-lean way. The 3-matrix residual in mp_cholesky.jl does not fit next to
# the DArrays at n=32768 on a 40 GB device.
#
#   DAGGER_CUDA_TASK_POOL=1 julia -t 16 --project=<env with Dagger + CUDA + BFloat16s> \
#       benchmark/mp_single_large.jl [out.csv]
#
# Per (tile, accuracy, variant): one warmup, DAGGER_MP_REPS timed runs (median),
# then the factor of the last run is gathered to the host, every device array
# is released, and the residual is computed on the device as
#     R = A; R -= L*L' (one in-place GEMM), ||R||_F / ||A||_F
# so it holds two n x n Float64 matrices at a time.
#
# Environment: DAGGER_MP_N (default 32768), DAGGER_MP_TILES (1024,2048,4096),
# DAGGER_MP_ACCS (1e-4,1e-6,1e-8), DAGGER_MP_VARIANTS (f64,mp,mp_recheck),
# DAGGER_MP_REPS (3), DAGGER_MP_GPU (1).
using Dagger, CUDA, BFloat16s, LinearAlgebra, Random, Printf, Statistics, Dates

envlist(name, default, f) = map(f, split(replace(get(ENV, name, default), ':' => ','), ','; keepempty=false))
const N = parse(Int, get(ENV, "DAGGER_MP_N", "32768"))
const TILES = envlist("DAGGER_MP_TILES", "1024,2048,4096", s -> parse(Int, s))
const ACCS = envlist("DAGGER_MP_ACCS", "1e-4,1e-6,1e-8", s -> parse(Float64, s))
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,mp,mp_recheck", String)
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "3"))
const GPU = parse(Int, get(ENV, "DAGGER_MP_GPU", "1"))
const OUT = get(ARGS, 1, "mp_single_large.csv")
const SCOPE = Dagger.scope(worker=1, cuda_gpu=GPU)
const LATTICE = (Float64, Float32, Dagger.TF32, BFloat16, Float16)

function kernel_matrix(n)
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
reclaim!() = (GC.gc(); CUDA.reclaim())
function place(A, bs)
    Dagger.with_options(; scope=SCOPE) do
        D = zeros(Blocks(bs, bs), Float64, size(A)...)
        copyto!(D, distribute(A, Blocks(bs, bs)))
        wait.(D.chunks); D
    end
end
fresh(D) = (C = Dagger.with_options(() -> copy(D); scope=SCOPE); wait.(C.chunks); CUDA.synchronize(); C)

function run_variant(v, D, acc)
    F, pmap = Dagger.with_options(; scope=SCOPE) do
        if v == "f64"
            L, info = LinearAlgebra._chol!(D, LowerTriangular)
            info == 0 || error("Float64 Cholesky failed (info=$info)")
            parent(L), nothing
        elseif v == "mp"
            C, p, _ = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE); C.factors, p
        elseif v == "mp_recheck"
            C, _, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, recheck_on_factor=true); C.factors, s.runtime_map
        else
            error("unknown variant $v")
        end
    end
    wait.(F.chunks); CUDA.synchronize()
    return F, pmap
end

# ||A - L L'||_F / ||A||_F with two n x n device matrices
function lean_residual(A::Matrix{Float64}, L::Matrix{Float64})
    R = CuArray(A); Ld = CuArray(L)
    nA = norm(R)
    CUDA.CUBLAS.gemm!('N', 'T', -1.0, Ld, Ld, 1.0, R)
    r = Float64(norm(R) / nA)
    CUDA.unsafe_free!(R); CUDA.unsafe_free!(Ld); reclaim!()
    return r
end

lower_hist(p) = (c = Dict{DataType,Int}(); for j in 1:size(p, 2), i in j:size(p, 1); c[p[i, j]] = get(c, p[i, j], 0) + 1; end; c)
hist_str(p) = p === nothing ? "" : join((string(get(lower_hist(p), T, 0)) for T in LATTICE), "/")
dagger_commit() = (dir = dirname(dirname(pathof(Dagger)));
                   c = try readchomp(`git -C $dir rev-parse --short HEAD`) catch; "unknown" end;
                   d = try !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`)) catch; false end;
                   d ? c * "+dirty" : c)

function main()
    header = ["# date=$(now()) host=$(gethostname()) device=$(CUDA.name(CUDA.device())) driver=$(CUDA.driver_version()) runtime=$(CUDA.runtime_version()) CUDA.jl=$(pkgversion(CUDA))",
              "# julia=$(VERSION) threads=$(Threads.nthreads()) dagger=$(pkgversion(Dagger)) dagger_commit=$(dagger_commit()) DAGGER_CUDA_TASK_POOL=$(get(ENV, "DAGGER_CUDA_TASK_POOL", "0")) reps=$REPS (median; warmup excluded)",
              "# lattice=$(join(string.(nameof.(LATTICE)), '/')); residual computed once per row, outside the timing",
              "n,tile,accuracy,variant,median_s,min_s,max_s,speedup_vs_f64,tflops,residual,residual_over_accuracy,hist_lower"]
    open(io -> foreach(l -> println(io, l), header), OUT, "w"); foreach(println, header)
    A = kernel_matrix(N)
    flops = N^3 / 3
    for bs in TILES
        N % bs == 0 || continue
        t64 = NaN
        for acc in ACCS, v in VARIANTS
            (v == "f64" && acc != first(ACCS)) && continue
            D0 = place(A, bs)
            run_variant(v, fresh(D0), acc)                       # warmup
            reclaim!()
            times = Float64[]; F = nothing; pmap = nothing
            for _ in 1:REPS
                D = fresh(D0); GC.gc()
                t0 = time_ns()
                F, pmap = run_variant(v, D, acc)
                push!(times, (time_ns() - t0) / 1e9)
                rep_done = length(times) == REPS
                rep_done || (F = nothing; D = nothing; reclaim!())
            end
            med = median(times); v == "f64" && (t64 = med)
            # Residual outside the timing: host factor, then release device memory
            L = tril(collect(F)); F = nothing; D0 = nothing; reclaim!()
            r = lean_residual(A, L); L = nothing; GC.gc()
            row = @sprintf("%d,%d,%s,%s,%.4f,%.4f,%.4f,%.3f,%.2f,%.3e,%s,%s", N, bs,
                           v == "f64" ? "any" : string(acc), v, med, minimum(times), maximum(times),
                           t64 / med, flops / med / 1e12, r,
                           v == "f64" ? "" : @sprintf("%.3e", r / acc), hist_str(pmap))
            println(row); flush(stdout); open(io -> println(io, row), OUT, "a")
        end
    end
end
main()
