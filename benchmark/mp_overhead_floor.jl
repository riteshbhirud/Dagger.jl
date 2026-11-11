# How much of mixed precision's single-GPU slowdown is Dagger's own overhead?
#
# One A100, n=16384, tile 2048, accuracy 1e-6 (env-overridable). Measures:
#   1. Dagger wall time: Float64 (`_chol!`), mixed (`cholesky_mp!`), and mixed
#      with the demotion fused into its trsm task (`fuse_demote=true`, the
#      default since the task-count fixes; `mp` here passes `false`)
#   2. kernel-only floors: the exact kernel sequence of each, with no Dagger
#      tasks. The same per-tile device arrays and the same kernel methods
#      (cuSOLVER potrf, cuBLAS trsm/syrk/gemm, CUDAExt's `Dagger.mp_*!`),
#      called in a plain loop on one stream. The mixed floor also runs the
#      tile norms and `precision_map`, as `cholesky_mp!` does inside its
#      timing, and must produce the same precision map
#   3. a mixed floor with the Float32 -> Float64 accumulate pass skipped. Not a
#      correct factorization: it bounds what accumulating straight into the
#      Float64 tile (gemmEx with a Float64 C, which cuBLAS does not support;
#      see gemmex_f64_output_probe.jl) could save
#   4. tasks per Dagger variant (`:compute` events in a logged run)
#
# Per-task overhead is calibrated on Float64, (Dagger - floor) / tasks, and
# applied to the mixed variants' extra tasks.
#
#   DAGGER_CUDA_TASK_POOL=1 julia -t 4 --project=<env with Dagger + CUDA + BFloat16s> \
#       benchmark/mp_overhead_floor.jl [out.csv]
using Dagger, CUDA, CUDA.CUBLAS, CUDA.CUSOLVER, LinearAlgebra, Random, Printf, Statistics, BFloat16s

const N = parse(Int, get(ENV, "DAGGER_MP_N", "16384"))
const BS = parse(Int, get(ENV, "DAGGER_MP_TILE", "2048"))
const ACC = parse(Float64, get(ENV, "DAGGER_MP_ACC", "1e-6"))
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "5"))
const OUT = get(ARGS, 1, "mp_overhead_floor.csv")
const SCOPE = Dagger.scope(worker=1, cuda_gpu=1)
const LATTICE = (Float64, Float32, Dagger.TF32, BFloat16, Float16)
const CUDAExt = Base.get_extension(Dagger, :CUDAExt)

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

# --- Dagger --------------------------------------------------------------
function place(A, bs)
    Dagger.with_options(; scope=SCOPE) do
        D = zeros(Blocks(bs, bs), Float64, size(A)...)
        copyto!(D, distribute(A, Blocks(bs, bs)))
        wait.(D.chunks); D
    end
end
fresh(D) = (C = Dagger.with_options(() -> copy(D); scope=SCOPE); wait.(C.chunks); CUDA.synchronize(); C)
function run_dagger(v, D)
    F, pmap = Dagger.with_options(; scope=SCOPE) do
        if v == "f64"
            L, info = LinearAlgebra._chol!(D, LowerTriangular)
            info == 0 || error("Float64 Cholesky failed (info=$info)")
            parent(L), nothing
        elseif v == "mp"
            C, p, _ = Dagger.cholesky_mp!(D; accuracy=ACC, lattice=LATTICE); C.factors, p
        elseif v == "mp_fused"
            C, p, _ = Dagger.cholesky_mp!(D; accuracy=ACC, lattice=LATTICE); C.factors, p
        end
    end
    wait.(F.chunks); CUDA.synchronize()
    return F, pmap
end
function compute_events(logs)
    n = 0
    for (_, wl) in logs, e in wl[:core]
        e.category === :compute && e.kind === :finish && (n += 1)
    end
    return n
end

# --- Kernel-only floors ----------------------------------------------------
device_tiles(A, bs) = [CuArray(A[(i-1)*bs+1:i*bs, (j-1)*bs+1:j*bs]) for i in 1:size(A, 1)÷bs, j in 1:size(A, 2)÷bs]
copy_tiles(T) = (C = map(copy, T); CUDA.synchronize(); C)

potrf!(A) = ((_, info) = CUSOLVER.potrf!('L', A); info == 0 || error("potrf failed (info=$info)"))

# `_chol!(D, LowerTriangular)`'s kernels, in its loop order
function floor_f64!(T)
    nt = size(T, 1)
    for k in 1:nt
        potrf!(T[k, k])
        for m in k+1:nt
            CUBLAS.trsm!('R', 'L', 'T', 'N', 1.0, T[k, k], T[m, k])
        end
        for n in k+1:nt
            CUBLAS.syrk!('L', 'N', -1.0, T[n, k], 1.0, T[n, n])
            for m in n+1:nt
                CUBLAS.gemm!('N', 'T', -1.0, T[m, k], T[n, k], 1.0, T[m, n])
            end
        end
    end
end

# `Dagger.mp_gemm!`/`mp_syrk!` (CUDAExt) without the final accumulate into C
function gemm_noacc!(A, B, C, tf32)
    Th = Dagger._mp_higher(eltype(A), eltype(B))
    # A Float64 product goes straight into the Float64 tile (plain gemm):
    # there is no accumulate pass to skip
    Th === Float64 && return Dagger.mp_gemm!('N', 'T', -1.0, A, B, 1.0, C, tf32)
    Ah, Bh = Dagger._mp_convert(Th, A), Dagger._mp_convert(Th, B)
    P = CuMatrix{Float32}(undef, size(A, 1), size(B, 1))
    CUDAExt._mp_with_tf32(() -> CUBLAS.gemmEx!('N', 'T', 1f0, Ah, Bh, 0f0, P), tf32 && Th === Float32)
end
function syrk_noacc!(A, tf32)
    P = CuMatrix{Float32}(undef, size(A, 1), size(A, 1))
    if eltype(A) <: Union{Float16,BFloat16}
        CUBLAS.gemmEx!('N', 'T', 1f0, A, A, 0f0, P)
    else
        CUDAExt._mp_with_tf32(() -> CUBLAS.syrk!('L', 'N', 1f0, A, 0f0, P), tf32)
    end
end

# `_cholesky_mp!`'s kernels, in its loop order, with the same shadow and
# cast-up rules. Returns the precision map and the kernel-call counts.
function floor_mp!(T; acc::Bool=true)
    nt = size(T, 1)
    counts = Dict{Symbol,Int}()
    tick(s) = (counts[s] = get(counts, s, 0) + 1)
    # The tile norms as `cholesky_mp!` computes them: one batched call
    tick(:norm); sq = reshape(Dagger._tiles_norm_sq(vec(T)...), size(T))
    pmap = Dagger.precision_map(sqrt.(sq), sqrt(sum(sq)), ACC; lattice=LATTICE,
                                tile_elems=length(T[1, 1]))
    planned(m, k) = m > k ? pmap[m, k] : Float64
    use_shadow(m, k, other) = (p = planned(m, k); p !== Float64 && Dagger._mp_key(p) <= Dagger._mp_key(other))
    used = Set{Tuple{Int,Int}}()
    for k in 1:nt, n in k+1:nt
        use_shadow(n, k, planned(n, k)) && push!(used, (n, k))
        for m in n+1:nt
            use_shadow(m, k, planned(n, k)) && push!(used, (m, k))
            use_shadow(n, k, planned(m, k)) && push!(used, (n, k))
        end
    end
    shadow = Dict(mk => (tick(:alloc_shadow); Dagger._mp_alloc_shadow(planned(mk...), T[mk...])) for mk in used)
    src(m, k, other) = use_shadow(m, k, other) ? (shadow[(m, k)], planned(m, k)) : (T[m, k], Float64)
    for k in 1:nt
        tick(:potrf); potrf!(T[k, k])
        for m in k+1:nt
            tick(:trsm); CUBLAS.trsm!('R', 'L', 'T', 'N', 1.0, T[k, k], T[m, k])
            haskey(shadow, (m, k)) && (tick(:demote); Dagger.demote!(shadow[(m, k)], T[m, k]))
        end
        for n in k+1:nt
            a, pa = src(n, k, planned(n, k))
            if pa === Float64
                tick(:syrk); CUBLAS.syrk!('L', 'N', -1.0, a, 1.0, T[n, n])
            else
                tick(:mp_syrk)
                acc ? Dagger.mp_syrk!('L', 'N', -1.0, a, 1.0, T[n, n], pa === Dagger.TF32) : syrk_noacc!(a, pa === Dagger.TF32)
            end
            for m in n+1:nt
                a, pa = src(m, k, planned(n, k))
                b, pb = src(n, k, planned(m, k))
                if pa === Float64 && pb === Float64
                    tick(:gemm); CUBLAS.gemm!('N', 'T', -1.0, a, b, 1.0, T[m, n])
                else
                    tick(:mp_gemm)
                    tf32 = pa === Dagger.TF32 && pb === Dagger.TF32
                    acc ? Dagger.mp_gemm!('N', 'T', -1.0, a, b, 1.0, T[m, n], tf32) : gemm_noacc!(a, b, T[m, n], tf32)
                end
            end
        end
    end
    return pmap, counts
end

function time_floor(f, T0)
    f(copy_tiles(T0))                               # warmup
    ts = map(1:REPS) do _
        T = copy_tiles(T0); GC.gc()
        CUDA.synchronize(); t = time_ns(); f(T); CUDA.synchronize()
        (time_ns() - t) / 1e9
    end
    return median(ts), ts
end
# Variants are interleaved rep by rep, so drift on a shared node hits all of
# them alike
function time_dagger_all(vs, D0)
    foreach(v -> run_dagger(v, fresh(D0)), vs)     # warmup
    ts = Dict(v => Float64[] for v in vs)
    for _ in 1:REPS, v in vs
        D = fresh(D0); GC.gc()
        t = time_ns(); run_dagger(v, D)
        push!(ts[v], (time_ns() - t) / 1e9)
    end
    return ts
end
function count_tasks(v, D0)
    D = fresh(D0); GC.gc()
    Dagger.enable_logging!(; all_task_deps=false, tasknames=false)
    run_dagger(v, D)
    ntasks = compute_events(Dagger.fetch_logs!())
    Dagger.disable_logging!()
    return ntasks
end
lower_tiles(X, nt, bs) = [X[(i-1)*bs+1:i*bs, (j-1)*bs+1:j*bs] for i in 1:nt, j in 1:nt]
maxdiff_lower(T, X, nt, bs) = maximum(maximum(abs.(tril(Array(T[i, j]) .- X[(i-1)*bs+1:i*bs, (j-1)*bs+1:j*bs], i == j ? 0 : size(X, 1))))
                                      for i in 1:nt, j in 1:nt if i >= j)

function main()
    nt = N ÷ BS
    println("# ", gethostname(), " ", CUDA.name(CUDA.device()), " julia=", VERSION, " threads=", Threads.nthreads(),
            " CUDA.jl=", pkgversion(CUDA), " DAGGER_CUDA_TASK_POOL=", get(ENV, "DAGGER_CUDA_TASK_POOL", "0"))
    println("# n=$N tile=$BS (NT=$nt) accuracy=$ACC reps=$REPS (median; warmup excluded)")
    A = kernel_matrix(N)
    D0 = place(A, BS)
    T0 = device_tiles(A, BS)

    res = Dict{String,Any}()
    vs = ("f64", "mp", "mp_fused")
    tsd = time_dagger_all(vs, D0)
    for v in vs
        ts = tsd[v]; med = median(ts); ntasks = count_tasks(v, D0)
        res[v] = (; med, ts, ntasks)
        @printf("dagger %-9s median %.4f s  runs %s  tasks %d\n", v, med, join((@sprintf("%.4f", t) for t in ts), "/"), ntasks)
    end

    # Correctness: the fused and unfused factors must be bit-identical, and the
    # floors must match Dagger's factors (same kernels, same update order)
    fused_identical, d64, dmp = missing, missing, missing
    counts = Dict{Symbol,Int}()
    if get(ENV, "DAGGER_MP_CHECK", "1") == "1"
    Fmp, pmap_dagger = run_dagger("mp", fresh(D0)); Xmp = collect(Fmp); Fmp = nothing
    Ffu, _ = run_dagger("mp_fused", fresh(D0)); Xfu = collect(Ffu); Ffu = nothing
    fused_identical = tril(Xmp) == tril(Xfu); Xfu = nothing
    F64, _ = run_dagger("f64", fresh(D0)); X64 = collect(F64); F64 = nothing; GC.gc()

    Tf = copy_tiles(T0); floor_f64!(Tf); CUDA.synchronize()
    d64 = maxdiff_lower(Tf, X64, nt, BS); Tf = nothing
    Tm = copy_tiles(T0); pmap_floor, counts = floor_mp!(Tm); CUDA.synchronize()
    dmp = maxdiff_lower(Tm, Xmp, nt, BS); Tm = nothing
    pmap_floor == pmap_dagger || error("floor precision map differs from cholesky_mp!'s")
    X64 = nothing; Xmp = nothing; GC.gc()
    println("check: fused == unfused bit-identical: $fused_identical; floor vs Dagger max |ΔL|: Float64 $d64, mixed $dmp; precision maps equal")
    else
    _, counts = floor_mp!(copy_tiles(T0)); CUDA.synchronize()
    end
    println("mixed kernel calls: ", join(("$k=$v" for (k, v) in sort(collect(counts))), " "))

    f64_floor, f64_fts = time_floor(floor_f64!, T0)
    mp_floor, mp_fts = time_floor(T -> floor_mp!(T), T0)
    mp_noacc, mp_nts = time_floor(T -> floor_mp!(T; acc=false), T0)
    for (name, med, ts) in (("floor f64", f64_floor, f64_fts), ("floor mp", mp_floor, mp_fts), ("floor mp no-acc", mp_noacc, mp_nts))
        @printf("%-16s median %.4f s  runs %s\n", name, med, join((@sprintf("%.4f", t) for t in ts), "/"))
    end

    # Per-task overhead, calibrated on Float64, applied to mixed's extra tasks
    o = (res["f64"].med - f64_floor) / res["f64"].ntasks
    open(OUT, "w") do io
        println(io, "# ", gethostname(), " ", CUDA.name(CUDA.device()), " threads=", Threads.nthreads(),
                " DAGGER_CUDA_TASK_POOL=", get(ENV, "DAGGER_CUDA_TASK_POOL", "0"), " n=$N tile=$BS accuracy=$ACC reps=$REPS")
        println(io, "# fused_bit_identical=$fused_identical floor_maxdiff_f64=$d64 floor_maxdiff_mp=$dmp")
        println(io, "# mixed kernel calls: ", join(("$k=$v" for (k, v) in sort(collect(counts))), " "))
        println(io, "row,median_s,runs,tasks")
        for v in ("f64", "mp", "mp_fused")
            println(io, "dagger_$v,", res[v].med, ",", join(res[v].ts, "/"), ",", res[v].ntasks)
        end
        println(io, "floor_f64,", f64_floor, ",", join(f64_fts, "/"), ",")
        println(io, "floor_mp,", mp_floor, ",", join(mp_fts, "/"), ",")
        println(io, "floor_mp_noacc,", mp_noacc, ",", join(mp_nts, "/"), ",")
    end
    @printf("\nper-task overhead (Float64 calibration): %.1f µs\n", o * 1e6)
    for v in ("mp", "mp_fused")
        gap = res[v].med - res["f64"].med
        dtasks = res[v].ntasks - res["f64"].ntasks
        @printf("%-9s gap vs f64 %+.4f s | kernel floor gap %+.4f s (%.0f%%) | %+d tasks x overhead = %+.4f s (%.0f%%) | unexplained %+.4f s\n",
                v, gap, mp_floor - f64_floor, 100 * (mp_floor - f64_floor) / gap, dtasks, dtasks * o,
                100 * dtasks * o / gap, gap - (mp_floor - f64_floor) - dtasks * o)
    end
    println("wrote ", OUT)
end
main()
