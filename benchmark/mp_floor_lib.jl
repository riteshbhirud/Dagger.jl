# Kernel-only floors on one CUDA GPU, for tiled Cholesky and GEMM: the exact kernel
# sequence of Dagger's Float64 `_chol!(…, LowerTriangular)` and of
# `cholesky_mp!` (default options), called in a plain loop on one stream with
# no Dagger tasks. Same per-tile device arrays, same kernel methods (cuSOLVER
# potrf, cuBLAS trsm/syrk/gemm, CUDAExt's `Dagger.mp_syrk!`/`mp_gemm!`), same
# precision map. Validated against Dagger's factors: exact match
# (benchmark/results/overhead-floor-2026-10-27).
#
# Included by benchmark scripts after `using Dagger, CUDA, LinearAlgebra`.
using CUDA.CUBLAS, CUDA.CUSOLVER

const _CUDAExt = Base.get_extension(Dagger, :CUDAExt)

device_tiles(A, bs) = [CuArray(A[(i-1)*bs+1:i*bs, (j-1)*bs+1:j*bs]) for i in 1:size(A, 1)÷bs, j in 1:size(A, 2)÷bs]
copy_tiles(T) = (C = map(copy, T); CUDA.synchronize(); C)
free_tiles!(T) = foreach(CUDA.unsafe_free!, T)

floor_potrf!(A) = ((_, info) = CUSOLVER.potrf!('L', A); info == 0 || error("potrf failed (info=$info)"))

function floor_f64!(T)
    nt = size(T, 1)
    for k in 1:nt
        floor_potrf!(T[k, k])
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

# `_cholesky_mp!` with default options (fused demote, no cast-before-transfer,
# no cache): one batched tile-norm call, the precision map, shadows allocated
# up front, then trsm+demote, syrk and gemm with the cast-up rule. Returns
# the precision map.
function floor_mp!(T, accuracy, lattice)
    nt = size(T, 1)
    sq = reshape(Dagger._tiles_norm_sq(vec(T)...), size(T))
    pmap = Dagger.precision_map(sqrt.(sq), sqrt(sum(sq)), accuracy; lattice)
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
    shadow = Dict(mk => Dagger._mp_alloc_shadow(planned(mk...), T[mk...]) for mk in used)
    src(m, k, other) = use_shadow(m, k, other) ? (shadow[(m, k)], planned(m, k)) : (T[m, k], Float64)
    for k in 1:nt
        floor_potrf!(T[k, k])
        for m in k+1:nt
            CUBLAS.trsm!('R', 'L', 'T', 'N', 1.0, T[k, k], T[m, k])
            haskey(shadow, (m, k)) && Dagger.demote!(shadow[(m, k)], T[m, k])
        end
        for n in k+1:nt
            a, pa = src(n, k, planned(n, k))
            if pa === Float64
                CUBLAS.syrk!('L', 'N', -1.0, a, 1.0, T[n, n])
            else
                Dagger.mp_syrk!('L', 'N', -1.0, a, 1.0, T[n, n], pa === Dagger.TF32)
            end
            for m in n+1:nt
                a, pa = src(m, k, planned(n, k))
                b, pb = src(n, k, planned(m, k))
                if pa === Float64 && pb === Float64
                    CUBLAS.gemm!('N', 'T', -1.0, a, b, 1.0, T[m, n])
                else
                    Dagger.mp_gemm!('N', 'T', -1.0, a, b, 1.0, T[m, n], pa === Dagger.TF32 && pb === Dagger.TF32)
                end
            end
        end
    end
    foreach(CUDA.unsafe_free!, values(shadow))
    return pmap
end

# Median wall time of `f(tiles)` over `reps` runs on fresh copies of `T0`
# (one warmup excluded); returns (median, all times, result of the last run)
function time_floor(f, T0, reps)
    T = copy_tiles(T0); f(T); free_tiles!(T)
    out = nothing
    ts = map(1:reps) do _
        T = copy_tiles(T0); GC.gc()
        CUDA.synchronize(); t = time_ns(); out = f(T); CUDA.synchronize()
        dt = (time_ns() - t) / 1e9
        free_tiles!(T)
        dt
    end
    return median(ts), ts, out
end

# --- GEMM: `C = A * B` as `mul!` and `gemm_mp!` issue it ---------------------
# Tile grids TA (mt x kt), TB (kt x nt), TC (mt x nt); C tiles are visited in
# `gemm_dagger!`'s diagonal order with each tile's k sequence unchanged.
function floor_gemm_f64!(TC, TA, TB)
    mt, nt = size(TC); kt = size(TA, 2)
    for d in 0:mt-1, n in 1:nt
        m = mod(n - 1 + d, mt) + 1
        for k in 1:kt
            CUBLAS.gemm!('N', 'N', 1.0, TA[m, k], TB[k, n], k == 1 ? 0.0 : 1.0, TC[m, n])
        end
    end
end

# `gemm_mp!` with default options: batched tile norms, both precision maps,
# shadows allocated up front, every demotion, then the products with the
# cast-up rule. Returns (pmapA, pmapB).
function floor_gemm_mp!(TC, TA, TB, accuracy, lattice)
    mt, nt = size(TC); kt = size(TA, 2)
    NT = max(mt, kt, nt)
    sqA = reshape(Dagger._tiles_norm_sq(vec(TA)...), size(TA))
    sqB = reshape(Dagger._tiles_norm_sq(vec(TB)...), size(TB))
    pA = Dagger.precision_map(sqrt.(sqA), sqrt(sum(sqA)), accuracy / 2; lattice, NT, pin_diagonal=false)
    pB = Dagger.precision_map(sqrt.(sqB), sqrt(sum(sqB)), accuracy / 2; lattice, NT, pin_diagonal=false)
    use_shadow(p, other) = p !== Float64 && Dagger._mp_key(p) <= Dagger._mp_key(other)
    usedA, usedB = Set{Tuple{Int,Int}}(), Set{Tuple{Int,Int}}()
    for m in 1:mt, n in 1:nt, k in 1:kt
        use_shadow(pA[m, k], pB[k, n]) && push!(usedA, (m, k))
        use_shadow(pB[k, n], pA[m, k]) && push!(usedB, (k, n))
    end
    shA = Dict(ij => Dagger._mp_alloc_shadow(pA[ij...], TA[ij...]) for ij in usedA)
    shB = Dict(ij => Dagger._mp_alloc_shadow(pB[ij...], TB[ij...]) for ij in usedB)
    foreach(((ij, s),) -> Dagger.demote!(s, TA[ij...]), shA)
    foreach(((ij, s),) -> Dagger.demote!(s, TB[ij...]), shB)
    for d in 0:mt-1, n in 1:nt
        m = mod(n - 1 + d, mt) + 1
        for k in 1:kt
            beta = k == 1 ? 0.0 : 1.0
            a, pa = use_shadow(pA[m, k], pB[k, n]) ? (shA[(m, k)], pA[m, k]) : (TA[m, k], Float64)
            b, pb = use_shadow(pB[k, n], pA[m, k]) ? (shB[(k, n)], pB[k, n]) : (TB[k, n], Float64)
            if pa === Float64 && pb === Float64
                CUBLAS.gemm!('N', 'N', 1.0, a, b, beta, TC[m, n])
            else
                Dagger.mp_gemm!('N', 'N', 1.0, a, b, beta, TC[m, n], pa === Dagger.TF32 && pb === Dagger.TF32)
            end
        end
    end
    foreach(CUDA.unsafe_free!, values(shA)); foreach(CUDA.unsafe_free!, values(shB))
    return pA, pB
end
