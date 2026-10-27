# Mixed-precision tiled GEMM, the counterpart of `cholesky_mp!`: the same
# per-tile precision criterion applied to the operands, the same cast-up rule
# and kernels (`mp_gemm!`, `mp_gemm_cached!`), and C kept in Float64.

"""
    gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
             accuracy, lattice=Dagger._mp_default_lattice(A),
             cast_before_transfer=cast_before_transfer_default(),
             shadow_cache=shadow_cache_default()) -> (C, pmapA, pmapB)

`C = A * B` with each tile of `A` and `B` stored, for the products, in the
lowest precision `T` of `lattice` with

    ‖X_ij‖_F < (accuracy / 2) · ‖X‖_F / (NT · eps(T))

for `X` in `A`, `B`, where `NT` is the number of tiles per side of the larger
dimension. Summed over at most `NT²` tiles, the storage error of each operand
is below `(accuracy / 2) · ‖X‖_F`, so the perturbation of `A * B` is about
`accuracy · ‖A‖_F ‖B‖_F` at most, plus the rounding of 16-bit products
(accumulated in Float32). `C` stays Float64, and no tile is pinned.

Each operand tile is demoted once, before any product: one task per processor
holding tiles (shadows allocated up front, outside the task graph). A product
whose inputs differ in precision reads the lower one's Float64 original and
computes in the higher precision of the two (the cast-up rule of
`cholesky_mp!`). With `cast_before_transfer`, it reads the lower one's shadow
and casts it up in the kernel, so only lower-precision bytes move between
memory spaces. With `shadow_cache`, cast-up conversions are cached per
(input, type) on each memory space for the duration of the call.

`C`'s tiles are visited in the diagonal order of Dagger's `mul!`, with each
tile's `k` sequence unchanged, so with nothing demoted the result is
bit-identical to `mul!(C, A, B)`.
"""
function gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
                  accuracy::Float64, lattice=_mp_default_lattice(A),
                  cast_before_transfer::Bool=cast_before_transfer_default(),
                  shadow_cache::Bool=shadow_cache_default())
    try
        return _gemm_mp!(C, A, B, accuracy, lattice, cast_before_transfer, shadow_cache)
    finally
        shadow_cache && _mp_cache_clear_everywhere!()
    end
end

function _gemm_mp!(C, A, B, accuracy, lattice, cast_before_transfer, shadow_cache)
    size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("C $(size(C)) = A $(size(A)) * B $(size(B))"))
    Ac, Bc, Cc = A.chunks, B.chunks, C.chunks
    Amt, Ant = size(Ac)
    Bmt, Bnt = size(Bc)
    Cmt, Cnt = size(Cc)
    Ant == Bmt && (Cmt, Cnt) == (Amt, Bnt) ||
        throw(DimensionMismatch("A has $Amt×$Ant tiles, B $Bmt×$Bnt, C $Cmt×$Cnt"))
    T = Float64
    NT = max(Amt, Ant, Bnt)

    # Both operands' tile norms in one round of tasks (one per processor)
    nA, nB = _tile_norms_sq(A), _tile_norms_sq(B)
    pmapA = precision_map(sqrt.(nA), sqrt(sum(nA)), accuracy / 2; lattice, NT, pin_diagonal=false)
    pmapB = precision_map(sqrt.(nB), sqrt(sum(nB)), accuracy / 2; lattice, NT, pin_diagonal=false)

    # Whether a product reads X's shadow when its other input has precision
    # `other` (see `use_shadow` in `_cholesky_mp!`)
    # (np, nq: the two tiles' norms, for the 16-bit pair rule `_mp_pair16`)
    use_shadow(p, other, np, nq) =
        p !== T && (cast_before_transfer || _mp_key(p) <= _mp_key(other) || _mp_pair16(p, other, np, nq))
    tnA, tnB = sqrt.(nA), sqrt.(nB)
    usedA, usedB = Set{Tuple{Int,Int}}(), Set{Tuple{Int,Int}}()
    for m in 1:Cmt, n in 1:Cnt, k in 1:Ant
        pa, pb = pmapA[m, k], pmapB[k, n]
        use_shadow(pa, pb, tnA[m, k], tnB[k, n]) && push!(usedA, (m, k))
        use_shadow(pb, pa, tnB[k, n], tnA[m, k]) && push!(usedB, (k, n))
    end
    chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
    keysA, keysB = collect(usedA), collect(usedB)
    shadows = _mp_alloc_shadows(Tuple{Chunk,DataType}[
        [(chunk_of(Ac[mk...]), pmapA[mk...]) for mk in keysA];
        [(chunk_of(Bc[kn...]), pmapB[kn...]) for kn in keysB]])
    shA = Dict(zip(keysA, shadows[1:length(keysA)]))
    shB = Dict(zip(keysB, shadows[length(keysA)+1:end]))
    srcA(m, k, n) = use_shadow(pmapA[m, k], pmapB[k, n], tnA[m, k], tnB[k, n]) ? (shA[(m, k)], pmapA[m, k]) : (Ac[m, k], T)
    srcB(k, n, m) = use_shadow(pmapB[k, n], pmapA[m, k], tnB[k, n], tnA[m, k]) ? (shB[(k, n)], pmapB[k, n]) : (Bc[k, n], T)
    gemm_f = shadow_cache ? mp_gemm_cached! : mp_gemm!

    # Demotions, grouped by the processor holding the source tiles
    groups = Dict{Processor,Vector{Any}}()
    for (sh, X) in ((shA, Ac), (shB, Bc)), (ij, s) in sh
        push!(get!(Vector{Any}, groups, chunk_of(X[ij...]).processor), (s, X[ij...]))
    end

    Dagger.spawn_datadeps() do
        for (_, pairs) in groups
            Dagger.spawn(_mp_demote_all!, Iterators.flatten((Out(s), In(x)) for (s, x) in pairs)...)
        end
        # Diagonal visiting order and per-tile k sequence of `gemm_dagger!`
        for d in 0:Cmt-1, n in 1:Cnt
            m = mod(n - 1 + d, Cmt) + 1
            for k in 1:Ant
                beta = k == 1 ? zero(T) : one(T)
                a, pa = srcA(m, k, n)
                b, pb = srcB(k, n, m)
                if pa === T && pb === T
                    Dagger.@spawn matmatmul!(InOut(Cc[m, n]), 'N', 'N', In(a), In(b), one(T), beta)
                else
                    Dagger.@spawn gemm_f('N', 'N', one(T), In(a), In(b), beta, InOut(Cc[m, n]),
                                         pa === TF32 && pb === TF32)
                end
            end
        end
    end
    return C, pmapA, pmapB
end

# `dst_i .= src_i` for each (dst, src) pair, as one task
function _mp_demote_all!(args...)
    for i in 1:2:length(args)
        demote!(args[i], args[i+1])
    end
    return nothing
end
