# Mixed-precision tiled GEMM, the counterpart of `cholesky_mp!`: the same
# per-tile precision criterion applied to the operands, the same update
# wrapper and kernel table (`mp_gemm_task!`), and C kept in Float64.

"""
    gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
             accuracy, lattice=Dagger._mp_default_lattice(A),
             cast_before_transfer=true, shadow_cache=shadow_cache_default())
        -> (C, pmapA, pmapB)

`C = A * B` with each tile of `A` and `B` stored, for the products, in the
lowest precision `T` of `lattice` with

    ‖X_ij‖_F < (accuracy / 2) · ‖X‖_F / (NT · eps(T))

for `X` in `A`, `B`, where `NT` is the number of tiles per side of the larger
dimension. Summed over at most `NT²` tiles, the storage error of each operand
is below `(accuracy / 2) · ‖X‖_F`, so the perturbation of `A * B` is about
`accuracy · ‖A‖_F ‖B‖_F` at most, plus the rounding of 16-bit products
(accumulated in Float32). `C` stays Float64, and no tile is pinned.

Each demoted operand tile is written once to a shadow at its planned
precision, before any product: one task per processor holding tiles (shadows
allocated up front, outside the task graph). Products read demoted tiles only
through their shadows, so only planned-precision bytes move between memory
spaces, and run through `mp_gemm_task!` (inputs converted in scratch to the
precision the backend's kernel table picks). `cast_before_transfer=false` is
no longer supported. With `shadow_cache`, those conversions are cached per
(input, type) on each memory space for the duration of the call.

`C`'s tiles are visited in the diagonal order of Dagger's `mul!`, with each
tile's `k` sequence unchanged, so with nothing demoted the result is
bit-identical to `mul!(C, A, B)`.
"""
function gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
                  accuracy::Float64, lattice=_mp_default_lattice(A),
                  cast_before_transfer::Bool=true,
                  shadow_cache::Bool=shadow_cache_default())
    _mp_check_cast_before_transfer(cast_before_transfer)
    return _mp_pool_balanced() do
        try
            return _gemm_mp!(C, A, B, accuracy, lattice, shadow_cache)
        finally
            shadow_cache && _mp_versions_clear_everywhere!()
        end
    end
end

function _gemm_mp!(C, A, B, accuracy, lattice, shadow_cache)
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
    pmapA = precision_map(sqrt.(nA), sqrt(sum(nA)), accuracy / 2; lattice, NT, pin_diagonal=false,
                          tile_elems=prod(A.partitioning.blocksize))
    pmapB = precision_map(sqrt.(nB), sqrt(sum(nB)), accuracy / 2; lattice, NT, pin_diagonal=false,
                          tile_elems=prod(B.partitioning.blocksize))

    # Every demoted operand tile gets a shadow at its planned precision, the
    # only form any product reads it in (see `_cholesky_mp!`)
    chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
    keysA = [(m, k) for k in 1:Ant for m in 1:Amt if pmapA[m, k] !== T]
    keysB = [(k, n) for n in 1:Bnt for k in 1:Bmt if pmapB[k, n] !== T]
    shadows = _mp_alloc_shadows(Tuple{Chunk,DataType}[
        [(chunk_of(Ac[mk...]), pmapA[mk...]) for mk in keysA];
        [(chunk_of(Bc[kn...]), pmapB[kn...]) for kn in keysB]])
    shA = Dict(zip(keysA, shadows[1:length(keysA)]))
    shB = Dict(zip(keysB, shadows[length(keysA)+1:end]))
    srcA(m, k) = (p = pmapA[m, k]; _mp_note_read(:A, m, k, p); p === T ? (Ac[m, k], T) : (shA[(m, k)], p))
    srcB(k, n) = (p = pmapB[k, n]; _mp_note_read(:B, k, n, p); p === T ? (Bc[k, n], T) : (shB[(k, n)], p))

    # Demotions, grouped by the processor holding the source tiles
    groups = Dict{Processor,Vector{Any}}()
    for (sh, X) in ((shA, Ac), (shB, Bc)), (ij, s) in sh
        push!(get!(Vector{Any}, groups, chunk_of(X[ij...]).processor), (s, X[ij...]))
    end

    _mp_with_shadows(shadows) do
    Dagger.spawn_datadeps() do
        # Each demotion runs where its sources are, so only the low-precision
        # copy ever leaves that memory space. Left to the scheduler, it can
        # run anywhere: it is the region's first task, so Datadeps has no
        # location for its arguments yet and places it by rotation.
        for (proc, pairs) in groups
            Dagger.spawn(_mp_demote_all!, Options(; scope=_mp_source_scope(proc)),
                         Iterators.flatten((Out(s), In(x)) for (s, x) in pairs)...)
        end
        # Diagonal visiting order and per-tile k sequence of `gemm_dagger!`
        for d in 0:Cmt-1, n in 1:Cnt
            m = mod(n - 1 + d, Cmt) + 1
            for k in 1:Ant
                beta = k == 1 ? zero(T) : one(T)
                a, pa = srcA(m, k)
                b, pb = srcB(k, n)
                if pa === T && pb === T
                    Dagger.@spawn matmatmul!(InOut(Cc[m, n]), 'N', 'N', In(a), In(b), one(T), beta)
                else
                    Dagger.@spawn mp_gemm_task!('N', 'N', one(T), In(a), In(b), beta, InOut(Cc[m, n]),
                                                pa, pb, shadow_cache, _mp_fits16(sqrt(nA[m, k]), sqrt(nB[k, n])))
                end
            end
        end
    end
    end   # _mp_with_shadows
    return C, pmapA, pmapB
end

# Scope of the processors that share the memory space of `proc`, the processor
# holding a demotion's sources, within the caller's scope. The caller's scope
# alone when it excludes that space (the conversion must then move the source).
function _mp_source_scope(proc)
    user = get_compute_scope()
    here = UnionScope(AbstractScope[ExactScope(p) for p in processors(only(memory_spaces(proc)))])
    both = constrain(user, here)
    return both isa InvalidScope ? user : both
end
# `dst_i .= src_i` for each (dst, src) pair, as one task
function _mp_demote_all!(args...)
    for i in 1:2:length(args)
        demote!(args[i], args[i+1])
    end
    return nothing
end
