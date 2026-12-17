"""
    gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
             accuracy, lattice, shadow_cache=false) -> (C, pmapA, pmapB)

`C = A * B` in place, with the products reading small tiles of `A` and `B` in reduced
precision. `C` is accumulated in Float64; returns the precision of each operand tile.

- `accuracy`: target error relative to `‖A‖_F ‖B‖_F`, split evenly between `A` and `B`.
- `lattice`, `shadow_cache`: as for [`cholesky_mp!`](@ref).
"""
function gemm_mp!(C::DArray{Float64,2}, A::DArray{Float64,2}, B::DArray{Float64,2};
                  accuracy::Float64, lattice=_mp_default_lattice(A),
                  shadow_cache::Bool=false)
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

    nA, nB = _tile_norms_sq(A), _tile_norms_sq(B)
    pmapA = precision_map(sqrt.(nA), sqrt(sum(nA)), accuracy / 2; lattice, NT, pin_diagonal=false,
                          tile_elems=prod(A.partitioning.blocksize))
    pmapB = precision_map(sqrt.(nB), sqrt(sum(nB)), accuracy / 2; lattice, NT, pin_diagonal=false,
                          tile_elems=prod(B.partitioning.blocksize))

    chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
    keysA = [(m, k) for k in 1:Ant for m in 1:Amt if pmapA[m, k] !== T]
    keysB = [(k, n) for n in 1:Bnt for k in 1:Bmt if pmapB[k, n] !== T]
    shadows = _mp_alloc_shadows(Tuple{Chunk,DataType}[
        [(chunk_of(Ac[mk...]), pmapA[mk...]) for mk in keysA];
        [(chunk_of(Bc[kn...]), pmapB[kn...]) for kn in keysB]])
    shA = Dict(zip(keysA, shadows[1:length(keysA)]))
    shB = Dict(zip(keysB, shadows[length(keysA)+1:end]))
    function srcA(m, k)
        p = pmapA[m, k]
        _mp_note_read(:A, m, k, p)
        return p === T ? (Ac[m, k], T) : (shA[(m, k)], p)
    end
    function srcB(k, n)
        p = pmapB[k, n]
        _mp_note_read(:B, k, n, p)
        return p === T ? (Bc[k, n], T) : (shB[(k, n)], p)
    end

    groups = Dict{Processor,Vector{Any}}()
    for (sh, X) in ((shA, Ac), (shB, Bc)), (ij, s) in sh
        push!(get!(Vector{Any}, groups, chunk_of(X[ij...]).processor), (s, X[ij...]))
    end

    _mp_with_shadows(shadows) do
    Dagger.spawn_datadeps() do
        # As the region's first tasks, demotions would otherwise be placed by rotation
        for (proc, pairs) in groups
            Dagger.spawn(_mp_demote_all!, Options(; scope=_mp_source_scope(proc)),
                         Iterators.flatten((Out(s), In(x)) for (s, x) in pairs)...)
        end
        # Same tile order as `gemm_dagger!`
        for d in 0:Cmt-1, n in 1:Cnt
            m = mod(n - 1 + d, Cmt) + 1
            for k in 1:Ant
                beta = k == 1 ? zero(T) : one(T)
                a, pa = srcA(m, k)
                b, pb = srcB(k, n)
                if pa === T && pb === T
                    Dagger.@spawn matmatmul!(InOut(Cc[m, n]), 'N', 'N', In(a), In(b), one(T), beta)
                else
                    fits = _mp_fits16(sqrt(nA[m, k]), sqrt(nB[k, n]))
                    Dagger.@spawn mp_gemm_task!('N', 'N', one(T), In(a), In(b), beta,
                                                InOut(Cc[m, n]), pa, pb, shadow_cache, fits)
                end
            end
        end
    end
    end
    return C, pmapA, pmapB
end

# Processors sharing `proc`'s memory space, within the caller's scope if possible
function _mp_source_scope(proc)
    user = get_compute_scope()
    here = UnionScope(AbstractScope[ExactScope(p) for p in processors(only(memory_spaces(proc)))])
    both = constrain(user, here)
    return both isa InvalidScope ? user : both
end
function _mp_demote_all!(args...)
    for i in 1:2:length(args)
        demote!(args[i], args[i+1])
    end
    return nothing
end
