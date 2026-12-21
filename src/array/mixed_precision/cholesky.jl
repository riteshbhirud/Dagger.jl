# One task, so the conversion runs where the Float64 tile was produced and only
# the lower-precision shadow leaves that memory space
function trsm_demote!(side, uplo, transA, diag, alpha, A, B, S)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    _mp_convert!(S, B)
    _mp_note_write!(B); _mp_note_write!(S)
    return nothing
end
function trsm_demote_recheck!(side, uplo, transA, diag, alpha, A, B, sel, test, s1, s2, s3)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    _mp_note_write!(B)
    return mp_demote_recheck!(sel, B, test, s1, s2, s3)
end

"""
    cholesky_mp!(A::DArray{Float64,2}; accuracy, lattice, criterion=:storage,
                 recheck_on_factor=false, shadow_cache=false)
        -> (C, pmap, (; promotions, runtime_map))

Lower Cholesky factorization of `A` in place, with the trailing updates reading small
factored tiles in reduced precision. Returns the `Cholesky`, the planned precision of
each tile, and the precisions actually used.

- `accuracy`: target relative residual `‖A - LLᵀ‖_F / ‖A‖_F`.
- `lattice`: precisions a tile may be stored in; the default depends on the device.
- `criterion`: `:storage` (storage rounding only) or `:product` (also product rounding).
- `recheck_on_factor`: apply the `:storage` rule again to each factored tile.
- `shadow_cache`: keep converted update inputs until their tile is written again.
"""
function cholesky_mp!(A::DArray{Float64,2}; accuracy::Float64,
                      lattice=_mp_default_lattice(A),
                      criterion::Symbol=:storage,
                      recheck_on_factor::Bool=false,
                      shadow_cache::Bool=false)
    criterion in (:storage, :product) ||
        throw(ArgumentError("criterion must be :storage or :product, got :$criterion"))
    accuracy > 0 || throw(ArgumentError("accuracy must be positive, got $accuracy"))
    return _mp_pool_balanced() do
        try
            if recheck_on_factor || criterion === :product
                return _cholesky_mp_recheck!(A; accuracy, lattice, shadow_cache, criterion)
            end
            return _cholesky_mp!(A, accuracy, lattice, shadow_cache)
        finally
            shadow_cache && _mp_versions_clear_everywhere!()
        end
    end
end
function _cholesky_mp!(A::DArray{Float64,2}, accuracy::Float64, lattice, shadow_cache::Bool)
    LinearAlgebra.checksquare(A)
    T = Float64
    zone = one(T)
    mzone = -one(T)
    uplo = 'L'
    trans = 'T'

    mb, nb = A.partitioning.blocksize
    min_bs = min(mb, nb)
    info = [convert(LinearAlgebra.BlasInt, 0)]
    pmap = Matrix{DataType}(undef, 0, 0)
    try
        maybe_copy_buffered(A => Blocks(min_bs, min_bs)) do A
            Ac = A.chunks
            mt, nt = size(Ac)

            global_norm, tile_norms = tile_frobenius_norms(A)
            pmap = precision_map(tile_norms, global_norm, accuracy; lattice, tile_elems=mb * nb)

            planned(m, k) = m > k ? pmap[m, k] : T
            demoted(m, k) = planned(m, k) !== T

            # Updates read a demoted tile only through its shadow, written once by its trsm
            keys_demoted = [(m, k) for k in 1:nt for m in (k+1):mt if demoted(m, k)]
            chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
            reqs = Tuple{Chunk,DataType}[(chunk_of(Ac[m, k]), planned(m, k))
                                         for (m, k) in keys_demoted]
            shadow = Dict(zip(keys_demoted, _mp_alloc_shadows(reqs)))
            src(m, k) = (p = planned(m, k); _mp_note_read(:L, m, k, p);
                         demoted(m, k) ? (shadow[(m, k)], p) : (Ac[m, k], T))

            _mp_with_shadows(collect(values(shadow))) do
            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if demoted(m, k)
                            Dagger.@spawn trsm_demote!('R', uplo, trans, 'N', zone, In(Ac[k, k]),
                                                       InOut(Ac[m, k]), Out(shadow[(m, k)]))
                        else
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]),
                                                     InOut(Ac[m, k]))
                        end
                    end
                    for n in range(k+1, nt)
                        a, pa = src(n, k)
                        if pa === T
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn mp_syrk_task!(uplo, 'N', mzone, In(a), zone,
                                                        InOut(Ac[n, n]), pa)
                        end
                        for m in range(n+1, mt)
                            a, pa = src(m, k)
                            b, pb = src(n, k)
                            if pa === T && pb === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b), zone,
                                                         InOut(Ac[m, n]))
                            else
                                fits = _mp_fits16(tile_norms[m, k], tile_norms[n, k])
                                Dagger.@spawn mp_gemm_task!('N', trans, mzone, In(a), In(b), zone,
                                                            InOut(Ac[m, n]), pa, pb,
                                                            shadow_cache, fits)
                            end
                        end
                    end
                end
            end
            end
        end
    catch err
        err isa DTaskFailedException || rethrow()
        err = Dagger.Sch.unwrap_nested_exception(err.ex)
        err isa PosDefException || rethrow()
    end
    info[1] == 0 || throw(PosDefException(info[1]))

    return Cholesky(A, uplo, info[1]), pmap, (; promotions=0, runtime_map=pmap)
end

# 0 selects the Float64 tile, i > 0 candidate shadow i
_mp_alloc_sel(x) = fill!(similar(x, Int8, 1), Int8(0))
_mp_sel(sel::Array) = Int(sel[1])
_mp_sel(sel) = Int(Array(sel)[1])

# The same error model as `precision_map`: an entry rounds with error at most
# min(|x|, rel*|x| + eta), and below the normal range the absolute term dominates
_mp_tile_round_err(nrm, rel, eta, elems) = min(nrm, rel * nrm + eta * sqrt(elems))

# Candidate i passes when scale * _mp_tile_round_err(...) < budget and the
# tile's norm is below maxes[i]
struct _MPRecheckTest
    rel::NTuple{3,Float64}
    eta::NTuple{3,Float64}
    maxes::NTuple{3,Float64}
    scale::Float64
    budget::Float64
end

# Candidates are ordered lowest precision first; unused slots are `nothing`
function mp_demote_recheck!(sel, L, test::_MPRecheckTest, s1, s2, s3)
    nrm = Float64(LinearAlgebra.norm(L))
    idx = 0
    for (i, S) in enumerate((s1, s2, s3))
        S === nothing && continue
        err = test.scale * _mp_tile_round_err(nrm, test.rel[i], test.eta[i], length(L))
        if err < test.budget && nrm < test.maxes[i]
            _mp_convert!(S, L)
            _mp_note_write!(S)
            idx = i
            break
        end
    end
    fill!(sel, Int8(idx))
    return nothing
end

_mp_trace(X) = sum(view(X, LinearAlgebra.diagind(X)))

_mp_compute_eps(::Type{T}) where T = T === TF32 ? _mp_eps(TF32) : _mp_eps(Float32)

function _cholesky_mp_recheck!(A::DArray{Float64,2}; accuracy::Float64, lattice,
                               shadow_cache::Bool=false, criterion::Symbol=:storage)
    LinearAlgebra.checksquare(A)
    T = Float64
    zone = one(T)
    mzone = -one(T)
    uplo = 'L'
    trans = 'T'

    mb, nb = A.partitioning.blocksize
    min_bs = min(mb, nb)
    info = [convert(LinearAlgebra.BlasInt, 0)]
    pmap = Matrix{DataType}(undef, 0, 0)
    runtime_map = Matrix{DataType}(undef, 0, 0)
    promotions = 0
    try
        maybe_copy_buffered(A => Blocks(min_bs, min_bs)) do A
            Ac = A.chunks
            mt, nt = size(Ac)

            global_norm, tile_norms = tile_frobenius_norms(A)
            pmap = precision_map(tile_norms, global_norm, accuracy; lattice, tile_elems=mb * nb)
            # L scales like sqrt(A), so tiles of L are compared against ||L||_F = sqrt(tr A).
            # A non-positive trace demotes nothing, so potrf reports the Float64 failing column.
            trA = sum(fetch(Dagger.@spawn _mp_trace(Ac[k, k]))::Float64 for k in 1:nt)
            trA <= 0 && fill!(pmap, T)
            L_norm = sqrt(max(trA, 0.0))
            NT = nt

            # Lowest precision first, from the planned type up to (excluding) Float64
            lowtypes = sort!(DataType[S for S in lattice if S !== T]; by=_mp_key, rev=true)
            cands = Dict{Tuple{Int,Int},Vector{DataType}}()
            for k in 1:nt, m in (k+1):mt
                p = pmap[m, k]
                p === T && continue
                # The recheck task has three slots
                cands[(m, k)] = first([S for S in lowtypes if _mp_key(S) <= _mp_key(p)], 3)
            end
            dkeys = [(m, k) for k in 1:nt for m in (k+1):mt if haskey(cands, (m, k))]
            chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
            reqs = Tuple{Chunk,DataType}[]
            for mk in dkeys, S in [cands[mk]; _MPSel]
                push!(reqs, (chunk_of(Ac[mk...]), S))
            end
            allocated = _mp_alloc_shadows(reqs)
            shadows = Dict{Tuple{Int,Int},Vector{Chunk}}()
            sels = Dict{Tuple{Int,Int},Chunk}()
            pos = 0
            for mk in dkeys
                nc = length(cands[mk])
                shadows[mk] = allocated[pos+1:pos+nc]
                sels[mk] = allocated[pos+nc+1]
                pos += nc + 1
            end
            slot(m, k, i) = i <= length(shadows[(m, k)]) ? shadows[(m, k)][i] : nothing
            # :storage: err(eps_S) < accuracy ||L||_F / NT
            # :product: err(u_S + sqrt(bs) u_C(S)) sqrt(tr A) < accuracy ||A||_F / NT
            rel(S) = criterion === :product ?
                _mp_eps(S) / 2 + sqrt(min_bs) * _mp_compute_eps(S) / 2 : _mp_eps(S)
            scale = criterion === :product ? L_norm : 1.0
            budget = criterion === :product ? accuracy * global_norm / NT : accuracy * L_norm / NT
            percand(f, m, k) = ntuple(i -> i <= length(cands[(m, k)]) ? f(cands[(m, k)][i]) : 0.0, 3)
            recheck_test(m, k) = _MPRecheckTest(percand(rel, m, k), percand(_mp_eta, m, k),
                                                percand(_mp_floatmax, m, k), scale, budget)
            types(m, k) = ntuple(i -> i <= length(cands[(m, k)]) ? cands[(m, k)][i] : nothing, 3)
            rechecked(m, k) = haskey(cands, (m, k))

            # A tile's precision is known only after its trsm, but Datadeps binds arguments
            # at spawn, so each region holds panel k-1's updates and panel k's factor tasks
            chosen = Dict{Tuple{Int,Int},Int}()
            function pick(m, k)
                i = rechecked(m, k) ? chosen[(m, k)] : 0
                return i == 0 ? (Ac[m, k], T) : (shadows[(m, k)][i], cands[(m, k)][i])
            end

            _mp_with_shadows(reduce(vcat, values(shadows); init=Chunk[])) do
            for k in 1:(mt + 1)
                Dagger.spawn_datadeps() do
                    if k > 1
                        p = k - 1
                        for n in range(p+1, nt)
                            a, pa = pick(n, p)
                            if pa === T
                                Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone,
                                                         InOut(Ac[n, n]))
                            else
                                Dagger.@spawn mp_syrk_task!(uplo, 'N', mzone, In(a), zone,
                                                            InOut(Ac[n, n]), pa)
                            end
                            for m in range(n+1, mt)
                                a, pa = pick(m, p)
                                b, pb = pick(n, p)
                                if pa === T && pb === T
                                    Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b),
                                                             zone, InOut(Ac[m, n]))
                                else
                                    fits = _mp_fits16(tile_norms[m, p], tile_norms[n, p])
                                    Dagger.@spawn mp_gemm_task!('N', trans, mzone, In(a), In(b),
                                                                zone, InOut(Ac[m, n]), pa, pb,
                                                                shadow_cache, fits)
                                end
                            end
                        end
                    end
                    k <= mt || return
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if rechecked(m, k)
                            s1, s2, s3 = slot(m, k, 1), slot(m, k, 2), slot(m, k, 3)
                            sc = _mp_source_scope(chunk_of(Ac[m, k]).processor)
                            Dagger.@spawn scope=sc trsm_demote_recheck!(
                                'R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]),
                                Out(sels[(m, k)]), recheck_test(m, k),
                                Out(s1), Out(s2), Out(s3))
                        else
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]),
                                                     InOut(Ac[m, k]))
                        end
                    end
                end
                if k <= mt
                    for m in range(k+1, mt)
                        rechecked(m, k) && (chosen[(m, k)] = _mp_sel(fetch(sels[(m, k)])))
                    end
                end
            end
            end

            runtime_map = copy(pmap)
            for ((m, k), i) in chosen
                runtime_map[m, k] = i == 0 ? T : cands[(m, k)][i]
                runtime_map[m, k] === pmap[m, k] || (promotions += 1)
            end
            log = MP_RECHECK_LOG[]
            if log !== nothing
                for ((m, k), i) in chosen
                    log[(m, k)] = (; orig=Ac[m, k], shadows=shadows[(m, k)],
                                     types=cands[(m, k)], chosen=i)
                end
            end
        end
    catch err
        err isa DTaskFailedException || rethrow()
        err = Dagger.Sch.unwrap_nested_exception(err.ex)
        err isa PosDefException || rethrow()
    end
    info[1] == 0 || throw(PosDefException(info[1]))

    return Cholesky(A, uplo, info[1]), pmap, (; promotions, runtime_map)
end
