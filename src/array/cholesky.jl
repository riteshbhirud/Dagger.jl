LinearAlgebra.cholcopy(A::DArray{T,2}) where T = copy(A)
# `offset` is the global index of this diagonal tile's first column, so the
# reported `info` names the failing column of the whole matrix, as LAPACK does.
function potrf_checked!(uplo, A, info_arr, offset::Integer=0)
    result = move(task_processor(), LAPACK.potrf!)(uplo, A)
    # Most LAPACK backends (OpenBLAS, CUBLAS, rocBLAS, ...) return an
    # `(A, info)` tuple, but some (e.g. oneMKL via oneAPI) return only the
    # factorized matrix and signal a non-positive-definite matrix by throwing
    # instead of returning a non-zero `info`. Handle both conventions here.
    if result isa Tuple
        _A, info = result
    else
        _A, info = result, 0
    end
    if info != 0
        info += offset
        fill!(info_arr, info)
        throw(PosDefException(info))
    end
    return _A, info
end
function LinearAlgebra._chol!(A::DArray{T,2}, ::Type{UpperTriangular}) where T
    LinearAlgebra.checksquare(A)

    zone = one(T)
    mzone = -one(T)
    rzone = one(real(T))
    rmzone = -one(real(T))
    uplo = 'U'
    iscomplex = T <: Complex
    trans = iscomplex ? 'C' : 'T'

    mb, nb = A.partitioning.blocksize
    min_bs = min(mb, nb)
    info = [convert(LinearAlgebra.BlasInt, 0)]
    try
        maybe_copy_buffered(A => Blocks(min_bs, min_bs)) do A
            Ac = A.chunks
            mt, nt = size(Ac)
            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for n in range(k+1, nt)
                        Dagger.@spawn BLAS.trsm!('L', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[k, n]))
                    end
                    for m in range(k+1, mt)
                        if iscomplex
                            Dagger.@spawn BLAS.herk!(uplo, 'C', rmzone, In(Ac[k, m]), rzone, InOut(Ac[m, m]))
                        else
                            Dagger.@spawn BLAS.syrk!(uplo, 'T', rmzone, In(Ac[k, m]), rzone, InOut(Ac[m, m]))
                        end
                        for n in range(m+1, nt)
                            Dagger.@spawn BLAS.gemm!(trans, 'N', mzone, In(Ac[k, m]), In(Ac[k, n]), zone, InOut(Ac[m, n]))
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

    return UpperTriangular(A), info[1]
end
function LinearAlgebra._chol!(A::DArray{T,2}, ::Type{LowerTriangular}) where T
    LinearAlgebra.checksquare(A)

    zone = one(T)
    mzone = -one(T)
    rzone = one(real(T))
    rmzone = -one(real(T))
    uplo = 'L'
    iscomplex = T <: Complex
    trans = iscomplex ? 'C' : 'T'

    mb, nb = A.partitioning.blocksize
    min_bs = min(mb, nb)
    info = [convert(LinearAlgebra.BlasInt, 0)]
    try
        maybe_copy_buffered(A => Blocks(min_bs, min_bs)) do A
            Ac = A.chunks
            mt, nt = size(Ac)
            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                    end
                    for n in range(k+1, nt)
                        if iscomplex
                            Dagger.@spawn BLAS.herk!(uplo, 'N', rmzone, In(Ac[n, k]), rzone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', rmzone, In(Ac[n, k]), rzone, InOut(Ac[n, n]))
                        end
                        for m in range(n+1, mt)
                            Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(Ac[m, k]), In(Ac[n, k]), zone, InOut(Ac[m, n]))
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

    return LowerTriangular(A), info[1]
end

# --- Mixed-precision Cholesky (v1) -----------------------------------------
# Tiles whose norm is small relative to the whole matrix are read by the
# trailing updates from a lower-precision shadow copy. The factorization itself
# (every `InOut` target, every `potrf`) stays Float64; only the inputs of
# `syrk`/`gemm` are demoted.

"""
    precision_map(tile_norms, global_norm, u_high;
                  lattice=(Float64, Float32, Float16),
                  NT=size(tile_norms, 1), check_range=true) -> Matrix{DataType}

Offline, per-tile storage precision for a tiled factorization with accuracy
target `u_high`. Tile `(i, j)` gets the lowest-precision `T` in `lattice` with

    tile_norms[i, j] < u_high * global_norm / (NT * eps(T))

and stays `Float64` when no type qualifies. Diagonal tiles are always
`Float64`.

`NT` defaults to the number of tiles per dimension. With that choice each
tile's rounding error is below `u_high * global_norm / NT`, so the errors of
all `NT^2` tiles sum (in Frobenius norm) to at most `u_high * global_norm`.
With `check_range`, a type is also rejected when the tile's norm is not
below `floatmax(T)`. The Frobenius norm bounds every entry, so this keeps the
tile's entries from overflowing.
"""
function precision_map(tile_norms::AbstractMatrix{<:Real}, global_norm::Real, u_high::Real;
                       lattice=(Float64, Float32, Float16),
                       NT::Integer=size(tile_norms, 1),
                       check_range::Bool=true)
    mt, nt = size(tile_norms)
    mt == nt || throw(DimensionMismatch("precision_map needs a square tile grid, got $mt×$nt"))
    u_high > 0 || throw(ArgumentError("u_high must be positive, got $u_high"))
    # Highest precision first, so the last type that passes is the lowest one.
    types = sort!(collect(DataType, lattice); by=eps)
    pmap = Matrix{DataType}(undef, mt, nt)
    for j in 1:nt, i in 1:mt
        T = Float64
        if i != j
            norm_ij = tile_norms[i, j]
            for S in types
                bound = u_high * global_norm / (NT * eps(S))
                if norm_ij < bound && (!check_range || norm_ij < floatmax(S))
                    T = S
                end
            end
        end
        pmap[i, j] = T
    end
    return pmap
end

# Write a (lower-precision) copy of `src` into `dst`.
demote!(dst, src) = (dst .= src; nothing)

# Allocate a tile shaped like `x` with element type `T`. Spawned on the tile
# so the shadow is allocated where the tile lives.
_mp_alloc_shadow(::Type{T}, x) where T = similar(x, T)

# Float16 products are accumulated in Float32, as GPU tensor-core GEMMs do.
_mp_compute_type(::Type{T}) where T = T === Float16 ? Float32 : T
_mp_as(::Type{T}, X) where T = eltype(X) === T ? X : T.(X)
_mp_op(trans::Char, X) = trans == 'N' ? X : trans == 'T' ? LinearAlgebra.transpose(X) : LinearAlgebra.adjoint(X)

# `C = beta*C + alpha*op(A)*op(A)'`, computed in `A`'s precision and
# accumulated into `C` (Float64). Unlike `BLAS.syrk!`, this updates the whole
# tile; `potrf!('L')` and the returned `LowerTriangular` read only the lower
# triangle.
function mp_syrk!(uplo::Char, trans::Char, alpha, A, beta, C)
    Ac = _mp_as(_mp_compute_type(eltype(A)), A)
    P = trans == 'N' ? Ac * _mp_op('C', Ac) : _mp_op('C', Ac) * Ac
    C .= beta .* C .+ alpha .* P
    return C
end

# `C = beta*C + alpha*op(A)*op(B)`, computed in the higher precision of `A`
# and `B` (cast-up) and accumulated into `C` (Float64).
function mp_gemm!(transA::Char, transB::Char, alpha, A, B, beta, C)
    Tc = _mp_compute_type(promote_type(eltype(A), eltype(B)))
    P = _mp_op(transA, _mp_as(Tc, A)) * _mp_op(transB, _mp_as(Tc, B))
    C .= beta .* C .+ alpha .* P
    return C
end

"""
    cholesky_mp!(A::DArray{Float64,2}; accuracy, lattice=(Float64, Float32, Float16))
        -> (C::Cholesky, pmap::Matrix{DataType})

Lower-triangular tiled Cholesky of `A` in place, with mixed-precision trailing
updates.

1. Compute the per-tile and global Frobenius norms
   (`tile_frobenius_norms`).
2. Assign each tile a storage precision (`precision_map` with
   `u_high = accuracy`).
3. Factorize. Each demoted tile `A[m,k]` (`m > k`) is copied into a
   preallocated shadow of its assigned type once, right after its `trsm`,
   which is its last write. Later `syrk`/`gemm` updates read that shadow.

When the two inputs of a `gemm` have different precisions, the
lower-precision one is read from its Float64 original instead, so the
kernel never computes below its higher-precision input. Every `potrf`, every
`InOut` target and the returned factor are Float64. When nothing is demoted,
this performs exactly the kernels of `_chol!(A, LowerTriangular)`.

`pmap` covers the whole tile grid; only its lower triangle is used. Throws
`PosDefException` (with the global failing column) if a `potrf` fails.
"""
function cholesky_mp!(A::DArray{Float64,2}; accuracy::Float64,
                      lattice=(Float64, Float32, Float16))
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
            pmap = precision_map(tile_norms, global_norm, accuracy; lattice)

            # Shadows for the demoted tiles of the strict lower triangle
            shadow = Dict{Tuple{Int,Int},DTask}()
            for k in 1:nt, m in (k+1):mt
                S = pmap[m, k]
                if S !== T
                    shadow[(m, k)] = Dagger.@spawn _mp_alloc_shadow(S, Ac[m, k])
                end
            end

            # The tile to read for input (m, k) of an update whose other input
            # has precision `other`. Cast-up: if `other` is higher, use the
            # Float64 original of (m, k) instead of its shadow.
            prec(m, k) = haskey(shadow, (m, k)) ? pmap[m, k] : T
            function src(m, k, other)
                p = prec(m, k)
                (p === T || eps(p) > eps(other)) && return Ac[m, k], T
                return shadow[(m, k)], p
            end

            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                        if haskey(shadow, (m, k))
                            Dagger.@spawn demote!(Out(shadow[(m, k)]), In(Ac[m, k]))
                        end
                    end
                    for n in range(k+1, nt)
                        a, pa = src(n, k, prec(n, k))
                        if pa === T
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn mp_syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                        end
                        for m in range(n+1, mt)
                            a, pa = src(m, k, prec(n, k))
                            b, pb = src(n, k, prec(m, k))
                            if pa === T && pb === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]))
                            else
                                Dagger.@spawn mp_gemm!('N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]))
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

    return Cholesky(A, uplo, info[1]), pmap
end
