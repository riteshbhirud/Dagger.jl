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
    Dagger.TF32

Precision marker for TensorFloat-32: Float32 storage and range, with the
products of tiles at this precision computed on TF32 tensor cores (10
explicit mantissa bits). Its machine epsilon is `2^-10` (unit roundoff
`2^-11`), the same as Float16's. In a lattice it sits above Float16 (it has
the same precision and a wider range), below Float32 and above BFloat16. On
the CPU, TF32 products are emulated by rounding the Float32 operands to 10
mantissa bits.
"""
struct TF32 end

# Machine epsilon of `T` as a Float64, so types without promotion rules
# between them (Float16, BFloat16) compare, and bounds are computed in Float64.
_mp_eps(::Type{T}) where T = Float64(eps(T))
_mp_eps(::Type{TF32}) = 2.0^-10
_mp_floatmax(::Type{T}) where T = Float64(floatmax(T))
_mp_floatmax(::Type{TF32}) = Float64(floatmax(Float32))
# Element type a tile of precision `T` is stored in
_mp_storage(::Type{T}) where T = T
_mp_storage(::Type{TF32}) = Float32
# Precision order: smaller epsilon is higher; at equal epsilon, wider storage
# (more range) is higher, so TF32 ranks above Float16.
_mp_key(::Type{T}) where T = (_mp_eps(T), -sizeof(_mp_storage(T)))


"""
    precision_map(tile_norms, global_norm, u_high;
                  lattice=(Float64, Float32, Float16),
                  NT=size(tile_norms, 1), check_range=true) -> Matrix{DataType}

Offline, per-tile storage precision for a tiled factorization with accuracy
target `u_high`. Tile `(i, j)` gets the lowest-precision `T` in `lattice` with

    tile_norms[i, j] < u_high * global_norm / (NT * eps(T))

and stays `Float64` when no type qualifies. Diagonal tiles are always
`Float64`, unless `pin_diagonal=false` (for operands such as GEMM's, which
have no factored diagonal; the tile grid may then be rectangular).

`lattice` may contain `Dagger.TF32`. Precisions are ordered by `eps`, and at
equal `eps` the type with the wider range ranks higher, so the order is
Float64 > Float32 > TF32 > Float16 > BFloat16. The lowest admissible type
is chosen, so a tile qualifying for both Float16 and TF32 gets Float16,
unless Float16's range check rejects it.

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
                       check_range::Bool=true, pin_diagonal::Bool=true)
    mt, nt = size(tile_norms)
    pin_diagonal && mt != nt && throw(DimensionMismatch("precision_map needs a square tile grid, got $mt×$nt"))
    u_high > 0 || throw(ArgumentError("u_high must be positive, got $u_high"))
    # Highest precision first, so the last type that passes is the lowest one.
    types = sort!(collect(DataType, lattice); by=_mp_key)
    pmap = Matrix{DataType}(undef, mt, nt)
    for j in 1:nt, i in 1:mt
        T = Float64
        if i != j || !pin_diagonal
            norm_ij = tile_norms[i, j]
            for S in types
                bound = u_high * global_norm / (NT * _mp_eps(S))
                if norm_ij < bound && (!check_range || norm_ij < _mp_floatmax(S))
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
_mp_alloc_shadow(::Type{T}, x) where T = similar(x, _mp_storage(T))

# 16-bit products (Float16, BFloat16) are accumulated in Float32, as
# tensor-core GEMMs (cuBLAS gemmEx with CUBLAS_COMPUTE_32F) do.
_mp_compute_type(::Type{T}) where T = sizeof(T) < 4 ? Float32 : T
_mp_as(::Type{T}, X) where T = eltype(X) === T ? X : T.(X)
_mp_op(trans::Char, X) = trans == 'N' ? X : trans == 'T' ? LinearAlgebra.transpose(X) : LinearAlgebra.adjoint(X)

# Round a Float32 to TF32 (10 explicit mantissa bits, round to nearest even),
# emulating TF32 tensor-core inputs on the CPU. Device methods use the hardware.
function _mp_tf32_round(x::Float32)
    isfinite(x) || return x
    u = reinterpret(UInt32, x)
    u += 0x00000fff + ((u >> 13) & 0x00000001)
    return reinterpret(Float32, u & 0xffffe000)
end
_mp_tf32(X, tf32::Bool) = tf32 && eltype(X) === Float32 ? _mp_tf32_round.(X) : X

# `C = beta*C + alpha*P` on the `uplo` triangle of `C` only (diagonal
# included); the other triangle is neither read nor written.
@kernel function _mp_tri_update_kernel!(C, P, alpha, beta, lower::Bool)
    i, j = @index(Global, NTuple)
    if lower ? i >= j : i <= j
        @inbounds C[i, j] = beta * C[i, j] + alpha * P[i, j]
    end
end
function _mp_tri_update!(C, P, alpha, beta, uplo::Char)
    backend = KernelAbstractions.get_backend(C)
    _mp_tri_update_kernel!(backend)(C, P, alpha, beta, uplo == 'L'; ndrange=size(C))
    # GPU launches stay ordered on the task's stream; CPU launches run on Julia
    # tasks and must finish before this task returns.
    backend isa KernelAbstractions.CPU && KernelAbstractions.synchronize(backend)
    return C
end

# `C = beta*C + alpha*op(A)*op(A)'` on the `uplo` triangle of `C` (Float64),
# with the product computed in `_mp_compute_type(eltype(A))`, or in TF32 when
# `tf32` (the tile's precision is `TF32`). Like `BLAS.syrk!`, the other
# triangle of `C` is left untouched.
function mp_syrk!(uplo::Char, trans::Char, alpha, A, beta, C, tf32::Bool=false)
    Tc = _mp_compute_type(eltype(A))
    Ac = _mp_tf32(_mp_as(Tc, A), tf32)
    n = size(A, trans == 'N' ? 1 : 2)
    # Host BLAS only for CPU arrays: GPU arrays are strided too, and would hand
    # device pointers to host BLAS (AGENTS.md lesson 78). Backends without
    # their own method (e.g. ROCm) take the generic product below.
    if Ac isa Matrix{<:LinearAlgebra.BlasFloat}
        P = Matrix{Tc}(undef, n, n)
        BLAS.syrk!(uplo, trans, one(Tc), Ac, zero(Tc), P)
    else
        P = trans == 'N' ? Ac * _mp_op('C', Ac) : _mp_op('C', Ac) * Ac
    end
    return _mp_tri_update!(C, P, alpha, beta, uplo)
end

# Two 16-bit inputs of different types (BFloat16 and Float16) are computed at
# Float16, the higher one, with Float32 accumulation, instead of in Float64
# from the lower one's original. Converting the BFloat16 tile to Float16 is
# exact unless it leaves Float16's range, so it is done only when both tiles'
# norms are below floatmax(Float16)/4. (The norms are A's; the L tiles the
# update reads measured within 1.3x of them, see benchmark/review.md.)
_mp_is16(T) = T !== TF32 && T !== Float64 && sizeof(_mp_storage(T)) == 2
_mp_pair16(p, q, np::Real, nq::Real) =
    p !== q && _mp_is16(p) && _mp_is16(q) && max(np, nq) < _mp_floatmax(Float16) / 4

# Default lattice for tiles on `proc`. GPUs whose FP64 runs on tensor cores
# (A100, H100) override this without Float32 (see CUDAExt): there Float32
# GEMMs run on CUDA cores, slower than Float64's, and Float32 tiles caused
# every accuracy miss of the dynamic path (benchmark/review.md, S1/S3).
_mp_default_lattice(proc) = (Float64, Float32, Float16)
function _mp_default_lattice(A::DArray)
    c = first(A.chunks)
    c = c isa DTask ? fetch(c; raw=true) : c
    return c isa Chunk ? _mp_default_lattice(c.processor) : _mp_default_lattice(OSProc())
end

# The higher of two precisions (see `_mp_key`). Unlike `promote_type`, this is
# defined for Float16 and BFloat16, and for the `TF32` marker.
_mp_higher(::Type{A}, ::Type{B}) where {A,B} = _mp_key(A) <= _mp_key(B) ? A : B

# --- Precision-copy cache (DAGGER_MP_SHADOW_CACHE=1) -----------------------
#
# Each demoted tile is converted once, by its demote task, and Datadeps keeps
# one replica of that shadow per memory space. What repeats is the cast-up
# inside the kernels: every gemm whose inputs differ converts the lower one up
# again. With the cache, `mp_gemm_cached!` keeps converted copies keyed by
# (input array, target type), by identity, so every later consumer on the
# same memory space reuses the copy. The keys are replicas of shadows or of
# final Float64 tiles, none written again during the factorization, so a
# cached copy cannot go stale. `cholesky_mp!` clears the cache on every
# process when it returns; the static layout, whose tiles are rewritten, never
# uses it.
const MP_CONVERSIONS = Threads.Atomic{Int}(0)  # element-type conversions done in mp kernels
const MP_CACHE_HITS = Threads.Atomic{Int}(0)   # conversions avoided by the cache
_mp_count_conversion!() = (Threads.atomic_add!(MP_CONVERSIONS, 1); nothing)
function _mp_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    _mp_count_conversion!()
    return T.(X)
end
# The cache is bounded per memory space (an LRU): cached bytes stay below
# `_mp_cache_budget`, by default min(25% of the space's memory, its free
# headroom), so it cannot run a device out of memory. Evicted copies are
# released at once with `_mp_cache_free!` (on a GPU, a stream-ordered free on
# Dagger's per-device stream, after every kernel already queued that reads
# it), not left to the GC. An entry is evicted only while no caller holds it:
# a caller holds its copies from the lookup until its kernel is enqueued
# (`_mp_cache_release!`).
mutable struct _MPCacheEntry
    Y::Any
    bytes::Int
    tick::Int
    inuse::Int
end
mutable struct _MPSpaceCache
    entries::IdDict{Any,Dict{DataType,_MPCacheEntry}}
    bytes::Int
end
const _MP_CONV_CACHE = Dict{Any,_MPSpaceCache}()   # memory space => its cache
const _MP_CONV_LOCK = ReentrantLock()
const _MP_CACHE_TICK = Ref(0)
const MP_CACHE_EVICTIONS = Threads.Atomic{Int}(0)

# Byte budget for cached copies in the memory space of `Y`. Host arrays: 25%
# of system memory, at most the free memory. Device arrays: 0 (no caching)
# unless the backend defines a budget (CUDAExt does).
_mp_cache_budget(Y) = 0
_mp_cache_budget(Y::Array) = min(Int(Sys.total_memory()) ÷ 4, Int(Sys.free_memory()))
# Release an evicted copy now. Host arrays are left to the GC.
_mp_cache_free!(Y) = nothing
# A fixed budget in bytes for every memory space when >= 0 (tests, benchmarks)
const MP_CACHE_BUDGET_OVERRIDE = Ref{Int}(-1)
_mp_cache_budget_for(Y) = (o = MP_CACHE_BUDGET_OVERRIDE[]; o >= 0 ? o : _mp_cache_budget(Y))

# A converted copy of `X` in `T`, from the cache if present. The returned copy
# must be handed back with `_mp_cache_release!` once its use is enqueued.
function _mp_cached_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    space = memory_space(X)
    hit = @lock _MP_CONV_LOCK begin
        c = get(_MP_CONV_CACHE, space, nothing)
        d = c === nothing ? nothing : get(c.entries, X, nothing)
        e = d === nothing ? nothing : get(d, T, nothing)
        e === nothing ? nothing : (e.tick = (_MP_CACHE_TICK[] += 1); e.inuse += 1; e.Y)
    end
    if hit !== nothing
        Threads.atomic_add!(MP_CACHE_HITS, 1)
        return hit
    end
    Y = _mp_convert(T, X)
    nb = sizeof(Y)
    budget = _mp_cache_budget_for(Y)
    evicted = Any[]
    @lock _MP_CONV_LOCK begin
        c = get!(() -> _MPSpaceCache(IdDict{Any,Dict{DataType,_MPCacheEntry}}(), 0), _MP_CONV_CACHE, space)
        # Evict least recently used entries nobody holds until the copy fits
        while c.bytes + nb > budget
            victim = nothing; vtick = typemax(Int)
            for (kx, d) in c.entries, (kt, e) in d
                if e.inuse == 0 && e.tick < vtick
                    victim = (kx, kt, e); vtick = e.tick
                end
            end
            victim === nothing && break
            kx, kt, e = victim
            delete!(c.entries[kx], kt)
            isempty(c.entries[kx]) && delete!(c.entries, kx)
            c.bytes -= e.bytes
            push!(evicted, e.Y)
        end
        if c.bytes + nb <= budget
            get!(Dict{DataType,_MPCacheEntry}, c.entries, X)[T] =
                _MPCacheEntry(Y, nb, (_MP_CACHE_TICK[] += 1), 1)
            c.bytes += nb
        end
    end
    Threads.atomic_add!(MP_CACHE_EVICTIONS, length(evicted))
    foreach(_mp_cache_free!, evicted)
    return Y
end
# Hand back a copy obtained from `_mp_cached_convert(T, X)`. Copies that were
# never cached (no room) are released at once.
function _mp_cache_release!(::Type{T}, X, Y) where T
    Y === X && return nothing
    held = @lock _MP_CONV_LOCK begin
        c = get(_MP_CONV_CACHE, memory_space(X), nothing)
        d = c === nothing ? nothing : get(c.entries, X, nothing)
        e = d === nothing ? nothing : get(d, T, nothing)
        e !== nothing && e.Y === Y ? (e.inuse -= 1; true) : false
    end
    held || _mp_cache_free!(Y)
    return nothing
end
# Bytes currently cached per memory space
_mp_cache_bytes() = @lock _MP_CONV_LOCK Dict(k => c.bytes for (k, c) in _MP_CONV_CACHE)
function _mp_cache_clear!()
    evicted = @lock _MP_CONV_LOCK begin
        ys = Any[e.Y for c in values(_MP_CONV_CACHE) for d in values(c.entries) for e in values(d)]
        empty!(_MP_CONV_CACHE)
        ys
    end
    foreach(_mp_cache_free!, evicted)
    return nothing
end
function _mp_cache_clear_everywhere!()
    _mp_cache_clear!()
    for p in procs()
        # No remotecall to self (AGENTS.md lesson 27)
        p == myid() || remotecall_wait(_mp_cache_clear!, p)
    end
end
shadow_cache_default() = get(ENV, "DAGGER_MP_SHADOW_CACHE", "0") == "1"

# `mp_gemm!` with the cast-up conversion taken from the cache
function mp_gemm_cached!(transA::Char, transB::Char, alpha, A, B, beta, C, tf32::Bool=false)
    Th = _mp_higher(eltype(A), eltype(B))
    Ah, Bh = _mp_cached_convert(Th, A), _mp_cached_convert(Th, B)
    try
        return mp_gemm!(transA, transB, alpha, Ah, Bh, beta, C, tf32)
    finally
        # The kernel is enqueued on the device stream; a later eviction's
        # stream-ordered free runs after it
        _mp_cache_release!(Th, A, Ah); _mp_cache_release!(Th, B, Bh)
    end
end

# `C = beta*C + alpha*P`; with `beta == 0`, `C` is not read (it may be
# uninitialized), as in BLAS
_mp_accumulate!(C, alpha, P, beta) = (iszero(beta) ? (C .= alpha .* P) : (C .= beta .* C .+ alpha .* P); C)

# `C = beta*C + alpha*op(A)*op(B)`, computed in the higher precision of `A`
# and `B` (cast-up) and accumulated into `C`, whose own type may be lower.
function mp_gemm!(transA::Char, transB::Char, alpha, A, B, beta, C, tf32::Bool=false)
    Tc = _mp_compute_type(_mp_higher(eltype(A), eltype(B)))
    P = _mp_op(transA, _mp_tf32(_mp_convert(Tc, A), tf32)) * _mp_op(transB, _mp_tf32(_mp_convert(Tc, B), tf32))
    _mp_accumulate!(C, alpha, P, beta)
    return C
end

# `B = alpha * B * op(A)^-1` (side 'R') for a Float64 triangular `A` and a
# lower-precision `B`, solved in `_mp_compute_type(eltype(B))` and stored back
# in `B`'s type. Used by the static layout, where off-diagonal tiles are stored
# in their reduced precision for the whole factorization.
function mp_trsm!(side::Char, uplo::Char, transA::Char, diag::Char, alpha, A, B, tf32::Bool=false)
    Tc = _mp_compute_type(eltype(B))
    Ac = _mp_tf32(Tc.(A), tf32)
    Bc = tf32 ? _mp_tf32(Tc.(B), tf32) : (eltype(B) === Tc ? B : Tc.(B))
    if Bc isa Matrix{<:LinearAlgebra.BlasFloat}
        BLAS.trsm!(side, uplo, transA, diag, Tc(alpha), Ac, Bc)
    else
        # Device arrays without a backend method: triangular division, which
        # GPU array packages map to their own trsm
        Tri = uplo == 'L' ? (diag == 'U' ? LinearAlgebra.UnitLowerTriangular : LinearAlgebra.LowerTriangular) :
                            (diag == 'U' ? LinearAlgebra.UnitUpperTriangular : LinearAlgebra.UpperTriangular)
        opA = _mp_op(transA, Tri(Ac))
        isone(alpha) || (Bc .*= Tc(alpha))
        side == 'R' ? LinearAlgebra.rdiv!(Bc, opA) : LinearAlgebra.ldiv!(opA, Bc)
    end
    Bc === B || (B .= Bc)
    return B
end

# --- Cast before transfer (v2 prototype) -----------------------------------

# Whether `cholesky_mp!` casts tiles before they move between memory spaces;
# read per call so tests and benchmarks can toggle it.
cast_before_transfer_default() = get(ENV, "DAGGER_MP_CAST_BEFORE_TRANSFER", "0") == "1"
# Whether `cholesky_mp!` runs each demotion inside the `trsm` task that
# produces the tile (`trsm_demote!`), one task instead of two, without the
# cast-up change of cast-before-transfer. The results are bit-identical, so
# it is on unless `DAGGER_MP_FUSE_DEMOTE=0`.
fuse_demote_default() = get(ENV, "DAGGER_MP_FUSE_DEMOTE", "1") == "1"

# Allocate a shadow of type `T` next to each tile in `reqs` (pairs of the
# tile's Chunk and `T`), outside the task graph: one call per worker holding
# tiles, none to self (AGENTS.md lesson 27). The shadows come back as Chunks,
# which Datadeps tracks like any other argument.
function _mp_alloc_shadows(reqs::Vector{Tuple{Chunk,DataType}})
    out = Vector{Chunk}(undef, length(reqs))
    byworker = Dict{Int,Vector{Int}}()
    for (i, (c, _)) in enumerate(reqs)
        push!(get!(Vector{Int}, byworker, root_worker_id(c.handle)), i)
    end
    for (w, idx) in byworker
        out[idx] = w == myid() ? _mp_alloc_shadows_local(reqs[idx]) :
                                 remotecall_fetch(_mp_alloc_shadows_local, w, reqs[idx])
    end
    return out
end
# `_MPSel` requests a recheck selector (`_mp_alloc_sel`) instead of a shadow
struct _MPSel end
_mp_alloc_shadow(::Type{_MPSel}, x) = _mp_alloc_sel(x)
_mp_alloc_shadows_local(reqs) =
    Chunk[with_context(() -> tochunk(_mp_alloc_shadow(T, poolget(c.handle)), c.processor), c.processor)
          for (c, T) in reqs]

# `trsm` followed by the demotion of its result, as one task, so the
# conversion runs on the device that produced the Float64 tile and only the
# lower-precision shadow leaves it. The trsm is the backend's (via `move`, as
# `potrf_checked!` does), so device tiles use device BLAS.
function trsm_demote!(side, uplo, transA, diag, alpha, A, B, S)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    S .= B
    return nothing
end
function trsm_demote_recheck!(side, uplo, transA, diag, alpha, A, B, sel, bounds, maxes, s1, s2, s3)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    return mp_demote_recheck!(sel, B, bounds, maxes, s1, s2, s3)
end

"""
    cholesky_mp!(A::DArray{Float64,2}; accuracy, lattice=Dagger._mp_default_lattice(A),
                 criterion=:storage, recheck_on_factor=false, ...)
        -> (C::Cholesky, pmap::Matrix{DataType}, (; promotions, runtime_map))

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
kernel never computes below its higher-precision input. The exception is a
BFloat16 and a Float16 input: both shadows are read and the product is
computed at Float16 with Float32 accumulation, when both tiles fit Float16's
range.

The default `lattice` depends on where the tiles live. It is Float64,
BFloat16, Float16 on A100/H100-class GPUs, where FP64 runs on tensor cores
and Float32 tiles would be slower than Float64 ones. Elsewhere it is
Float64, Float32, Float16. TF32 is available as `Dagger.TF32` but is never in
a default lattice.

`criterion=:storage` (the default) is the offline rule of `precision_map`,
which counts the rounding of storing a tile once.
`criterion=:product` re-tests each factored tile `L_mk` after its `trsm`
(the recheck machinery below). The test also counts the error of computing
the tile's products in their compute precision against partner tiles:

    (u_T + sqrt(bs) * u_C(T)) * ||L_mk||_F * sqrt(tr(A)) < accuracy * ||A||_F / NT

Here `u = eps/2`, and `u_C` is the compute precision (Float32 for Float32
and 16-bit tiles, TF32 for TF32). See `benchmark/review.md` (S1). It is a
sufficient condition, and conservative. Every `potrf`, every
`InOut` target and the returned factor are Float64. When nothing is demoted,
this performs exactly the kernels of `_chol!(A, LowerTriangular)`.

`pmap` covers the whole tile grid; only its lower triangle is used. Throws
`PosDefException` (with the global failing column) if a `potrf` fails.

With `recheck_on_factor=true`, the demote task for tile `(m, k)` re-evaluates
the criterion on the factored tile `L_mk`, after its `trsm`. Since `L` scales
like `sqrt(A)`, the check uses `||L||_F = sqrt(tr(A))` in place of
`||A||_F`: `||L_mk||_F < accuracy * ||L||_F / (NT * eps(T))`. It then stores
the tile in the lowest-precision type, from the planned one upward, that
passes. If none passes, it stores nothing, and consumers read the Float64
original. Each demoted tile then holds one preallocated shadow per candidate
type, and consumers choose between them when they run.

With `cast_before_transfer=true` (default from `DAGGER_MP_CAST_BEFORE_TRANSFER=1`),
tiles are cast before they move between memory spaces:
1. Each demoted tile's `trsm` and its demotion run as one task
   (`trsm_demote!`), so the conversion happens where the Float64 tile was
   produced, and only the shadow travels to consumers on other devices.
2. When a `gemm`'s two inputs have different precisions, the lower one is read
   from its shadow and cast up in the kernel, instead of being read from its
   Float64 original. The criterion already admitted that tile at its
   precision, and the product is still computed in the higher precision of
   the two. Only the bytes moved get smaller.
This is a v2 prototype: it changes what moves and, through (2), which values
the cast-up `gemm`s read.

With `shadow_cache=true` (default from `DAGGER_MP_SHADOW_CACHE=1`), the
cast-up conversion of a gemm input is cached by (input array, target type).
Every later consumer on the same memory space then reuses the converted copy
instead of converting again. `Dagger.MP_CONVERSIONS` and
`Dagger.MP_CACHE_HITS` count conversions performed and avoided on each
process.

With `fuse_demote=true` (the default; `DAGGER_MP_FUSE_DEMOTE=0` turns it off), each
demotion runs inside the `trsm` task that produces the tile, one task instead
of two. Unlike `cast_before_transfer`, the cast-up rule is unchanged, so the
result is bit-identical to the unfused one. It is on by default; set
`DAGGER_MP_FUSE_DEMOTE=0` to turn it off. Ignored with `recheck_on_factor`.

The third return value is `(; promotions, runtime_map)`. `promotions` counts
tiles whose runtime type differs from `pmap`, and `runtime_map` has the types
actually used (equal to `pmap` without the recheck).
"""
function cholesky_mp!(A::DArray{Float64,2}; accuracy::Float64,
                      lattice=_mp_default_lattice(A),
                      recheck_on_factor::Bool=false,
                      cast_before_transfer::Bool=cast_before_transfer_default(),
                      shadow_cache::Bool=shadow_cache_default(),
                      fuse_demote::Bool=fuse_demote_default(),
                      criterion::Symbol=:storage)
    criterion in (:storage, :product) ||
        throw(ArgumentError("criterion must be :storage or :product, got :$criterion"))
    if recheck_on_factor || criterion === :product
        try
            return _cholesky_mp_recheck!(A; accuracy, lattice, cast_before_transfer, shadow_cache,
                                         fuse_demote, criterion)
        finally
            shadow_cache && _mp_cache_clear_everywhere!()
        end
    end
    shadow_cache && return try
        _cholesky_mp!(A, accuracy, lattice, cast_before_transfer, true, fuse_demote)
    finally
        _mp_cache_clear_everywhere!()
    end
    return _cholesky_mp!(A, accuracy, lattice, cast_before_transfer, false, fuse_demote)
end
function _cholesky_mp!(A::DArray{Float64,2}, accuracy::Float64, lattice,
                       cast_before_transfer::Bool, shadow_cache::Bool, fuse_demote::Bool=false)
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

            # Planned precision of tile (m, k) of the strict lower triangle.
            planned(m, k) = m > k ? pmap[m, k] : T
            # Whether an update reads input (m, k) from its shadow when its other
            # input is tile (i, j). Cast-up: if the other input's precision is
            # higher, the Float64 original of (m, k) is read instead, except
            # for two 16-bit inputs of different types, which both read their
            # shadows and compute at the higher one (`_mp_pair16`).
            # (With cast-before-transfer, a demoted input is always read from
            # its shadow, and the kernel casts it up.)
            use_shadow(m, k, i, j) =
                (p = planned(m, k); q = planned(i, j);
                 p !== T && (cast_before_transfer || _mp_key(p) <= _mp_key(q) ||
                             _mp_pair16(p, q, tile_norms[m, k], tile_norms[i, j])))

            # Allocate (and later write) a shadow only for tiles some update
            # actually reads through it.
            used = Set{Tuple{Int,Int}}()
            for k in 1:mt, n in (k+1):nt
                use_shadow(n, k, n, k) && push!(used, (n, k))
                for m in (n+1):mt
                    use_shadow(m, k, n, k) && push!(used, (m, k))
                    use_shadow(n, k, m, k) && push!(used, (n, k))
                end
            end
            # Preallocated in one pass, so no allocation tasks enter the graph
            keys_used = [(m, k) for k in 1:nt for m in (k+1):mt if (m, k) in used]
            chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
            shadow = Dict(zip(keys_used, _mp_alloc_shadows(
                Tuple{Chunk,DataType}[(chunk_of(Ac[m, k]), planned(m, k)) for (m, k) in keys_used])))
            src(m, k, i, j) = use_shadow(m, k, i, j) ? (shadow[(m, k)], planned(m, k)) : (Ac[m, k], T)
            gemm_f = shadow_cache ? mp_gemm_cached! : mp_gemm!

            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if (cast_before_transfer || fuse_demote) && haskey(shadow, (m, k))
                            Dagger.@spawn trsm_demote!('R', uplo, trans, 'N', zone, In(Ac[k, k]),
                                                       InOut(Ac[m, k]), Out(shadow[(m, k)]))
                        else
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                            if haskey(shadow, (m, k))
                                Dagger.@spawn demote!(Out(shadow[(m, k)]), In(Ac[m, k]))
                            end
                        end
                    end
                    for n in range(k+1, nt)
                        a, pa = src(n, k, n, k)
                        if pa === T
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn mp_syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]), pa === TF32)
                        end
                        for m in range(n+1, mt)
                            a, pa = src(m, k, n, k)
                            b, pb = src(n, k, m, k)
                            if pa === T && pb === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]))
                            else
                                Dagger.@spawn gemm_f(
                                    'N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]),
                                    pa === TF32 && pb === TF32)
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

# --- recheck_on_factor -----------------------------------------------------

# Selector for a rechecked tile: 0 means "read the Float64 original", i > 0
# means "read candidate shadow i". Allocated on the tile, like the shadows.
_mp_alloc_sel(x) = fill!(similar(x, Int8, 1), Int8(0))
_mp_sel(sel::Array) = Int(sel[1])
_mp_sel(sel) = Int(Array(sel)[1])
# The tile and its precision. `types` names the candidates' precisions:
# TF32 and Float32 shadows share a storage type, so `eltype` cannot.
_mp_pick(orig, sel, types, s1, s2, s3) =
    (i = _mp_sel(sel); i == 0 ? (orig, Float64) : ((s1, s2, s3)[i], types[i]))

# Store `L` in the lowest-precision candidate whose bound it meets, and record
# the choice in `sel`. Candidates are ordered lowest precision first; unused
# slots are `nothing`.
function mp_demote_recheck!(sel, L, bounds::NTuple{3,Float64}, maxes::NTuple{3,Float64}, s1, s2, s3)
    nrm = Float64(LinearAlgebra.norm(L))
    idx = 0
    for (i, S) in enumerate((s1, s2, s3))
        S === nothing && continue
        if nrm < bounds[i] && nrm < maxes[i]
            S .= L
            idx = i
            break
        end
    end
    fill!(sel, Int8(idx))
    return nothing
end

function mp_syrk_recheck!(uplo, trans, alpha, beta, C, types, orig, sel, s1, s2, s3)
    a, pa = _mp_pick(orig, sel, types, s1, s2, s3)
    return mp_syrk!(uplo, trans, alpha, a, beta, C, pa === TF32)
end

# Cast-up decided at run time: if the two inputs ended up at different
# precisions, the lower one is read from its Float64 original.
function mp_gemm_recheck!(transA, transB, alpha, beta, C,
                          atypes, aorig, asel, a1, a2, a3,
                          btypes, borig, bsel, b1, b2, b3, cache::Bool=false)
    a, pa = _mp_pick(aorig, asel, atypes, a1, a2, a3)
    b, pb = _mp_pick(borig, bsel, btypes, b1, b2, b3)
    if pa !== pb
        if _mp_higher(pa, pb) === pa
            b, pb = borig, Float64
        else
            a, pa = aorig, Float64
        end
    end
    gemm! = cache ? mp_gemm_cached! : mp_gemm!
    return gemm!(transA, transB, alpha, a, b, beta, C, pa === TF32 && pb === TF32)
end

_mp_trace(X) = sum(view(X, LinearAlgebra.diagind(X)))

# Unit roundoff (as eps) of the precision a product of tiles stored at `T` is
# computed in: Float32 for Float32 and 16-bit tiles (Float32 accumulation),
# TF32 for TF32 tiles
_mp_compute_eps(::Type{T}) where T = T === TF32 ? _mp_eps(TF32) : _mp_eps(Float32)

function _cholesky_mp_recheck!(A::DArray{Float64,2}; accuracy::Float64, lattice,
                               cast_before_transfer::Bool=false, shadow_cache::Bool=false,
                               fuse_demote::Bool=false, criterion::Symbol=:storage)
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
            pmap = precision_map(tile_norms, global_norm, accuracy; lattice)
            # The recheck applies the criterion to the factor: L scales like
            # sqrt(A), so ||L_mk||_F is compared against ||L||_F rather than
            # ||A||_F. ||L||_F is exact and cheap: ||L||_F^2 = tr(L L') = tr(A).
            L_norm = sqrt(sum(fetch(Dagger.@spawn _mp_trace(Ac[k, k]))::Float64 for k in 1:nt))
            NT = nt

            # Candidate types per demoted tile, lowest precision first, from
            # the planned type up to (excluding) Float64
            lowtypes = sort!(DataType[S for S in lattice if S !== T]; by=_mp_key, rev=true)
            cands = Dict{Tuple{Int,Int},Vector{DataType}}()
            for k in 1:nt, m in (k+1):mt
                p = pmap[m, k]
                p === T && continue
                cands[(m, k)] = [S for S in lowtypes if _mp_key(S) <= _mp_key(p)]
            end
            # Candidate shadows and selectors, preallocated in one pass (no
            # allocation tasks in the graph)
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
            # :storage: ||L_mk|| against u_high*||L||_F/(NT*eps(S)).
            # :product: the per-tile rule of benchmark/review.md (S1), which
            # also counts the error of computing the tile's products in
            # their compute precision against partner tiles (bounded by
            # ||L||_F = sqrt(tr A)), with u = eps/2:
            #   (u_S + sqrt(bs) u_C(S)) ||L_mk|| sqrt(tr A) < u_high ||A||_F / NT
            bound(S) = criterion === :product ?
                accuracy * global_norm / (NT * (_mp_eps(S) / 2 + sqrt(min_bs) * _mp_compute_eps(S) / 2) * L_norm) :
                accuracy * L_norm / (NT * _mp_eps(S))
            bounds(m, k) = ntuple(i -> i <= length(cands[(m, k)]) ? bound(cands[(m, k)][i]) : 0.0, 3)
            maxes(m, k) = ntuple(i -> i <= length(cands[(m, k)]) ?
                                 _mp_floatmax(cands[(m, k)][i]) : 0.0, 3)
            types(m, k) = ntuple(i -> i <= length(cands[(m, k)]) ? cands[(m, k)][i] : nothing, 3)
            dyn(m, k) = haskey(cands, (m, k))

            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if (cast_before_transfer || fuse_demote) && dyn(m, k)
                            s1, s2, s3 = slot(m, k, 1), slot(m, k, 2), slot(m, k, 3)
                            Dagger.@spawn trsm_demote_recheck!('R', uplo, trans, 'N', zone, In(Ac[k, k]),
                                                               InOut(Ac[m, k]), Out(sels[(m, k)]),
                                                               bounds(m, k), maxes(m, k),
                                                               Out(s1), Out(s2), Out(s3))
                        else
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                            if dyn(m, k)
                                s1, s2, s3 = slot(m, k, 1), slot(m, k, 2), slot(m, k, 3)
                                Dagger.@spawn mp_demote_recheck!(Out(sels[(m, k)]), In(Ac[m, k]),
                                                                 bounds(m, k), maxes(m, k),
                                                                 Out(s1), Out(s2), Out(s3))
                            end
                        end
                    end
                    for n in range(k+1, nt)
                        if dyn(n, k)
                            Dagger.@spawn mp_syrk_recheck!(uplo, 'N', mzone, zone, InOut(Ac[n, n]), types(n, k),
                                                           In(Ac[n, k]), In(sels[(n, k)]),
                                                           In(slot(n, k, 1)), In(slot(n, k, 2)), In(slot(n, k, 3)))
                        else
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(Ac[n, k]), zone, InOut(Ac[n, n]))
                        end
                        for m in range(n+1, mt)
                            if dyn(m, k) && dyn(n, k)
                                Dagger.@spawn mp_gemm_recheck!('N', trans, mzone, zone, InOut(Ac[m, n]),
                                    types(m, k), In(Ac[m, k]), In(sels[(m, k)]), In(slot(m, k, 1)), In(slot(m, k, 2)), In(slot(m, k, 3)),
                                    types(n, k), In(Ac[n, k]), In(sels[(n, k)]), In(slot(n, k, 1)), In(slot(n, k, 2)), In(slot(n, k, 3)),
                                    shadow_cache)
                            else
                                # A Float64-planned input: the other one is read
                                # from its original too (cast-up)
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(Ac[m, k]), In(Ac[n, k]), zone, InOut(Ac[m, n]))
                            end
                        end
                    end
                end
            end

            runtime_map = copy(pmap)
            for ((m, k), sel) in sels
                i = _mp_sel(fetch(sel))
                runtime_map[m, k] = i == 0 ? T : cands[(m, k)][i]
                runtime_map[m, k] === pmap[m, k] || (promotions += 1)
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

"""
    cholesky_mp_static!(A::DArray{Float64,2}; accuracy, lattice=Dagger._mp_default_lattice(A))
        -> (C::Cholesky, pmap::Matrix{DataType})

Baseline for [`cholesky_mp!`](@ref): the static, offline layout used by tile
mixed-precision Cholesky codes (e.g. the KAUST/PaRSEC geostatistics work).
`precision_map` is the same, but every off-diagonal tile of the lower triangle
is converted to its type *before* factorization. The factorization then runs
on the stored tiles:
- `trsm` solves in each tile's precision (`mp_trsm!`).
- `syrk` and `gemm` read the stored tiles and update their own target tiles in
  the target's stored precision. When the two inputs of a `gemm` differ, the
  lower one is converted up (there is no Float64 original to read).
- Diagonal tiles and `potrf` stay Float64.

The tiles are converted back to Float64 at the end, so the factor is returned
as a Float64 DArray like `cholesky_mp!`'s.
"""
function cholesky_mp_static!(A::DArray{Float64,2}; accuracy::Float64,
                             lattice=_mp_default_lattice(A))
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

            # Up-front conversion of every demoted tile, before factorization
            low = Dict{Tuple{Int,Int},DTask}()
            for k in 1:nt, m in (k+1):mt
                if pmap[m, k] !== T
                    low[(m, k)] = Dagger.@spawn _mp_alloc_shadow(pmap[m, k], Ac[m, k])
                end
            end
            Dagger.spawn_datadeps() do
                for ((m, k), L) in low
                    Dagger.@spawn demote!(Out(L), In(Ac[m, k]))
                end
            end
            tile(m, k) = get(low, (m, k), Ac[m, k])
            stored(m, k) = haskey(low, (m, k)) ? pmap[m, k] : T

            Dagger.spawn_datadeps() do
                for k in range(1, mt)
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if stored(m, k) === T
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                        else
                            Dagger.@spawn mp_trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(tile(m, k)),
                                                  stored(m, k) === TF32)
                        end
                    end
                    for n in range(k+1, nt)
                        if stored(n, k) === T
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(Ac[n, k]), zone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn mp_syrk!(uplo, 'N', mzone, In(tile(n, k)), zone, InOut(Ac[n, n]),
                                                  stored(n, k) === TF32)
                        end
                        for m in range(n+1, mt)
                            if stored(m, k) === T && stored(n, k) === T && stored(m, n) === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(Ac[m, k]), In(Ac[n, k]), zone, InOut(Ac[m, n]))
                            else
                                Dagger.@spawn mp_gemm!('N', trans, mzone, In(tile(m, k)), In(tile(n, k)), zone, InOut(tile(m, n)),
                                                  _mp_higher(stored(m, k), stored(n, k)) === TF32)
                            end
                        end
                    end
                end
            end

            # Return the factor in Float64
            Dagger.spawn_datadeps() do
                for ((m, k), L) in low
                    Dagger.@spawn demote!(Out(Ac[m, k]), In(L))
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
