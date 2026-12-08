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
# Smallest positive (subnormal) value of `T`: below floatmin(T), rounding to `T`
# has an absolute error up to this, not a relative one. TF32 has Float32's
# exponent range and a 10-bit fraction.
_mp_eta(::Type{T}) where T = Float64(nextfloat(zero(T)))
_mp_eta(::Type{TF32}) = 2.0^-136
# Element type a tile of precision `T` is stored in
_mp_storage(::Type{T}) where T = T
_mp_storage(::Type{TF32}) = Float32
# Precision order: smaller epsilon is higher; at equal epsilon, wider storage
# (more range) is higher, so TF32 ranks above Float16.
_mp_key(::Type{T}) where T = (_mp_eps(T), -sizeof(_mp_storage(T)))


"""
    precision_map(tile_norms, global_norm, u_high;
                  lattice=(Float64, Float32, Float16),
                  NT=size(tile_norms, 1), check_range=true, tile_elems=0) -> Matrix{DataType}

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

`tile_elems` (entries per tile; the factorizations pass it) accounts for
underflow. Rounding an entry `x` to `T` has error at most
`min(|x|, eps(T)|x| + η(T))`, `η(T)` the smallest subnormal, so the tile's
error is bounded by `min(‖A_ij‖, eps(T)‖A_ij‖ + η(T)√tile_elems)`, and that
bound, not `eps(T)‖A_ij‖` alone, must be below `u_high * global_norm / NT`.
For tiles in `T`'s normal range this is the rule above. It rejects tiles whose
entries would sit in `T`'s subnormal range (in practice Float16 below ~6e-5,
whose absolute error dominates there), and still admits tiles so small that
flushing them to zero is within the budget. With `tile_elems=0` the rule is
`eps(T)‖A_ij‖` alone.
"""
function precision_map(tile_norms::AbstractMatrix{<:Real}, global_norm::Real, u_high::Real;
                       lattice=(Float64, Float32, Float16),
                       NT::Integer=size(tile_norms, 1),
                       check_range::Bool=true, pin_diagonal::Bool=true, tile_elems::Real=0)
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
            budget = u_high * global_norm / NT
            for S in types
                err = min(norm_ij, _mp_eps(S) * norm_ij + _mp_eta(S) * sqrt(tile_elems))
                if err < budget && (!check_range || norm_ij < _mp_floatmax(S))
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

# --- Kernel table and the update wrapper ----------------------------------

const _MP_BF16 = @static isdefined(Core, :BFloat16) ? (Core.BFloat16,) : ()

"""
    _mp_kernel_table(X) -> Dict{Tuple{DataType,DataType},Symbol}

The input precisions the update kernels (`mp_gemm!`, `mp_syrk!`) run natively
for tiles of `X`'s array type, as `(TA, TB) => kernel`, with `TA`, `TB`
lattice types (so `TF32` is distinct from `Float32`). Every other pair is
resolved by `_mp_kernel_inputs`: both inputs are promoted to the higher of the
two (`_mp_higher`) and that pair is looked up again.

Default table (CPU, and any backend without its own):

| inputs              | kernel |
|---------------------|--------|
| Float64 × Float64   | `:gemm64`, Float64 BLAS |
| Float32 × Float32   | `:gemm32`, Float32 BLAS |
| TF32 × TF32         | `:gemm32_tf32`, Float32 BLAS on TF32-rounded inputs |
| Float16 × Float16   | `:gemm16_acc32`, Float32 BLAS on the converted inputs (Float32 accumulation) |
| BFloat16 × BFloat16 | `:gemm16_acc32`, the same |

CUDAExt's table names the device kernels: 16-bit × 16-bit of one type →
`gemmEx` with `CUBLAS_COMPUTE_32F` (Float32 accumulation); Float32 × Float32 →
`sgemm`; TF32 × TF32 → `sgemm` with TF32 tensor-core math; Float64 × Float64 →
`dgemm`. So, for example, Float64 × Float16 runs as `dgemm` on a Float64
scratch copy of the Float16 input, and BFloat16 × Float16 runs as Float16
`gemmEx` on a Float16 scratch copy of the BFloat16 input.
"""
_mp_kernel_table(X) = _MP_KERNEL_TABLE_DEFAULT
const _MP_KERNEL_TABLE_DEFAULT = Dict{Tuple{DataType,DataType},Symbol}(
    (Float64, Float64) => :gemm64, (Float32, Float32) => :gemm32, (TF32, TF32) => :gemm32_tf32,
    (Float16, Float16) => :gemm16_acc32,
    ((T, T) => :gemm16_acc32 for T in _MP_BF16)...)

# The lattice type both inputs of a `(pa, pb)` update are converted to (see
# `_mp_kernel_table`)
#
# `fits16=false` (from the driver's tile norms, `_mp_fits16`) marks a mixed
# 16-bit pair whose larger tile might not fit Float16's range: that pair goes
# to Float32 (exact for both 16-bit inputs) instead of Float16.
_mp_is16(T) = T !== TF32 && T !== Float64 && sizeof(_mp_storage(T)) == 2
_mp_fits16(n1::Real, n2::Real) = max(n1, n2) < _mp_floatmax(Float16) / 4
function _mp_kernel_inputs(table, pa::DataType, pb::DataType, fits16::Bool=true)
    haskey(table, (pa, pb)) && return pa
    if !fits16 && pa !== pb && _mp_is16(pa) && _mp_is16(pb)
        return haskey(table, (Float32, Float32)) ? Float32 : Float64
    end
    Th = _mp_higher(pa, pb)
    haskey(table, (Th, Th)) && return Th
    return Float64
end

# `X` converted to storage type `S` for one kernel: `X` itself when it already
# is, else a scratch copy (a versioned copy when `cache`), handed
# back with `_mp_unscratch!` after the kernel is enqueued.
_mp_scratch(S, X, cache::Bool) =
    eltype(X) === S ? X : cache ? _mp_versioned_read(S, X) : _mp_pool_convert(S, X)
function _mp_unscratch!(S, X, Y, cache::Bool)
    Y === X && return nothing
    cache && _mp_versions_holds(S, X, Y) && return nothing
    _mp_scratch_free!(Y)
    return nothing
end
# Release a scratch copy from inside the task that used it, back to the pool
# (`mp_release!`). On a GPU its next user enqueues on the same per-device
# stream, so reuse is ordered after the kernel that read it.
_mp_scratch_free!(Y) = mp_release!(Y)

"""
    mp_gemm_task!(transA, transB, alpha, A, B, beta, C, pa, pb, cache=false, fits16=true)

The task-level update `C = beta*C + alpha*op(A)*op(B)`. `pa` and `pb` are the
planned precisions of `A` and `B` (lattice types, from the driver's decision
matrix): `A` and `B` arrive stored at those precisions. The inputs are
converted, in scratch, to the precision `_mp_kernel_table` picks for this
backend, the kernel runs, and `C` is updated in place at its own declared type
(the kernel's product is accumulated into it, written back if it is a
lower-precision tile). `A` and `B` are not modified. `fits16=false` sends a
BFloat16 × Float16 pair to Float32 instead of Float16 (see `_mp_kernel_inputs`).
"""
function mp_gemm_task!(transA::Char, transB::Char, alpha, A, B, beta, C,
                       pa::DataType, pb::DataType, cache::Bool=false, fits16::Bool=true)
    Tin = _mp_kernel_inputs(_mp_kernel_table(A), pa, pb, fits16)
    S = _mp_storage(Tin)
    Ah = _mp_scratch(S, A, cache)
    Bh = _mp_scratch(S, B, cache)
    try
        mp_gemm!(transA, transB, alpha, Ah, Bh, beta, C, Tin === TF32)
        _mp_note_write!(C)
    finally
        _mp_unscratch!(S, A, Ah, cache)
        _mp_unscratch!(S, B, Bh, cache)
    end
    return C
end
"""
    mp_syrk_task!(uplo, trans, alpha, A, beta, C, pa)

The task-level `syrk` counterpart of `mp_gemm_task!`: `A` arrives stored at
its planned precision `pa`.
"""
function mp_syrk_task!(uplo::Char, trans::Char, alpha, A, beta, C, pa::DataType)
    Tin = _mp_kernel_inputs(_mp_kernel_table(A), pa, pa)
    S = _mp_storage(Tin)
    Ah = _mp_scratch(S, A, false)
    try
        mp_syrk!(uplo, trans, alpha, Ah, beta, C, Tin === TF32)
        _mp_note_write!(C)
    finally
        _mp_unscratch!(S, A, Ah, false)
    end
    return C
end

# Test hook: when set to a vector, `cholesky_mp!` and `gemm_mp!` record each
# update input they spawn as `(tag, i, j, T)`: the tile and the precision it is
# read at.
const MP_READ_LOG = Ref{Union{Nothing,Vector{Tuple{Symbol,Int,Int,DataType}}}}(nothing)
_mp_note_read(tag, i, j, T) = (log = MP_READ_LOG[]; log === nothing || push!(log, (tag, i, j, T)); nothing)
# Test hook: when set to a Dict, the recheck path records each rechecked tile
# `(m, k)` as `(; orig, shadows, types, chosen)`: its Float64 tile, candidate
# shadows and their types, and the index it chose (0 = the Float64 tile).
const MP_RECHECK_LOG = Ref{Union{Nothing,Dict{Tuple{Int,Int},Any}}}(nothing)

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

# --- Precision versions (shadow_cache=true, DAGGER_MP_SHADOW_CACHE=1) -------
#
# A kernel input arrives at its planned precision, and `_mp_kernel_inputs` may
# need it at a higher one (a Float16 shadow paired with a Float64 tile is read
# as Float64). Without `shadow_cache`, every such read converts into scratch.
# With it, each buffer that has been read at another type gets a version
# record, kept on its process and keyed by the buffer's identity:
#
#   type => (buffer or nothing, version), plus a tile-wide `counter` and
#   `written`, the version of the latest write.
#
# - A write at T (through a wrapper: `mp_gemm_task!`, `mp_syrk_task!`,
#   `trsm_demote!`; see `_mp_note_write!`) sets `counter += 1`,
#   `written = counter`, and T's version to `written`. Every other entry is
#   then stale, since its version is below `written`.
# - A read at S (`_mp_versioned_read`) returns S's buffer when its version is
#   at least `written`. Otherwise it converts from the newest current entry,
#   into S's existing buffer when there is one (so a stale copy is refreshed,
#   not reallocated), and sets S's version to `written`.
#
# Concurrency:
# - Readers of one buffer can run at the same time (Datadeps runs all `In`
#   uses of a buffer concurrently), so a read holds the record's lock. A
#   second reader of a stale or missing entry waits, then finds it current.
# - Writers take no lock on the record. Datadeps runs a task that writes a
#   buffer (`Out`/`InOut`) only after every earlier reader and writer of
#   that buffer has finished, and before any later one starts. So no other
#   task touches the record while its writer updates it, and the dependency
#   edge orders those updates before the next reader takes the lock.
# - The registry of records (buffer => record) is shared by all buffers on
#   the process, so creating or looking up a record takes the registry lock.
#
# GPU ordering: conversions and kernels for a device go to Dagger's one stream
# for that device, so a refresh is ordered after every kernel that read the
# old contents.
#
# Datadeps copies into an existing replica (a refresh after a write on another
# memory space) are writes too: every `move!` that writes into an existing
# chunk calls `datadeps_copied_into!`, which calls `_mp_note_write!` (see
# benchmark/blockers.md). `MP_VERSION_CHECK[] = true` re-converts on every hit
# and counts differences in `MP_VERSION_MISMATCHES`; the tests run with it on.
#
# Lifetime: retained copies are released when the call (`cholesky_mp!`,
# `gemm_mp!`) returns, on every process (`_mp_versions_clear_everywhere!`).
# Retained bytes per memory space stay below `_mp_cache_budget`; a conversion
# that does not fit is used as scratch and freed by its task.
const MP_CONVERSIONS = Threads.Atomic{Int}(0)   # element-type conversions done in mp kernels
const MP_CACHE_HITS = Threads.Atomic{Int}(0)    # conversions avoided by a current version
const MP_STALE_REFRESHES = Threads.Atomic{Int}(0)   # stale entries re-converted after a write
const MP_VERSION_CHECK = Ref(false)
const MP_VERSION_MISMATCHES = Threads.Atomic{Int}(0)
_mp_count_conversion!() = (Threads.atomic_add!(MP_CONVERSIONS, 1); nothing)
function _mp_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    _mp_count_conversion!()
    return T.(X)
end
# `X` converted to `T` into a buffer from the pool (`mp_acquire`); the caller
# hands it back with `mp_release!`.
function _mp_pool_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    _mp_count_conversion!()
    Y = mp_acquire(T, X)
    Y .= X
    return Y
end

mutable struct _MPEntry
    buf::Any        # `nothing` when no buffer is held for this type
    version::Int
end
mutable struct _MPVersions
    const lock::ReentrantLock
    const native::DataType   # element type of the buffer the record is keyed by
    counter::Int             # tile-wide counter
    written::Int             # version of the latest write
    const entries::Dict{DataType,_MPEntry}
end
const _MP_VERSIONS = IdDict{Any,_MPVersions}()   # buffer => its record (this process)
const _MP_VERSIONS_LOCK = ReentrantLock()
const _MP_VERSIONS_BYTES = Dict{Any,Int}()       # memory space => retained bytes
const _MP_NRECORDS = Threads.Atomic{Int}(0)       # fast path for writers when no records exist

# Byte budget for retained copies in the memory space of `Y`. Host arrays: 25%
# of system memory, at most the free memory. Device arrays: 0 (no retention)
# unless the backend defines a budget (CUDAExt does).
_mp_cache_budget(Y) = 0
_mp_cache_budget(Y::Array) = min(Int(Sys.total_memory()) ÷ 4, Int(Sys.free_memory()))
# Free a buffer for real (the pool shrinking). Host arrays are left to the GC;
# CUDAExt frees device buffers after the stream that may still read them.
_mp_cache_free!(Y) = nothing
# A fixed budget in bytes for every memory space when >= 0 (tests, benchmarks)
const MP_CACHE_BUDGET_OVERRIDE = Ref{Int}(-1)
_mp_cache_budget_for(Y) = (o = MP_CACHE_BUDGET_OVERRIDE[]; o >= 0 ? o : _mp_cache_budget(Y))

function _mp_record!(X)
    return @lock _MP_VERSIONS_LOCK get!(_MP_VERSIONS, X) do
        Threads.atomic_add!(_MP_NRECORDS, 1)
        T = eltype(X)
        _MPVersions(ReentrantLock(), T, 1, 1, Dict{DataType,_MPEntry}(T => _MPEntry(X, 1)))
    end
end

"""
    _mp_versioned_read(S, X) -> Y

`X` at element type `S`, current with `X`'s latest write: a retained copy when
its version is current, else a fresh conversion (retained if the memory
space's budget allows). Release it with `_mp_unscratch!(S, X, Y, true)`.
"""
function _mp_versioned_read(::Type{S}, X) where S
    eltype(X) === S && return X
    r = _mp_record!(X)
    return @lock r.lock begin
        e = get(r.entries, S, nothing)
        if e !== nothing && e.buf !== nothing && e.version >= r.written
            Threads.atomic_add!(MP_CACHE_HITS, 1)
            if MP_VERSION_CHECK[]
                # Against the buffer itself, which every write updates
                all(e.buf .== S.(X)) || Threads.atomic_add!(MP_VERSION_MISMATCHES, 1)
            end
            return e.buf
        end
        src = _mp_newest(r)
        if e !== nothing && e.buf !== nothing
            # Stale: refresh the existing copy in place
            e.buf .= src
            _mp_count_conversion!()
            Threads.atomic_add!(MP_STALE_REFRESHES, 1)
            e.version = r.written
            return e.buf
        end
        Y = _mp_pool_convert(S, src)
        nb = sizeof(Y)
        space = memory_space(Y)
        keep = @lock _MP_VERSIONS_LOCK begin
            used = get(_MP_VERSIONS_BYTES, space, 0)
            ok = used + nb <= _mp_cache_budget_for(Y)
            ok && (_MP_VERSIONS_BYTES[space] = used + nb)
            ok
        end
        keep && (r.entries[S] = _MPEntry(Y, r.written))
        Y
    end
end
# The newest current entry: the one written last. Copies refreshed from it
# carry the same version; on a tie the record's own buffer wins, since every
# write lands there. Called with the record's lock held.
function _mp_newest(r::_MPVersions)
    native = r.entries[r.native]
    native.version >= r.written && return native.buf
    best = nothing
    for e in values(r.entries)
        (e.buf === nothing || e.version < r.written) && continue
        (best === nothing || e.version > best.version) && (best = e)
    end
    return best.buf
end
# Whether `Y` is the copy `X`'s record retains for `S`
function _mp_versions_holds(::Type{S}, X, Y) where S
    r = @lock _MP_VERSIONS_LOCK get(_MP_VERSIONS, X, nothing)
    r === nothing && return false
    return @lock r.lock begin
        e = get(r.entries, S, nothing)
        e !== nothing && e.buf === Y
    end
end

"""
    _mp_note_write!(X)

Record that a task wrote buffer `X` at its own element type. Every other entry
of `X`'s record becomes stale. Writers take no lock on the record (see the
comment above `MP_CONVERSIONS`).
"""
function _mp_note_write!(X)
    _MP_NRECORDS[] == 0 && return nothing
    r = @lock _MP_VERSIONS_LOCK get(_MP_VERSIONS, X, nothing)
    r === nothing && return nothing
    r.counter += 1
    r.written = r.counter
    r.entries[r.native].version = r.written
    return nothing
end

# Retained bytes per memory space, and the number of records on this process
_mp_versions_bytes() = @lock _MP_VERSIONS_LOCK copy(_MP_VERSIONS_BYTES)
_mp_versions_count() = @lock _MP_VERSIONS_LOCK length(_MP_VERSIONS)
function _mp_versions_clear!()
    freed = @lock _MP_VERSIONS_LOCK begin
        ys = Any[e.buf for r in values(_MP_VERSIONS) for (T, e) in r.entries
                 if T !== r.native && e.buf !== nothing]
        empty!(_MP_VERSIONS)
        empty!(_MP_VERSIONS_BYTES)
        _MP_NRECORDS[] = 0
        ys
    end
    foreach(mp_release!, freed)   # retained copies came from the pool
    return nothing
end
function _mp_versions_clear_everywhere!()
    _mp_versions_clear!()
    for p in procs()
        # No remotecall to self (AGENTS.md lesson 27)
        p == myid() || remotecall_wait(_mp_versions_clear!, p)
    end
end
shadow_cache_default() = get(ENV, "DAGGER_MP_SHADOW_CACHE", "0") == "1"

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

# `cast_before_transfer=false` (reading a demoted tile's Float64 original
# when its partner is of higher precision) was removed: every demoted tile is
# stored, moved and read at its planned precision.
function _mp_check_cast_before_transfer(cbt::Bool)
    cbt || throw(ArgumentError("cast_before_transfer=false is no longer supported: demoted tiles are always stored, moved and read at their planned precision"))
    return nothing
end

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
# Shadows of the dynamic paths come from the pool (`mp_acquire`) and go back
# to it when their region has returned (`_mp_release_shadows!`); selectors and
# the static layout's tiles are plain allocations.
_mp_pool_shadow(::Type{T}, x) where T = mp_acquire(_mp_storage(T), x)
_mp_pool_shadow(::Type{_MPSel}, x) = _mp_alloc_sel(x)
_mp_alloc_shadows_local(reqs) =
    Chunk[with_context(() -> tochunk(_mp_pool_shadow(T, poolget(c.handle)), c.processor), c.processor)
          for (c, T) in reqs]

# Hand pooled shadows back, on the workers that hold them, once the region
# that used them has returned: Datadeps has then finished every task and
# written every replica back, so nothing reads or writes them any more. (On a
# GPU, kernels still queued on the device's stream are ordered before the next
# user of the buffer, which enqueues on the same stream.) Called through
# `_mp_with_shadows`, which also covers a region that throws.
function _mp_release_shadows!(chunks)
    byworker = Dict{Int,Vector{Chunk}}()
    for c in chunks
        push!(get!(Vector{Chunk}, byworker, root_worker_id(c.handle)), c)
    end
    for (w, cs) in byworker
        w == myid() ? _mp_release_shadows_local(cs) : remotecall_wait(_mp_release_shadows_local, w, cs)
    end
    return nothing
end
# Run `f` (a `spawn_datadeps` region using `chunks` as shadows), then return
# the shadows to the pool, also when the region threw (a non-SPD input's
# `PosDefException`): a synchronous region (the default) has waited for every
# task before it rethrows, so nothing can still write them, and leaving them
# out would leak them for the life of the process. A region the caller made
# asynchronous (`DATADEPS_SYNC`) may still have tasks in flight when it
# throws; there they stay out of the pool, and `_mp_pool_balanced` then
# reports a leak that names the original error.
function _mp_with_shadows(f, chunks)
    ok = false
    try
        r = f()
        ok = true
        return r
    finally
        (ok || something(DATADEPS_SYNC[], true)) && _mp_release_shadows!(chunks)
    end
end
function _mp_release_shadows_local(cs)
    for c in cs
        b = poolget(c.handle)
        mp_pool_is_inuse(b) && mp_release!(b)
    end
    return nothing
end

# `trsm` followed by the demotion of its result, as one task, so the
# conversion runs on the device that produced the Float64 tile and only the
# lower-precision shadow leaves it. The trsm is the backend's (via `move`, as
# `potrf_checked!` does), so device tiles use device BLAS.
function trsm_demote!(side, uplo, transA, diag, alpha, A, B, S)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    S .= B
    _mp_note_write!(B); _mp_note_write!(S)
    return nothing
end
function trsm_demote_recheck!(side, uplo, transA, diag, alpha, A, B, sel, bounds, maxes, s1, s2, s3)
    move(task_processor(), BLAS.trsm!)(side, uplo, transA, diag, alpha, A, B)
    _mp_note_write!(B)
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
3. Factorize. Each demoted tile `A[m,k]` (`m > k`) is written to a
   preallocated shadow of its planned type by the task that runs its `trsm`
   (`trsm_demote!`), its last write. From then on the shadow is the only form
   any update reads: a demoted tile is stored, moved between memory spaces and
   read at its planned precision, never as its Float64 original.

Each update task receives its inputs' planned precisions from the driver (the
decision matrix) and runs through `mp_syrk_task!`/`mp_gemm_task!`: the
inputs are converted in scratch, right before the kernel, to the precision
the backend's kernel table (`_mp_kernel_table`) picks for that pair, and the
`InOut` target is updated at its own type. Same-type 16-bit inputs run as
Float32-accumulated 16-bit products, BFloat16 × Float16 at Float16, and a
Float64 × lower pair in Float64 on a promoted copy of the lower input.

The default `lattice` depends on where the tiles live. It is Float64,
BFloat16, Float16 on CUDA devices of compute capability exactly 8.0 or 9.0
(A100, H100) when `Core.BFloat16` exists, where FP64 runs on tensor cores and
Float32 tiles would be slower than Float64 ones. Elsewhere, including other
CUDA capabilities, it is Float64, Float32, Float16. TF32 is available as `Dagger.TF32` but is never in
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
passes. If none passes, it stores nothing, and the tile is read as its
Float64 original. Each demoted tile has one preallocated shadow per candidate
type, on the tile's memory space, and the trsm/recheck task runs there.

What moves under the recheck (and `criterion=:product`): the factorization
runs as one Datadeps region per panel, and the driver reads panel `k`'s
choices between region `k` and region `k+1`, which holds the updates that
read panel `k`. Each update's arguments are its `InOut` target and, for each
input, only the version its recheck chose. So between memory spaces, a
rechecked tile moves only as that version: the chosen shadow, at its type's
size, or the Float64 tile when the recheck kept it in Float64. The unchosen
shadows are never arguments of a consumer and never leave the tile's memory
space. The price is one region barrier per panel.

`cast_before_transfer=true` (the default) names the behavior of step 3: tiles
are cast where they are produced, before they move. `false`, which used to
read a demoted tile's Float64 original whenever its partner had a higher
precision, is no longer supported and throws an `ArgumentError`.

With `shadow_cache=true` (default from `DAGGER_MP_SHADOW_CACHE=1`), the
conversion of an update input to its kernel type is kept in a per-buffer
version record (see `_mp_versioned_read`): later readers on the same memory
space reuse it while it is current, and a write through a wrapper marks it
stale, so the next read converts again. `Dagger.MP_CONVERSIONS`,
`Dagger.MP_CACHE_HITS` and `Dagger.MP_STALE_REFRESHES` count conversions
performed, avoided, and redone after a write, on each process.

The third return value is `(; promotions, runtime_map)`. `promotions` counts
tiles whose runtime type differs from `pmap`, and `runtime_map` has the types
actually used (equal to `pmap` without the recheck).

`criterion=:product` takes the same path as `recheck_on_factor=true`, with
the `:product` bound in place of the `:storage` one.
"""
function cholesky_mp!(A::DArray{Float64,2}; accuracy::Float64,
                      lattice=_mp_default_lattice(A),
                      recheck_on_factor::Bool=false,
                      cast_before_transfer::Bool=true,
                      shadow_cache::Bool=shadow_cache_default(),
                      criterion::Symbol=:storage)
    _mp_check_cast_before_transfer(cast_before_transfer)
    criterion in (:storage, :product) ||
        throw(ArgumentError("criterion must be :storage or :product, got :$criterion"))
    # The pool must be balanced when the call returns (`_mp_pool_balanced`)
    return _mp_pool_balanced() do
        if recheck_on_factor || criterion === :product
            try
                return _cholesky_mp_recheck!(A; accuracy, lattice, shadow_cache, criterion)
            finally
                shadow_cache && _mp_versions_clear_everywhere!()
            end
        end
        shadow_cache && return try
            _cholesky_mp!(A, accuracy, lattice, true)
        finally
            _mp_versions_clear_everywhere!()
        end
        return _cholesky_mp!(A, accuracy, lattice, false)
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

            # Planned precision of tile (m, k) of the strict lower triangle: the
            # driver's decision matrix. Each update task gets the entries of
            # its own inputs as plain values; nothing is fetched remotely.
            planned(m, k) = m > k ? pmap[m, k] : T
            demoted(m, k) = planned(m, k) !== T

            # Every demoted tile gets a shadow at its planned precision, written
            # once by the `trsm` that produces the tile and the only form any
            # update reads it in: its Float64 original is never read again, so
            # only planned-precision bytes leave its memory space.
            keys_demoted = [(m, k) for k in 1:nt for m in (k+1):mt if demoted(m, k)]
            chunk_of(x) = x isa DTask ? fetch(x; raw=true)::Chunk : x::Chunk
            shadow = Dict(zip(keys_demoted, _mp_alloc_shadows(
                Tuple{Chunk,DataType}[(chunk_of(Ac[m, k]), planned(m, k)) for (m, k) in keys_demoted])))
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
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                        end
                    end
                    for n in range(k+1, nt)
                        a, pa = src(n, k)
                        if pa === T
                            Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                        else
                            Dagger.@spawn mp_syrk_task!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]), pa)
                        end
                        for m in range(n+1, mt)
                            a, pa = src(m, k)
                            b, pb = src(n, k)
                            if pa === T && pb === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]))
                            else
                                Dagger.@spawn mp_gemm_task!('N', trans, mzone, In(a), In(b), zone,
                                                            InOut(Ac[m, n]), pa, pb, shadow_cache,
                                                            _mp_fits16(tile_norms[m, k], tile_norms[n, k]))
                            end
                        end
                    end
                end
            end
            end   # _mp_with_shadows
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
            _mp_note_write!(S)
            idx = i
            break
        end
    end
    fill!(sel, Int8(idx))
    return nothing
end

function mp_syrk_recheck!(uplo, trans, alpha, beta, C, types, orig, sel, s1, s2, s3)
    a, pa = _mp_pick(orig, sel, types, s1, s2, s3)
    return mp_syrk_task!(uplo, trans, alpha, a, beta, C, pa)
end

# Each input is read at the precision its recheck chose (its Float64 original
# only if the recheck promoted it to Float64); `mp_gemm_task!` converts them
# as the kernel table requires.
function mp_gemm_recheck!(transA, transB, alpha, beta, C,
                          atypes, aorig, asel, a1, a2, a3,
                          btypes, borig, bsel, b1, b2, b3, cache::Bool=false, fits16::Bool=true)
    a, pa = _mp_pick(aorig, asel, atypes, a1, a2, a3)
    b, pb = _mp_pick(borig, bsel, btypes, b1, b2, b3)
    return mp_gemm_task!(transA, transB, alpha, a, b, beta, C, pa, pb, cache, fits16)
end

_mp_trace(X) = sum(view(X, LinearAlgebra.diagind(X)))

# Unit roundoff (as eps) of the precision a product of tiles stored at `T` is
# computed in: Float32 for Float32 and 16-bit tiles (Float32 accumulation),
# TF32 for TF32 tiles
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
            # The recheck applies the criterion to the factor: L scales like
            # sqrt(A), so ||L_mk||_F is compared against ||L||_F rather than
            # ||A||_F. ||L||_F is exact and cheap: ||L||_F^2 = tr(L L') = tr(A).
            # A non-positive trace means a non-positive diagonal entry, so A is not
            # positive definite: it is left to `potrf` to report (with the
            # failing column), as without a recheck. No tile is demoted then,
            # so the column is the one a Float64 factorization fails at.
            trA = sum(fetch(Dagger.@spawn _mp_trace(Ac[k, k]))::Float64 for k in 1:nt)
            trA <= 0 && fill!(pmap, T)
            L_norm = sqrt(max(trA, 0.0))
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

            # The recheck decides a tile's precision when its trsm runs, and
            # Datadeps fixes a task's arguments when the task is spawned. So
            # this path runs one region per panel: region k holds the updates
            # that read panel k-1, whose choices are known by then, and panel
            # k's potrf and trsm/recheck tasks; after it, the driver reads panel
            # k's selectors. Each update names only the version its input's
            # recheck chose (one candidate shadow, or the Float64 tile when
            # none passed), so no other version of a rechecked tile is an
            # argument of any consumer. The trsm/recheck task is scoped to the
            # tile's memory space, where its shadows are, so the candidates it
            # does not write are never copied.
            chosen = Dict{Tuple{Int,Int},Int}()   # (m, k) => candidate index, 0 = Float64 tile
            function pick(m, k)
                i = dyn(m, k) ? chosen[(m, k)] : 0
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
                                Dagger.@spawn BLAS.syrk!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]))
                            else
                                Dagger.@spawn mp_syrk_task!(uplo, 'N', mzone, In(a), zone, InOut(Ac[n, n]), pa)
                            end
                            for m in range(n+1, mt)
                                a, pa = pick(m, p)
                                b, pb = pick(n, p)
                                if pa === T && pb === T
                                    Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(a), In(b), zone, InOut(Ac[m, n]))
                                else
                                    Dagger.@spawn mp_gemm_task!('N', trans, mzone, In(a), In(b), zone,
                                                                InOut(Ac[m, n]), pa, pb, shadow_cache,
                                                                _mp_fits16(tile_norms[m, p], tile_norms[n, p]))
                                end
                            end
                        end
                    end
                    k <= mt || return
                    Dagger.@spawn potrf_checked!(uplo, InOut(Ac[k, k]), Out(info), (k-1)*min_bs)
                    for m in range(k+1, mt)
                        if dyn(m, k)
                            s1, s2, s3 = slot(m, k, 1), slot(m, k, 2), slot(m, k, 3)
                            Dagger.@spawn scope=_mp_source_scope(chunk_of(Ac[m, k]).processor) trsm_demote_recheck!(
                                'R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]), Out(sels[(m, k)]),
                                bounds(m, k), maxes(m, k), Out(s1), Out(s2), Out(s3))
                        else
                            Dagger.@spawn BLAS.trsm!('R', uplo, trans, 'N', zone, In(Ac[k, k]), InOut(Ac[m, k]))
                        end
                    end
                end
                if k <= mt
                    for m in range(k+1, mt)
                        dyn(m, k) && (chosen[(m, k)] = _mp_sel(fetch(sels[(m, k)])))
                    end
                end
            end
            end   # _mp_with_shadows

            runtime_map = copy(pmap)
            for ((m, k), i) in chosen
                runtime_map[m, k] = i == 0 ? T : cands[(m, k)][i]
                runtime_map[m, k] === pmap[m, k] || (promotions += 1)
            end
            log = MP_RECHECK_LOG[]
            if log !== nothing
                for ((m, k), i) in chosen
                    log[(m, k)] = (; orig=Ac[m, k], shadows=shadows[(m, k)], types=cands[(m, k)], chosen=i)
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

"""
    cholesky_mp_static!(A::DArray{Float64,2}; accuracy, lattice=Dagger._mp_default_lattice(A))
        -> (C::Cholesky, pmap::Matrix{DataType}, (; promotions=0, runtime_map=pmap))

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
            pmap = precision_map(tile_norms, global_norm, accuracy; lattice, tile_elems=mb * nb)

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
                            Dagger.@spawn mp_syrk_task!(uplo, 'N', mzone, In(tile(n, k)), zone, InOut(Ac[n, n]),
                                                       stored(n, k))
                        end
                        for m in range(n+1, mt)
                            if stored(m, k) === T && stored(n, k) === T && stored(m, n) === T
                                Dagger.@spawn BLAS.gemm!('N', trans, mzone, In(Ac[m, k]), In(Ac[n, k]), zone, InOut(Ac[m, n]))
                            else
                                Dagger.@spawn mp_gemm_task!('N', trans, mzone, In(tile(m, k)), In(tile(n, k)), zone,
                                                           InOut(tile(m, n)), stored(m, k), stored(n, k), false,
                                                           _mp_fits16(tile_norms[m, k], tile_norms[n, k]))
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
