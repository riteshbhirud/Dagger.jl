# Only the inputs of `syrk`/`gemm` updates are demoted; every `InOut` target and
# every `potrf` stays Float64.

"""
    Dagger.TF32

Lattice entry for TensorFloat-32: tiles are stored as Float32 and their products
use TF32 tensor cores (emulated on the CPU). Its epsilon is `2^-10`.
"""
struct TF32 end

# As Float64, since Float16 and BFloat16 have no promotion rule between them
_mp_eps(::Type{T}) where T = Float64(eps(T))
_mp_eps(::Type{TF32}) = 2.0^-10
_mp_floatmax(::Type{T}) where T = Float64(floatmax(T))
_mp_floatmax(::Type{TF32}) = Float64(floatmax(Float32))
# Smallest subnormal: below floatmin(T) rounding error is absolute, not relative
_mp_eta(::Type{T}) where T = Float64(nextfloat(zero(T)))
_mp_eta(::Type{TF32}) = 2.0^-136
# Core.BFloat16 has no `eps`, `floatmax` or `nextfloat` until BFloat16s.jl is loaded
@static if isdefined(Core, :BFloat16)
    _mp_eps(::Type{Core.BFloat16}) = 2.0^-7
    _mp_floatmax(::Type{Core.BFloat16}) = Float64(reinterpret(Float32, 0x7f7f0000))
    _mp_eta(::Type{Core.BFloat16}) = 2.0^-133
end
_mp_storage(::Type{T}) where T = T
_mp_storage(::Type{TF32}) = Float32
# At equal epsilon the wider range ranks higher, so TF32 is above Float16
_mp_key(::Type{T}) where T = (_mp_eps(T), -sizeof(_mp_storage(T)))

"""
    precision_map(tile_norms, global_norm, u_high; lattice=(Float64, Float32, Float16),
                  NT=size(tile_norms, 1), check_range=true, pin_diagonal=true,
                  tile_elems=0) -> Matrix{DataType}

Per-tile precision for accuracy target `u_high`. Tile `(i, j)` with norm `n` gets the
lowest `T` in `lattice` with `min(n, eps(T)*n + η(T)*sqrt(tile_elems)) < u_high *
global_norm / NT`, where `η(T)` is the smallest subnormal of `T`, and `Float64` if none.

- `lattice`: candidate types; may include `Dagger.TF32` and `Core.BFloat16`.
- `NT`: number of tiles the error budget is split over.
- `check_range`: also require `n < floatmax(T)`.
- `pin_diagonal`: keep diagonal tiles `Float64`; requires a square tile grid.
- `tile_elems`: entries per tile, for the underflow term (`0` disables it).
"""
function precision_map(tile_norms::AbstractMatrix{<:Real}, global_norm::Real, u_high::Real;
                       lattice=(Float64, Float32, Float16),
                       NT::Integer=size(tile_norms, 1),
                       check_range::Bool=true, pin_diagonal::Bool=true, tile_elems::Real=0)
    mt, nt = size(tile_norms)
    pin_diagonal && mt != nt &&
        throw(DimensionMismatch("precision_map needs a square tile grid, got $mt×$nt"))
    u_high > 0 || throw(ArgumentError("u_high must be positive, got $u_high"))
    # Highest first, so the last type that passes is the lowest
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

# BFloat16 conversions go through Float32 bits: a direct f64<->bf16 `cvt` needs
# sm_90 on devices, and broadcasting BFloat16 on AVX512-BF16 hosts can crash
# LLVM instruction selection, so host methods loop over the UInt16 bits.
_mp_convert!(dst, src) = (dst .= src; dst)
# Round to nearest even; NaN stays NaN
function _mp_bf16_bits(x::Float32)
    u = reinterpret(UInt32, x)
    isnan(x) && return ((u >> 16) % UInt16) | 0x0040
    u += 0x00007fff + ((u >> 16) & 0x00000001)
    return (u >> 16) % UInt16
end
_mp_f32_from_bf16_bits(b::UInt16) = reinterpret(Float32, UInt32(b) << 16)
@static if isdefined(Core, :BFloat16)
    _mp_to_bf16(x) = reinterpret(Core.BFloat16, _mp_bf16_bits(Float32(x)))
    _mp_from_bf16(::Type{T}, x::Core.BFloat16) where {T} =
        T(_mp_f32_from_bf16_bits(reinterpret(UInt16, x)))
    function _mp_convert!(dst::AbstractArray{Core.BFloat16}, src)
        dst .= _mp_to_bf16.(src)
        return dst
    end
    function _mp_convert!(dst::AbstractArray{T}, src::AbstractArray{Core.BFloat16}) where {T}
        dst .= _mp_from_bf16.(T, src)
        return dst
    end
    function _mp_convert!(dst::AbstractArray{Core.BFloat16}, src::AbstractArray{Core.BFloat16})
        copyto!(dst, src)
        return dst
    end
    function _mp_convert!(dst::Array{Core.BFloat16}, src::Array)
        d = reinterpret(UInt16, dst)
        for i in eachindex(d, src)
            @inbounds d[i] = _mp_bf16_bits(Float32(src[i]))
        end
        return dst
    end
    function _mp_convert!(dst::Array{T}, src::Array{Core.BFloat16}) where {T}
        s = reinterpret(UInt16, src)
        for i in eachindex(dst, s)
            @inbounds dst[i] = T(_mp_f32_from_bf16_bits(s[i]))
        end
        return dst
    end
    function _mp_convert!(dst::Array{Core.BFloat16}, src::Array{Core.BFloat16})
        copyto!(dst, src)
        return dst
    end
end
_mp_cast(::Type{T}, X) where T = eltype(X) === T ? X : _mp_convert!(similar(X, T), X)

demote!(dst, src) = (_mp_convert!(dst, src); nothing)

# 16-bit products accumulate in Float32, as tensor-core GEMMs do
_mp_compute_type(::Type{T}) where T = sizeof(T) < 4 ? Float32 : T
_mp_op(trans::Char, X) =
    trans == 'N' ? X : trans == 'T' ? LinearAlgebra.transpose(X) : LinearAlgebra.adjoint(X)

# CPU emulation of TF32 tensor-core inputs: round to 10 mantissa bits, nearest even
function _mp_tf32_round(x::Float32)
    isfinite(x) || return x
    u = reinterpret(UInt32, x)
    u += 0x00000fff + ((u >> 13) & 0x00000001)
    return reinterpret(Float32, u & 0xffffe000)
end
_mp_tf32(X, tf32::Bool) = tf32 && eltype(X) === Float32 ? _mp_tf32_round.(X) : X

# The other triangle of `C` is neither read nor written
@kernel function _mp_tri_update_kernel!(C, P, alpha, beta, lower::Bool)
    i, j = @index(Global, NTuple)
    if lower ? i >= j : i <= j
        @inbounds C[i, j] = beta * C[i, j] + alpha * P[i, j]
    end
end
function _mp_tri_update!(C, P, alpha, beta, uplo::Char)
    backend = KernelAbstractions.get_backend(C)
    _mp_tri_update_kernel!(backend)(C, P, alpha, beta, uplo == 'L'; ndrange=size(C))
    # CPU launches run on Julia tasks and must finish before this task returns
    backend isa KernelAbstractions.CPU && KernelAbstractions.synchronize(backend)
    return C
end

# Like `BLAS.syrk!`, with the product computed in `_mp_compute_type(eltype(A))`
function mp_syrk!(uplo::Char, trans::Char, alpha, A, beta, C, tf32::Bool=false)
    Tc = _mp_compute_type(eltype(A))
    Ac = _mp_tf32(_mp_cast(Tc, A), tf32)
    n = size(A, trans == 'N' ? 1 : 2)
    # Not `StridedMatrix`: device arrays are strided too and would reach host BLAS
    if Ac isa Matrix{<:LinearAlgebra.BlasFloat}
        P = Matrix{Tc}(undef, n, n)
        BLAS.syrk!(uplo, trans, one(Tc), Ac, zero(Tc), P)
    else
        P = trans == 'N' ? Ac * _mp_op('C', Ac) : _mp_op('C', Ac) * Ac
    end
    return _mp_tri_update!(C, P, alpha, beta, uplo)
end

const _MP_BF16 = @static isdefined(Core, :BFloat16) ? (Core.BFloat16,) : ()

# Input precision pairs the update kernels run natively for `X`'s array type; any
# other pair is promoted by `_mp_kernel_inputs`
_mp_kernel_table(X) = _MP_KERNEL_TABLE_DEFAULT
const _MP_KERNEL_TABLE_DEFAULT = Dict{Tuple{DataType,DataType},Symbol}(
    (Float64, Float64) => :gemm64, (Float32, Float32) => :gemm32, (TF32, TF32) => :gemm32_tf32,
    (Float16, Float16) => :gemm16_acc32,
    ((T, T) => :gemm16_acc32 for T in _MP_BF16)...)

# A mixed 16-bit pair whose larger tile may not fit Float16's range
# (`fits16=false`) goes to Float32, which holds both exactly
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

_mp_scratch(S, X, cache::Bool) =
    eltype(X) === S ? X : cache ? _mp_versioned_read(S, X) : _mp_pool_convert(S, X)
function _mp_unscratch!(S, X, Y, cache::Bool)
    Y === X && return nothing
    cache && _mp_versions_holds(S, X, Y) && return nothing
    _mp_scratch_free!(Y)
    return nothing
end
_mp_scratch_free!(Y) = mp_release!(Y)

# `A` and `B` arrive stored at their planned precisions `pa` and `pb`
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

# Test hooks: the precision each update input is read at, and each recheck's choice
const MP_READ_LOG = Ref{Union{Nothing,Vector{Tuple{Symbol,Int,Int,DataType}}}}(nothing)
function _mp_note_read(tag, i, j, T)
    log = MP_READ_LOG[]
    log === nothing || push!(log, (tag, i, j, T))
    return nothing
end
const MP_RECHECK_LOG = Ref{Union{Nothing,Dict{Tuple{Int,Int},Any}}}(nothing)

_mp_default_lattice(proc) = (Float64, Float32, Float16)
function _mp_default_lattice(A::DArray)
    c = first(A.chunks)
    c = c isa DTask ? fetch(c; raw=true) : c
    return c isa Chunk ? _mp_default_lattice(c.processor) : _mp_default_lattice(OSProc())
end

# Unlike `promote_type`, defined for Float16 with BFloat16 and for `TF32`
_mp_higher(::Type{A}, ::Type{B}) where {A,B} = _mp_key(A) <= _mp_key(B) ? A : B

# shadow_cache: per-buffer records of copies at other types. A write bumps the
# record's version; a read reuses a copy only if it is current. Writers take no
# lock, since Datadeps orders a writer after every earlier reader and writer.
const MP_CONVERSIONS = Threads.Atomic{Int}(0)
const MP_CACHE_HITS = Threads.Atomic{Int}(0)
const MP_STALE_REFRESHES = Threads.Atomic{Int}(0)
const MP_VERSION_CHECK = Ref(false)
const MP_VERSION_MISMATCHES = Threads.Atomic{Int}(0)
_mp_count_conversion!() = (Threads.atomic_add!(MP_CONVERSIONS, 1); nothing)
function _mp_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    _mp_count_conversion!()
    return _mp_cast(T, X)
end
function _mp_pool_convert(::Type{T}, X) where T
    eltype(X) === T && return X
    _mp_count_conversion!()
    Y = mp_acquire(T, X)
    _mp_convert!(Y, X)
    return Y
end

mutable struct _MPEntry
    buf::Any        # `nothing` when no copy is held
    version::Int
end
mutable struct _MPVersions
    const lock::ReentrantLock
    const native::DataType
    counter::Int
    written::Int             # version of the latest write
    const entries::Dict{DataType,_MPEntry}
end
const _MP_VERSIONS = IdDict{Any,_MPVersions}()
const _MP_VERSIONS_LOCK = ReentrantLock()
const _MP_VERSIONS_BYTES = Dict{Any,Int}()       # memory space => retained bytes
const _MP_NRECORDS = Threads.Atomic{Int}(0)

# Retained-copy budget per memory space; 0 (no retention) unless a backend defines one
_mp_cache_budget(Y) = 0
_mp_cache_budget(Y::Array) = min(Int(Sys.total_memory()) ÷ 4, Int(Sys.free_memory()))
# Host arrays are left to the GC
_mp_cache_free!(Y) = nothing

function _mp_record!(X)
    return @lock _MP_VERSIONS_LOCK get!(_MP_VERSIONS, X) do
        Threads.atomic_add!(_MP_NRECORDS, 1)
        T = eltype(X)
        _MPVersions(ReentrantLock(), T, 1, 1, Dict{DataType,_MPEntry}(T => _MPEntry(X, 1)))
    end
end

# Release with `_mp_unscratch!(S, X, Y, true)`
function _mp_versioned_read(::Type{S}, X) where S
    eltype(X) === S && return X
    r = _mp_record!(X)
    return @lock r.lock begin
        e = get(r.entries, S, nothing)
        if e !== nothing && e.buf !== nothing && e.version >= r.written
            Threads.atomic_add!(MP_CACHE_HITS, 1)
            if MP_VERSION_CHECK[]
                all(e.buf .== _mp_cast(S, X)) || Threads.atomic_add!(MP_VERSION_MISMATCHES, 1)
            end
            return e.buf
        end
        src = _mp_newest(r)
        if e !== nothing && e.buf !== nothing
            _mp_convert!(e.buf, src)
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
            ok = used + nb <= _mp_cache_budget(Y)
            ok && (_MP_VERSIONS_BYTES[space] = used + nb)
            ok
        end
        keep && (r.entries[S] = _MPEntry(Y, r.written))
        Y
    end
end
# On a tie the record's own buffer wins, since every write lands there.
# Called with the record's lock held.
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
function _mp_versions_holds(::Type{S}, X, Y) where S
    r = @lock _MP_VERSIONS_LOCK get(_MP_VERSIONS, X, nothing)
    r === nothing && return false
    return @lock r.lock begin
        e = get(r.entries, S, nothing)
        e !== nothing && e.buf === Y
    end
end

function _mp_note_write!(X)
    _MP_NRECORDS[] == 0 && return nothing
    r = @lock _MP_VERSIONS_LOCK get(_MP_VERSIONS, X, nothing)
    r === nothing && return nothing
    r.counter += 1
    r.written = r.counter
    r.entries[r.native].version = r.written
    return nothing
end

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
    foreach(mp_release!, freed)
    return nothing
end
function _mp_versions_clear_everywhere!()
    _mp_versions_clear!()
    for p in procs()
        p == myid() || remotecall_wait(_mp_versions_clear!, p)
    end
end

# As in BLAS, `C` is not read when `beta == 0`
function _mp_accumulate!(C, alpha, P, beta)
    iszero(beta) ? (C .= alpha .* P) : (C .= beta .* C .+ alpha .* P)
    return C
end

# Computed in the higher precision of `A` and `B`; `C` may be lower
function mp_gemm!(transA::Char, transB::Char, alpha, A, B, beta, C, tf32::Bool=false)
    Tc = _mp_compute_type(_mp_higher(eltype(A), eltype(B)))
    Ac = _mp_tf32(_mp_convert(Tc, A), tf32)
    Bc = _mp_tf32(_mp_convert(Tc, B), tf32)
    P = _mp_op(transA, Ac) * _mp_op(transB, Bc)
    _mp_accumulate!(C, alpha, P, beta)
    return C
end

# Outside the task graph, one call per worker holding tiles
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
# Requests a recheck selector instead of a shadow
struct _MPSel end
_mp_pool_shadow(::Type{T}, x) where T = mp_acquire(_mp_storage(T), x)
_mp_pool_shadow(::Type{_MPSel}, x) = _mp_alloc_sel(x)
_mp_alloc_shadows_local(reqs) =
    Chunk[with_context(() -> tochunk(_mp_pool_shadow(T, poolget(c.handle)), c.processor),
                       c.processor)
          for (c, T) in reqs]

function _mp_release_shadows!(chunks)
    byworker = Dict{Int,Vector{Chunk}}()
    for c in chunks
        push!(get!(Vector{Chunk}, byworker, root_worker_id(c.handle)), c)
    end
    for (w, cs) in byworker
        w == myid() ? _mp_release_shadows_local(cs) :
                      remotecall_wait(_mp_release_shadows_local, w, cs)
    end
    return nothing
end
# A synchronous region has waited for every task even when it throws, so its
# shadows can go back; an asynchronous one may still have tasks writing them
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
