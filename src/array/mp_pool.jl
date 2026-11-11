# --- Buffer pool for the mixed-precision kernels (Step 3) -----------------
#
# Scratch conversions, retained precision copies (see `_mp_versioned_read`)
# and shadows come from one pool per process, keyed by (memory space, element
# type, shape). `mp_acquire` hands out a free buffer of that key or allocates
# one; `mp_release!` returns it. Free buffers are held for reuse only while
# the pool's idle bytes in a memory space stay below a watermark derived from
# that space's free memory (`_mp_pool_watermark`); above it, the oldest free
# buffers are released for real (`_mp_cache_free!`: on a GPU, a free ordered
# after the kernels already queued on Dagger's stream for the device).
#
# Ordering on GPUs: a buffer is released by the task that used it, after its
# kernels are enqueued on Dagger's single stream for the device. The next
# task to acquire it on that device enqueues its kernels on the same stream,
# so they run after the earlier reads and writes. Buffers never move between
# memory spaces (the key includes the space).
#
# Invariant (asserted): `mp_acquire` never returns a buffer that is in use,
# and `mp_release!` accepts only buffers that are.

struct _MPPoolKey
    space::Any
    T::DataType
    dims::Tuple{Vararg{Int}}
end
const _MP_POOL_LOCK = ReentrantLock()
const _MP_POOL_FREE = Dict{_MPPoolKey,Vector{Any}}()   # key => free buffers (oldest first)
const _MP_POOL_INUSE = IdDict{Any,_MPPoolKey}()         # buffer => its key
const _MP_POOL_IDLE = Dict{Any,Int}()                   # memory space => bytes held free
const MP_POOL_ALLOCS = Threads.Atomic{Int}(0)    # buffers allocated
const MP_POOL_REUSES = Threads.Atomic{Int}(0)    # acquisitions served from the pool
const MP_POOL_SHRINKS = Threads.Atomic{Int}(0)   # free buffers released above the watermark
const MP_POOL_PEAK_INUSE = Threads.Atomic{Int}(0)   # most bytes in use at once (this process)
const _MP_POOL_INUSE_BYTES = Ref(0)

# Free memory of the host as this process may use it: the system's free
# memory, capped by every enclosing cgroup v2 limit (SLURM jobs run in one,
# and `Sys.free_memory()` reports the whole node).
function _mp_host_free()
    free = Int(Sys.free_memory())
    try
        line = readline("/proc/self/cgroup")
        startswith(line, "0::") || return free
        d = joinpath("/sys/fs/cgroup", lstrip(line[4:end], '/'))
        while startswith(d, "/sys/fs/cgroup") && d != "/sys/fs/cgroup"
            mx = joinpath(d, "memory.max"); cur = joinpath(d, "memory.current")
            if isfile(mx) && isfile(cur)
                s = strip(read(mx, String))
                if s != "max"
                    free = min(free, parse(Int, s) - parse(Int, strip(read(cur, String))))
                end
            end
            d = dirname(d)
        end
    catch
    end
    return max(free, 0)
end

# Idle bytes the pool may hold in the memory space of `Y`: a quarter of that
# space's free memory. CUDAExt defines it for device arrays from
# `CUDA.free_memory()`.
_mp_pool_watermark(Y) = 0
_mp_pool_watermark(Y::Array) = _mp_host_free() ÷ 4
const MP_POOL_WATERMARK_OVERRIDE = Ref{Int}(-1)   # fixed bytes when >= 0 (tests)
_mp_pool_watermark_for(Y) = (o = MP_POOL_WATERMARK_OVERRIDE[]; o >= 0 ? o : _mp_pool_watermark(Y))

_mp_pool_alloc(::Type{T}, like, dims) where T = similar(like, T, dims)

"""
    mp_acquire(T, like, dims=size(like)) -> buffer

A buffer of element type `T` and shape `dims` in the memory space of `like`
(same array type), from the pool when one is free, else newly allocated. Its
contents are undefined. Hand it back with `mp_release!`.
"""
function mp_acquire(::Type{T}, like, dims::Tuple{Vararg{Int}}=size(like)) where T
    key = _MPPoolKey(memory_space(like), T, dims)
    nb = prod(dims) * sizeof(T)
    buf = @lock _MP_POOL_LOCK begin
        v = get(_MP_POOL_FREE, key, nothing)
        if v !== nothing && !isempty(v)
            b = popfirst!(v)
            haskey(_MP_POOL_INUSE, b) && error("mp_acquire: pool returned a buffer that is in use")
            _MP_POOL_IDLE[key.space] -= nb
            _MP_POOL_INUSE[b] = key
            _mp_pool_note_inuse!(nb)
            Threads.atomic_add!(MP_POOL_REUSES, 1)
            b
        else
            nothing
        end
    end
    buf === nothing || return buf
    b = _mp_pool_alloc(T, like, dims)
    Threads.atomic_add!(MP_POOL_ALLOCS, 1)
    @lock _MP_POOL_LOCK begin
        haskey(_MP_POOL_INUSE, b) && error("mp_acquire: a new buffer is already marked in use")
        _MP_POOL_INUSE[b] = key
        _mp_pool_note_inuse!(nb)
    end
    return b
end
function _mp_pool_note_inuse!(nb)
    _MP_POOL_INUSE_BYTES[] += nb
    _MP_POOL_INUSE_BYTES[] > MP_POOL_PEAK_INUSE[] && (MP_POOL_PEAK_INUSE[] = _MP_POOL_INUSE_BYTES[])
    return nothing
end

"""
    mp_release!(buf)

Return a buffer obtained from `mp_acquire`. It is kept for reuse unless the
pool's idle bytes in its memory space would exceed the watermark, in which
case the oldest free buffers of that space are freed.
"""
function mp_release!(buf)
    freed = Any[]
    @lock _MP_POOL_LOCK begin
        key = get(_MP_POOL_INUSE, buf, nothing)
        key === nothing && error("mp_release!: buffer is not in use (released twice, or not from mp_acquire)")
        delete!(_MP_POOL_INUSE, buf)
        nb = prod(key.dims) * sizeof(key.T)
        _MP_POOL_INUSE_BYTES[] -= nb
        push!(get!(Vector{Any}, _MP_POOL_FREE, key), buf)
        _MP_POOL_IDLE[key.space] = get(_MP_POOL_IDLE, key.space, 0) + nb
        # Shrink: release the oldest free buffers of this space above the watermark
        wm = _mp_pool_watermark_for(buf)
        while _MP_POOL_IDLE[key.space] > wm
            victim = nothing
            for (k, v) in _MP_POOL_FREE
                k.space == key.space && !isempty(v) && (victim = (k, v); break)
            end
            victim === nothing && break
            k, v = victim
            b = popfirst!(v)
            _MP_POOL_IDLE[key.space] -= prod(k.dims) * sizeof(k.T)
            push!(freed, b)
        end
    end
    Threads.atomic_add!(MP_POOL_SHRINKS, length(freed))
    foreach(_mp_cache_free!, freed)
    return nothing
end

mp_pool_is_inuse(buf) = @lock _MP_POOL_LOCK haskey(_MP_POOL_INUSE, buf)
# Bytes held free and buffers in use, per memory space
function mp_pool_stats()
    @lock _MP_POOL_LOCK begin
        inuse = Dict{Any,Int}()
        for (_, k) in _MP_POOL_INUSE
            inuse[k.space] = get(inuse, k.space, 0) + prod(k.dims) * sizeof(k.T)
        end
        return (; idle=copy(_MP_POOL_IDLE), inuse, nfree=sum(length, values(_MP_POOL_FREE); init=0),
                ninuse=length(_MP_POOL_INUSE))
    end
end
# Release every free buffer (buffers in use are left alone)
function mp_pool_drain!()
    freed = @lock _MP_POOL_LOCK begin
        bs = Any[b for v in values(_MP_POOL_FREE) for b in v]
        empty!(_MP_POOL_FREE); empty!(_MP_POOL_IDLE)
        bs
    end
    foreach(_mp_cache_free!, freed)
    return length(freed)
end
