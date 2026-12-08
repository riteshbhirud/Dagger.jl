# --- Buffer pool for the mixed-precision kernels (Step 3) -----------------
#
# Scratch conversions, retained precision copies (see `_mp_versioned_read`)
# and shadows come from one pool per process, keyed by (memory space, element
# type, shape). `mp_acquire` hands out a free buffer of that key or allocates
# one; `mp_release!` returns it. Free buffers are held for reuse only while
# the pool's idle bytes in a memory space stay below a watermark derived from
# that space's free memory (`_mp_pool_watermark`); above it, free buffers of
# that space are released for real, taking the free lists in `Dict` order and
# each list's oldest buffer first (`_mp_cache_free!`: on a GPU, a free ordered
# after the kernels already queued on Dagger's stream for the device). When a
# `cholesky_mp!` or `gemm_mp!` call returns, every free buffer is released and
# the pool must have no buffer of that call left in use (`_mp_pool_balanced`).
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
const MP_POOL_RELEASES = Threads.Atomic{Int}(0)  # buffers handed back (acquisitions = ALLOCS + REUSES)
const _MP_POOL_INUSE_BYTES = Ref(0)
# (element type, shape) => [acquisitions, releases], over the process's lifetime
const _MP_POOL_COUNTS = Dict{Tuple{DataType,Tuple{Vararg{Int}}},Vector{Int}}()
_mp_pool_count!(k::_MPPoolKey, i) = (get!(() -> [0, 0], _MP_POOL_COUNTS, (k.T, k.dims))[i] += 1; nothing)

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
            _mp_pool_count!(key, 1)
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
        _mp_pool_count!(key, 1)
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
case free buffers of that space are freed until it is below: the free lists
in `Dict` iteration order, and each list's oldest buffer first.
"""
function mp_release!(buf)
    freed = Any[]
    @lock _MP_POOL_LOCK begin
        key = get(_MP_POOL_INUSE, buf, nothing)
        key === nothing && error("mp_release!: buffer is not in use (released twice, or not from mp_acquire)")
        delete!(_MP_POOL_INUSE, buf)
        Threads.atomic_add!(MP_POOL_RELEASES, 1)
        _mp_pool_count!(key, 2)
        nb = prod(key.dims) * sizeof(key.T)
        _MP_POOL_INUSE_BYTES[] -= nb
        push!(get!(Vector{Any}, _MP_POOL_FREE, key), buf)
        _MP_POOL_IDLE[key.space] = get(_MP_POOL_IDLE, key.space, 0) + nb
        # Shrink: release free buffers of this space while above the watermark
        # (free lists in Dict order, each list's oldest buffer first)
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
# Per (element type, shape), all memory spaces: buffers in use and held free
# now, and acquisitions and releases over the process's lifetime.
# (T, dims) => (; inuse, free, acquired, released)
function mp_pool_stats_by_type()
    @lock _MP_POOL_LOCK begin
        out = Dict{Tuple{DataType,Tuple{Vararg{Int}}},NamedTuple{(:inuse, :free, :acquired, :released),NTuple{4,Int}}}()
        get0(k) = get(out, k, (inuse=0, free=0, acquired=0, released=0))
        for (_, k) in _MP_POOL_INUSE
            o = get0((k.T, k.dims)); out[(k.T, k.dims)] = merge(o, (; inuse=o.inuse + 1))
        end
        for (k, v) in _MP_POOL_FREE
            isempty(v) && continue
            o = get0((k.T, k.dims)); out[(k.T, k.dims)] = merge(o, (; free=o.free + length(v)))
        end
        for (k, (a, r)) in _MP_POOL_COUNTS
            out[k] = merge(get0(k), (; acquired=a, released=r))
        end
        return out
    end
end
_mp_pool_ninuse() = @lock _MP_POOL_LOCK length(_MP_POOL_INUSE)

# The leak check run when `cholesky_mp!` and `gemm_mp!` return normally: every
# buffer acquired during the call has been released, on every process. Taken
# as the in-use count per process before and after the call, so it assumes no
# other mixed-precision call runs concurrently on those processes (Dagger runs
# one at a time from one driver; the tests do). Also run when the call
# throws (see `_mp_pool_balanced`).
_mp_pool_ninuse_everywhere() =
    Dict(p => (p == myid() ? _mp_pool_ninuse() : remotecall_fetch(_mp_pool_ninuse, p)) for p in procs())
function _mp_pool_assert_balanced(before::Dict{Int,Int})
    for (p, n0) in before
        n = p == myid() ? _mp_pool_ninuse() : remotecall_fetch(_mp_pool_ninuse, p)
        if n != n0
            st = p == myid() ? mp_pool_stats_by_type() : remotecall_fetch(mp_pool_stats_by_type, p)
            held = join(("$(T)$(dims): $(s.inuse) in use" for ((T, dims), s) in st if s.inuse > 0), ", ")
            error("mixed-precision buffer pool leak on process $p: $(n - n0) buffer(s) acquired during the call " *
                  "were not released ($held)")
        end
    end
    return nothing
end
# Run `f()` (one `cholesky_mp!` or `gemm_mp!` call), then empty the pool's free
# buffers on every process and check the pool is balanced, also when `f`
# throws (a non-SPD input): there a leak is reported with the original error
# named, and otherwise the original error is rethrown. A region the caller
# made asynchronous (`DATADEPS_SYNC[] == false`) keeps its shadows in use when
# it throws (`_mp_with_shadows`), so such a call reports a pool leak naming
# the original error instead of rethrowing it.
#
# Free buffers are reused within a call. They are not kept across calls: the
# free set would otherwise grow to the most buffers any call ever had in
# flight at once, which differs between calls (task timing), so device memory
# after a call would ratchet up call after call, up to the watermark
# (invariant I5). DAGGER_MP_POOL_KEEP=1 keeps them (the Step 3 behavior; for
# measurements only).
_mp_pool_keep_across_calls() = get(ENV, "DAGGER_MP_POOL_KEEP", "0") == "1"
function _mp_pool_drain_everywhere!()
    for p in procs()
        p == myid() ? mp_pool_drain!() : remotecall_wait(mp_pool_drain!, p)
    end
    return nothing
end
function _mp_pool_balanced(f)
    before = _mp_pool_ninuse_everywhere()
    r = try
        f()
    catch err
        _mp_pool_keep_across_calls() || _mp_pool_drain_everywhere!()
        try
            _mp_pool_assert_balanced(before)
        catch leak
            error(sprint(showerror, leak) * " (the call threw: " * first(sprint(showerror, err), 200) * ")")
        end
        rethrow()
    end
    _mp_pool_keep_across_calls() || _mp_pool_drain_everywhere!()
    _mp_pool_assert_balanced(before)
    return r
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
