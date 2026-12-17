# Scratch conversions, retained copies and shadows come from one pool per process,
# keyed by (memory space, element type, shape). Buffers never change memory space,
# and on a GPU a reused buffer's next kernels go to the same stream as its last ones.

struct _MPPoolKey
    space::Any
    T::DataType
    dims::Tuple{Vararg{Int}}
end
const _MP_POOL_LOCK = ReentrantLock()
const _MP_POOL_FREE = Dict{_MPPoolKey,Vector{Any}}()   # oldest first
const _MP_POOL_INUSE = IdDict{Any,_MPPoolKey}()
const _MP_POOL_IDLE = Dict{Any,Int}()                   # memory space => bytes held free
const MP_POOL_REUSES = Threads.Atomic{Int}(0)
const MP_POOL_SHRINKS = Threads.Atomic{Int}(0)
# (element type, shape) => [acquisitions, releases]
const _MP_POOL_COUNTS = Dict{Tuple{DataType,Tuple{Vararg{Int}}},Vector{Int}}()
function _mp_pool_count!(k::_MPPoolKey, i)
    get!(() -> [0, 0], _MP_POOL_COUNTS, (k.T, k.dims))[i] += 1
    return nothing
end

# `Sys.free_memory()` ignores cgroup limits; cap it by every enclosing cgroup v2 limit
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

# Idle bytes the pool may hold in the memory space of `Y`
_mp_pool_watermark(Y) = 0
_mp_pool_watermark(Y::Array) = _mp_host_free() ÷ 4
const MP_POOL_WATERMARK_OVERRIDE = Ref{Int}(-1)
_mp_pool_watermark_for(Y) = (o = MP_POOL_WATERMARK_OVERRIDE[]; o >= 0 ? o : _mp_pool_watermark(Y))

_mp_pool_alloc(::Type{T}, like, dims) where T = similar(like, T, dims)

# Uninitialized buffer like `like`; hand it back with `mp_release!`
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
            _mp_pool_count!(key, 1)
            Threads.atomic_add!(MP_POOL_REUSES, 1)
            b
        else
            nothing
        end
    end
    buf === nothing || return buf
    b = _mp_pool_alloc(T, like, dims)
    @lock _MP_POOL_LOCK begin
        haskey(_MP_POOL_INUSE, b) && error("mp_acquire: a new buffer is already marked in use")
        _MP_POOL_INUSE[b] = key
        _mp_pool_count!(key, 1)
    end
    return b
end

function mp_release!(buf)
    freed = Any[]
    @lock _MP_POOL_LOCK begin
        key = get(_MP_POOL_INUSE, buf, nothing)
        key === nothing &&
            error("mp_release!: buffer is not in use (released twice, or not from mp_acquire)")
        delete!(_MP_POOL_INUSE, buf)
        _mp_pool_count!(key, 2)
        nb = prod(key.dims) * sizeof(key.T)
        push!(get!(Vector{Any}, _MP_POOL_FREE, key), buf)
        _MP_POOL_IDLE[key.space] = get(_MP_POOL_IDLE, key.space, 0) + nb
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
function mp_pool_stats_by_type()
    @lock _MP_POOL_LOCK begin
        Stats = NamedTuple{(:inuse, :free, :acquired, :released),NTuple{4,Int}}
        out = Dict{Tuple{DataType,Tuple{Vararg{Int}}},Stats}()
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

# Compares in-use counts before and after a call, so it assumes no concurrent
# mixed-precision call on the same processes
_mp_pool_ninuse_everywhere() =
    Dict(p => (p == myid() ? _mp_pool_ninuse() : remotecall_fetch(_mp_pool_ninuse, p))
         for p in procs())
function _mp_pool_assert_balanced(before::Dict{Int,Int})
    for (p, n0) in before
        n = p == myid() ? _mp_pool_ninuse() : remotecall_fetch(_mp_pool_ninuse, p)
        if n != n0
            st = p == myid() ? mp_pool_stats_by_type() : remotecall_fetch(mp_pool_stats_by_type, p)
            held = join(("$(T)$(dims): $(s.inuse) in use"
                         for ((T, dims), s) in st if s.inuse > 0), ", ")
            error("mixed-precision buffer pool leak on process $p: $(n - n0) buffer(s) " *
                  "acquired during the call were not released ($held)")
        end
    end
    return nothing
end
# Free buffers are not kept across calls: the free set would grow to the most
# buffers any call had in flight, which varies with task timing, so device
# memory would ratchet up call after call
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
        _mp_pool_drain_everywhere!()
        try
            _mp_pool_assert_balanced(before)
        catch leak
            error(sprint(showerror, leak) * " (the call threw: " *
                  first(sprint(showerror, err), 200) * ")")
        end
        rethrow()
    end
    _mp_pool_drain_everywhere!()
    _mp_pool_assert_balanced(before)
    return r
end

function mp_pool_drain!()
    freed = @lock _MP_POOL_LOCK begin
        bs = Any[b for v in values(_MP_POOL_FREE) for b in v]
        empty!(_MP_POOL_FREE); empty!(_MP_POOL_IDLE)
        bs
    end
    foreach(_mp_cache_free!, freed)
    return length(freed)
end
