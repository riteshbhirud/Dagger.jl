# Job B: mixed-precision tiled GEMM (`Dagger.gemm_mp!`), the algorithm
# question. On one GPU (B1) each timing sits next to its kernel-only floor;
# on several GPUs (B2) each row records the bytes Datadeps moved between
# GPUs, by element type.
#
#   DAGGER_CUDA_TASK_POOL=1 julia -t 16 --project=<env> benchmark/jobB_gemm.jl <out.csv>
#
# Environment (lists comma-separated):
#   DAGGER_MP_NGPU      1 (default: B1, device 1) or the number of GPUs (B2,
#                       all visible devices; no floor, transfer accounting on)
#   DAGGER_MP_NS / _TILES / _ACCS / _LATTICE / _PASS / _REPS / _PROFILE as in
#                       benchmark/jobA_cholesky.jl
#   DAGGER_MP_VARIANTS  subset of f64,f32,mp,mp_cache (default all), or
#                       f64_emulated alone (own process; see jobA_cholesky.jl)
#
# Variants: f64 / f32 are Dagger's `mul!` on Float64 / Float32 tiles (stock
# GEMM, a different driver from `gemm_mp!`); mp is `gemm_mp!` with defaults
# (every demoted operand is read from its shadow at its planned precision);
# mp_cache adds the precision-copy cache; mp_f64 ("f64-same-driver") is
# `gemm_mp!` with lattice=(Float64,), so nothing is demoted and the code path
# is mp's. There is no recheck variant: GEMM has no factor to re-check.
#
# With several GPUs, DAGGER_MP_TRACE=1 also writes <out>_trace.csv: per row,
# tasks by function and GPU→GPU copies by logical operand (A, B, C, shadow,
# other), with how many distinct (tile, destination GPU) pairs they cover.
#
# A = Gaussian kernel (length 0.1), B = Gaussian kernel (length 0.05), so tile
# norms decay away from the diagonal. Residual: ||C - AB||_F / (||A||_F ||B||_F)
# against a Float64 cuBLAS product, once per row outside the timing.
using Dagger, CUDA, LinearAlgebra, Random, Printf, Statistics, Dates, BFloat16s
include(joinpath(@__DIR__, "mp_floor_lib.jl"))

envlist(name, default, f) = map(f, split(get(ENV, name, default), ','; keepempty=false))
const NGPU = parse(Int, get(ENV, "DAGGER_MP_NGPU", "1"))
const NS = envlist("DAGGER_MP_NS", "16384,32768", s -> parse(Int, s))
const TILES = envlist("DAGGER_MP_TILES", "1024,2048,4096", s -> parse(Int, s))
const ACCS = envlist("DAGGER_MP_ACCS", "1e-4,1e-6,1e-8", s -> parse(Float64, s))
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,f32,mp,mp_cache", String)
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "3"))
const PROFILE = get(ENV, "DAGGER_MP_PROFILE", "1") == "1" && NGPU == 1
const OUT = ARGS[1]
const BUSY_OUT = replace(OUT, r"\.csv$" => "") * "_busy.csv"
const SCOPE = NGPU == 1 ? Dagger.scope(worker=1, cuda_gpu=1) : Dagger.scope(worker=1, cuda_gpus=Colon())
const LATNAMES = Dict("f64" => Float64, "f32" => Float32, "tf32" => Dagger.TF32, "bf16" => BFloat16, "f16" => Float16)
const LATSPEC = get(ENV, "DAGGER_MP_LATTICE", "f64,f32,tf32,bf16,f16")
const LATTICE = Tuple(LATNAMES[strip(s)] for s in split(LATSPEC, ','))
const PASS = get(ENV, "DAGGER_MP_PASS", join(split(LATSPEC, ','), "+"))
const EMULATED = VARIANTS == ["f64_emulated"]
const UNIFORM = ("f64", "f64_bias", "f32", "f64_emulated")
# Variants ending in "_bias" run with Datadeps' locality bias at this value
# (others at its default, 0.5), set here around the call, not in the scheduler
const BIAS = parse(Float64, get(ENV, "DAGGER_MP_LOCALITY_BIAS", "0.75"))
isbias(v) = endswith(v, "_bias")
basev(v) = replace(v, r"_bias$" => "")
function with_bias(f, v)
    old = Dagger.DATADEPS_LOCALITY_BIAS[]
    isbias(v) && (Dagger.DATADEPS_LOCALITY_BIAS[] = BIAS)
    try f() finally Dagger.DATADEPS_LOCALITY_BIAS[] = old end
end

in_scope(f) = Dagger.with_options(f; scope=SCOPE)
sync_all() = foreach(d -> CUDA.device!(() -> CUDA.synchronize(), d), collect(CUDA.devices())[1:NGPU])
reclaim!() = (GC.gc(); foreach(d -> CUDA.device!(CUDA.reclaim, d), collect(CUDA.devices())[1:NGPU]))
function kernel_matrix(n, l)
    x = sort(rand(MersenneTwister(1234), n))
    A = Matrix{Float64}(undef, n, n)
    Threads.@threads for j in 1:n
        for i in 1:n
            A[i, j] = exp(-(x[i] - x[j])^2 / l^2)
        end
    end
    return A
end
function place(A, ::Type{T}, bs) where T
    in_scope() do
        D = zeros(Blocks(bs, bs), T, size(A)...)
        copyto!(D, distribute(T === Float64 ? A : T.(A), Blocks(bs, bs)))
        wait.(D.chunks); D
    end
end
newC(::Type{T}, n, bs) where T = in_scope(() -> (C = zeros(Blocks(bs, bs), T, n, n); wait.(C.chunks); C))

# `mul!`'s C for uniform variants, `gemm_mp!`'s (C, pmapA, pmapB) otherwise
function run_on(v, A, B, C, acc)
    w = basev(v)
    res = with_bias(v) do; in_scope() do
        if v in UNIFORM
            mul!(C, A, B)
        elseif w == "mp"
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=LATTICE, shadow_cache=false)
        elseif w == "mp_cache"
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=LATTICE, shadow_cache=true)
        elseif w == "mp_f64"
            # f64-same-driver: `gemm_mp!`'s own code path with nothing demoted
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=(Float64,), shadow_cache=false)
        else
            error("unknown variant $v")
        end
    end; end
    wait.(C.chunks); sync_all()
    return res
end
# Returns (seconds, C, pmapA, pmapB)
function timed(v, D, n, bs, acc)
    A, B = v == "f32" ? (D.A32, D.B32) : (D.A, D.B)
    C = newC(v == "f32" ? Float32 : Float64, n, bs); GC.gc()
    t = time_ns()
    out = run_on(v, A, B, C, acc)
    dt = (time_ns() - t) / 1e9
    return v in UNIFORM ? (dt, out, nothing, nothing) : (dt, out[1], out[2], out[3])
end

space_kind(s) = s isa Dagger.CPURAMMemorySpace ? :host : occursin("CUDAVRAM", string(typeof(s))) ? :gpu : :other
function copy_bytes(arg)
    T = eltype(Dagger.chunktype(arg))
    n = arg isa Dagger.ChunkView ? prod(length, arg.slices) : prod(size(arg.domain))
    return T, n * sizeof(T)
end
const TRACE = get(ENV, "DAGGER_MP_TRACE", "0") == "1" && NGPU > 1
const TRACE_OUT = replace(OUT, r"\.csv$" => "") * "_trace.csv"
const TRACE_HEADER = "pass,n,tile,accuracy,variant,tasks,tasks_by_function,kernel_tasks_by_gpu," *
                     "copies,copies_A,copies_B,copies_C,copies_shadow,copies_other," *
                     "MiB_A,MiB_B,MiB_C,MiB_shadow,MiB_other,distinct_tile_dest_A,distinct_tile_dest_B," *
                     "distinct_tile_dest_C,distinct_tile_dest_shadow,max_copies_same_tile_dest,copies_C_back_to_owner,demote_tasks_on,demoted_tiles_src_gpu0,demoted_tiles_src_gpu1,demoted_tiles_unknown_src,demoted_originals_copied_to_gpu0,demoted_originals_copied_to_gpu1,flag"
# The handle a Chunk, ChunkView or DTask argument refers to (Chunks compare by handle)
function arg_handle(x)
    x isa Dagger.DTask && (x = fetch(x; raw=true))
    x isa Dagger.ChunkView && (x = x.chunk)
    return x isa Dagger.Chunk ? x.handle : x
end
gpu_of(s) = hasproperty(s, :device) ? s.device : -1
# Logical operand of each tile handle of A, B and C, with C's owner GPU
function operand_index(A, B, C)
    idx = Dict{Any,Tuple{Symbol,Int,Int}}()
    for (name, X) in ((:A, A), (:B, B), (:C, C)), j in axes(X.chunks, 2), i in axes(X.chunks, 1)
        idx[arg_handle(X.chunks[i, j])] = (name, i, j)
    end
    owner = Dict((i, j) => gpu_of(Dagger.memory_space(fetch(C.chunks[i, j]; raw=true)))
                 for j in axes(C.chunks, 2), i in axes(C.chunks, 1))
    return idx, owner
end
# (tasks, conversions, GPU->GPU bytes by element type, trace row or nothing)
# from one logged run
function logged_run(v, D, n, bs, acc)
    A, B = v == "f32" ? (D.A32, D.B32) : (D.A, D.B)
    C = newC(v == "f32" ? Float32 : Float64, n, bs); GC.gc()
    idx, Cowner = TRACE ? operand_index(A, B, C) : (nothing, nothing)
    c0 = Dagger.MP_CONVERSIONS[]
    Dagger.enable_logging!(; all_task_deps=false, tasknames=false, taskfuncnames=TRACE, timeline=NGPU > 1)
    ran = run_on(v, A, B, C, acc)
    logs = Dagger.fetch_logs!()
    Dagger.disable_logging!()
    ntasks = 0
    bytes = Dict{Any,Int}()
    fnames = Dict{Int,String}()           # thunk id => function name
    procs_of = Dict{Int,Any}()            # thunk id => processor (compute start)
    ncopy = Dict{Symbol,Int}(); bcopy = Dict{Symbol,Int}()
    pairs = Dict{Any,Int}()               # (operand, i, j, destination GPU) => copies
    cback = 0
    # Demoted tiles (by the plan the run returned) and the GPU holding each
    # original. A demotion that runs on another GPU has to copy its Float64
    # original there, so any such copy marks an off-source demotion; the GPU
    # list of the demotion tasks alone cannot show two that are swapped.
    demoted = Dict{Any,Int}()             # (operand, i, j) => source GPU
    if TRACE && !(v in UNIFORM)
        for (name, X, pm) in ((:A, A, ran[2]), (:B, B, ran[3])), j in axes(pm, 2), i in axes(pm, 1)
            pm[i, j] === Float64 || (demoted[(name, i, j)] = gpu_of(Dagger.memory_space(fetch(X.chunks[i, j]; raw=true))))
        end
    end
    origcopies = Dict{Int,Int}()          # destination GPU => copies of demoted originals
    for (_, wl) in logs
        core = wl[:core]; ids = wl[:id]   # core events carry no id; it is in the :id log
        for i in eachindex(core)
            e = core[i]
            e.category === :compute && e.kind === :finish && (ntasks += 1)
            if TRACE
                if e.category === :add_thunk && e.kind === :start && haskey(wl, :taskfuncnames)
                    nm = wl[:taskfuncnames][i]
                    nm isa AbstractString && (fnames[ids[i].thunk_id] = nm)
                elseif e.category === :compute && e.kind === :start
                    procs_of[ids[i].thunk_id] = ids[i].processor
                end
            end
            if NGPU > 1 && e.category === :datadeps_copy && e.kind === :finish && haskey(wl, :timeline)
                p = wl[:timeline][i]
                (p isa NamedTuple && haskey(p, :from_arg)) || continue
                space_kind(p.from_space) === :gpu && space_kind(p.to_space) === :gpu && p.from_space != p.to_space || continue
                T, b = try copy_bytes(p.from_arg) catch; (Any, 0) end
                bytes[T] = get(bytes, T, 0) + b
                if TRACE
                    op = get(idx, try arg_handle(p.arg_w.arg) catch; nothing end, nothing)
                    cls = op !== nothing ? op[1] : (T isa Type && T !== Float64 ? :shadow : :other)
                    ncopy[cls] = get(ncopy, cls, 0) + 1; bcopy[cls] = get(bcopy, cls, 0) + b
                    key = op !== nothing ? (op..., gpu_of(p.to_space)) : (cls, objectid(arg_handle(p.arg_w.arg)), 0, gpu_of(p.to_space))
                    pairs[key] = get(pairs, key, 0) + 1
                    op !== nothing && haskey(demoted, op) && (g = gpu_of(p.to_space); origcopies[g] = get(origcopies, g, 0) + 1)
                    op !== nothing && op[1] === :C && gpu_of(p.to_space) == Cowner[(op[2], op[3])] && (cback += 1)
                end
            end
        end
    end
    nconv = Dagger.MP_CONVERSIONS[] - c0
    trace = nothing
    if TRACE
        byname = Dict{String,Int}()
        kgpu = Dict{Int,Int}(); demote_gpus = String[]
        for (id, nm) in fnames
            byname[nm] = get(byname, nm, 0) + 1
            if nm in ("matmatmul!", "mp_gemm_task!") && haskey(procs_of, id)
                g = gpu_of(procs_of[id])   # CuArrayDeviceProc has a `device` field
                kgpu[g] = get(kgpu, g, 0) + 1
            elseif nm == "_mp_demote_all!" && haskey(procs_of, id)
                push!(demote_gpus, "gpu$(gpu_of(procs_of[id]))")
            end
        end
        dist(cls) = count(k -> k[1] === cls, keys(pairs))
        mib(cls) = @sprintf("%.1f", get(bcopy, cls, 0) / 2^20)
        trace = join(Any[PASS, n, bs, isnan(acc) ? "any" : string(acc), v, ntasks,
                         join(("$k=$c" for (k, c) in sort(collect(byname); by=x -> -x[2])), " "),
                         join(("gpu$k=$c" for (k, c) in sort(collect(kgpu))), " "),
                         sum(values(ncopy); init=0), (get(ncopy, c, 0) for c in (:A, :B, :C, :shadow, :other))...,
                         (mib(c) for c in (:A, :B, :C, :shadow, :other))...,
                         (dist(c) for c in (:A, :B, :C, :shadow))...,
                         maximum(values(pairs); init=0), cback,
                         join(sort(demote_gpus), " "),
                         count(==(0), values(demoted)), count(==(1), values(demoted)), count(x -> !(x in (0, 1)), values(demoted)),
                         get(origcopies, 0, 0), get(origcopies, 1, 0),
                         sum(values(origcopies); init=0) > 0 ? "OFF_SOURCE" : "ok"], ',')
    end
    return ntasks, nconv, bytes, trace, sum(values(origcopies); init=0)
end
fmt_bytes(b) = join(("$(T isa Type ? nameof(T) : T)=$(round(v / 2^20; digits=1))" for (T, v) in sort(collect(b); by=x -> -x[2])), " ")

# ||C - AB||_F / (||A||_F ||B||_F), against a Float64 cuBLAS product held on the host
function residual(Cref::Matrix{Float64}, normAB, C)
    Ch = collect(C)
    R = CuArray{Float64}(Ch); Ch = nothing
    R .-= CuArray(Cref)
    r = Float64(norm(R)) / normAB
    CUDA.unsafe_free!(R); reclaim!()
    return r
end

hist_str(p) = p === nothing ? "" : join((string(count(==(T), p)) for T in LATTICE), "/")

function gpu_busy_s(prof)
    m = match(r"GPU was busy for ([0-9.]+) (s|ms|µs)", sprint(show, prof))
    m === nothing && return NaN
    v = parse(Float64, m[1])
    return m[2] == "s" ? v : m[2] == "ms" ? v / 1e3 : v / 1e6
end
function emulation_probe()
    CUBLAS.version() >= v"13.1" || return "cuBLAS $(CUBLAS.version()) < 13.1: no FP64 emulation"
    n = 8192
    A = CUDA.randn(Float64, n, n); B = CUDA.randn(Float64, n, n)
    run(mode, prec) = (CUDA.math_mode!(mode; precision=prec); C = A * B; CUDA.synchronize();
                       t = CUDA.@elapsed (C = A * B); (C, t))
    C0, t0 = run(CUDA.DEFAULT_MATH, :TensorFloat32)
    C1, t1 = run(CUDA.FAST_MATH, :FixedPoint)
    d = Float64(norm(C1 - C0) / norm(C0))
    return @sprintf("dgemm %d: native %.2f ms, fixed-point mode %.2f ms, rel diff %.2e (%s)",
                    n, 1e3t0, 1e3t1, d, d > 0 ? "emulation engaged" : "emulation NOT engaged")
end
dagger_commit() = (dir = dirname(dirname(pathof(Dagger)));
                   try readchomp(`git -C $dir rev-parse --short HEAD`) catch; "unknown" end)

const HEADER = "pass,ngpu,n,tile,accuracy,variant,median_s,min_s,max_s,floor_s,floor_over_wall,tasks," *
               "overhead_us_per_task,conversions,residual,residual_over_accuracy,tilesA,tilesB," *
               "gpu_gpu_MiB,gpu_gpu_by_type_MiB,status"

function main()
    emu = EMULATED ? emulation_probe() : ""
    EMULATED && CUDA.math_mode!(CUDA.FAST_MATH; precision=:FixedPoint)
    meta = ["# date=$(now()) host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) ngpu=$NGPU driver=$(CUDA.driver_version()) runtime=$(CUDA.runtime_version()) cuBLAS=$(CUBLAS.version()) default_bias=$(Dagger.DATADEPS_LOCALITY_BIAS[]) bias=$BIAS",
            "# julia=$(VERSION) threads=$(Threads.nthreads()) CUDA.jl=$(pkgversion(CUDA)) dagger_commit=$(dagger_commit()) DAGGER_CUDA_TASK_POOL=$(get(ENV, "DAGGER_CUDA_TASK_POOL", "0"))",
            "# pass=$PASS lattice=$(join(nameof.(LATTICE), '/')) reps=$REPS (median; warmup excluded); tilesA/tilesB count tiles per lattice entry",
            "# floor = same kernels and precision maps in a plain CUDA.jl loop, no Dagger (benchmark/mp_floor_lib.jl); one GPU only"]
    EMULATED && push!(meta, "# emulation probe: $emu")
    new = !isfile(OUT)
    open(OUT, "a") do io
        foreach(l -> println(io, l), meta)
        new && println(io, HEADER)
    end
    foreach(println, meta)
    to_profile = Tuple{String,Int,Int,Float64,Float64}[]

    for n in NS
        Ah, Bh = kernel_matrix(n, 0.1), kernel_matrix(n, 0.05)
        normAB = norm(Ah) * norm(Bh)
        Cref = let Ad = CuArray(Ah), Bd = CuArray(Bh)
            C = Array(Ad * Bd); CUDA.unsafe_free!(Ad); CUDA.unsafe_free!(Bd); reclaim!(); C
        end
        for bs in TILES
            n % bs == 0 || continue
            D = (; A=place(Ah, Float64, bs), B=place(Bh, Float64, bs),
                   A32="f32" in VARIANTS ? place(Ah, Float32, bs) : nothing,
                   B32="f32" in VARIANTS ? place(Bh, Float32, bs) : nothing)
            floors = NGPU == 1 && any(in(("f64", "f64_emulated", "mp")), VARIANTS)
            TA0, TB0 = floors ? (device_tiles(Ah, bs), device_tiles(Bh, bs)) : (nothing, nothing)
            for v in VARIANTS, acc in (v in UNIFORM ? [NaN] : ACCS)
                status = "ok"
                row = try
                    timed(v, D, n, bs, acc); reclaim!()                   # warmup
                    ts = Float64[]; C = nothing; pA = pB = nothing
                    for _ in 1:REPS
                        t, C, pA, pB = timed(v, D, n, bs, acc)
                        push!(ts, t)
                    end
                    med = median(ts)
                    r = residual(Cref, normAB, C); C = nothing; reclaim!()
                    ntasks, nconv, bytes, trace, noff = logged_run(v, D, n, bs, acc); reclaim!()
                    noff > 0 && (status = "OFF_SOURCE demotions: $noff Float64 originals copied")
                    if trace !== nothing
                        isfile(TRACE_OUT) || open(io -> println(io, TRACE_HEADER), TRACE_OUT, "w")
                        open(io -> println(io, trace), TRACE_OUT, "a")
                        println("trace: ", trace)
                    end
                    fl = NaN
                    if floors && v in ("f64", "f64_emulated", "mp")
                        nt = n ÷ bs
                        f = v == "mp" ? (TC -> floor_gemm_mp!(TC, TA0, TB0, acc, LATTICE)) : (TC -> floor_gemm_f64!(TC, TA0, TB0))
                        fl, _, fp = time_floor(f, [CUDA.zeros(Float64, bs, bs) for _ in 1:nt, _ in 1:nt], REPS)
                        v == "mp" && fp != (pA, pB) && (status = "floor precision maps differ")
                    end
                    reclaim!()
                    push!(to_profile, (v, n, bs, acc, med))
                    @sprintf("%s,%d,%d,%d,%s,%s,%.6f,%.6f,%.6f,%s,%s,%d,%s,%d,%.3e,%s,%s,%s,%s,%s,%s",
                             PASS, NGPU, n, bs, isnan(acc) ? "any" : string(acc), v, med, minimum(ts), maximum(ts),
                             isnan(fl) ? "" : @sprintf("%.6f", fl), isnan(fl) ? "" : @sprintf("%.3f", fl / med),
                             ntasks, isnan(fl) ? "" : @sprintf("%.1f", (med - fl) / ntasks * 1e6), nconv,
                             r, isnan(acc) ? "" : @sprintf("%.3e", r / acc), hist_str(pA), hist_str(pB),
                             NGPU > 1 ? @sprintf("%.1f", sum(values(bytes); init=0) / 2^20) : "",
                             NGPU > 1 ? fmt_bytes(bytes) : "", status)
                catch err
                    msg = replace(first(sprint(showerror, err), 160), ',' => ';', '\n' => ' ')
                    "$PASS,$NGPU,$n,$bs,$(isnan(acc) ? "any" : acc),$v,,,,,,,,,,,,,,,error: $msg"
                end
                println(row); flush(stdout)
                open(io -> println(io, row), OUT, "a")
                reclaim!()
            end
            TA0 === nothing || (free_tiles!(TA0); free_tiles!(TB0))
            D = nothing; TA0 = TB0 = nothing; reclaim!()
        end
    end
    PROFILE && profile_pass(to_profile)
end

# GPU busy for every row, after all timings (AGENTS.md lesson 120)
function profile_pass(cfgs)
    isfile(BUSY_OUT) || open(io -> println(io, "pass,n,tile,accuracy,variant,gpu_busy_s,gpu_busy_frac"), BUSY_OUT, "w")
    for n in unique(c[2] for c in cfgs)
        Ah, Bh = kernel_matrix(n, 0.1), kernel_matrix(n, 0.05)
        for bs in unique(c[3] for c in cfgs if c[2] == n)
            f32 = any(c -> c[1] == "f32" && c[2] == n && c[3] == bs, cfgs)
            D = (; A=place(Ah, Float64, bs), B=place(Bh, Float64, bs),
                   A32=f32 ? place(Ah, Float32, bs) : nothing, B32=f32 ? place(Bh, Float32, bs) : nothing)
            for (v, _, _, acc, med) in filter(c -> c[2] == n && c[3] == bs, cfgs)
                A, B = v == "f32" ? (D.A32, D.B32) : (D.A, D.B)
                C = newC(v == "f32" ? Float32 : Float64, n, bs)
                busy = try gpu_busy_s(CUDA.@profile trace=false run_on(v, A, B, C, acc)) catch; NaN end
                row = @sprintf("%s,%d,%d,%s,%s,%.4f,%.3f", PASS, n, bs, isnan(acc) ? "any" : string(acc), v, busy, busy / med)
                println("busy: ", row); flush(stdout)
                open(io -> println(io, row), BUSY_OUT, "a")
                C = nothing; reclaim!()
            end
            D = nothing; reclaim!()
        end
    end
end

main()
