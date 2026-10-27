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
#   DAGGER_MP_VARIANTS  subset of f64,f32,mp,mp_cbt,mp_cache (default all), or
#                       f64_emulated alone (own process; see jobA_cholesky.jl)
#
# Variants: f64 / f32 are Dagger's `mul!` on Float64 / Float32 tiles; mp is
# `gemm_mp!` with defaults; mp_cbt reads every demoted operand from its shadow
# (cast-before-transfer: the GEMM counterpart of the static layout, since
# operands are never updated); mp_cache adds the precision-copy cache. There
# is no recheck variant: GEMM has no factor to re-check.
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
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,f32,mp,mp_cbt,mp_cache", String)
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
const UNIFORM = ("f64", "f32", "f64_emulated")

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
    res = in_scope() do
        if v in UNIFORM
            mul!(C, A, B)
        elseif v == "mp"
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=LATTICE, cast_before_transfer=false, shadow_cache=false)
        elseif v == "mp_cbt"
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=LATTICE, cast_before_transfer=true, shadow_cache=false)
        elseif v == "mp_cache"
            Dagger.gemm_mp!(C, A, B; accuracy=acc, lattice=LATTICE, cast_before_transfer=false, shadow_cache=true)
        else
            error("unknown variant $v")
        end
    end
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
# (tasks, conversions, GPU->GPU bytes by element type) from one logged run
function logged_run(v, D, n, bs, acc)
    A, B = v == "f32" ? (D.A32, D.B32) : (D.A, D.B)
    C = newC(v == "f32" ? Float32 : Float64, n, bs); GC.gc()
    c0 = Dagger.MP_CONVERSIONS[]
    Dagger.enable_logging!(; all_task_deps=false, tasknames=false, timeline=NGPU > 1)
    run_on(v, A, B, C, acc)
    logs = Dagger.fetch_logs!()
    Dagger.disable_logging!()
    ntasks = 0
    bytes = Dict{Any,Int}()
    for (_, wl) in logs
        core = wl[:core]
        for i in eachindex(core)
            e = core[i]
            e.category === :compute && e.kind === :finish && (ntasks += 1)
            if NGPU > 1 && e.category === :datadeps_copy && e.kind === :finish && haskey(wl, :timeline)
                p = wl[:timeline][i]
                (p isa NamedTuple && haskey(p, :from_arg)) || continue
                space_kind(p.from_space) === :gpu && space_kind(p.to_space) === :gpu && p.from_space != p.to_space || continue
                T, b = try copy_bytes(p.from_arg) catch; (Any, 0) end
                bytes[T] = get(bytes, T, 0) + b
            end
        end
    end
    return ntasks, Dagger.MP_CONVERSIONS[] - c0, bytes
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
    meta = ["# date=$(now()) host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) ngpu=$NGPU driver=$(CUDA.driver_version()) runtime=$(CUDA.runtime_version()) cuBLAS=$(CUBLAS.version())",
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
                    ntasks, nconv, bytes = logged_run(v, D, n, bs, acc); reclaim!()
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
