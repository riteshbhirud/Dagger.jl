# Job A: single-GPU mixed-precision Cholesky, each timing next to its
# hardware ceiling (the kernel-only floor, benchmark/mp_floor_lib.jl).
#
#   DAGGER_CUDA_TASK_POOL=1 julia -t 16 --project=<env> benchmark/jobA_cholesky.jl <out.csv>
#
# Environment (lists comma-separated):
#   DAGGER_MP_NS        default 16384,32768
#   DAGGER_MP_TILES     default 1024,2048,4096
#   DAGGER_MP_ACCS      default 1e-4,1e-6,1e-8
#   DAGGER_MP_VARIANTS  subset of f64,f32,mp,mp_product,mp_recheck,static
#                       (default all but mp_product; mp_product is
#                       cholesky_mp!(; criterion=:product)), or mp_f64,
#                       "f64-same-driver": cholesky_mp! with
#                       lattice=(Float64,), nothing demoted,
#                       or f64_emulated alone (see below)
#   DAGGER_MP_LATTICE   from f64,f32,tf32,bf16,f16 (default all five)
#   DAGGER_MP_PASS      label written into every row (default the lattice)
#   DAGGER_MP_REPS      timed runs per row (default 3; median; one warmup)
#   DAGGER_MP_PROFILE   1 (default): GPU busy for every row, in a final pass
#                       into <out>_busy.csv (CUPTI must not run between
#                       timings, AGENTS.md lesson 120); 0 skips it
#
# Every row: median/min/max wall; Dagger task count (`:compute` events in one
# logged run); kernel-only floor for f64, f64_emulated and mp rows;
# per-task overhead (wall - floor) / tasks; mixed-precision conversions;
# ||A - LL'||_F/||A||_F once per row outside the timing; tiles per precision.
#
# f64_emulated is plain Float64 Cholesky with cuBLAS's fixed-point (Ozaki)
# FP64 emulation (cuBLAS >= 13.1). CUDA.jl takes a task's math mode from a
# process-wide default when the task first uses CUDA, so this variant runs in
# its own process with the mode set before any Dagger task starts. A DGEMM
# probe records whether emulation actually changes the result on this GPU.
using Dagger, CUDA, LinearAlgebra, Random, Printf, Statistics, Dates, BFloat16s
include(joinpath(@__DIR__, "mp_floor_lib.jl"))

envlist(name, default, f) = map(f, split(get(ENV, name, default), ','; keepempty=false))
const NS = envlist("DAGGER_MP_NS", "16384,32768", s -> parse(Int, s))
const TILES = envlist("DAGGER_MP_TILES", "1024,2048,4096", s -> parse(Int, s))
const ACCS = envlist("DAGGER_MP_ACCS", "1e-4,1e-6,1e-8", s -> parse(Float64, s))
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,f32,mp,mp_recheck,static", String)
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "3"))
const PROFILE = get(ENV, "DAGGER_MP_PROFILE", "1") == "1"
const OUT = ARGS[1]
const BUSY_OUT = replace(OUT, r"\.csv$" => "") * "_busy.csv"
const SCOPE = Dagger.scope(worker=1, cuda_gpu=1)
const LATNAMES = Dict("f64" => Float64, "f32" => Float32, "tf32" => Dagger.TF32, "bf16" => BFloat16, "f16" => Float16)
const LATTICE = Tuple(LATNAMES[strip(s)] for s in split(get(ENV, "DAGGER_MP_LATTICE", "f64,f32,tf32,bf16,f16"), ','))
const PASS = get(ENV, "DAGGER_MP_PASS", join(split(get(ENV, "DAGGER_MP_LATTICE", "f64,f32,tf32,bf16,f16"), ','), "+"))
const EMULATED = VARIANTS == ["f64_emulated"]

in_scope(f) = Dagger.with_options(f; scope=SCOPE)
function kernel_matrix(n)
    x = sort(rand(MersenneTwister(1234), n))
    A = Matrix{Float64}(undef, n, n)
    Threads.@threads for j in 1:n
        for i in 1:n
            A[i, j] = exp(-(x[i] - x[j])^2 / 0.01)
        end
    end
    A[diagind(A)] .+= 0.1
    return A
end
reclaim!() = (GC.gc(); CUDA.reclaim())
function place(A, ::Type{T}, bs) where T
    in_scope() do
        D = zeros(Blocks(bs, bs), T, size(A)...)
        copyto!(D, distribute(T === Float64 ? A : T.(A), Blocks(bs, bs)))
        wait.(D.chunks); D
    end
end
fresh(D) = (C = in_scope(() -> copy(D)); wait.(C.chunks); CUDA.synchronize(); C)

# One factorization of a fresh copy (copied outside the timing); returns
# (seconds, factor DArray, precision map or nothing)
function timed_variant(v, D64, D32, acc)
    D = v == "f32" ? fresh(D32) : fresh(D64)   # fresh() outside the timing
    GC.gc()
    t = time_ns()
    out = run_variant_on(v, D, acc)
    return (time_ns() - t) / 1e9, out...
end
function run_variant_on(v, D, acc)
    F, pmap = in_scope() do
        if v in ("f64", "f32", "f64_emulated")
            L, info = LinearAlgebra._chol!(D, LowerTriangular)
            info == 0 || error("$v Cholesky failed (info=$info)")
            parent(L), nothing
        elseif v == "mp"
            C, p, _ = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE); C.factors, p
        elseif v == "mp_f64"
            # f64-same-driver: cholesky_mp!'s own path with nothing demoted
            C, p, _ = Dagger.cholesky_mp!(D; accuracy=acc, lattice=(Float64,)); C.factors, p
        elseif v == "mp_product"
            C, _, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, criterion=:product); C.factors, s.runtime_map
        elseif v == "mp_recheck"
            C, _, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, recheck_on_factor=true); C.factors, s.runtime_map
        elseif v == "static"
            C, p, _ = Dagger.cholesky_mp_static!(D; accuracy=acc, lattice=LATTICE); C.factors, p
        else
            error("unknown variant $v")
        end
    end
    wait.(F.chunks); CUDA.synchronize()
    return F, pmap
end

function count_tasks(v, D64, D32, acc)
    D = v == "f32" ? fresh(D32) : fresh(D64); GC.gc()
    c0 = Dagger.MP_CONVERSIONS[]
    Dagger.enable_logging!(; all_task_deps=false, tasknames=false)
    run_variant_on(v, D, acc)
    logs = Dagger.fetch_logs!()
    Dagger.disable_logging!()
    n = 0
    for (_, wl) in logs, e in wl[:core]
        e.category === :compute && e.kind === :finish && (n += 1)
    end
    return n, Dagger.MP_CONVERSIONS[] - c0
end

# ||A - LL'||_F / ||A||_F on the device, in place: two n x n device arrays
function residual(A::Matrix{Float64}, normA, F)
    L = collect(F); tril!(L)
    Ld = CuArray{Float64}(L); L = nothing
    R = CuArray(A)
    CUBLAS.gemm!('N', 'T', -1.0, Ld, Ld, 1.0, R)
    r = Float64(norm(R)) / normA
    CUDA.unsafe_free!(Ld); CUDA.unsafe_free!(R); reclaim!()
    return r
end

lower_hist(pmap) = (c = Dict{DataType,Int}();
                    for j in 1:size(pmap, 2), i in j:size(pmap, 1)
                        c[pmap[i, j]] = get(c, pmap[i, j], 0) + 1
                    end; c)
hist_str(pmap) = pmap === nothing ? "" : join((string(get(lower_hist(pmap), T, 0)) for T in LATTICE), "/")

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

const HEADER = "pass,n,tile,accuracy,variant,median_s,min_s,max_s,floor_s,floor_over_wall,tasks," *
               "overhead_us_per_task,conversions,residual,residual_over_accuracy,hist_lower,status"

function main()
    emu = EMULATED ? emulation_probe() : ""
    # f64_emulated: every later task (Dagger's pool included) inherits this mode
    EMULATED && CUDA.math_mode!(CUDA.FAST_MATH; precision=:FixedPoint)
    meta = ["# date=$(now()) host=$(gethostname()) gpu=$(CUDA.name(CUDA.device())) driver=$(CUDA.driver_version()) runtime=$(CUDA.runtime_version()) cuBLAS=$(CUBLAS.version())",
            "# julia=$(VERSION) threads=$(Threads.nthreads()) CUDA.jl=$(pkgversion(CUDA)) dagger_commit=$(dagger_commit()) DAGGER_CUDA_TASK_POOL=$(get(ENV, "DAGGER_CUDA_TASK_POOL", "0"))",
            "# pass=$PASS lattice=$(join(nameof.(LATTICE), '/')) reps=$REPS (median; warmup excluded); hist_lower counts lower-triangle tiles per lattice entry",
            "# floor = same kernels and precision map in a plain CUDA.jl loop, no Dagger (benchmark/mp_floor_lib.jl)"]
    EMULATED && push!(meta, "# emulation probe: $emu")
    new = !isfile(OUT)
    open(OUT, "a") do io
        foreach(l -> println(io, l), meta)
        new && println(io, HEADER)
    end
    foreach(println, meta)
    to_profile = Tuple{String,Int,Int,Float64,Float64}[]   # (variant, n, tile, acc, median)

    for n in NS
        A = kernel_matrix(n); normA = norm(A)
        for bs in TILES
            n % bs == 0 || continue
            D64 = place(A, Float64, bs)
            D32 = "f32" in VARIANTS ? place(A, Float32, bs) : nothing
            needs_floor = any(in(("f64", "f64_emulated", "mp", "mp_product")), VARIANTS)
            T0 = needs_floor ? device_tiles(A, bs) : nothing
            for (vi, v) in enumerate(VARIANTS), acc in (v in ("f64", "f32", "f64_emulated") ? [NaN] : ACCS)
                status = "ok"
                row = try
                    timed_variant(v, D64, D32, acc)                       # warmup
                    reclaim!()
                    ts = Float64[]; F = nothing; pmap = nothing
                    for _ in 1:REPS
                        t, F, pmap = timed_variant(v, D64, D32, acc)
                        push!(ts, t)
                    end
                    med = median(ts)
                    r = residual(A, normA, F); F = nothing; reclaim!()
                    ntasks, nconv = count_tasks(v, D64, D32, acc); reclaim!()
                    fl = NaN
                    if v in ("f64", "f64_emulated")
                        fl, _, _ = time_floor(floor_f64!, T0, REPS)
                    elseif v == "mp"
                        fl, _, fpmap = time_floor(T -> floor_mp!(T, acc, LATTICE), T0, REPS)
                        fpmap == pmap || (status = "floor precision map differs")
                    elseif v == "mp_product"
                        # The kernels of the run's runtime precision map
                        fl, _, _ = time_floor(T -> floor_mp!(T, acc, LATTICE; pmap=pmap), T0, REPS)
                    end
                    reclaim!()
                    push!(to_profile, (v, n, bs, acc, med))
                    @sprintf("%s,%d,%d,%s,%s,%.6f,%.6f,%.6f,%s,%s,%d,%s,%d,%.3e,%s,%s,%s",
                             PASS, n, bs, isnan(acc) ? "any" : string(acc), v, med, minimum(ts), maximum(ts),
                             isnan(fl) ? "" : @sprintf("%.6f", fl), isnan(fl) ? "" : @sprintf("%.3f", fl / med),
                             ntasks, isnan(fl) ? "" : @sprintf("%.1f", (med - fl) / ntasks * 1e6), nconv,
                             r, isnan(acc) ? "" : @sprintf("%.3e", r / acc), hist_str(pmap), status)
                catch err
                    msg = replace(first(sprint(showerror, err), 160), ',' => ';', '\n' => ' ')
                    "$PASS,$n,$bs,$(isnan(acc) ? "any" : acc),$v,,,,,,,,,,,,error: $msg"
                end
                println(row); flush(stdout)
                open(io -> println(io, row), OUT, "a")
                reclaim!()
            end
            T0 === nothing || free_tiles!(T0)
            D64 = D32 = T0 = nothing; reclaim!()
        end
    end
    PROFILE && profile_pass(to_profile)
end

# GPU busy for every row, after all timings (AGENTS.md lesson 120)
function profile_pass(cfgs)
    isfile(BUSY_OUT) || open(io -> println(io, "pass,n,tile,accuracy,variant,gpu_busy_s,gpu_busy_frac"), BUSY_OUT, "w")
    for n in unique(c[2] for c in cfgs)
        A = kernel_matrix(n)
        for bs in unique(c[3] for c in cfgs if c[2] == n)
            D64 = place(A, Float64, bs)
            D32 = any(c -> c[1] == "f32" && c[2] == n && c[3] == bs, cfgs) ? place(A, Float32, bs) : nothing
            for (v, _, _, acc, med) in filter(c -> c[2] == n && c[3] == bs, cfgs)
                D = v == "f32" ? fresh(D32) : fresh(D64)
                busy = try gpu_busy_s(CUDA.@profile trace=false run_variant_on(v, D, acc)) catch; NaN end
                row = @sprintf("%s,%d,%d,%s,%s,%.4f,%.3f", PASS, n, bs, isnan(acc) ? "any" : string(acc), v, busy, busy / med)
                println("busy: ", row); flush(stdout)
                open(io -> println(io, row), BUSY_OUT, "a")
                D = nothing; reclaim!()
            end
            D64 = D32 = nothing; reclaim!()
        end
    end
end

main()
