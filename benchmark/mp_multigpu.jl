# Multi-GPU mixed-precision Cholesky with transfer accounting.
#
#   DAGGER_CUDA_TASK_POOL=1 julia -t 16 --project=<env with Dagger + CUDA + BFloat16s> \
#       benchmark/mp_multigpu.jl [out.csv]
#
# Uses every visible CUDA GPU from one process (`Dagger.scope(worker=1,
# cuda_gpus=Colon())`). Per (n, tile, accuracy, variant):
#   - one warmup, then DAGGER_MP_REPS timed runs (median)
#   - a separate logged run whose `:datadeps_copy` events give the bytes
#     moved by Datadeps, split by direction (GPU->GPU, host->GPU, ...) and by
#     element type
#   - GPU busy time from `CUDA.@profile`. With several GPUs the profiler's
#     figure is a sum over devices, so the busy fraction is reported against
#     NGPU x wall time. By default (DAGGER_MP_PROFILE=deferred) this runs in a
#     final pass after every timing row is written, into <out>_busy.csv: once
#     CUPTI is active, its buffer callback can race with ordinary CUDA calls on
#     other threads (seen as an UndefRefError in CUPTI.request_buffer that
#     killed a 4-GPU run), so it must not precede the timings. `inline`
#     restores the old per-row run; `off` skips it
#   - the residual ||A - LL'||_F/||A||_F, computed outside the timing on one
#     GPU, for n <= DAGGER_MP_RESIDUAL_MAX_N; larger n get one residual per
#     (tile, variant) at the last accuracy, computed after all timings
#
# Environment (all optional):
#   DAGGER_MP_NS             default 16384,32768
#   DAGGER_MP_TILES          default 1024,2048
#   DAGGER_MP_ACCS           default 1e-4,1e-6,1e-8
#   DAGGER_MP_VARIANTS       default f64,mp,mp_recheck,static; also mp_cbt
#                            (cholesky_mp! with cast_before_transfer=true)
#   DAGGER_MP_REPS           default 3
#   DAGGER_MP_RESIDUAL       1 (default) or 0
#   DAGGER_MP_RESIDUAL_MAX_N default 16384
#   DAGGER_MP_PROFILE        deferred (default), inline or off
#   DAGGER_MP_ACCT_REPS      logged runs per row for transfer accounting
#                            (default 3). Placement varies between runs, so the
#                            row reports the median-total run's split plus the
#                            min/max totals
#   DAGGER_MP_PLACE          gpu (default): tiles start on the GPUs;
#                            host: tiles start in host memory (exercises the
#                            host<->GPU accounting on a single GPU)
using Dagger, CUDA, BFloat16s, LinearAlgebra, Random, Printf, Statistics, Dates

envlist(name, default, f) = map(f, split(get(ENV, name, default), ','; keepempty=false))
const NS = envlist("DAGGER_MP_NS", "16384,32768", s -> parse(Int, s))
const TILES = envlist("DAGGER_MP_TILES", "1024,2048", s -> parse(Int, s))
const ACCS = envlist("DAGGER_MP_ACCS", "1e-4,1e-6,1e-8", s -> parse(Float64, s))
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,mp,mp_recheck,static", String)
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "3"))
const RESIDUAL = get(ENV, "DAGGER_MP_RESIDUAL", "1") == "1"
const RESIDUAL_MAX_N = parse(Int, get(ENV, "DAGGER_MP_RESIDUAL_MAX_N", "16384"))
const OUT = get(ARGS, 1, "mp_multigpu.csv")
const PLACE = get(ENV, "DAGGER_MP_PLACE", "gpu")
const PROFILE = get(ENV, "DAGGER_MP_PROFILE", "deferred")
const ACCT_REPS = parse(Int, get(ENV, "DAGGER_MP_ACCT_REPS", "3"))
const BUSY_OUT = replace(OUT, r"\.csv$" => "") * "_busy.csv"
const LATTICE = (Float64, Float32, Dagger.TF32, BFloat16, Float16)
const NGPU = CUDA.ndevices()
const SCOPE = Dagger.scope(worker=1, cuda_gpus=Colon())

sync_all() = foreach(d -> CUDA.device!(() -> CUDA.synchronize(), d), CUDA.devices())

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
function place(A, bs)
    PLACE == "host" && return (D = distribute(A, Blocks(bs, bs)); wait.(D.chunks); D)
    Dagger.with_options(; scope=SCOPE) do
        D = zeros(Blocks(bs, bs), Float64, size(A)...)
        copyto!(D, distribute(A, Blocks(bs, bs)))
        wait.(D.chunks); D
    end
end
fresh(D) = (C = PLACE == "host" ? copy(D) : Dagger.with_options(() -> copy(D); scope=SCOPE);
            wait.(C.chunks); sync_all(); C)

function run_variant(v, D, acc)
    F, pmap, stats = Dagger.with_options(; scope=SCOPE) do
        if v == "f64"
            L, info = LinearAlgebra._chol!(D, LowerTriangular)
            info == 0 || error("Float64 Cholesky failed (info=$info)")
            parent(L), nothing, nothing
        elseif v == "mp"
            C, p, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE); C.factors, p, s
        elseif v == "mp_cbt"
            # v2 prototype: cast before transfer (see cholesky_mp!'s docstring)
            C, p, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, cast_before_transfer=true); C.factors, p, s
        elseif v == "mp_recheck"
            C, p, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, recheck_on_factor=true); C.factors, p, s
        elseif v == "static"
            C, p, s = Dagger.cholesky_mp_static!(D; accuracy=acc, lattice=LATTICE); C.factors, p, s
        else
            error("unknown variant $v")
        end
    end
    wait.(F.chunks); sync_all()
    return F, pmap, stats
end

# ||A - LL'||_F/||A||_F on GPU 1, freeing as it goes
function residual(A, F)
    L = tril(collect(F))
    CUDA.device!(0)
    Ad = CuArray(A); Ld = CuArray(L); L = nothing
    R = Ad - Ld * Ld'
    r = Float64(norm(R) / norm(Ad))
    foreach(CUDA.unsafe_free!, (Ad, Ld, R)); GC.gc(); CUDA.reclaim()
    return r
end

# Datadeps copy accounting from `:datadeps_copy` log payloads
space_kind(s) = s isa Dagger.CPURAMMemorySpace ? :host :
                occursin("CUDAVRAM", string(typeof(s))) ? :gpu : :other
function copy_bytes(arg)
    T = eltype(Dagger.chunktype(arg))
    n = arg isa Dagger.ChunkView ? prod(length, arg.slices) : prod(size(arg.domain))
    return T, n * sizeof(T)
end
function transfer_accounting(logs)
    acc = Dict{Tuple{Symbol,Any},Tuple{Int,Int}}()   # (direction, eltype) => (copies, bytes)
    for (_, wl) in logs
        haskey(wl, :timeline) || continue
        core, tl = wl[:core], wl[:timeline]
        for i in eachindex(core)
            e = core[i]
            (e.category === :datadeps_copy && e.kind === :finish) || continue
            p = tl[i]
            (p isa NamedTuple && haskey(p, :from_arg)) || continue
            src, dst = space_kind(p.from_space), space_kind(p.to_space)
            dir = src === :gpu && dst === :gpu ? (p.from_space == p.to_space ? :same_gpu : :gpu_gpu) :
                  Symbol(src, :_, dst)
            T, b = try copy_bytes(p.from_arg) catch; (Any, 0) end
            c, tot = get(acc, (dir, T), (0, 0))
            acc[(dir, T)] = (c + 1, tot + b)
        end
    end
    return acc
end
fmt_acct(acc) = join(("$(d):$(T isa Type ? nameof(T) : T)=$(c)x/$(round(b / 2^20; digits=1))MiB"
                      for ((d, T), (c, b)) in sort(collect(acc); by=x -> (string(x[1][1]), string(x[1][2])))), " ")
gpu_gpu_bytes(acc, pred) = sum((b for ((d, T), (_, b)) in acc if d === :gpu_gpu && pred(T)); init=0)

gpu_busy_s(prof) = (m = match(r"GPU was busy for ([0-9.]+) (s|ms|µs)", sprint(show, prof));
                    m === nothing ? NaN : parse(Float64, m[1]) / (m[2] == "s" ? 1 : m[2] == "ms" ? 1e3 : 1e6))

lower_hist(p) = (c = Dict{DataType,Int}(); for j in 1:size(p, 2), i in j:size(p, 1); c[p[i, j]] = get(c, p[i, j], 0) + 1; end; c)
hist_str(p) = p === nothing ? "" : join((string(get(lower_hist(p), T, 0)) for T in LATTICE), "/")

dagger_commit() = (dir = dirname(dirname(pathof(Dagger)));
                   c = try readchomp(`git -C $dir rev-parse --short HEAD`) catch; "unknown" end;
                   d = try !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`)) catch; false end;
                   d ? c * "+dirty" : c)

function main()
    pool = get(ENV, "DAGGER_CUDA_TASK_POOL", "0")
    header = ["# date=$(now()) host=$(gethostname()) gpus=$NGPU x $(CUDA.name(CUDA.device()))",
              "# driver=$(CUDA.driver_version()) runtime=$(CUDA.runtime_version()) CUDA.jl=$(pkgversion(CUDA)) julia=$(VERSION) threads=$(Threads.nthreads())",
              "# dagger=$(pkgversion(Dagger)) dagger_commit=$(dagger_commit()) DAGGER_CUDA_TASK_POOL=$pool place=$PLACE reps=$REPS (median; warmup excluded) acct_reps=$ACCT_REPS profile=$PROFILE",
              "# lattice=$(join(string.(nameof.(LATTICE)), '/')); transfers = Datadeps copies from :datadeps_copy logs, by direction and element type",
              "n,tile,accuracy,variant,median_s,min_s,max_s,speedup_vs_f64,gpu_busy_s,gpu_busy_frac,residual,residual_over_accuracy,hist_lower,gpu_gpu_MiB,gpu_gpu_f64_MiB,gpu_gpu_lowprec_MiB,gpu_gpu_MiB_min,gpu_gpu_MiB_max,transfers"]
    open(io -> foreach(l -> println(io, l), header), OUT, "w"); foreach(println, header)
    deferred = Tuple{Int,Int,String,Float64}[]
    to_profile = Tuple{Int,Int,String,Float64,Float64}[]   # (n, tile, variant, accuracy, median s)
    for n in NS
        A = kernel_matrix(n)
        for bs in TILES
            n % bs == 0 || continue
            D0 = place(A, bs)
            t64 = NaN
            for acc in ACCS, v in VARIANTS
                (v == "f64" && acc != first(ACCS)) && continue   # accuracy-independent
                run_variant(v, fresh(D0), acc)                   # warmup
                times = Float64[]; F = pmap = nothing
                for _ in 1:REPS
                    D = fresh(D0); GC.gc()
                    t0 = time_ns()
                    F, pmap, _ = run_variant(v, D, acc)
                    push!(times, (time_ns() - t0) / 1e9)
                end
                med = median(times); v == "f64" && (t64 = med)
                # Separate logged runs for transfer accounting; keep the run
                # with the median total and the spread of totals
                accts = map(1:ACCT_REPS) do _
                    D = fresh(D0)
                    Dagger.enable_logging!(; timeline=true, all_task_deps=false, tasknames=false)
                    run_variant(v, D, acc)
                    a = transfer_accounting(Dagger.fetch_logs!())
                    Dagger.disable_logging!()
                    a
                end
                totals = [gpu_gpu_bytes(a, _ -> true) for a in accts]
                acct = accts[sortperm(totals)[cld(length(totals), 2)]]
                busy = NaN
                if PROFILE == "inline"
                    D = fresh(D0)
                    busy = gpu_busy_s(CUDA.@profile trace=false run_variant(v, D, acc))
                elseif PROFILE == "deferred"
                    push!(to_profile, (n, bs, v, acc, med))
                end
                r = NaN
                if RESIDUAL && n <= RESIDUAL_MAX_N
                    r = residual(A, F)
                elseif RESIDUAL && acc == last(ACCS)
                    push!(deferred, (n, bs, v, acc))
                end
                row = @sprintf("%d,%d,%s,%s,%.4f,%.4f,%.4f,%.3f,%s,%s,%s,%s,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%s",
                               n, bs, v == "f64" ? "any" : string(acc), v, med, minimum(times), maximum(times),
                               t64 / med, isnan(busy) ? "" : @sprintf("%.4f", busy),
                               isnan(busy) ? "" : @sprintf("%.3f", busy / (NGPU * med)),
                               isnan(r) ? "" : @sprintf("%.3e", r),
                               isnan(r) || v == "f64" ? "" : @sprintf("%.3e", r / acc), hist_str(pmap),
                               gpu_gpu_bytes(acct, _ -> true) / 2^20, gpu_gpu_bytes(acct, ==(Float64)) / 2^20,
                               gpu_gpu_bytes(acct, T -> T !== Float64) / 2^20,
                               minimum(totals) / 2^20, maximum(totals) / 2^20, fmt_acct(acct))
                println(row); flush(stdout); open(io -> println(io, row), OUT, "a")
                F = D = nothing; GC.gc(); foreach(d -> CUDA.device!(CUDA.reclaim, d), CUDA.devices())
            end
            # Residuals deferred for large n, computed once, outside all timings
            for (dn, dbs, v, acc) in filter(x -> x[1] == n && x[2] == bs, deferred)
                F, _, _ = run_variant(v, fresh(D0), acc)
                r = residual(A, F)
                row = @sprintf("# residual n=%d tile=%d variant=%s accuracy=%g: %.3e (%.3e of accuracy)", dn, dbs, v, acc, r, r / acc)
                println(row); open(io -> println(io, row), OUT, "a")
                F = nothing; GC.gc()
            end
            D0 = nothing; GC.gc()
        end
    end
    isempty(to_profile) || profile_pass(to_profile)
end

# GPU busy time for every row, after all timings are written (see the header)
function profile_pass(cfgs)
    open(io -> println(io, "n,tile,accuracy,variant,gpu_busy_s,gpu_busy_frac"), BUSY_OUT, "w")
    for n in unique(first.(cfgs))
        A = kernel_matrix(n)
        for bs in unique(c[2] for c in cfgs if c[1] == n)
            D0 = place(A, bs)
            for (_, _, v, acc, med) in filter(c -> c[1] == n && c[2] == bs, cfgs)
                busy = gpu_busy_s(CUDA.@profile trace=false run_variant(v, fresh(D0), acc))
                row = @sprintf("%d,%d,%s,%s,%.4f,%.3f", n, bs, v == "f64" ? "any" : string(acc), v,
                               busy, busy / (NGPU * med))
                println("busy: ", row); flush(stdout); open(io -> println(io, row), BUSY_OUT, "a")
                GC.gc(); foreach(d -> CUDA.device!(CUDA.reclaim, d), CUDA.devices())
            end
            D0 = nothing; GC.gc()
        end
    end
end
main()
