# Timing harness for mixed-precision tiled Cholesky.
#
#   DAGGER_MP_DEVICE=cuda julia -t 16 --project=<env> benchmark/mp_cholesky.jl [out.csv]
#
# Environment (all optional):
#   DAGGER_MP_DEVICE   cpu (default) | cuda | rocm
#   DAGGER_MP_GPU      device index for cuda/rocm (default 1)
#   DAGGER_MP_WORKERS  extra Distributed workers for cpu (default 0)
#   DAGGER_MP_NS       comma-separated n        (default 4096,8192,16384,32768)
#   DAGGER_MP_TILES    comma-separated tile size (default 256,512,1024)
#   DAGGER_MP_ACCS     comma-separated accuracy (default 1e-4,1e-6,1e-8)
#   DAGGER_MP_VARIANTS comma-separated subset of f64,f32,mp,mp_recheck,static
#   DAGGER_MP_REPS     timed repetitions (default 3; one extra untimed warmup)
#   DAGGER_MP_RESIDUAL 1 (default) computes ||A - LL'||_F/||A||_F per row,
#                      outside the timing; 0 skips it (and the device copy of A)
#   DAGGER_MP_RESIDUAL_MAX_N  skip the residual above this n (default: no limit)
#   DAGGER_MP_LATTICE  comma-separated precisions, from f64,f32,tf32,bf16,f16
#                      (default: cuda f64,f32,tf32,bf16,f16; rocm and cpu
#                      f64,f32,f16)
#   DAGGER_CUDA_TASK_POOL=1  (read by Dagger's CUDA extension) runs kernels on
#                      long-lived per-device tasks; recorded in the CSV header
#
# Variants, all timed from a materialized input to a synchronized result:
#   f64        plain Float64 `_chol!` (lower)
#   f32        plain Float32 `_chol!` on a Float32 copy (conversion not timed)
#   mp         `cholesky_mp!`: norms + precision map + demote-after-trsm
#   mp_recheck `cholesky_mp!(; recheck_on_factor=true)`, skipped if unsupported
#   static     `cholesky_mp_static!`: same map, all tiles converted up front
#
# The test matrix is a Gaussian kernel on sorted 1-D points plus a 0.1 shift,
# so off-diagonal tile norms decay and the criterion demotes tiles.
using Distributed, Dates, Printf, Statistics, LinearAlgebra, Random

const DEVICE = lowercase(get(ENV, "DAGGER_MP_DEVICE", "cpu"))
const GPU_INDEX = parse(Int, get(ENV, "DAGGER_MP_GPU", "1"))
const NWORKERS = parse(Int, get(ENV, "DAGGER_MP_WORKERS", "0"))
envlist(name, default, f) = map(f, split(get(ENV, name, default), ','; keepempty=false))
const NS = envlist("DAGGER_MP_NS", "4096,8192,16384,32768", s -> parse(Int, s))
const TILES = envlist("DAGGER_MP_TILES", "256,512,1024", s -> parse(Int, s))
const ACCS = envlist("DAGGER_MP_ACCS", "1e-4,1e-6,1e-8", s -> parse(Float64, s))
const VARIANTS = envlist("DAGGER_MP_VARIANTS", "f64,f32,mp,mp_recheck,static", String)
const REPS = parse(Int, get(ENV, "DAGGER_MP_REPS", "3"))
const OUT = get(ARGS, 1, "mp_cholesky_$(DEVICE).csv")
const RESIDUAL = get(ENV, "DAGGER_MP_RESIDUAL", "1") == "1"
const RESIDUAL_MAX_N = parse(Int, get(ENV, "DAGGER_MP_RESIDUAL_MAX_N", string(typemax(Int))))
const LATTICE_SPEC = get(ENV, "DAGGER_MP_LATTICE", "")

NWORKERS > 0 && addprocs(NWORKERS; lazy=false, exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger, LinearAlgebra
@everywhere BLAS.set_num_threads(1)

# --- Device abstraction: everything device-specific lives here -------------
if DEVICE == "cuda"
    using CUDA, BFloat16s
    const SCOPE = Dagger.scope(worker=1, cuda_gpu=GPU_INDEX)
    # TF32 is a lattice entry (Float32 storage, TF32 tensor-core products)
    const DEFAULT_LATTICE = "f64,f32,tf32,bf16,f16"
    device_sync() = CUDA.synchronize()
    to_device(A) = CuArray(A)
    free_device!(x) = CUDA.unsafe_free!(x)
    reclaim!() = (GC.gc(); CUDA.reclaim())
    device_info() = (; device=CUDA.name(CUDA.device()),
                     driver=string(CUDA.driver_version()),
                     runtime=string(CUDA.runtime_version()),
                     backend_pkg="CUDA.jl $(pkgversion(CUDA))")
elseif DEVICE == "rocm"
    # Not run on AMD hardware yet. ROCExt has no mixed-precision kernels, so
    # the generic ones run on ROCArrays: 16-bit products are computed as
    # Float32 rocBLAS GEMMs (no gemm_ex mapping yet) and trsm goes through
    # AMDGPU's triangular rdiv!. Correct, but not the tensor-core path.
    # The external AMD LLVM backend must be loaded before AMDGPU compiles
    # anything (AGENTS.md lesson 98); mp_env_setup.jl installs it
    using AMDGPU_LLVM_Backend_jll, AMDGPU
    occursin("bf16", LATTICE_SPEC) && @eval using BFloat16s
    const SCOPE = Dagger.scope(worker=1, rocm_gpu=GPU_INDEX)
    const DEFAULT_LATTICE = "f64,f32,f16"
    device_sync() = AMDGPU.synchronize()
    to_device(A) = ROCArray(A)
    free_device!(x) = AMDGPU.unsafe_free!(x)
    reclaim!() = GC.gc()
    device_info() = (; device=replace(string(AMDGPU.device()), ',' => ';'),
                     driver="", runtime=(try string(AMDGPU.HIP.runtime_version()) catch; "" end),
                     backend_pkg="AMDGPU.jl $(pkgversion(AMDGPU))")
elseif DEVICE == "cpu"
    occursin("bf16", LATTICE_SPEC) && @eval using BFloat16s
    const SCOPE = nothing
    const DEFAULT_LATTICE = "f64,f32,f16"
    device_sync() = nothing
    to_device(A) = A
    free_device!(x) = nothing
    reclaim!() = GC.gc()
    device_info() = (; device="CPU $(Sys.cpu_info()[1].model) x$(Sys.CPU_THREADS)",
                     driver="", runtime="", backend_pkg="")
else
    error("DAGGER_MP_DEVICE must be cpu, cuda or rocm, got $DEVICE")
end
in_scope(f) = SCOPE === nothing ? f() : Dagger.with_options(f; scope=SCOPE)

function parse_lattice(spec)
    names = Dict("f64" => Float64, "f32" => Float32, "tf32" => Dagger.TF32, "f16" => Float16)
    out = DataType[]
    for name in split(lowercase(spec), ','; keepempty=false)
        name = strip(name)
        T = name == "bf16" ? Core.BFloat16 : get(names, name, nothing)
        T === nothing && error("DAGGER_MP_LATTICE: unknown precision $name")
        push!(out, T)
    end
    Float64 in out || pushfirst!(out, Float64)
    return Tuple(out)
end
const LATTICE = parse_lattice(isempty(LATTICE_SPEC) ? DEFAULT_LATTICE : LATTICE_SPEC)

# --- Problem and helpers -----------------------------------------------------
function kernel_matrix(n; l=0.1, shift=0.1)
    x = sort(rand(MersenneTwister(1234), n))
    A = Matrix{Float64}(undef, n, n)
    Threads.@threads for j in 1:n
        for i in 1:n
            A[i, j] = exp(-(x[i] - x[j])^2 / l^2)
        end
    end
    A[diagind(A)] .+= shift
    return A
end

# A DArray of the given element type, resident where `SCOPE` computes
function place(A::Matrix, ::Type{T}, bs) where T
    in_scope() do
        D = zeros(Blocks(bs, bs), T, size(A)...)
        copyto!(D, distribute(T === Float64 ? A : T.(A), Blocks(bs, bs)))
        wait.(D.chunks)
        D
    end
end
fresh(D) = (C = in_scope(() -> copy(D)); wait.(C.chunks); device_sync(); C)

# ||A - L L'||_F / ||A||_F, on the device when there is one
function residual(Ad, L::Matrix)
    nthreads = BLAS.get_num_threads()
    BLAS.set_num_threads(Threads.nthreads())
    try
        Ld = to_device(Float64.(L))
        R = Ad - Ld * Ld'
        r = Float64(norm(R) / norm(Ad))
        free_device!(Ld); free_device!(R)
        return r
    finally
        BLAS.set_num_threads(nthreads)
    end
end
host_L(F::DArray) = tril(collect(F))

lower_hist(pmap) = (c = Dict{DataType,Int}();
                    for j in 1:size(pmap, 2), i in j:size(pmap, 1)
                        c[pmap[i, j]] = get(c, pmap[i, j], 0) + 1
                    end; c)
hist_str(h) = join((string(get(h, T, 0)) for T in LATTICE), "/")
lat_names() = join((string(nameof(T)) for T in LATTICE), "/")

supports_recheck() = :recheck_on_factor in Base.kwarg_decl(first(methods(Dagger.cholesky_mp!)))

# One factorization; returns (seconds, factor DArray, pmap or nothing)
function run_variant(v, D64, D32, acc)
    if v == "f32"
        D = fresh(D32)
        t = @elapsed begin
            L, info = in_scope(() -> LinearAlgebra._chol!(D, LowerTriangular))
            wait.(parent(L).chunks); device_sync()
        end
        info == 0 || error("Float32 Cholesky failed (info=$info)")
        return t, parent(L), nothing
    end
    D = fresh(D64)
    t = @elapsed begin
        F, pmap = in_scope() do
            if v == "f64"
                L, info = LinearAlgebra._chol!(D, LowerTriangular)
                info == 0 || error("Float64 Cholesky failed (info=$info)")
                parent(L), nothing
            elseif v == "mp"
                C, p = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE)
                C.factors, p
            elseif v == "mp_recheck"
                # The types actually used after the recheck, not the plan
                C, _, s = Dagger.cholesky_mp!(D; accuracy=acc, lattice=LATTICE, recheck_on_factor=true)
                C.factors, s.runtime_map
            elseif v == "static"
                C, p = Dagger.cholesky_mp_static!(D; accuracy=acc, lattice=LATTICE)
                C.factors, p
            else
                error("unknown variant $v")
            end
        end
        wait.(F.chunks); device_sync()
    end
    return t, F, pmap
end

# --- Main --------------------------------------------------------------------
function dagger_commit()
    dir = dirname(dirname(pathof(Dagger)))
    c = try readchomp(`git -C $dir rev-parse --short HEAD`) catch; "unknown" end
    dirty = try !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`)) catch; false end
    return dirty ? c * "+dirty" : c
end

function main()
    info = device_info()
    header = [
        "# date=$(now())",
        "# host=$(gethostname()) device_kind=$DEVICE device=$(info.device)",
        "# driver=$(info.driver) runtime=$(info.runtime) $(info.backend_pkg)",
        "# julia=$(VERSION) dagger=$(pkgversion(Dagger)) dagger_commit=$(dagger_commit())",
        "# julia_threads=$(Threads.nthreads()) workers=$(nworkers() == 1 && nprocs() == 1 ? 0 : nworkers()) blas_threads_per_proc=1 reps=$REPS (median; warmup excluded)",
        "# lattice=$(lat_names()) DAGGER_CUDA_TASK_POOL=$(get(ENV, "DAGGER_CUDA_TASK_POOL", "0")) residual=$(RESIDUAL ? "on" : "off")",
        "n,tile,accuracy,variant,median_s,min_s,max_s,residual,residual_over_accuracy,speedup_vs_f64,hist_lower,status",
    ]
    open(OUT, "w") do io
        foreach(l -> println(io, l), header)
    end
    foreach(println, header)
    have_recheck = supports_recheck()

    for n in NS
        A = kernel_matrix(n)
        want_residual = RESIDUAL && n <= RESIDUAL_MAX_N
        Ad = want_residual ? to_device(A) : nothing
        for bs in TILES
            n % bs == 0 || continue
            D64 = place(A, Float64, bs)
            D32 = "f32" in VARIANTS ? place(A, Float32, bs) : nothing
            # f64/f32 do not depend on the accuracy: time them once per (n, tile)
            base = Dict{String,Any}()
            for acc in ACCS, v in VARIANTS
                if v == "mp_recheck" && !have_recheck
                    row = "$n,$bs,$acc,$v,,,,,,,,unsupported"
                elseif v in ("f64", "f32") && haskey(base, v)
                    row = replace(base[v], "ACC" => string(acc))
                else
                    times = Float64[]
                    F = nothing
                    pmap = nothing
                    status = "ok"
                    try
                        run_variant(v, D64, D32, acc)  # warmup
                        reclaim!()
                        for _ in 1:REPS
                            t, F, pmap = run_variant(v, D64, D32, acc)
                            push!(times, t)
                        end
                    catch err
                        status = "error: " * replace(first(sprint(showerror, err), 120), ',' => ';', '\n' => ' ')
                    end
                    if isempty(times)
                        row = "$n,$bs,$acc,$v,,,,,,,,$status"
                    else
                        r = want_residual ? residual(Ad, host_L(F)) : NaN
                        med = median(times)
                        h = pmap === nothing ? "" : hist_str(lower_hist(pmap))
                        tag = v in ("f64", "f32") ? "ACC" : string(acc)
                        rs = isnan(r) ? "" : @sprintf("%.3e", r)
                        ra = isnan(r) || v in ("f64", "f32") ? "" : @sprintf("%.3e", r / acc)
                        row = @sprintf("%d,%d,%s,%s,%.6f,%.6f,%.6f,%s,%s,SPEEDUP,%s,%s",
                                       n, bs, tag, v, med, minimum(times), maximum(times), rs, ra, h, status)
                        v in ("f64", "f32") && (base[v] = row; row = replace(row, "ACC" => string(acc)))
                    end
                    F = nothing; reclaim!()
                end
                # speedup relative to f64 at the same (n, tile)
                f64row = get(base, "f64", nothing)
                if f64row !== nothing && occursin("SPEEDUP", row)
                    t64 = parse(Float64, split(f64row, ',')[5])
                    tv = parse(Float64, split(row, ',')[5])
                    row = replace(row, "SPEEDUP" => @sprintf("%.3f", t64 / tv))
                else
                    row = replace(row, "SPEEDUP" => "")
                end
                println(row); flush(stdout)
                open(io -> println(io, row), OUT, "a")
            end
            D64 = D32 = nothing; reclaim!()
        end
        Ad === nothing || free_device!(Ad); reclaim!()
    end
    write_markdown(OUT)
end

# Markdown table next to the CSV
function write_markdown(csv)
    lines = readlines(csv)
    meta = filter(startswith("#"), lines)
    rows = [split(l, ',') for l in lines if !startswith(l, "#") && !startswith(l, "n,")]
    md = replace(csv, r"\.csv$" => "") * ".md"
    open(md, "w") do io
        foreach(l -> println(io, "<!-- ", lstrip(l, ['#', ' ']), " -->"), meta)
        println(io, "| n | tile | accuracy | variant | median (s) | speedup vs f64 | residual | residual/accuracy | tiles $(lat_names()) | status |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|")
        for r in rows
            println(io, "| ", join((r[1], r[2], r[3], r[4], r[5], r[10], r[8], r[9], r[11], r[12]), " | "), " |")
        end
    end
    println("wrote ", csv, " and ", md)
end

main()
