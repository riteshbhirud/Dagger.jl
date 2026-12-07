# One profiled Cholesky call for the H100 tile-2048 diagnosis, meant to run
# under `nsys profile --capture-range=cudaProfilerApi`: one warm-up call at the
# profiled size outside the capture, then one call inside
# `CUDA.@profile external=true`, with an NVTX range around it when NVTX is
# reachable through CUDA.jl.
#
#   julia -t <n> --project=<env> benchmark/mp_profile.jl <variant> [n=32768] [tile=2048] [accuracy=1e-6]
#
# variant: mp_f64  cholesky_mp! with lattice=(Float64,) (same-driver Float64)
#          mp      cholesky_mp! with the lattice Float64/BFloat16/Float16
# Kernels are told apart by name in the trace (benchmark/nsys_trace_split.py):
# no instrumentation is added to src/. Without a functional GPU it runs on host
# tiles and skips the profiler calls (a dry run of the script).
using Dagger, LinearAlgebra, Random, Printf
try; @eval using BFloat16s; catch; end
const HAVE_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end
variant = ARGS[1]
n = parse(Int, get(ARGS, 2, "32768")); bs = parse(Int, get(ARGS, 3, "2048"))
acc = parse(Float64, get(ARGS, 4, "1e-6"))
variant in ("mp_f64", "mp") || error("variant must be mp_f64 or mp")
scope = HAVE_CUDA ? Dagger.scope(worker=1, cuda_gpu=1) : Dagger.scope(worker=1)
const BF16 = isdefined(Core, :BFloat16) ? Core.BFloat16 : Float16
lattice = variant == "mp_f64" ? (Float64,) : (Float64, BF16, Float16)
println("host=$(gethostname()) cuda=$HAVE_CUDA variant=$variant n=$n tile=$bs accuracy=$acc ",
        "lattice=$(join(nameof.(lattice), '/')) DAGGER_CUDA_TASK_POOL=$(get(ENV, "DAGGER_CUDA_TASK_POOL", "0"))")

const X = sort(rand(MersenneTwister(1234), n))
function kernel_tile!(T, i, j, x, bs)
    h = Matrix{Float64}(undef, bs, bs)
    for c in 1:bs, r in 1:bs
        gi, gj = (i - 1) * bs + r, (j - 1) * bs + c
        h[r, c] = exp(-(x[gi] - x[gj])^2 / 0.01) + (gi == gj ? 0.1 : 0.0)
    end
    copyto!(T, h)
    return nothing
end
fill_tile!(T, i, j, bs) = kernel_tile!(T, i, j, X, bs)   # X stays a host global (see mp_bandwidth.jl)
function kernel_darray(n, bs)
    Dagger.with_options(; scope) do
        D = zeros(Blocks(bs, bs), Float64, n, n)
        m = n ÷ bs
        Dagger.spawn_datadeps() do
            for j in 1:m, i in 1:m
                Dagger.@spawn fill_tile!(InOut(D.chunks[i, j]), i, j, bs)
            end
        end
        D
    end
end
run_once(D) = Dagger.with_options(() -> Dagger.cholesky_mp!(D; accuracy=acc, lattice); scope)

const NVTXMOD = HAVE_CUDA && isdefined(CUDA, :NVTX) ? CUDA.NVTX : nothing
function in_range(f, name)
    NVTXMOD === nothing && return f()
    r = try
        NVTXMOD.range_start(NVTXMOD.Domain("dagger_mp"); message=name)
    catch err
        println("NVTX range not started: ", first(sprint(showerror, err), 120))
        return f()
    end
    try
        return f()
    finally
        NVTXMOD.range_end(r)
    end
end

# Warm-up at the profiled size: compiles every method the profiled call uses
let D = kernel_darray(n, bs)
    t = @elapsed (run_once(D); HAVE_CUDA && CUDA.synchronize())
    @printf("warmup seconds=%.4f\n", t)
end
D = kernel_darray(n, bs)
HAVE_CUDA && CUDA.synchronize()
GC.gc(true)
# CUDA.@profile is expanded only when CUDA is loaded (@eval), so the dry run parses
t = if HAVE_CUDA
    @eval CUDA.@profile external=true begin
        in_range("cholesky $variant") do
            @elapsed (run_once(D); CUDA.synchronize())
        end
    end
else
    @elapsed run_once(D)
end
@printf("variant=%s seconds=%.4f nvtx=%s\n", variant, t, NVTXMOD === nothing ? "none" : "range around the call")
