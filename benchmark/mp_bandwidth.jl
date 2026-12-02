# One profiled factorization for the bandwidth study (Step 4), meant to run
# under `nsys profile --capture-range=cudaProfilerApi`: warm-up outside the
# capture, then exactly one timed call inside `CUDA.@profile external=true`.
#
#   julia -t <n> --project=<env> benchmark/mp_bandwidth.jl <variant> [n=32768] [tile=4096] [accuracy=1e-4]
#
# variant: f64   Dagger's cholesky! on Float64 device tiles
#          mp    cholesky_mp! (default lattice for the device)
#          floor the mixed kernels alone, in cholesky_mp!'s order (mp_floor_lib.jl)
# Without a functional GPU it runs on host tiles and skips the profiler calls
# (a dry run of the script).
using Dagger, LinearAlgebra, Random, Printf
try; @eval using BFloat16s; catch; end
const HAVE_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end
variant = ARGS[1]
n = parse(Int, get(ARGS, 2, "32768")); bs = parse(Int, get(ARGS, 3, "4096"))
acc = parse(Float64, get(ARGS, 4, "1e-4"))
variant in ("f64", "mp", "floor") || error("variant must be f64, mp or floor")
scope = HAVE_CUDA ? Dagger.scope(worker=1, cuda_gpu=1) : Dagger.scope(worker=1)
println("host=$(gethostname()) cuda=$HAVE_CUDA variant=$variant n=$n tile=$bs accuracy=$acc")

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
# The task reads the points `X` as a global on the host: passed as a task
# argument, Dagger would move it to the task's GPU, where indexing it entry
# by entry is disallowed. Only the tile and integers are arguments.
fill_tile!(T, i, j, bs) = kernel_tile!(T, i, j, X, bs)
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

if variant == "floor"
    HAVE_CUDA || (println("variant=floor skipped: the floor needs CUDA (dry run)"); exit(0))
    include(joinpath(@__DIR__, "mp_floor_lib.jl"))
end
# Device tiles for the floor (a plain matrix of CuArrays, as `device_tiles`)
function floor_tiles(n, bs)
    m = n ÷ bs
    return [(h = Matrix{Float64}(undef, bs, bs); kernel_tile!(h, i, j, X, bs); CuArray(h)) for i in 1:m, j in 1:m]
end
make_input(n, bs) = variant == "floor" ? floor_tiles(n, bs) : kernel_darray(n, bs)
lattice = Dagger._mp_default_lattice(kernel_darray(bs, bs))
function run_once(D)
    Dagger.with_options(; scope) do
        if variant == "f64"
            cholesky!(D)
        elseif variant == "mp"
            Dagger.cholesky_mp!(D; accuracy=acc, lattice)
        else
            floor_mp!(D, acc, lattice)
            CUDA.synchronize()
        end
    end
    return nothing
end

run_once(make_input(2bs, bs))      # warm-up: compile every kernel
D = make_input(n, bs)
HAVE_CUDA && CUDA.synchronize()
GC.gc(true)
t = if HAVE_CUDA
    CUDA.@profile external=true begin
        @elapsed (run_once(D); CUDA.synchronize())
    end
else
    @elapsed run_once(D)
end
@printf("variant=%s seconds=%.4f lattice=%s\n", variant, t, join(nameof.(lattice), "/"))
