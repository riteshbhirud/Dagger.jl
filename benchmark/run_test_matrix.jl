# The mixed-precision test matrix: the LinearAlgebra core, Cholesky,
# mixed-precision Cholesky and mixed-precision GEMM test files, in one process
# with `nworkers` Distributed workers (0 = single process). The CUDA file runs
# too when a functional GPU is present.
#
#   julia -t 4 --project=<env with Dagger, BFloat16s[, CUDA]> benchmark/run_test_matrix.jl <nworkers>
using Distributed
const NW = parse(Int, get(ARGS, 1, "0"))
const REPO = dirname(@__DIR__)
NW > 0 && addprocs(NW; lazy=false, exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger, LinearAlgebra, Random, BFloat16s
using Test

const HAVE_CUDA = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

# DAGGER_TEST_FILES=a.jl,b.jl runs a subset (for debugging only)
files = haskey(ENV, "DAGGER_TEST_FILES") ? split(ENV["DAGGER_TEST_FILES"], ',') :
        ["core.jl", "cholesky.jl", "cholesky_mp.jl", "gemm_mp.jl"]
@testset "mixed-precision test matrix, $NW workers" begin
    for f in files
        @testset "$f" begin
            include(joinpath(REPO, "test", "array", "linalg", f))
        end
    end
    if HAVE_CUDA
        @testset "cholesky_mp_gpu.jl" begin
            include(joinpath(REPO, "test", "array", "linalg", "cholesky_mp_gpu.jl"))
        end
    else
        @info "No functional GPU: CUDA tests skipped"
    end
end
