# Mixed-precision Cholesky on CUDA device tiles. Included from test/gpu.jl
# inside the CUDA testset, so CUDA is loaded and functional here.
using Random, LinearAlgebra
# BFloat16 is Core.BFloat16 on Julia >= 1.11 (CUDA loads BFloat16s, which
# defines its arithmetic); Julia 1.10 runs without it.
const MP_BF16 = isdefined(Core, :BFloat16) ? (Core.BFloat16,) : ()

function gpu_mp_kernel_spd(n; l=0.1, shift=0.1)
    x = sort(rand(MersenneTwister(1234), n))
    A = [exp(-(x[i] - x[j])^2 / l^2) for i in 1:n, j in 1:n]
    A[diagind(A)] .+= shift
    return A
end

@testset "Mixed-precision Cholesky (CUDA)" begin
    gscope = Dagger.scope(worker=1, cuda_gpu=1)
    lattice = (Float64, Float32, Dagger.TF32, MP_BF16..., Float16)
    resid(A, C) = (L = tril(collect(C.factors)); norm(A - L * L') / norm(A))
    @testset "n=$n, tiles=$bs" for (n, bs) in ((2048, 256), (4096, 512))
        A = gpu_mp_kernel_spd(n)
        for acc in (1e-4, 1e-6, 1e-8)
            DG = Dagger.with_options(; scope=gscope) do
                D = zeros(Blocks(bs, bs), Float64, n, n)
                copyto!(D, distribute(A, Blocks(bs, bs)))
                D
            end
            @test Dagger.chunktype(fetch(first(DG.chunks); raw=true)) <: CUDA.CuArray{Float64}
            Cg, pg = Dagger.with_options(; scope=gscope) do
                Dagger.cholesky_mp!(DG; accuracy=acc, lattice)
            end
            @test Dagger.chunktype(fetch(first(Cg.factors.chunks); raw=true)) <: CUDA.CuArray{Float64}
            Cc, pc = Dagger.cholesky_mp!(distribute(A, Blocks(bs, bs)); accuracy=acc, lattice)
            # Same precision map on device and host, and tiles were demoted
            @test pg == pc
            @test any(T -> T !== Float64, pg)
            rg, rc = resid(A, Cg), resid(A, Cc)
            @test rg <= acc
            @test rc / 10 <= rg <= 10 * rc
        end
    end
    @testset "16-bit device kernels" begin
        for T16 in (Float16, MP_BF16...)
            A = CUDA.CuArray(rand(Float32, 64, 32))
            B = CUDA.CuArray(rand(Float32, 48, 32))
            C = CUDA.CuArray(rand(64, 48))
            C0 = Array(C)
            A16, B16 = T16.(A), T16.(B)
            Dagger.mp_gemm!('N', 'T', -1.0, A16, B16, 1.0, C)
            ref = C0 .- Float64.(Array(Float32.(A16))) * Float64.(Array(Float32.(B16)))'
            @test Array(C) ≈ ref rtol=1e-5
            # syrk only updates the lower triangle
            S = CUDA.CuArray(rand(64, 64)); S0 = Array(S)
            Dagger.mp_syrk!('L', 'N', -1.0, A16, 1.0, S)
            A64 = Float64.(Array(Float32.(A16)))
            @test tril(Array(S)) ≈ tril(S0 .- A64 * A64') rtol=1e-5
            @test triu(Array(S), 1) == triu(S0, 1)
        end
    end
end
