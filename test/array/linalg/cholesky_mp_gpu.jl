using Random, LinearAlgebra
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
            @test pg == pc
            @test any(T -> T !== Float64, pg)
            rg, rc = resid(A, Cg), resid(A, Cc)
            @test rg <= acc
            @test rc / 10 <= rg <= 10 * rc
        end
    end
    @testset "bit-identical without demotion" begin
        n, bs = 2048, 256
        A = gpu_mp_kernel_spd(n)
        mk() = Dagger.with_options(; scope=gscope) do
            D = zeros(Blocks(bs, bs), Float64, n, n)
            copyto!(D, distribute(A, Blocks(bs, bs)))
            D
        end
        L_ref, info_ref = Dagger.with_options(; scope=gscope) do
            LinearAlgebra._chol!(mk(), LowerTriangular)
        end
        @test info_ref == 0
        C1, p1 = Dagger.with_options(; scope=gscope) do
            Dagger.cholesky_mp!(mk(); accuracy=1e-300)
        end
        @test all(==(Float64), p1)
        @test tril(collect(C1.factors)) == tril(collect(parent(L_ref)))
    end
    @testset "default lattice" begin
        dev = CUDA.device()
        proc = Dagger.CuArrayDeviceProc(myid(), dev.handle)
        cap = CUDA.capability(dev)
        @test Dagger._mp_default_lattice(proc) ==
              (cap >= v"8.0" && !isempty(MP_BF16) ? (Float64, MP_BF16[1], Float16) :
                                                    (Float64, Float32, Float16))
    end
    @testset "update wrapper" begin
        pairs = Any[(Float16, Float16), (Float32, Float16)]
        isempty(MP_BF16) || push!(pairs, (Float16, MP_BF16[1]), (MP_BF16[1], MP_BF16[1]))
        for (Ta, Tb) in pairs, TC in (Float64, Float32)
            A = CUDA.CuArray(Dagger._mp_cast(Ta, rand(Float32, 64, 32)))
            B = CUDA.CuArray(Dagger._mp_cast(Tb, rand(Float32, 48, 32)))
            A0, B0 = Dagger._mp_cast(Float32, Array(A)), Dagger._mp_cast(Float32, Array(B))
            C = CUDA.CuArray(rand(TC, 64, 48)); C0 = Array(C)
            Dagger.mp_gemm_task!('N', 'T', -one(TC), A, B, one(TC), C, Ta, Tb)
            @test eltype(C) === TC
            @test Dagger._mp_cast(Float32, Array(A)) == A0 && Dagger._mp_cast(Float32, Array(B)) == B0
            ref = Float64.(C0) .- Float64.(A0) * Float64.(B0)'
            @test Float64.(Array(C)) ≈ ref rtol=(Ta === Tb === Float16 || TC === Float32 ? 1e-3 : 1e-2)
        end
    end
    @testset "device memory over 20 calls" begin
        if !isdefined(Dagger, :cuda_task_pool!)
            @test_skip "needs the CUDA kernel task pool (Dagger.cuda_task_pool!)"
        else
            n, bs = 4096, 512
            A = gpu_mp_kernel_spd(n)
            mk() = Dagger.with_options(; scope=gscope) do
                D = zeros(Blocks(bs, bs), Float64, n, n)
                copyto!(D, distribute(A, Blocks(bs, bs)))
                D
            end
            stats() = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.memory_stats() : CUDA.memory_stats()
            live() = stats().live
            function settle()
                prev = typemax(Int)
                for _ in 1:10
                    GC.gc(true); CUDA.synchronize(); sleep(0.5)
                    cur = live()
                    cur >= prev && return cur
                    prev = cur
                end
                return prev
            end
            inuse_before = Dagger.mp_pool_stats().ninuse
            used = Int[]
            for call in 1:20
                Dagger.with_options(; scope=gscope) do
                    Dagger.cholesky_mp!(mk(); accuracy=1e-6, lattice)
                end
                push!(used, settle())
            end
            @test maximum(used[3:end]) - used[2] <= bs * bs * sizeof(Float64)
            @test Dagger.mp_pool_stats().ninuse == inuse_before
            @test all(iszero, values(Dagger.mp_pool_stats().idle))
        end
    end
    @testset "Float32 products ignore math mode" begin
        A32 = CUDA.CuArray(rand(MersenneTwister(7), Float32, 256, 128))
        B32 = CUDA.CuArray(rand(MersenneTwister(8), Float32, 192, 128))
        function prods(mode, prec, tf32)
            m0, p0 = CUDA.math_mode(), CUDA.math_precision()
            CUDA.math_mode!(mode; precision=prec)
            try
                C = CUDA.zeros(Float64, 256, 192)
                S = CUDA.zeros(Float64, 256, 256)
                Dagger.mp_gemm!('N', 'T', -1.0, A32, B32, 1.0, C, tf32)
                Dagger.mp_syrk!('L', 'N', -1.0, A32, 1.0, S, tf32)
                CUDA.synchronize()
                return Array(C), tril(Array(S))
            finally
                CUDA.math_mode!(m0; precision=p0)
            end
        end
        C0, S0 = prods(CUDA.DEFAULT_MATH, :TensorFloat32, false)
        C1, S1 = prods(CUDA.FAST_MATH, :TensorFloat32, false)
        @test C1 == C0
        @test S1 == S0
        Ct, St = prods(CUDA.DEFAULT_MATH, :TensorFloat32, true)
        @test Ct != C0
        @test St != S0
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
            S = CUDA.CuArray(rand(64, 64)); S0 = Array(S)
            Dagger.mp_syrk!('L', 'N', -1.0, A16, 1.0, S)
            A64 = Float64.(Array(Float32.(A16)))
            @test tril(Array(S)) ≈ tril(S0 .- A64 * A64') rtol=1e-5
            @test triu(Array(S), 1) == triu(S0, 1)
        end
    end
end
