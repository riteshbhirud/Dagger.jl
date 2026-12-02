using Random, Distributed

# Gaussian kernel on sorted 1-D points: tile norms decay away from the
# diagonal, so the criterion demotes tiles.
function gemm_kernel_matrix(rng, n; l=0.1)
    x = sort(rand(rng, n))
    return [exp(-(x[i] - x[j])^2 / l^2) for i in 1:n, j in 1:n]
end

@testset "gemm_mp!" begin
    rng = MersenneTwister(4321)
    n, bs = 512, 64
    A = gemm_kernel_matrix(rng, n)
    B = gemm_kernel_matrix(rng, n; l=0.05)
    DA, DB = distribute(A, Blocks(bs, bs)), distribute(B, Blocks(bs, bs))
    newC() = zeros(Blocks(bs, bs), Float64, n, n)
    ref = A * B
    relerr(C) = norm(collect(C) - ref) / (norm(A) * norm(B))

    @testset "nothing demoted is bit-identical to mul!" begin
        # BLAS results depend on the thread count; pin it everywhere (as the
        # Cholesky test does)
        others = filter(!=(myid()), procs())
        local_threads = BLAS.get_num_threads()
        remote_threads = [remotecall_fetch(BLAS.get_num_threads, p) for p in others]
        try
            BLAS.set_num_threads(1)
            foreach(p -> remotecall_wait(BLAS.set_num_threads, p, 1), others)
            C0 = newC(); mul!(C0, DA, DB)
            C1, pA, pB = Dagger.gemm_mp!(newC(), DA, DB; accuracy=1e-300)
            @test all(==(Float64), pA) && all(==(Float64), pB)
            @test collect(C1) == collect(C0)
        finally
            BLAS.set_num_threads(local_threads)
            foreach(((p, t),) -> remotecall_wait(BLAS.set_num_threads, p, t), zip(others, remote_threads))
        end
    end

    @testset "accuracy $acc" for acc in (1e-4, 1e-6, 1e-8)
        C, pA, pB = Dagger.gemm_mp!(newC(), DA, DB; accuracy=acc)
        @test any(!=(Float64), pA) || any(!=(Float64), pB)   # something was demoted
        @test eltype(collect(C)) == Float64
        @test relerr(C) <= acc
    end

    @testset "lattice with BFloat16 and TF32" begin
        C, pA, pB = Dagger.gemm_mp!(newC(), DA, DB; accuracy=1e-4,
                                    lattice=(Float64, Float32, Dagger.TF32, Core.BFloat16, Float16))
        @test relerr(C) <= 1e-4
    end

    @testset "precision versions on and off" begin
        for cache in (false, true)
            C, _, _ = Dagger.gemm_mp!(newC(), DA, DB; accuracy=1e-6, shadow_cache=cache)
            @test relerr(C) <= 1e-6
        end
        @test Dagger._mp_versions_count() == 0
    end

    @testset "demoted operand tiles are read only at their planned precision" begin
        log = Tuple{Symbol,Int,Int,DataType}[]
        Dagger.MP_READ_LOG[] = log
        C, pA, pB = try
            Dagger.gemm_mp!(newC(), DA, DB; accuracy=1e-6)
        finally
            Dagger.MP_READ_LOG[] = nothing
        end
        @test all(((t, i, j, T),) -> T === (t === :A ? pA : pB)[i, j], log)
        @test relerr(C) <= 1e-6
        @test_throws ArgumentError Dagger.gemm_mp!(newC(), DA, DB; accuracy=1e-6, cast_before_transfer=false)
    end

    @testset "demotions are scoped to their sources' memory space" begin
        for w in procs()
            proc = Dagger.ThreadProc(w, 1)
            sc = Dagger._mp_source_scope(proc)
            inscope = Dagger.compatible_processors(sc)
            @test !isempty(inscope)
            @test all(p -> Dagger.root_worker_id(p) == w, inscope)
            # A caller's scope that excludes the sources' space wins
            others = filter(!=(w), procs())
            isempty(others) && continue
            user = Dagger.scope(worker=first(others))
            got = Dagger.with_options(() -> Dagger._mp_source_scope(proc); scope=user)
            @test all(p -> Dagger.root_worker_id(p) == first(others), Dagger.compatible_processors(got))
        end
    end

    @testset "rectangular tile grid" begin
        A2, B2 = A[:, 1:384], B[1:384, 1:256]
        C, pA, pB = Dagger.gemm_mp!(zeros(Blocks(bs, bs), Float64, n, 256),
                                    distribute(A2, Blocks(bs, bs)), distribute(B2, Blocks(bs, bs)); accuracy=1e-6)
        @test size(pA) == (8, 6) && size(pB) == (6, 4)
        @test norm(collect(C) - A2 * B2) / (norm(A2) * norm(B2)) <= 1e-6
    end
end
