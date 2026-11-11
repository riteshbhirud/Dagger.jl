using Random, Distributed

# ‖A - LLᵀ‖_F / ‖A‖_F must stay below RESIDUAL_C * accuracy. At n=512 with
# 64×64 tiles the measured ratio is 3e-3 to 5e-2 across 1e-4, 1e-6 and 1e-8.
const RESIDUAL_C = 1.0

# SPD matrix whose off-diagonal tile norms decay with distance from the
# diagonal: a Gaussian kernel on sorted 1-D points, plus a diagonal shift.
function gaussian_kernel_spd(rng, n; l=0.1, shift=0.1)
    x = sort(rand(rng, n))
    A = [exp(-(x[i] - x[j])^2 / l^2) for i in 1:n, j in 1:n]
    A[diagind(A)] .+= shift
    return A
end

# Lower factor of a `Cholesky` with DArray factors, gathered to the host.
# (`collect(::LowerTriangular{<:DArray})` falls back to scalar indexing.)
host_L(C::Cholesky) = tril(collect(C.factors))

# Lower-triangle tiles (diagonal included) at each precision
function lower_histogram(pmap)
    counts = Dict{DataType,Int}()
    for j in 1:size(pmap, 2), i in j:size(pmap, 1)
        counts[pmap[i, j]] = get(counts, pmap[i, j], 0) + 1
    end
    return counts
end

@testset "tile_frobenius_norms" begin
    for T in (Float64, Float32)
        A = rand(T, 100, 70)
        DA = distribute(A, Blocks(32, 32))
        gnorm, tnorms = Dagger.tile_frobenius_norms(DA)
        @test size(tnorms) == size(DA.chunks)
        @test eltype(tnorms) == T
        @test gnorm == norm(DA)
        @test gnorm ≈ norm(A)
        for (idx, sd) in zip(CartesianIndices(DA.chunks), DA.subdomains)
            rows, cols = Dagger.indexes(sd)
            @test tnorms[idx] ≈ norm(A[rows, cols])
        end
    end
end

# Tiles not held by a compute processor (views own their tiles through
# `OSProc`) must still reduce: `norm` and `isapprox` go through the same path
@testset "norm of DArrays not built by tasks" begin
    X = rand(64, 64)
    @test norm(view(X, Blocks(16, 16))) ≈ norm(X)
    @test view(X, Blocks(16, 16)) ≈ X
    @test norm(distribute(X, Blocks(16, 16))) ≈ norm(X)
    gnorm, tnorms = Dagger.tile_frobenius_norms(view(X, Blocks(16, 16)))
    @test gnorm ≈ norm(X)
    @test tnorms[2, 3] ≈ norm(X[17:32, 33:48])
end

@testset "precision_map" begin
    # Bounds for global_norm=1, u_high=1e-8, NT=3:
    #   Float32: 1e-8 / (3 * eps(Float32)) ≈ 2.796e-2
    #   Float16: 1e-8 / (3 * eps(Float16)) ≈ 3.413e-6
    tn = [1e-12  0.03   0.027
          0.5    1e-12  3e-6
          1e-3   1e-7   1e-12]
    P = Dagger.precision_map(tn, 1.0, 1e-8)
    @test P == [Float64 Float64 Float32
                Float64 Float64 Float16
                Float32 Float16 Float64]
    @test P isa Matrix{DataType}

    # The lattice limits the choice, in any order
    @test Dagger.precision_map(tn, 1.0, 1e-8; lattice=(Float64, Float32)) ==
          [Float64 Float64 Float32
           Float64 Float64 Float32
           Float32 Float32 Float64]
    @test Dagger.precision_map(tn, 1.0, 1e-8; lattice=(Float16, Float64, Float32)) == P

    # A larger NT tightens every bound
    # (NT=30: Float32 bound ≈ 2.796e-3, Float16 bound ≈ 3.413e-7)
    @test Dagger.precision_map(tn, 1.0, 1e-8; NT=30) ==
          [Float64 Float64 Float64
           Float64 Float64 Float32
           Float32 Float16 Float64]

    # A tile that passes the norm criterion but would overflow Float16
    big = [1.0 1e5; 1e5 1.0]
    @test Dagger.precision_map(big, 1e20, 1e-8)[2, 1] === Float32
    @test Dagger.precision_map(big, 1e20, 1e-8; check_range=false)[2, 1] === Float16

    # Diagonal tiles stay Float64 even when they would qualify
    @test all(==(Float64), Dagger.precision_map(fill(1e-30, 4, 4), 1.0, 1e-4)[i, i] for i in 1:4)

    @test_throws DimensionMismatch Dagger.precision_map(rand(3, 2), 1.0, 1e-8)
    # Underflow: a 64×64 tile of norm 1e-7 has entries ~1.6e-9, far below
    # Float16's smallest subnormal (6e-8), so storing it there costs up to the
    # whole tile, not eps(Float16) of it. With the tile size the rule sees that.
    small = [1.0 0.0; 1e-7 1.0]
    @test Dagger.precision_map(small, 1.0, 1e-8; NT=2)[2, 1] === Float16
    @test Dagger.precision_map(small, 1.0, 1e-8; NT=2, tile_elems=64^2)[2, 1] === Float32
    # ... unless flushing it to zero is already within budget
    @test Dagger.precision_map([1.0 0.0; 1e-12 1.0], 1.0, 1e-8; NT=2, tile_elems=64^2)[2, 1] === Float16

    # TF32 has Float16's epsilon (2^-10) and Float32's range: it ranks above
    # Float16, so it is chosen only where Float16's range check fails
    lat = (Float64, Float32, Dagger.TF32, Float16)
    @test Dagger._mp_eps(Dagger.TF32) == Dagger._mp_eps(Float16) == 2.0^-10
    @test Dagger._mp_higher(Dagger.TF32, Float16) === Dagger.TF32
    @test Dagger._mp_higher(Float32, Dagger.TF32) === Float32
    @test Dagger.precision_map(tn, 1.0, 1e-8; lattice=lat) == P
    @test Dagger.precision_map(big, 1e20, 1e-8; lattice=lat)[2, 1] === Dagger.TF32
    @test Dagger.precision_map(big, 1e20, 1e-8; lattice=(Float64, Float32, Dagger.TF32))[2, 1] === Dagger.TF32
    # TF32 rounding keeps 10 mantissa bits, to nearest even
    @test Dagger._mp_tf32_round(1f0 + 2f0^-10) == 1f0 + 2f0^-10
    @test Dagger._mp_tf32_round(1f0 + 2f0^-11) == 1f0
    @test Dagger._mp_tf32_round(1f0 + 3 * 2f0^-11) == 1f0 + 2f0^-9
end

@testset "cholesky_mp!" begin
    rng = MersenneTwister(1234)
    n, bs = 512, 64
    A = gaussian_kernel_spd(rng, n)
    DA = distribute(A, Blocks(bs, bs))

    @testset "no demotion is bit-identical to _chol!" begin
        # BLAS results depend on its thread count, and the driver and workers
        # usually differ, so `_chol!` only reproduces itself bit-for-bit when
        # every process uses the same count. Pin it for this comparison.
        others = filter(!=(myid()), procs())
        local_threads = BLAS.get_num_threads()
        remote_threads = [remotecall_fetch(BLAS.get_num_threads, p) for p in others]
        try
            BLAS.set_num_threads(1)
            foreach(p -> remotecall_wait(BLAS.set_num_threads, p, 1), others)
            L_ref, info_ref = LinearAlgebra._chol!(copy(DA), LowerTriangular)
            @test info_ref == 0
            C, pmap = Dagger.cholesky_mp!(copy(DA); accuracy=1e-300)
            @test all(==(Float64), pmap)
            @test C.info == 0
            @test host_L(C) == tril(collect(parent(L_ref)))
        finally
            BLAS.set_num_threads(local_threads)
            foreach(((p, t),) -> remotecall_wait(BLAS.set_num_threads, p, t), zip(others, remote_threads))
        end
    end

    @testset "accuracy $acc" for acc in (1e-4, 1e-6, 1e-8)
        C, pmap = Dagger.cholesky_mp!(copy(DA); accuracy=acc)
        hist = lower_histogram(pmap)
        @test all(pmap[i, i] === Float64 for i in 1:size(pmap, 1))
        @test sum(values(hist)) == (n ÷ bs) * (n ÷ bs + 1) ÷ 2
        # The criterion must actually demote tiles on this matrix
        @test get(hist, Float64, 0) < sum(values(hist))
        L = host_L(C)
        @test norm(A - L * L') / norm(A) <= RESIDUAL_C * acc
    end

    @testset "static layout baseline, accuracy $acc" for acc in (1e-4, 1e-6, 1e-8)
        C, pmap = Dagger.cholesky_mp_static!(copy(DA); accuracy=acc)
        _, pmap_mp = Dagger.cholesky_mp!(copy(DA); accuracy=acc)
        @test pmap == pmap_mp
        L = host_L(C)
        @test norm(A - L * L') / norm(A) <= RESIDUAL_C * acc
    end

    @testset "TF32 lattice entry, accuracy $acc" for acc in (1e-4, 1e-6, 1e-8)
        lat = (Float64, Float32, Dagger.TF32, Float16)
        C, pmap = Dagger.cholesky_mp!(copy(DA); accuracy=acc, lattice=lat)
        L = host_L(C)
        @test norm(A - L * L') / norm(A) <= RESIDUAL_C * acc
        Cs, ps = Dagger.cholesky_mp_static!(copy(DA); accuracy=acc, lattice=lat)
        @test ps == pmap
        Ls = host_L(Cs)
        @test norm(A - Ls * Ls') / norm(A) <= RESIDUAL_C * acc
        Cr, pr, sr = Dagger.cholesky_mp!(copy(DA); accuracy=acc, lattice=lat, recheck_on_factor=true)
        Lr = host_L(Cr)
        @test norm(A - Lr * Lr') / norm(A) <= RESIDUAL_C * acc
    end

    @testset "syrk updates only the lower triangle" begin
        for T in (Float32, Float16)
            Alow = T.(rand(rng, 32, 16))
            S = rand(rng, 32, 32); S0 = copy(S)
            Dagger.mp_syrk!('L', 'N', -1.0, Alow, 1.0, S)
            A64 = Float64.(Float32.(Alow))
            @test tril(S) ≈ tril(S0 - A64 * A64') rtol=1e-5
            @test triu(S, 1) == triu(S0, 1)
        end
    end

    @testset "recheck_on_factor, accuracy $acc" for acc in (1e-4, 1e-6, 1e-8)
        C0, p0, s0 = Dagger.cholesky_mp!(copy(DA); accuracy=acc)
        @test s0.promotions == 0 && s0.runtime_map == p0
        C, pmap, stats = Dagger.cholesky_mp!(copy(DA); accuracy=acc, recheck_on_factor=true)
        @test pmap == p0
        rt = stats.runtime_map
        # The recheck only ever moves a tile up (or to Float64), never down
        for j in 1:size(pmap, 2), i in (j+1):size(pmap, 1)
            @test Dagger._mp_eps(rt[i, j]) <= Dagger._mp_eps(pmap[i, j])
        end
        @test stats.promotions == count(rt[i, j] !== pmap[i, j]
                                        for j in 1:size(pmap, 2) for i in (j+1):size(pmap, 1))
        L = host_L(C)
        @test norm(A - L * L') / norm(A) <= RESIDUAL_C * acc
    end

    @testset "demoted tiles move at their planned precision" begin
        # Bytes Datadeps copies between memory spaces, by element type
        function copied_bytes(logs)
            out = Dict{Any,Int}()
            for (_, wl) in logs
                haskey(wl, :timeline) || continue
                for i in eachindex(wl[:core])
                    e = wl[:core][i]
                    (e.category === :datadeps_copy && e.kind === :finish) || continue
                    p = wl[:timeline][i]
                    p.from_space == p.to_space && continue
                    a = p.from_arg
                    T = eltype(Dagger.chunktype(a))
                    out[T] = get(out, T, 0) + (a isa Dagger.ChunkView ? prod(length, a.slices) : prod(size(a.domain))) * sizeof(T)
                end
            end
            return out
        end
        if length(procs()) > 1
            Dagger.enable_logging!(; timeline=true, all_task_deps=false, tasknames=false)
            local bytes
            C, pmap = try
                Dagger.cholesky_mp!(copy(DA); accuracy=1e-6)
            finally
                bytes = copied_bytes(Dagger.fetch_logs!())
                Dagger.disable_logging!()
            end
            L = host_L(C)
            @test norm(A - L * L') / norm(A) <= RESIDUAL_C * 1e-6
            # Whether anything crosses memory spaces is the scheduler's choice:
            # after the earlier testsets its estimates can keep every task on
            # the driver. When tiles did move, demoted ones moved as shadows.
            # (The deterministic check is the read log below; the measured
            # bytes come from benchmark/mp_bytes_by_type.jl in a fresh process.)
            if isempty(bytes)
                @info "no tile crossed memory spaces in this run; bytes check skipped"
            else
                @test any(T !== Float64 && v > 0 for (T, v) in bytes)
            end
        else
            @test_skip "needs Distributed workers to move data between memory spaces"
        end
    end

    @testset "demoted tiles are read only at their planned precision" begin
        # No update reads the Float64 original of a demoted tile (Step 1); the
        # driver decides every read's precision when it builds the graph
        for acc in (1e-4, 1e-6, 1e-8), lat in ((Float64, Float32, Float16), (Float64, Core.BFloat16, Float16))
            log = Tuple{Symbol,Int,Int,DataType}[]
            Dagger.MP_READ_LOG[] = log
            C, pmap = try
                Dagger.cholesky_mp!(copy(DA); accuracy=acc, lattice=lat)
            finally
                Dagger.MP_READ_LOG[] = nothing
            end
            @test !isempty(log)
            @test all(((_, m, k, T),) -> T === pmap[m, k], log)
            @test any(!=(Float64), pmap)
        end
    end

    @testset "update wrapper keeps every declared output current" begin
        # I3: inputs of any lattice pair are converted in scratch; the InOut
        # target is updated at its own declared type and the inputs untouched
        Ah = rand(Float16, 16, 16); Bh = Core.BFloat16.(rand(16, 16))
        A0, B0 = copy(Ah), copy(Bh)
        for TC in (Float64, Float32, Float16)
            C = TC.(rand(16, 16)); C0 = Float64.(C)
            Dagger.mp_gemm_task!('N', 'T', -1.0, Ah, Bh, 1.0, C, Float16, Core.BFloat16)
            @test eltype(C) === TC
            ref = C0 .- Float64.(Float32.(Ah)) * Float64.(Float32.(Float16.(Bh)))'
            @test isapprox(Float64.(C), ref; rtol=TC === Float16 ? 1e-2 : 1e-5)
            @test Ah == A0 && Bh == B0
        end
        # The kernel table: native pairs stay, others go to the higher type
        tab = Dagger._mp_kernel_table(Ah)
        @test Dagger._mp_kernel_inputs(tab, Float16, Float16) === Float16
        @test Dagger._mp_kernel_inputs(tab, Core.BFloat16, Float16) === Float16
        @test Dagger._mp_kernel_inputs(tab, Float64, Float16) === Float64
        @test Dagger._mp_kernel_inputs(tab, Float32, Core.BFloat16) === Float32
        @test Dagger._mp_kernel_inputs(tab, Dagger.TF32, Float16) === Dagger.TF32
        # a mixed 16-bit pair outside Float16's range goes to Float32, not Float16
        @test Dagger._mp_kernel_inputs(tab, Core.BFloat16, Float16, false) === Float32
        @test Dagger._mp_kernel_inputs(tab, Float16, Float16, false) === Float16
        @test Dagger._mp_fits16(1.0, 2.0) && !Dagger._mp_fits16(1.0, 2.0e4)
    end

    @testset "precision-copy cache" begin
        # The cache changes how many cast-up conversions run, not their values
        let
            c0 = Dagger.MP_CONVERSIONS[]
            C0, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=false)
            n_off = Dagger.MP_CONVERSIONS[] - c0
            c1 = Dagger.MP_CONVERSIONS[]
            C1, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=true)
            n_on = Dagger.MP_CONVERSIONS[] - c1
            # Counters are per process; with workers, conversions are spread out
            length(procs()) == 1 && @test n_on <= n_off
            @test host_L(C1) == host_L(C0)
            @test isempty(Dagger._MP_CONV_CACHE)   # cleared when the call returns
        end
    end

    @testset "cast_before_transfer=false is rejected" begin
        @test_throws ArgumentError Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, cast_before_transfer=false)
    end

    @testset "precision-copy cache is bounded" begin
        # A budget of three tiles' Float64 copies: the cache must evict (and
        # stay within the budget) while the results stay identical
        tile_bytes = bs * bs * sizeof(Float64)
        C0, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=false)
        ev0 = Dagger.MP_CACHE_EVICTIONS[]
        try
            Dagger.MP_CACHE_BUDGET_OVERRIDE[] = 3 * tile_bytes
            C1, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=true)
            @test host_L(C1) == host_L(C0)
            length(procs()) == 1 && @test Dagger.MP_CACHE_EVICTIONS[] > ev0
            # Direct use: never more than the budget cached, LRU order
            Dagger.MP_CACHE_BUDGET_OVERRIDE[] = 2 * sizeof(Float32) * 64
            xs = [rand(Float16, 8, 8) for _ in 1:4]
            for x in xs
                y = Dagger._mp_cached_convert(Float32, x)
                @test y == Float32.(x)
                Dagger._mp_cache_release!(Float32, x, y)
                @test all(<=(2 * sizeof(Float32) * 64), values(Dagger._mp_cache_bytes()))
            end
            h0 = Dagger.MP_CACHE_HITS[]
            y = Dagger._mp_cached_convert(Float32, xs[end])     # most recent: still cached
            Dagger._mp_cache_release!(Float32, xs[end], y)
            @test Dagger.MP_CACHE_HITS[] == h0 + 1
            y = Dagger._mp_cached_convert(Float32, xs[1])       # oldest: evicted
            Dagger._mp_cache_release!(Float32, xs[1], y)
            @test Dagger.MP_CACHE_HITS[] == h0 + 1
        finally
            Dagger.MP_CACHE_BUDGET_OVERRIDE[] = -1
            Dagger._mp_cache_clear!()
        end
        @test isempty(Dagger._MP_CONV_CACHE)
    end

    @testset "GPU lattice: Float64, BFloat16, Float16" begin
        lat = (Float64, Core.BFloat16, Float16)
        # The CPU default keeps Float32
        @test Dagger._mp_default_lattice(DA) == (Float64, Float32, Float16)
        for acc in (1e-4, 1e-6, 1e-8)
            C, pmap = Dagger.cholesky_mp!(copy(DA); accuracy=acc, lattice=lat)
            L = host_L(C)
            @test norm(A - L * L') / norm(A) <= RESIDUAL_C * acc
        end
        C, pmap = Dagger.cholesky_mp!(copy(DA); accuracy=1e-300, lattice=lat)
        @test all(==(Float64), pmap)
        L_ref, _ = LinearAlgebra._chol!(copy(DA), LowerTriangular)
        @test host_L(C) ≈ tril(collect(parent(L_ref)))
    end

    @testset "criterion=:product removes the Float32-product error" begin
        # Large tiles admitted to Float32 by the storage rule carry the whole
        # residual of the dynamic path (benchmark/review.md, S1): at n=8192,
        # NT=8, 1e-8 the storage rule's residual is 0.23 of the target and
        # the product rule's 1e-8 of it, with tiles still demoted.
        x = sort(rand(MersenneTwister(1234), 8192))
        B = [exp(-(x[i] - x[j])^2 / 0.01) for i in 1:8192, j in 1:8192]
        B[diagind(B)] .+= 0.1
        DB = distribute(B, Blocks(1024, 1024))
        res(C) = (L = host_L(C); norm(B - L * L') / norm(B))
        Cs, _, ss = Dagger.cholesky_mp!(copy(DB); accuracy=1e-8, lattice=(Float64, Float32), criterion=:storage)
        Cp, _, sp = Dagger.cholesky_mp!(copy(DB); accuracy=1e-8, lattice=(Float64, Float32), criterion=:product)
        rs, rp = res(Cs), res(Cp)
        @test rp <= 1e-8
        @test rp < rs / 100
        @test any(!=(Float64), sp.runtime_map)       # still demotes
        @test_throws ArgumentError Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, criterion=:other)
    end

    @testset "non-SPD input surfaces as PosDefException" begin
        B = copy(A)
        B[200, 200] = -1e6
        DB = distribute(B, Blocks(bs, bs))
        err = try
            Dagger.cholesky_mp!(DB; accuracy=1e-6)
            nothing
        catch e
            e
        end
        @test err isa PosDefException
        @test err.info == 200
    end
end
