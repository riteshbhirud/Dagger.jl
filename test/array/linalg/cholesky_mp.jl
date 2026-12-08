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

    # With the recheck, each consumer names only the version its input's
    # recheck chose, so nothing else of a rechecked tile moves. Checked on the
    # first panel's tiles, which are written only by their own trsm (scoped to
    # the tile's memory space): every copy of one of their versions between
    # memory spaces is a consumer's read. It must be of the chosen version,
    # and its size that version's.
    @testset "recheck: only the chosen version of a tile moves" begin
        if nprocs() < 3
            @test_skip "Needs 2 worker processes"
        else
            handle(x) = (x isa Dagger.DTask && (x = fetch(x; raw=true)); x isa Dagger.ChunkView && (x = x.chunk); x isa Dagger.Chunk ? x.handle : x)
            # Tiles and tasks on the two workers only, so tiles live in two
            # memory spaces and updates read tiles from the other one
            wscope = Dagger.UnionScope(map(w -> Dagger.scope(worker=w), workers()[1:2])...)
            DW = Dagger.with_options(() -> distribute(A, Blocks(bs, bs)); scope=wscope)
            @test length(unique(Dagger.root_worker_id(handle(c)) for c in DW.chunks)) == 2
            log = Dict{Tuple{Int,Int},Any}()
            Dagger.MP_RECHECK_LOG[] = log
            Dagger.enable_logging!(; all_task_deps=false, tasknames=false, timeline=true)
            local C, pmap, st, logs
            try
                C, pmap, st = Dagger.with_options(; scope=wscope) do
                    Dagger.cholesky_mp!(DW; accuracy=1e-4, recheck_on_factor=true)
                end
            finally
                Dagger.MP_RECHECK_LOG[] = nothing
                logs = Dagger.fetch_logs!()
                Dagger.disable_logging!()
            end
            # version handle => (tile, candidate index (0 = Float64 tile), element type)
            versions = Dict{Any,Tuple{Tuple{Int,Int},Int,DataType}}()
            for ((m, k), r) in log
                k == 1 || continue
                versions[handle(r.orig)] = ((m, k), 0, Float64)
                for (i, (s, T)) in enumerate(zip(r.shadows, r.types))
                    versions[handle(s)] = ((m, k), i, Dagger._mp_storage(T))
                end
            end
            @test !isempty(versions)
            moved = Tuple{Tuple{Int,Int},Int,Int,Int}[]   # (tile, index, bytes, elements)
            for (_, wl) in logs, i in eachindex(wl[:core])
                e = wl[:core][i]
                (e.category === :datadeps_copy && e.kind === :finish) || continue
                p = wl[:timeline][i]
                (p isa NamedTuple && haskey(p, :arg_w)) || continue
                p.from_space == p.to_space && continue
                v = get(versions, handle(p.arg_w.arg), nothing)
                v === nothing && continue
                T = eltype(Dagger.chunktype(p.from_arg))
                nel = p.from_arg isa Dagger.ChunkView ? prod(length, p.from_arg.slices) : prod(size(p.from_arg.domain))
                push!(moved, (v[1], v[2], nel * sizeof(T), nel))
            end
            # The check observes something: some first-panel version crossed memory spaces
            @test !isempty(moved)
            for (mk, idx, nb, nel) in moved
                @test idx == log[mk].chosen
                chosenT = log[mk].chosen == 0 ? Float64 : Dagger._mp_storage(log[mk].types[log[mk].chosen])
                @test nb == nel * sizeof(chosenT)
            end
            L = host_L(C)
            @test norm(A - L * L') / norm(A) <= 1e-4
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

    @testset "precision versions: reuse with identical results, $(hier ? "hierarchical" : "flat")" for hier in (true, false)
        # (no remotecall to self: AGENTS.md lesson 27)
        onall(f) = [p == myid() ? f() : remotecall_fetch(f, p) for p in procs()]
        mism() = sum(onall(() -> Dagger.MP_VERSION_MISMATCHES[]))
        m0 = mism()
        onall(() -> (Dagger.MP_VERSION_CHECK[] = true; nothing))
        try
            Base.ScopedValues.with(Dagger.DATADEPS_HIERARCHICAL => hier) do
                c0 = Dagger.MP_CONVERSIONS[]
                C0, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=false)
                n_off = Dagger.MP_CONVERSIONS[] - c0
                c1 = Dagger.MP_CONVERSIONS[]
                C1, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=true)
                n_on = Dagger.MP_CONVERSIONS[] - c1
                # Counters are per process; with workers, conversions are spread out
                length(procs()) == 1 && @test n_on < n_off
                @test host_L(C1) == host_L(C0)
                @test all(==(0), onall(Dagger._mp_versions_count))   # released when the call returns
                G0, _, _ = Dagger.gemm_mp!(zeros(Blocks(bs, bs), Float64, n, n), DA, DA; accuracy=1e-6, shadow_cache=false)
                G1, _, _ = Dagger.gemm_mp!(zeros(Blocks(bs, bs), Float64, n, n), DA, DA; accuracy=1e-6, shadow_cache=true)
                @test collect(G1) == collect(G0)
            end
        finally
            onall(() -> (Dagger.MP_VERSION_CHECK[] = false; nothing))
        end
        @test mism() == m0
    end

    @testset "cast_before_transfer=false is rejected" begin
        @test_throws ArgumentError Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, cast_before_transfer=false)
    end

    @testset "I4: a write makes the other precisions stale" begin
        try
            X = rand(Float16, 8, 8)
            c0, h0, s0 = Dagger.MP_CONVERSIONS[], Dagger.MP_CACHE_HITS[], Dagger.MP_STALE_REFRESHES[]
            Y1 = Dagger._mp_versioned_read(Float64, X)
            @test Y1 == Float64.(X) && Dagger.MP_CONVERSIONS[] == c0 + 1
            @test Dagger._mp_versioned_read(Float64, X) === Y1        # current: reused
            @test Dagger.MP_CACHE_HITS[] == h0 + 1 && Dagger.MP_CONVERSIONS[] == c0 + 1
            X .= rand(Float16, 8, 8); Dagger._mp_note_write!(X)       # update at Float16
            Y3 = Dagger._mp_versioned_read(Float64, X)                # read at Float64 again
            @test Y3 == Float64.(X)                                   # reconverted, not stale
            @test Y3 === Y1                                           # into the same buffer
            @test Dagger.MP_CONVERSIONS[] == c0 + 2 && Dagger.MP_STALE_REFRESHES[] == s0 + 1
            # Through the wrappers: update -> read at Float64 -> update -> read at Float64
            X16 = rand(Float16, 8, 8); B = rand(8, 8)
            P, Q = Float16.(rand(8, 8) ./ 8), Float16.(rand(8, 8) ./ 8)
            for it in 1:3
                Dagger.mp_gemm_task!('N', 'T', 1.0, P, Q, 1.0, X16, Float16, Float16)
                R = zeros(8, 8)
                Dagger.mp_gemm_task!('N', 'T', 1.0, X16, B, 0.0, R, Float16, Float64, true)
                @test R ≈ Float64.(X16) * B'
            end
            @test Dagger._mp_versions_count() > 0
        finally
            Dagger._mp_versions_clear!()
        end
        @test Dagger._mp_versions_count() == 0
    end

    @testset "I3/I4 under Datadeps, $(hier ? "hierarchical" : "flat")" for hier in (true, false)
        # A Float16 tile updated in place three times, read at Float64 twice
        # after each update. Every read must see the latest update (I4), and
        # every output must be complete when its task returns (I3). The check
        # mode re-converts on every reuse and counts differences.
        # (no remotecall to self: AGENTS.md lesson 27)
        onall(f) = [p == myid() ? f() : remotecall_fetch(f, p) for p in procs()]
        setcheck(v) = onall(() -> (Dagger.MP_VERSION_CHECK[] = v; nothing))
        mism() = sum(onall(() -> Dagger.MP_VERSION_MISMATCHES[]))
        nb = 32
        X0 = rand(MersenneTwister(7), Float16, 2nb, 2nb)
        P = Float16.(rand(MersenneTwister(8), 2nb, 2nb) ./ nb)
        Q = Float16.(rand(MersenneTwister(9), 2nb, 2nb) ./ nb)
        Bm = rand(MersenneTwister(10), 2nb, 2nb)
        DX, DP, DQ, DB = (distribute(M, Blocks(nb, nb)) for M in (X0, P, Q, Bm))
        R = [[zeros(Blocks(nb, nb), Float64, 2nb, 2nb) for _ in 1:3] for _ in 1:2]
        m0 = mism()
        setcheck(true)
        try
            Base.ScopedValues.with(Dagger.DATADEPS_HIERARCHICAL => hier) do
                Dagger.spawn_datadeps() do
                    for it in 1:3, t in eachindex(DX.chunks)
                        Dagger.@spawn Dagger.mp_gemm_task!('N', 'T', 1.0, In(DP.chunks[t]), In(DQ.chunks[t]), 1.0,
                                                           InOut(DX.chunks[t]), Float16, Float16)
                        for r in 1:2
                            Dagger.@spawn Dagger.mp_gemm_task!('N', 'T', 1.0, In(DX.chunks[t]), In(DB.chunks[t]), 0.0,
                                                               Out(R[r][it].chunks[t]), Float16, Float64, true)
                        end
                    end
                end
            end
        finally
            setcheck(false)
        end
        @test mism() == m0
        Dagger._mp_versions_clear_everywhere!()
        # Host replay of the same sequence
        Xh = [copy(X0[(i-1)*nb+1:i*nb, (j-1)*nb+1:j*nb]) for i in 1:2, j in 1:2]
        tileof(M, t) = (c = CartesianIndices((2, 2))[t]; M[(c[1]-1)*nb+1:c[1]*nb, (c[2]-1)*nb+1:c[2]*nb])
        for it in 1:3, t in 1:4
            c = CartesianIndices((2, 2))[t]
            Dagger.mp_gemm_task!('N', 'T', 1.0, tileof(P, t), tileof(Q, t), 1.0, Xh[c], Float16, Float16)
            ref = Float64.(Xh[c]) * tileof(Bm, t)'
            for r in 1:2
                @test tileof(collect(R[r][it]), t) ≈ ref
            end
        end
    end

    @testset "buffer pool" begin
        like = zeros(Float64, 4, 4)
        a = Dagger.mp_acquire(Float32, like); b = Dagger.mp_acquire(Float32, like)
        @test a !== b && size(a) == (4, 4) && eltype(a) == Float32
        @test Dagger.mp_pool_is_inuse(a)
        Dagger.mp_release!(a)
        @test !Dagger.mp_pool_is_inuse(a)
        @test_throws ErrorException Dagger.mp_release!(a)       # released twice
        c = Dagger.mp_acquire(Float32, like)
        @test c === a                                            # reused
        d = Dagger.mp_acquire(Float32, like)
        @test d !== b && d !== c                                 # in-use buffers are never handed out
        foreach(Dagger.mp_release!, (b, c, d))
        try
            Dagger.MP_POOL_WATERMARK_OVERRIDE[] = 2 * 16 * 4     # two 4x4 Float32 buffers
            s0 = Dagger.MP_POOL_SHRINKS[]
            xs = [Dagger.mp_acquire(Float32, like) for _ in 1:4]
            foreach(Dagger.mp_release!, xs)
            @test Dagger.mp_pool_stats().idle[Dagger.memory_space(like)] <= 2 * 16 * 4
            @test Dagger.MP_POOL_SHRINKS[] > s0
        finally
            Dagger.MP_POOL_WATERMARK_OVERRIDE[] = -1
        end
        # The host watermark follows the job's cgroup limit, not the node's memory
        @test Dagger._mp_host_free() <= Sys.free_memory()
    end

    @testset "I5 (host): no pool buffer outlives its call" begin
        # (no remotecall to self: AGENTS.md lesson 27)
        onall(f) = [p == myid() ? f() : remotecall_fetch(f, p) for p in procs()]
        ninuse() = onall(() -> Dagger.mp_pool_stats().ninuse)
        idle() = onall(() -> sum(values(Dagger.mp_pool_stats().idle); init=0))
        n0 = ninuse()
        r0 = Dagger.MP_POOL_REUSES[]
        C0, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6)
        # No free buffer is kept after a call (else the free set ratchets up
        # across calls)...
        @test all(iszero, idle())
        for _ in 1:4
            C, _ = Dagger.cholesky_mp!(copy(DA); accuracy=1e-6)
            @test host_L(C) == host_L(C0)
            @test all(iszero, idle())
        end
        # ...but free buffers are reused within a call (one process: the
        # scratch conversions of later tasks reuse earlier tasks' buffers)
        length(procs()) == 1 && @test Dagger.MP_POOL_REUSES[] > r0
        Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, shadow_cache=true)
        Dagger.cholesky_mp!(copy(DA); accuracy=1e-6, recheck_on_factor=true)
        Dagger.gemm_mp!(zeros(Blocks(bs, bs), Float64, n, n), DA, DA; accuracy=1e-6)
        @test ninuse() == n0
        @test all(iszero, idle())
        # Every acquisition of each type was matched by a release
        st = Dagger.mp_pool_stats_by_type()
        @test all(s -> s.acquired - s.released == s.inuse, values(st))
    end

    @testset "pool leak check" begin
        like = zeros(Float32, 2, 2)
        local leaked
        @test_throws ErrorException Dagger._mp_pool_balanced() do
            leaked = Dagger.mp_acquire(Float32, like)
            nothing
        end
        @test Dagger.mp_pool_is_inuse(leaked)
        Dagger.mp_release!(leaked)
        @test Dagger._mp_pool_balanced(() -> (Dagger.mp_release!(Dagger.mp_acquire(Float32, like)); 7)) == 7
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

    # A negative trace reaches `potrf` like any other non-SPD input, on every
    # path, with the column the Float64 factorization fails at
    @testset "negative trace is a PosDefException ($kw)" for kw in
            ((;), (; criterion=:product), (; recheck_on_factor=true))
        B = copy(A)
        B[200, 200] = -1e6
        err = try
            Dagger.cholesky_mp!(distribute(B, Blocks(bs, bs)); accuracy=1e-6, kw...)
            nothing
        catch e
            e
        end
        @test err isa PosDefException && err.info == 200
    end

    # A failed factorization still returns its shadows to the pool: before
    # the fix, each non-SPD call left its shadows in use for the life of the
    # process
    @testset "non-SPD input leaves the pool balanced ($kw)" for kw in
            ((;), (; criterion=:product), (; recheck_on_factor=true), (; shadow_cache=true))
        # Indefinite through a symmetric off-diagonal pair, so the trace stays
        # positive and tiles are demoted before `potrf` fails
        B = copy(A)
        B[200, 201] = B[201, 200] = 1e6
        before = Dagger._mp_pool_ninuse_everywhere()
        err = try
            Dagger.cholesky_mp!(distribute(B, Blocks(bs, bs)); accuracy=1e-4, kw...)
            nothing
        catch e
            e
        end
        @test err isa PosDefException
        @test Dagger._mp_pool_ninuse_everywhere() == before
    end
end
