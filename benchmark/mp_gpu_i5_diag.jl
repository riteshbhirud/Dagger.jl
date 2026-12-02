# I5 diagnosis on one GPU (the CUDA test's I5 failed at b6342cd5: used memory
# grew 137 MiB over 20 calls, and the pool had 28 buffers in use after them).
#
#   julia -t <n> --project=<GPU env> benchmark/mp_gpu_i5_diag.jl
#
# 1. Which step of cholesky_mp_gpu.jl leaves pool buffers in use: the pool's
#    in-use count by type after each step that precedes I5 in that file.
# 2. Device memory over 20 calls, the I5 test's problem (n=4096, tile 512,
#    the test's lattice), for Dagger's Float64 `LinearAlgebra._chol!(D, LowerTriangular)` (control) and
#    `cholesky_mp!`. Per call: CUDA's live bytes (`memory_stats().live`) and
#    `used_memory()`, each measured right after GC (what the test does) and
#    again after MemPool's release queue has had time to drain (AGENTS.md
#    lesson 77), plus MemPool's datastore size.
using Dagger, LinearAlgebra, Random, Printf, CUDA
const MemPool = Dagger.MemPool
CUDA.functional() || error("CUDA not functional")
println("host=$(gethostname()) ", CUDA.name(CUDA.device()), " Dagger=", pathof(Dagger))
const MP_BF16 = isdefined(Core, :BFloat16) ? (Core.BFloat16,) : ()
const gscope = Dagger.scope(worker=1, cuda_gpu=1)
const lattice = (Float64, Float32, Dagger.TF32, MP_BF16..., Float16)

function gpu_mp_kernel_spd(n; l=0.1, shift=0.1)
    x = sort(rand(MersenneTwister(1234), n))
    A = [exp(-(x[i] - x[j])^2 / l^2) for i in 1:n, j in 1:n]
    A[diagind(A)] .+= shift
    return A
end
mkD(A, bs) = Dagger.with_options(; scope=gscope) do
    D = zeros(Blocks(bs, bs), Float64, size(A)...)
    copyto!(D, distribute(A, Blocks(bs, bs)))
    D
end
memstats() = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.memory_stats() : CUDA.memory_stats()
live() = memstats().live
ndatastore() = length(MemPool.datastore)   # read without the lock: a diagnostic count
inuse() = (s = Dagger.mp_pool_stats(); s.ninuse)
inuse_types() = join(("$(nameof(T))$(join(d, 'x')):$(s.inuse)" for ((T, d), s) in
                      Dagger.mp_pool_stats_by_type() if s.inuse > 0), " ")
step(name) = @printf("%-44s pool in use %3d  %s\n", name, inuse(), inuse_types())

println("\n== 1. pool buffers in use after each step before I5")
step("start")
for (n, bs) in ((2048, 256), (4096, 512)), acc in (1e-4, 1e-6, 1e-8)
    A = gpu_mp_kernel_spd(n)
    Dagger.with_options(() -> Dagger.cholesky_mp!(mkD(A, bs); accuracy=acc, lattice); scope=gscope)
    step("device cholesky_mp! n=$n bs=$bs acc=$acc")
    Dagger.cholesky_mp!(distribute(A, Blocks(bs, bs)); accuracy=acc, lattice)
    step("host cholesky_mp!   n=$n bs=$bs acc=$acc")
end
let A = gpu_mp_kernel_spd(2048)
    Dagger.with_options(() -> LinearAlgebra._chol!(mkD(A, 256), LowerTriangular); scope=gscope)
    step("I1: _chol! Lower")
    Dagger.with_options(() -> Dagger.cholesky_mp!(mkD(A, 256); accuracy=1e-300); scope=gscope)
    step("I1: cholesky_mp! accuracy=1e-300")
end
let pairs = Any[(Float16, Float16), (Float32, Float16)]
    isempty(MP_BF16) || push!(pairs, (Float16, MP_BF16[1]), (MP_BF16[1], MP_BF16[1]))
    for (Ta, Tb) in pairs, TC in (Float64, Float32)
        A = CUDA.CuArray(Ta.(rand(Float32, 64, 32))); B = CUDA.CuArray(Tb.(rand(Float32, 48, 32)))
        C = CUDA.CuArray(rand(TC, 64, 48))
        Dagger.mp_gemm_task!('N', 'T', -one(TC), A, B, one(TC), C, Ta, Tb)
        step("I3: mp_gemm_task! $Ta x $Tb -> $TC")
    end
end

println("\n== 2. device memory over 20 calls, n=4096 tile 512")
function settle_fast()
    GC.gc(true); CUDA.synchronize(); CUDA.reclaim()
    return (live(), CUDA.used_memory())
end
# One GC.gc(true) and CUDA.reclaim() after the call, nothing else (no sleeps):
# what stays allocated after it is either a retained object or a release
# MemPool has queued; settle_slow() tells those two apart. `live` (CUDA.jl's
# own count) and `used_memory` (CUDA's pool, USED_MEM_CURRENT) are allocated
# bytes; `cached_memory` (RESERVED_MEM_CURRENT) is what the pool holds from
# the driver, free or not.
reserved() = CUDA.cached_memory()
devused() = CUDA.total_memory() - CUDA.free_memory()
function settle_slow()
    for _ in 1:5
        GC.gc(true); sleep(1)
    end
    CUDA.synchronize(); CUDA.reclaim()
    return (live(), CUDA.used_memory())
end
MiB(x) = x / 2^20
function series(name, f; calls=20)
    A = gpu_mp_kernel_spd(4096)
    f(mkD(A, 512)); settle_slow()
    l0, u0 = settle_slow(); d0 = ndatastore(); r0 = reserved(); v0 = devused()
    try CUDA.pool_status() catch err; println("pool_status: ", typeof(err)) end; println()
    @printf("%s: before live=%.1f MiB used=%.1f MiB datastore=%d\n", name, MiB(l0), MiB(u0), d0)
    for c in 1:calls
        f(mkD(A, 512))
        lf, uf = settle_fast(); rf = reserved()
        ls, us = settle_slow()
        @printf("%s alloc call %2d  after gc+reclaim: allocated %+8.1f reserved %+8.1f   settled: allocated %+8.1f reserved %+8.1f reserved-but-free %7.1f device-used %+8.1f MiB\n",
                name, c, MiB(uf - u0), MiB(rf - r0), MiB(us - u0), MiB(reserved() - r0), MiB(reserved() - us), MiB(devused() - v0))
        @printf("%s call %2d  fast: live %+8.1f used %+8.1f   slow: live %+8.1f used %+8.1f MiB   datastore %+d   pool in use %d\n",
                name, c, MiB(lf - l0), MiB(uf - u0), MiB(ls - l0), MiB(us - u0), ndatastore() - d0, inuse())
    end
    sleep(30)
    ls, us = settle_slow()
    try CUDA.pool_status() catch err; println("pool_status: ", typeof(err)) end; println()
    @printf("%s after 30 s more: live %+.1f used %+.1f MiB datastore %+d\n", name, MiB(ls - l0), MiB(us - u0), ndatastore() - d0)
end
const SERIES = get(ENV, "DAGGER_I5_SERIES", "float64,mixed")
const NCALLS = parse(Int, get(ENV, "DAGGER_I5_CALLS", "20"))
occursin("float64", SERIES) && series("float64", D -> Dagger.with_options(() -> LinearAlgebra._chol!(D, LowerTriangular); scope=gscope); calls=NCALLS)
occursin("mixed", SERIES) && series("mixed", D -> Dagger.with_options(() -> Dagger.cholesky_mp!(D; accuracy=1e-6, lattice); scope=gscope); calls=NCALLS)
if haskey(ENV, "DAGGER_I5_SNAPDIR") && get(ENV, "DAGGER_CUDA_TASK_POOL", "0") == "1"
    # What holds the arrays: a heap snapshot after the last call (values redacted)
    try
        @eval using Profile
        f = joinpath(ENV["DAGGER_I5_SNAPDIR"], "heap-$(replace(SERIES, ',' => '-'))-$(getpid()).heapsnapshot")
        Base.invokelatest(Profile.take_heap_snapshot, f; redact_data=true); println("heap snapshot: ", f)
    catch err
        println("heap snapshot failed: ", first(sprint(showerror, err), 300))
    end
end
println("\n== done")
