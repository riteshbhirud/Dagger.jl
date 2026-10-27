# Which lattice entry causes the 1e-8 misses? Same matrix family as Job A, NT=8.
using Dagger, LinearAlgebra, Random, Printf, BFloat16s
BLAS.set_num_threads(1)
kmat(n) = (x = sort(rand(MersenneTwister(1234), n)); A = [exp(-(x[i]-x[j])^2/0.01) for i in 1:n, j in 1:n]; A[diagind(A)] .+= 0.1; A)
for n in (8192, 16384)
    A = kmat(n); bs = n ÷ 8
    for (name, lat) in (("F64+F32", (Float64, Float32)), ("F64+BF16", (Float64, BFloat16)), ("F64+F16", (Float64, Float16)),
                        ("full", (Float64, Float32, Dagger.TF32, BFloat16, Float16)))
        C, p = Dagger.cholesky_mp!(distribute(A, Blocks(bs, bs)); accuracy=1e-8, lattice=lat)
        L = tril(collect(C.factors)); BLAS.set_num_threads(Threads.nthreads())
        r = norm(A - L * L') / norm(A); BLAS.set_num_threads(1)
        h = join(["$(nameof(T))=$(count(p[i, j] === T for j in 1:8 for i in j+1:8))" for T in lat if T !== Float64], " ")
        @printf("n=%d tile=%d %-9s acc=1e-8: residual/acc %.3g  (%s)\n", n, bs, name, r / 1e-8, h); flush(stdout)
    end
end
