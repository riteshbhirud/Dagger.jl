# Review findings 6 and 2 on the Job A matrix (Gaussian kernel, l=0.1, shift
# 0.1, MersenneTwister(1234)), CPU only.
#  2: classify every syrk/gemm product of cholesky_mp! by the precisions it
#     actually computes in (from the same precision maps Job A used).
#  6: factor A in Float64, round each demoted L tile to its planned type, and
#     evaluate the first-order backward-error bound 2*||E||_F*||L||_F/||A||_F
#     (E = L-tile storage errors) against the accuracy target.
using Dagger, LinearAlgebra, Random, Printf, BFloat16s
BLAS.set_num_threads(Threads.nthreads())
const FULL = (Float64, Float32, Dagger.TF32, BFloat16, Float16)
const F16 = (Float64, Float16)
kmat(n) = (x = sort(rand(MersenneTwister(1234), n)); A = Matrix{Float64}(undef, n, n);
           Threads.@threads for j in 1:n; for i in 1:n; A[i, j] = exp(-(x[i]-x[j])^2/0.01); end; end;
           A[diagind(A)] .+= 0.1; A)
tilenorms(A, bs) = (nt = size(A, 1) ÷ bs; [norm(view(A, (i-1)*bs+1:i*bs, (j-1)*bs+1:j*bs)) for i in 1:nt, j in 1:nt])
st(T) = Dagger._mp_storage(T)
key(T) = Dagger._mp_key(T)

# Finding 2: what each product computes in
function classify(pmap)
    nt = size(pmap, 1); T = Float64
    planned(m, k) = m > k ? pmap[m, k] : T
    c = Dict{Symbol,Int}(:all_f64 => 0, :f64_partner => 0, :same_low => 0, :mixed_low_in_f64 => 0)
    used_low = Set{Tuple{Int,Int}}()
    for k in 1:nt, n in k+1:nt
        pn = planned(n, k)
        pn === T ? (c[:all_f64] += 1) : (c[:same_low] += 1; push!(used_low, (n, k)))      # syrk
        for m in n+1:nt
            pm = planned(m, k)
            if pm === T && pn === T; c[:all_f64] += 1
            elseif pm === T || pn === T; c[:f64_partner] += 1
            elseif pm === pn; c[:same_low] += 1; push!(used_low, (m, k), (n, k))
            else c[:mixed_low_in_f64] += 1
                # the higher one's shadow is read, cast up to Float64
                push!(used_low, key(pm) <= key(pn) ? (m, k) : (n, k))
            end
        end
    end
    demoted = [(m, k) for k in 1:nt for m in k+1:nt if pmap[m, k] !== T]
    never = count(mk -> !(mk in used_low), demoted)
    return c, length(demoted), never
end

println("FINDING 2: products by the precision they run in (Job A maps)")
for n in (16384, 32768)
    A = kmat(n); gn = norm(A)
    for bs in (1024, 2048, 4096), (lname, lat) in (("full", FULL), ("f64+f16", F16)), acc in (1e-4, 1e-6, 1e-8)
        p = Dagger.precision_map(tilenorms(A, bs), gn, acc; lattice=lat)
        c, nd, never = classify(p)
        tot = sum(values(c))
        @printf("n=%d tile=%d %-7s acc=%.0e | products %d: all-f64 %d, f64-partner %d, same-low %d, mixed-low-run-in-F64 %d (%.0f%% of products with two demoted inputs) | demoted tiles %d, never used at low precision %d\n",
                n, bs, lname, acc, tot, c[:all_f64], c[:f64_partner], c[:same_low], c[:mixed_low_in_f64],
                100 * c[:mixed_low_in_f64] / max(1, c[:same_low] + c[:mixed_low_in_f64]), nd, never)
    end
    A = nothing; GC.gc()
end

println("\nFINDING 6: first-order bound from the L-tile storage error, n=32768")
n = 32768
A = kmat(n); gn = norm(A); trA = tr(A)
norms = Dict(bs => tilenorms(A, bs) for bs in (1024, 2048, 4096))
cholesky!(Hermitian(A, :L)); L = A; A = nothing   # in place: L in the lower triangle
nL = sqrt(trA)
@printf("||A||_F = %.4e, tr(A) = %.4e, ||L||_F = sqrt(tr A) = %.4e, tr(A)/||A||_F = %.2f\n", gn, trA, nL, trA / gn)
for bs in (1024, 2048, 4096), (lname, lat) in (("full", FULL), ("f64+f16", F16)), acc in (1e-4, 1e-6, 1e-8)
    nt = n ÷ bs
    p = Dagger.precision_map(norms[bs], gn, acc; lattice=lat)
    E2 = 0.0; ratio = 0.0; nd = 0; ok_fixed = 0
    for k in 1:nt, m in k+1:nt
        T = p[m, k]; T === Float64 && continue
        Lmk = view(L, (m-1)*bs+1:m*bs, (k-1)*bs+1:k*bs)
        R = st(T).(Lmk)
        T === Dagger.TF32 && (R = Dagger._mp_tf32_round.(R))
        e = norm(Float64.(R) .- Lmk)
        E2 += e^2; nd += 1
        ratio = max(ratio, norm(Lmk) / norms[bs][m, k])
        # corrected per-tile rule (unit roundoff u = eps/2, N_d < NT^2/2)
        norm(Lmk) < sqrt(2) * acc * gn / (nt * Dagger._mp_eps(T) * nL) && (ok_fixed += 1)
    end
    B = 2 * sqrt(E2) * nL / gn
    @printf("tile=%d %-7s acc=%.0e: demoted %3d, max ||L_mk||/||A_mk|| %.2f, bound/acc %.3g, tiles kept by the corrected rule %d\n",
            bs, lname, acc, nd, ratio, B / acc, ok_fixed)
end
