# Does cuBLAS accept 16-bit A/B with a Float64 C in cublasGemmEx? That would
# let the mixed-precision gemm accumulate straight into the Float64 tile,
# removing the Float32 product buffer and the accumulate-and-cast pass.
#
# Calls the raw cublasGemmEx (CUDA.jl's gemmEx! refuses type combinations it
# does not know about before reaching cuBLAS) for each combination, and checks
# any that run against a Float64 reference.
#
#   julia --project=<env with CUDA + BFloat16s> benchmark/gemmex_f64_output_probe.jl
using CUDA, CUDA.CUBLAS, BFloat16s, LinearAlgebra, Printf

const n = 2048
dt(T) = convert(CUBLAS.cudaDataType, T)

function probe(TA, TC, compute)
    A = CuArray(TA.(randn(Float32, n, n)))
    B = CuArray(TA.(randn(Float32, n, n)))
    C = CuArray(TC.(randn(n, n)))
    C0 = Array{Float64}(Array(C))
    Ts = compute in (CUBLAS.CUBLAS_COMPUTE_64F, CUBLAS.CUBLAS_COMPUTE_64F_PEDANTIC) ? Float64 : Float32
    alpha, beta = Ref{Ts}(-1), Ref{Ts}(1)
    status = try
        CUBLAS.cublasGemmEx(CUBLAS.handle(), CUBLAS.CUBLAS_OP_N, CUBLAS.CUBLAS_OP_T, n, n, n,
                            alpha, A, dt(TA), n, B, dt(TA), n, beta, C, dt(TC), n,
                            compute, CUBLAS.CUBLAS_GEMM_DEFAULT)
        CUDA.synchronize()
        "ok"
    catch err
        err isa CUBLAS.CUBLASError ? string(err.code) : rethrow()
    end
    relerr = NaN
    if status == "ok"
        ref = C0 .- Float64.(Array(A)) * transpose(Float64.(Array(B)))
        relerr = norm(Float64.(Array(C)) .- ref) / norm(ref)
    end
    @printf("A,B=%-9s C=%-8s compute=%-28s -> %-32s rel err %s\n", TA, TC, compute, status,
            isnan(relerr) ? "—" : @sprintf("%.2e", relerr))
    return status
end

println(CUDA.name(CUDA.device()), ", CUDA.jl ", pkgversion(CUDA), ", cuBLAS ", CUBLAS.version())
for TA in (Float16, BFloat16)
    probe(TA, Float64, CUBLAS.CUBLAS_COMPUTE_64F)
    probe(TA, Float64, CUBLAS.CUBLAS_COMPUTE_64F_PEDANTIC)
    probe(TA, Float64, CUBLAS.CUBLAS_COMPUTE_32F)
    probe(TA, Float32, CUBLAS.CUBLAS_COMPUTE_32F)   # the current path, as a control
end
probe(Float32, Float64, CUBLAS.CUBLAS_COMPUTE_64F)
probe(Float32, Float64, CUBLAS.CUBLAS_COMPUTE_32F)
