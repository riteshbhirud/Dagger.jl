# Create a Julia environment for the mixed-precision Cholesky benchmarks,
# non-interactively.
#
#   julia benchmark/mp_env_setup.jl <env_dir> <cpu|cuda|rocm>
#
# The GPU backend is added before Dagger is dev'd, so shared dependencies
# (LLVM, Atomix, GPUArraysCore) resolve together in one step (AGENTS.md
# lesson 91). ROCm also gets the external AMD LLVM backend, which must be
# loaded before kernels compile (lesson 98).
using Pkg

length(ARGS) == 2 || error("usage: julia benchmark/mp_env_setup.jl <env_dir> <cpu|cuda|rocm>")
env_dir, device = abspath(ARGS[1]), lowercase(ARGS[2])
device in ("cpu", "cuda", "rocm") || error("device must be cpu, cuda or rocm, got $device")
repo = dirname(@__DIR__)

mkpath(env_dir)
Pkg.activate(env_dir)
pkgs = ["BFloat16s", "Distributed", "Random", "Printf", "Statistics", "LinearAlgebra", "Test", "Dates"]
device == "cuda" && push!(pkgs, "CUDA")
device == "rocm" && append!(pkgs, ["AMDGPU", "AMDGPU_LLVM_Backend_jll"])
Pkg.add(pkgs)
Pkg.develop([PackageSpec(path=repo), PackageSpec(path=joinpath(repo, "lib", "TimespanLogging"))])
Pkg.instantiate()
Pkg.precompile()

# Smoke check: the backend sees a device
if device == "cuda"
    @eval using CUDA
    CUDA.functional() || error("CUDA.jl is installed but not functional on this node")
    println("CUDA.jl ", pkgversion(CUDA), ": ", CUDA.ndevices(), " device(s), ", CUDA.name(CUDA.device()))
elseif device == "rocm"
    @eval using AMDGPU_LLVM_Backend_jll, AMDGPU
    AMDGPU.functional() || error("AMDGPU.jl is installed but not functional on this node")
    println("AMDGPU.jl ", pkgversion(AMDGPU), ": ", length(AMDGPU.devices()), " device(s)")
end
@eval using Dagger
println("Dagger ", pkgversion(Dagger), " from ", pathof(Dagger))
println("environment ready: ", env_dir)
