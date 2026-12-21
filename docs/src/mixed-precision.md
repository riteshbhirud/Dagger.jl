# Mixed-Precision Tile Algorithms

In a tiled matrix whose entries decay away from the diagonal (covariance
matrices, kernel matrices, discretized integral operators), most tiles are
small relative to the whole matrix. Rounding such a tile to a lower precision
changes the result by much less than its own size, so it can be stored, moved
between devices and multiplied in `Float32`, `Float16` or `BFloat16` while the
result keeps a chosen accuracy. Dagger provides two such algorithms on
`DArray`s:

- [`Dagger.cholesky_mp!`](@ref): Cholesky factorization whose trailing
  updates read small factored tiles in reduced precision.
- [`Dagger.gemm_mp!`](@ref): `C = A * B` whose products read small tiles of
  `A` and `B` in reduced precision.

Both pick a precision per tile from its Frobenius norm, convert each demoted
tile once, where it lives, and from then on read it only in that precision, so
less data moves between memory spaces and the products of demoted tiles run in
lower-precision kernels (on CUDA, 16-bit tiles use tensor-core `gemmEx` with
Float32 accumulation). Everything they write is `Float64`.

## Usage

```julia
using Dagger, LinearAlgebra

# An SPD kernel matrix whose off-diagonal tiles decay
x = sort(rand(4096))
A = [exp(-(x[i] - x[j])^2 / 0.01) for i in 1:4096, j in 1:4096]
A[diagind(A)] .+= 0.1

DA = distribute(A, Blocks(512, 512))
C, pmap, info = Dagger.cholesky_mp!(copy(DA); accuracy=1e-8)

L = tril(collect(C.factors))
norm(A - L * L') / norm(A)   # the target is 1e-8
pmap                         # the precision each tile was stored in

# Mixed-precision product, accumulated in Float64
DB = distribute(A, Blocks(512, 512))
DC = zeros(Blocks(512, 512), Float64, 4096, 4096)
Dagger.gemm_mp!(DC, DA, DB; accuracy=1e-8)
```

On GPUs, create the `DArray`s inside a GPU scope (see [GPU Support](@ref)); the
kernels then run on the device that holds each tile.

## Choosing precisions

`accuracy` is the target relative error: `‖A - LLᵀ‖_F / ‖A‖_F` for Cholesky,
and about `‖AB - C‖_F / (‖A‖_F ‖B‖_F)` for GEMM. The `lattice` keyword lists the
precisions a tile may be stored in: any of `Float64`, `Float32`,
[`Dagger.TF32`](@ref), `Float16` and `Core.BFloat16` (Julia 1.11 and newer).
The default is `(Float64, Float32, Float16)`, and
`(Float64, Core.BFloat16, Float16)` on CUDA devices of compute capability 8.0
and newer. Each tile gets the lowest precision in the lattice that its
criterion admits, and diagonal tiles of the Cholesky factorization are always
`Float64`.

With `NT` tiles per side, `bs` the tile size and `u = eps/2`, the criteria
are (`cholesky_mp!`'s `criterion` keyword):

| criterion | admits precision `T` for tile `(m, k)` when |
|-----------|---------------------------------------------|
| `:storage` (default) | `‖A_mk‖_F < accuracy · ‖A‖_F / (NT · eps(T))` |
| `:product` | `min(‖L_mk‖_F, (u_T + sqrt(bs) · u_C(T)) · ‖L_mk‖_F + η(T) · bs) · sqrt(tr(A)) < accuracy · ‖A‖_F / NT` |

`:storage` bounds the error of storing each tile once ([`Dagger.precision_map`](@ref)
also checks that the tile fits the type's range and does not underflow). It
does not count the rounding of the products themselves, which grows with the
tile size and is most of the residual for large `Float32` tiles. `:product`
also counts that rounding, in the compute precision `u_C(T)` of the tile's
products (Float32 for `Float32` and 16-bit tiles), and is tested on each
factored tile after its `trsm`. `recheck_on_factor=true` applies the
`:storage` rule to the factored tile as well. Both tests on factored tiles
include the underflow term of `precision_map`, `η(T)`, the smallest subnormal
of `T`: tiles of `L` far from the diagonal can sit below a 16-bit type's normal
range, where rounding has an absolute rather than a relative error. `gemm_mp!` uses the
`:storage` rule on each operand with half the budget.

The criteria are sufficient conditions under a first-order error model, not a
guaranteed bound. What is guaranteed is that when nothing is demoted, the
result is bit-identical to Dagger's `Float64` algorithm on the same
processors, and that a matrix that is not positive definite raises
`PosDefException` with the failing column of the whole matrix.

## Limitations

- **One input element type.** `A` (and `B`, `C` for GEMM) must be
  `DArray{Float64,2}`.
- **Dense, square tiles.** Tiles are dense arrays. `cholesky_mp!` factors
  with square tiles (it retiles a non-square tiling, like `cholesky`), and
  only the lower factor. The matrix size need not be a multiple of the tile
  size.
- **ROCm is experimental.** AMD GPUs take a rocBLAS `gemm_ex` path for 16-bit
  tiles that has not been run on AMD hardware. CUDA and the CPU are tested.
- **No Datadeps-level version tracking.** The per-tile precision copies kept
  with `shadow_cache=true` are tracked by the mixed-precision code, which
  treats a write through its own kernels and a copy by Datadeps' `move!` as a
  write. Datadeps itself does not know about them, so a tile written by any
  other task while such a copy exists leaves the copy stale. Copies made by
  MPIExt are not reported, so `shadow_cache=true` is not supported with MPI.
- **One call at a time.** Each call checks, when it returns, that every
  temporary buffer it took from its pool was released, on every process;
  concurrent mixed-precision calls would see each other's buffers.

## API

```@docs
Dagger.cholesky_mp!
Dagger.gemm_mp!
Dagger.precision_map
Dagger.tile_frobenius_norms
Dagger.TF32
```
