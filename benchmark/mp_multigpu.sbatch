#!/bin/bash
# Multi-GPU mixed-precision Cholesky with Datadeps transfer accounting
# (benchmark/mp_multigpu.jl), on every GPU of the allocation.
#   sbatch -p gpu-preempt --gres=gpu:a100:4 benchmark/mp_multigpu.sbatch     # Unity, 4x A100
#SBATCH --job-name=dagger_mp_multigpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
set -euo pipefail

REPO="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
ENV_DIR="${DAGGER_MP_ENV:-$REPO/../envs/mp_cuda}"
OUT_DIR="${DAGGER_MP_OUT:-$REPO/benchmark/results/$(hostname -s)-multigpu-$(date +%Y%m%d-%H%M%S)}"
THREADS="${DAGGER_MP_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
mkdir -p logs "$OUT_DIR"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || true
nvidia-smi topo -m || true
git -C "$REPO" log --oneline -1 || true
[ -f "$ENV_DIR/Manifest.toml" ] || "$JULIA" "$REPO/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda

# List variables use ':' between items on the sbatch command line, because
# `sbatch --export` splits on commas; translate them back for the harness.
for v in DAGGER_MP_NS DAGGER_MP_TILES DAGGER_MP_ACCS DAGGER_MP_VARIANTS DAGGER_MP_LATTICE; do
    [ -n "${!v:-}" ] && export "$v=${!v//:/,}"
done
export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL="${DAGGER_CUDA_TASK_POOL:-1}"
# n=16384 and 32768, tiles 1024 and 2048; residual computed per row for
# n <= 16384 and once per (tile, variant) for 32768, outside all timings
export DAGGER_MP_NS="${DAGGER_MP_NS:-16384,32768}" DAGGER_MP_TILES="${DAGGER_MP_TILES:-1024,2048}"
export DAGGER_MP_VARIANTS="${DAGGER_MP_VARIANTS:-f64,mp,mp_cbt,mp_recheck,static}"

"$JULIA" -t "$THREADS" --project="$ENV_DIR" "$REPO/benchmark/mp_multigpu.jl" "$OUT_DIR/mp_multigpu.csv"
echo "results in $OUT_DIR"
date
