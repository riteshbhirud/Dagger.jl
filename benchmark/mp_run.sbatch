#!/bin/bash
# Unattended mixed-precision Cholesky benchmark on one GPU (or CPU).
# Device and grid come from the environment; see benchmark/README-mp.md.
# Set partition/GPU flags on the sbatch command line, e.g.
#   sbatch -p <partition> --gpus=1 --export=ALL,DAGGER_MP_DEVICE=cuda benchmark/mp_run.sbatch
#SBATCH --job-name=dagger_mp_cholesky
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
set -euo pipefail

: "${DAGGER_MP_DEVICE:?set DAGGER_MP_DEVICE to cuda, rocm or cpu}"
REPO="${DAGGER_MP_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# sbatch copies the script elsewhere; prefer the submit directory's repo
[ -f "$REPO/benchmark/mp_cholesky.jl" ] || REPO="${SLURM_SUBMIT_DIR:-$PWD}"
JULIA="${DAGGER_MP_JULIA:-julia}"
ENV_DIR="${DAGGER_MP_ENV:-$REPO/../envs/mp_$DAGGER_MP_DEVICE}"
OUT_DIR="${DAGGER_MP_OUT:-$REPO/benchmark/results/$(hostname -s)-$DAGGER_MP_DEVICE-$(date +%Y%m%d-%H%M%S)}"
THREADS="${DAGGER_MP_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
mkdir -p logs "$OUT_DIR"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
[ "$DAGGER_MP_DEVICE" = cuda ] && { nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || true; }
[ "$DAGGER_MP_DEVICE" = rocm ] && { rocm-smi --showproductname || true; }
git -C "$REPO" log --oneline -1 || true

# One-time environment setup (no-op if the env already exists)
if [ ! -f "$ENV_DIR/Manifest.toml" ]; then
    "$JULIA" "$REPO/benchmark/mp_env_setup.jl" "$ENV_DIR" "$DAGGER_MP_DEVICE"
fi

# List variables use ':' between items on the sbatch command line, because
# `sbatch --export` splits on commas; translate them back for the harness.
for v in DAGGER_MP_NS DAGGER_MP_TILES DAGGER_MP_ACCS DAGGER_MP_VARIANTS DAGGER_MP_LATTICE; do
    [ -n "${!v:-}" ] && export "$v=${!v//:/,}"
done
export JULIA_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Kernels on long-lived per-device tasks (CUDA); default on for GPU runs.
export DAGGER_CUDA_TASK_POOL="${DAGGER_CUDA_TASK_POOL:-1}"

"$JULIA" -t "$THREADS" --project="$ENV_DIR" "$REPO/benchmark/mp_cholesky.jl" "$OUT_DIR/mp_cholesky.csv"
echo "results in $OUT_DIR"
date
