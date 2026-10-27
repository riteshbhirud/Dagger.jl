#!/bin/bash
# Job A: single-GPU mixed-precision Cholesky against its kernel-only floor.
# Self-contained: runs from a worktree pinned at DAGGER_MP_COMMIT (created if
# missing), builds its environment if missing, writes CSV, markdown and
# figures to <worktree>/benchmark/results/<host>-jobA-<date>/.
#
#   sbatch -p gpu --gres=gpu:h100:1 \
#     --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobA_cholesky.sbatch
#
# Passes (one CSV): lattice f64/f32/tf32/bf16/f16 with every variant; lattice
# f64/f16 with the mixed variants; f64_emulated (cuBLAS FP64 emulation) in its
# own process. Grid from DAGGER_MP_NS / DAGGER_MP_TILES / DAGGER_MP_ACCS
# (':'-separated on the sbatch line), default 16384:32768 / 1024:2048:4096 /
# 1e-4:1e-6:1e-8.
#SBATCH --job-name=dagger_jobA_cholesky
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -euo pipefail

: "${DAGGER_MP_COMMIT:?set DAGGER_MP_COMMIT (git rev-parse HEAD at submit time)}"
SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
SHORT="${DAGGER_MP_COMMIT:0:8}"
WT="$(dirname "$SRC")/Dagger.jl-run-$SHORT"
ENV_DIR="${DAGGER_MP_ENV:-$(dirname "$SRC")/envs/mp_cuda_$SHORT}"
PLOTS_ENV="${DAGGER_MP_PLOTS_ENV:-$(dirname "$SRC")/envs/plots}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
mkdir -p "$SRC/logs"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || true

# Pinned source tree: later edits to the main checkout cannot reach this job
if [ ! -d "$WT" ]; then
    git -C "$SRC" worktree add --detach "$WT" "$DAGGER_MP_COMMIT"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$SRC" rev-parse "$DAGGER_MP_COMMIT")" ] || {
    echo "worktree $WT is not at $DAGGER_MP_COMMIT"; exit 1; }
git -C "$WT" log --oneline -1
OUT_DIR="$WT/benchmark/results/$(hostname -s)-jobA-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
CSV="$OUT_DIR/jobA_cholesky.csv"

if [ ! -f "$ENV_DIR/Manifest.toml" ]; then
    "$JULIA" "$WT/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda
fi

for v in DAGGER_MP_NS DAGGER_MP_TILES DAGGER_MP_ACCS; do
    [ -n "${!v:-}" ] && export "$v=${!v//:/,}"
done
export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL=1
run() { "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$WT/benchmark/jobA_cholesky.jl" "$CSV"; }

# Pass 1: full lattice, every variant
DAGGER_MP_LATTICE=f64,f32,tf32,bf16,f16 DAGGER_MP_VARIANTS=f64,f32,mp,mp_recheck,static run
# Pass 2: Float64 and Float16 only, the largest possible compute win
DAGGER_MP_LATTICE=f64,f16 DAGGER_MP_VARIANTS=mp,mp_recheck,static run
# Pass 3: Float64 with cuBLAS fixed-point FP64 emulation, in its own process
CUBLAS_EMULATION_STRATEGY=eager DAGGER_MP_VARIANTS=f64_emulated run

# Markdown report and figures (CairoMakie env built if missing)
"$JULIA" "$WT/benchmark/jobA_report.jl" "$CSV"
if [ ! -f "$PLOTS_ENV/Manifest.toml" ]; then
    "$JULIA" --project="$PLOTS_ENV" -e 'using Pkg; Pkg.add("CairoMakie")'
fi
"$JULIA" --project="$PLOTS_ENV" "$WT/benchmark/jobA_figures.jl" "$CSV" || echo "figures failed (results are intact)"
echo "results in $OUT_DIR"
date
