#!/bin/bash
# Job A2: Job A's mixed rows rerun after the review fixes: default GPU lattice
# (Float64, BFloat16, Float16; BFloat16 x Float16 pairs at Float16), both
# criteria (mp = :storage, mp_product = :product), Float64 baseline, floors.
# Self-contained: runs from a worktree pinned at DAGGER_MP_COMMIT (created if
# missing), builds its environment if missing, writes CSV, markdown and
# figures to <worktree>/benchmark/results/<host>-jobA-<date>/.
#
#   sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
#     --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobA2_cholesky.sbatch
#
# Grid: n=32768, tiles 2048 and 4096, accuracy 1e-4/1e-6/1e-8 (override with
# DAGGER_MP_NS / DAGGER_MP_TILES / DAGGER_MP_ACCS, ':'-separated). A smoke run
# at n=4096 goes first and stops the job if any variant fails.
#SBATCH --job-name=dagger_jobA2_cholesky
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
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
OUT_DIR="$WT/benchmark/results/$(hostname -s)-jobA2-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
CSV="$OUT_DIR/jobA2_cholesky.csv"

if [ ! -f "$ENV_DIR/Manifest.toml" ]; then
    "$JULIA" "$WT/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda
fi

for v in DAGGER_MP_NS DAGGER_MP_TILES DAGGER_MP_ACCS; do
    [ -n "${!v:-}" ] && export "$v=${!v//:/,}"
done
export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL=1
run() { "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$WT/benchmark/jobA_cholesky.jl" "$CSV"; }

export DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_VARIANTS=f64,mp,mp_product
# Smoke run: every variant at a small size, into its own CSV
SMOKE="$OUT_DIR/smoke.csv"
DAGGER_MP_NS=4096 DAGGER_MP_TILES=1024 DAGGER_MP_ACCS=1e-6 DAGGER_MP_REPS=1 DAGGER_MP_PROFILE=0 \
    "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$WT/benchmark/jobA_cholesky.jl" "$SMOKE"
if grep -q ',error' "$SMOKE" || grep -q 'floor precision map differs' "$SMOKE"; then
    echo "smoke run failed; stopping before the full grid"; cat "$SMOKE"; exit 1
fi
export DAGGER_MP_NS="${DAGGER_MP_NS:-32768}" DAGGER_MP_TILES="${DAGGER_MP_TILES:-2048,4096}"
run

"$JULIA" "$WT/benchmark/jobA_report.jl" "$CSV"
if [ ! -f "$PLOTS_ENV/Manifest.toml" ]; then
    "$JULIA" --project="$PLOTS_ENV" -e 'using Pkg; Pkg.add("CairoMakie")'
fi
"$JULIA" --project="$PLOTS_ENV" "$WT/benchmark/jobA_figures.jl" "$CSV" || echo "figures failed (results are intact)"
echo "results in $OUT_DIR"
date
