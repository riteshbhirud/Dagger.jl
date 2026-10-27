#!/bin/bash
# Job B: mixed-precision tiled GEMM (Dagger.gemm_mp!). Self-contained like
# jobA_cholesky.sbatch: worktree pinned at DAGGER_MP_COMMIT, env built if
# missing, CSV + markdown + figures in <worktree>/benchmark/results/<host>-jobB<ngpu>-<date>/.
#
#   B1, one GPU, against kernel-only floors:
#     sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
#       --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD) benchmark/jobB_gemm.sbatch
#   B2, two GPUs, bytes moved between them by element type:
#     sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:2 \
#       --export=ALL,DAGGER_MP_COMMIT=$(git rev-parse HEAD),DAGGER_MP_NGPU=2,DAGGER_MP_NS=32768,DAGGER_MP_TILES=1024:2048 \
#       benchmark/jobB_gemm.sbatch
#
# B1 runs the same lattice passes as Job A (all five types; Float64 +
# Float16) plus f64_emulated; B2 runs pass 1 only.
#SBATCH --job-name=dagger_jobB_gemm
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
set -euo pipefail

: "${DAGGER_MP_COMMIT:?set DAGGER_MP_COMMIT (git rev-parse HEAD at submit time)}"
SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
SHORT="${DAGGER_MP_COMMIT:0:8}"
WT="$(dirname "$SRC")/Dagger.jl-run-$SHORT"
ENV_DIR="${DAGGER_MP_ENV:-$(dirname "$SRC")/envs/mp_cuda_$SHORT}"
PLOTS_ENV="${DAGGER_MP_PLOTS_ENV:-$(dirname "$SRC")/envs/plots}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
NGPU="${DAGGER_MP_NGPU:-1}"
mkdir -p "$SRC/logs"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || true

if [ ! -d "$WT" ]; then
    git -C "$SRC" worktree add --detach "$WT" "$DAGGER_MP_COMMIT"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$SRC" rev-parse "$DAGGER_MP_COMMIT")" ] || {
    echo "worktree $WT is not at $DAGGER_MP_COMMIT"; exit 1; }
git -C "$WT" log --oneline -1
OUT_DIR="$WT/benchmark/results/$(hostname -s)-jobB$NGPU-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
CSV="$OUT_DIR/jobB_gemm.csv"

if [ ! -f "$ENV_DIR/Manifest.toml" ]; then
    "$JULIA" "$WT/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda
fi

for v in DAGGER_MP_NS DAGGER_MP_TILES DAGGER_MP_ACCS; do
    [ -n "${!v:-}" ] && export "$v=${!v//:/,}"
done
export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL=1 DAGGER_MP_NGPU="$NGPU"
run() { "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$WT/benchmark/jobB_gemm.jl" "$CSV"; }

# DAGGER_MP_PASSES selects passes (':'-separated), default 1:2:3; pass 1
# includes the f64/f32 baselines the others are compared against
PASSES=":${DAGGER_MP_PASSES:-1:2:3}:"
if [[ "$PASSES" == *:1:* ]]; then
    DAGGER_MP_LATTICE=f64,f32,tf32,bf16,f16 DAGGER_MP_VARIANTS=f64,f32,mp,mp_cbt,mp_cache run
fi
if [ "$NGPU" = 1 ] && [[ "$PASSES" == *:2:* ]]; then
    DAGGER_MP_LATTICE=f64,f16 DAGGER_MP_VARIANTS=f64,mp,mp_cbt,mp_cache run
fi
if [ "$NGPU" = 1 ] && [[ "$PASSES" == *:3:* ]]; then
    CUBLAS_EMULATION_STRATEGY=eager DAGGER_MP_VARIANTS=f64_emulated run
fi

"$JULIA" "$WT/benchmark/jobB_report.jl" "$CSV"
if [ ! -f "$PLOTS_ENV/Manifest.toml" ]; then
    "$JULIA" --project="$PLOTS_ENV" -e 'using Pkg; Pkg.add("CairoMakie")'
fi
"$JULIA" --project="$PLOTS_ENV" "$WT/benchmark/jobB_figures.jl" "$CSV" || echo "figures failed (results are intact)"
echo "results in $OUT_DIR"
date
