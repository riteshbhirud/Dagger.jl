#!/bin/bash
# Cholesky against a same-driver Float64 baseline, one GPU, one process:
# f64 (_chol!, lower), mp_f64 (cholesky_mp!, lattice=(Float64,)) and mp
# (:storage), with kernel floors for f64 and mp. Submit once per process.
#   sbatch -p ... --gres=gpu:<type>:1 --export=ALL,DAGGER_MP_WT=..,DAGGER_MP_ENV=..,DAGGER_MP_SCRIPTS=.. benchmark/table_cholesky.sbatch
#SBATCH --job-name=dagger_table_chol
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -euo pipefail
WT="${DAGGER_MP_WT:?}"; ENV_DIR="${DAGGER_MP_ENV:?}"; SCRIPTS="${DAGGER_MP_SCRIPTS:?}"
JULIA="${DAGGER_MP_JULIA:-julia}"; THREADS="${SLURM_CPUS_PER_TASK:-16}"
hostname; date; module list 2>&1 || true; command -v "$JULIA"; "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
git -C "$WT" log --oneline -1; git -C "$WT" diff | sha256sum
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DAGGER_CUDA_TASK_POOL=1 DAGGER_MP_PROFILE=0
# TABLE_NS / TABLE_TILES / TABLE_ACCS / TABLE_VARIANTS select a subset (defaults: the Dec 2 grid)
# (lists separated by ":" or ",": sbatch --export splits on ",")
for v in TABLE_NS TABLE_TILES TABLE_ACCS TABLE_VARIANTS; do [ -n "${!v:-}" ] && export "$v=${!v//:/,}"; done
export DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_VARIANTS="${TABLE_VARIANTS:-f64,mp_f64,mp}"
"$JULIA" --project="$ENV_DIR" -e 'using CUDA; CUDA.functional() || exit(3); println("CUDA ok: ", CUDA.name(CUDA.device()))' || { echo "CUDA not functional; stopping"; exit 1; }
OUT="$WT/benchmark/results/$(hostname -s)-tablechol-${SLURM_JOB_ID}"; mkdir -p "$OUT"; cp -r "$SCRIPTS" "$OUT/scripts"
run() { "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$SCRIPTS/jobA_cholesky.jl" "$1"; }
DAGGER_MP_NS=4096 DAGGER_MP_TILES=1024 DAGGER_MP_ACCS=1e-6 DAGGER_MP_REPS=1 run "$OUT/smoke.csv"
if grep -qE ',error|floor precision map differs' "$OUT/smoke.csv"; then echo "smoke failed"; cat "$OUT/smoke.csv"; exit 1; fi
DAGGER_MP_NS="${TABLE_NS:-16384,32768}" DAGGER_MP_TILES="${TABLE_TILES:-2048,4096}" DAGGER_MP_ACCS="${TABLE_ACCS:-1e-4,1e-6,1e-8}" run "$OUT/jobA_cholesky.csv"
echo "results in $OUT"; date
