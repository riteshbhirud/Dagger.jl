#!/bin/bash
# CPU validation of a commit (no Sapphire Rapids: see cpu_flagprobe.sbatch):
#   1. the mixed-precision test matrix, single process and 2 workers;
#   2. the buffer pool over 20 cholesky_mp! calls on host tiles, its state
#      logged per call, with free buffers kept across calls
#      (DAGGER_MP_POOL_KEEP=1, the Step 3 behavior) and without (default).
# Dagger comes from a worktree pinned at DAGGER_MP_COMMIT.
#
#   sbatch -p cpu-preempt --requeue --constraint="amd|icelake" \
#     --export=ALL,DAGGER_MP_COMMIT=<sha> benchmark/cpu_validate.sbatch   (from Dagger.jl/)
#SBATCH --job-name=dagger_mp_cpu_validate
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail

: "${DAGGER_MP_COMMIT:?set DAGGER_MP_COMMIT}"
SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
SHORT="${DAGGER_MP_COMMIT:0:8}"
WT="$(dirname "$SRC")/Dagger.jl-run-$SHORT"
ENV_DIR="${DAGGER_MP_ENV:-$(dirname "$SRC")/envs/mp_cpu_$SHORT}"   # no CUDA: see gpu_validate.sbatch
THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$SRC/logs"

hostname; date
module list 2>&1 || true
command -v "$JULIA"; "$JULIA" --version
lscpu | grep -E 'Model name' || true
if grep -qwE 'avx512_fp16|avx512_bf16' /proc/cpuinfo; then
    echo "Sapphire Rapids-class CPU: host BFloat16 codegen aborts here; use cpu_flagprobe.sbatch"; exit 1
fi
[ -d "$WT" ] || git -C "$SRC" worktree add --detach "$WT" "$DAGGER_MP_COMMIT"
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$SRC" rev-parse "$DAGGER_MP_COMMIT")" ] || {
    echo "worktree $WT is not at $DAGGER_MP_COMMIT"; exit 1; }
git -C "$WT" log --oneline -1
[ -f "$ENV_DIR/Manifest.toml" ] || { echo "no environment at $ENV_DIR"; exit 1; }
OUT="$WT/benchmark/results/tests-2026-11/cpuval-$SHORT-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "results: $OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS="$THREADS"
J=("$JULIA" -t "$THREADS" --project="$ENV_DIR")
"${J[@]}" -e 'using Dagger; println(pathof(Dagger))'

# 1. Test matrix
for nw in 0 2; do
    echo "== test matrix, $nw workers"; date
    rc=0
    "${J[@]}" "$WT/benchmark/run_test_matrix.jl" $nw > "$OUT/tests-${nw}w.log" 2>&1 || rc=$?
    echo "tests-${nw}w: exit=$rc" | tee -a "$OUT/summary.txt"
    grep -E '^Test Summary|^mixed-precision test matrix|Test Failed|Error During' -A1 "$OUT/tests-${nw}w.log" | head -20 || true
done

# 2. Pool over 20 calls: kept across calls vs drained after each
echo "== pool"; date
for run in "keep 8192 1024" "drain 8192 1024" "keep 8192 512" "drain 8192 512"; do
    set -- $run
    keep=0; [ "$1" = keep ] && keep=1
    tag="pool_$1-$2-$3"
    rc=0
    DAGGER_MP_POOL_KEEP=$keep "${J[@]}" "$WT/benchmark/mp_gpu_memory.jl" "$OUT/$tag.csv" "$2" "$3" 20 1e-6 \
        > "$OUT/$tag.log" 2>&1 || rc=$?
    echo "$tag: exit=$rc" | tee -a "$OUT/summary.txt"
    grep -E '^call +(1|2|10|19|20) |growth|leak|ERROR' "$OUT/$tag.log" | cut -c1-300 || true
done
echo "== done"; date
cat "$OUT/summary.txt"
