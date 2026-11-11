#!/bin/bash
# GPU validation for the November steps, on one GPU:
#   1. smoke run (2 minutes): the memory script at n=8192, 2 calls;
#   2. the mixed-precision test matrix, single process, with the CUDA tests
#      (cholesky_mp_gpu.jl: I1, I3, I6 on the device);
#   3. device memory over 20 cholesky_mp! calls at n=32768, tile 4096 (I5),
#      with the version records off and on, peak memory sampled by nvidia-smi.
#      With DAGGER_MP_MEM_TILE256=1, also one n=32768, tile 2048 (256 tiles) run.
#
# Dagger comes from a worktree pinned at DAGGER_MP_COMMIT; the driver scripts
# from DAGGER_MP_SCRIPTS, a snapshot taken at submit time.
#
#   sbatch -p gpu-highvram --gres=gpu:a100:1 --constraint=a100-80g [-q short] \
#     --export=ALL,DAGGER_MP_COMMIT=<sha>,DAGGER_MP_SCRIPTS=<snapshot dir> benchmark/gpu_validate.sbatch
#SBATCH --job-name=dagger_mp_gpu_validate
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=03:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -euo pipefail

: "${DAGGER_MP_COMMIT:?set DAGGER_MP_COMMIT}"
: "${DAGGER_MP_SCRIPTS:?set DAGGER_MP_SCRIPTS (snapshot of the driver scripts)}"
SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
SHORT="${DAGGER_MP_COMMIT:0:8}"
WT="$(dirname "$SRC")/Dagger.jl-run-$SHORT"
ENV_DIR="${DAGGER_MP_ENV:-$(dirname "$SRC")/envs/mp_cuda_$SHORT}"
THREADS="${SLURM_CPUS_PER_TASK:-16}"
mkdir -p "$SRC/logs"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

if [ ! -d "$WT" ]; then
    git -C "$SRC" worktree add --detach "$WT" "$DAGGER_MP_COMMIT"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$SRC" rev-parse "$DAGGER_MP_COMMIT")" ] || {
    echo "worktree $WT is not at $DAGGER_MP_COMMIT"; exit 1; }
git -C "$WT" log --oneline -1
[ -f "$ENV_DIR/Manifest.toml" ] || "$JULIA" "$WT/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda
OUT_DIR="$WT/benchmark/results/$(hostname -s)-gpuval-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
cp -r "$DAGGER_MP_SCRIPTS" "$OUT_DIR/scripts"
echo "results: $OUT_DIR"

export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL=1
J=("$JULIA" -t "$THREADS" --project="$ENV_DIR")
# DAGGER_MP_DRYRUN=1: shell logic only (CPU node, small sizes, no tests)
DRY="${DAGGER_MP_DRYRUN:-0}"
if [ "$DRY" = "1" ]; then
    N=1024; T=256; N256=1024; T256=128; CALLS=3; SMOKE_N=512; SMOKE_T=128
else
    N=32768; T=4096; N256=32768; T256=2048; CALLS=20; SMOKE_N=8192; SMOKE_T=2048
    "${J[@]}" -e 'using CUDA; CUDA.functional() || error("CUDA not functional"); println(CUDA.name(CUDA.device())); using Dagger; println(pathof(Dagger))'
fi

# Peak device memory: sample nvidia-smi while a command runs
with_peak() {
    local tag="$1"; shift
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 500 > "$OUT_DIR/$tag.nvsmi.csv" &
    local sampler=$!
    local rc=0
    "$@" || rc=$?
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    local peak
    peak=$(awk -F', ' 'BEGIN{m=0} {if ($2+0 > m) m=$2+0} END{print m}' "$OUT_DIR/$tag.nvsmi.csv")
    echo "$tag: exit=$rc peak_device_MiB=$peak" | tee -a "$OUT_DIR/summary.txt"
    return 0
}

# 1. Smoke run: must pass, or nothing else runs
echo "== smoke"; date
"${J[@]}" "$DAGGER_MP_SCRIPTS/mp_gpu_memory.jl" "$OUT_DIR/smoke.csv" "$SMOKE_N" "$SMOKE_T" 2 1e-6 \
    > "$OUT_DIR/smoke.log" 2>&1 || { echo "smoke run failed"; tail -40 "$OUT_DIR/smoke.log"; exit 1; }
tail -4 "$OUT_DIR/smoke.log"

# 2. Test matrix with the CUDA tests (a failure is recorded, the job goes on)
echo "== test matrix (CUDA)"; date
rc=0
if [ "$DRY" = "1" ]; then echo "(dry run: tests skipped)" > "$OUT_DIR/tests-0w-cuda.log"; else
"${J[@]}" "$WT/benchmark/run_test_matrix.jl" 0 > "$OUT_DIR/tests-0w-cuda.log" 2>&1 || rc=$?
fi
echo "tests-0w-cuda: exit=$rc" | tee -a "$OUT_DIR/summary.txt"
grep -E 'test matrix,|cholesky_mp_gpu|Test Failed|Error During' "$OUT_DIR/tests-0w-cuda.log" | head -40 || true

# 3. Memory over 20 calls (I5), records off and on
echo "== memory"; date
for sc in false true; do
    tag="mem-$N-$T-cache_$sc"
    with_peak "$tag" "${J[@]}" "$DAGGER_MP_SCRIPTS/mp_gpu_memory.jl" \
        "$OUT_DIR/$tag.csv" "$N" "$T" "$CALLS" 1e-6 shadow_cache=$sc > "$OUT_DIR/$tag.log" 2>&1
    tail -3 "$OUT_DIR/$tag.log"
done
if [ "${DAGGER_MP_MEM_TILE256:-0}" = "1" ]; then
    tag="mem-$N256-$T256-tiles256"
    with_peak "$tag" "${J[@]}" "$DAGGER_MP_SCRIPTS/mp_gpu_memory.jl" \
        "$OUT_DIR/$tag.csv" "$N256" "$T256" 1 1e-6 > "$OUT_DIR/$tag.log" 2>&1
    tail -5 "$OUT_DIR/$tag.log"
fi
echo "== done"; date
cat "$OUT_DIR/summary.txt"
