#!/bin/bash
# GPU validation for the November steps, on one GPU:
#   1. smoke run (2 minutes): the memory script at n=8192, 2 calls;
#   2. the mixed-precision test matrix, single process, with the CUDA tests
#      (cholesky_mp_gpu.jl: I1, I3, I5, I6 on the device). On a Sapphire
#      Rapids host Julia's host codegen aborts on some BFloat16/Float16 code
#      ("LLVM ERROR: Do not know how to soft promote this operator's
#      operand!"), so there the matrix runs with a lower CPU target (-C):
#      DAGGER_MP_JULIA_CPU_TARGET if set, else x86-64-v4 (README-mp.md), with
#      the other candidates as fallbacks if the abort recurs;
#   3. device memory over 20 cholesky_mp! calls at n=32768, tile 4096 (I5),
#      peak memory sampled by nvidia-smi, the pool's state logged per call:
#      with free buffers kept across calls (DAGGER_MP_POOL_KEEP=1, the Step 3
#      behavior) and without (the default since the I5 fix), version records
#      off and on. With DAGGER_MP_MEM_TILE256=1, also one n=32768, tile 2048
#      (256 tiles) run.
#
# Dagger comes from a worktree pinned at DAGGER_MP_COMMIT; the driver scripts
# from DAGGER_MP_SCRIPTS, a snapshot taken at submit time.
#
# The environment (envs/mp_cuda_<sha>) must be used only on GPU nodes. A
# process on a node without a driver that precompiles CUDA in a shared depot
# can leave images that report "precompiled without an NVIDIA driver
# present", and GPU jobs may then load them (job 1563678). Every step below
# fails the job if it ran without a functional GPU. Do not pin the runtime
# version with a CUDA_Runtime_jll preference: CUDA_Compiler_jll reads the same
# preference and then needs its own artifact for that version, which is lazy
# and was not in the depot, so CUDA failed to load (jobs 1805697, 1806737;
# README-mp.md).
#
#   sbatch -p gpu-highvram --gres=gpu:a100:1 --constraint=a100-80g [-q short] \
#     --export=ALL,DAGGER_MP_COMMIT=<sha>,DAGGER_MP_SCRIPTS=<snapshot dir> benchmark/gpu_validate.sbatch
#SBATCH --job-name=dagger_mp_gpu_validate
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:30:00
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
# DAGGER_MP_WT: a prepared worktree at that commit plus a recorded patch
WT="${DAGGER_MP_WT:-$(dirname "$SRC")/Dagger.jl-run-$SHORT}"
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
    # Images precompiled on a node without a driver are kept per CPU target
    # in the shared depot; if this node's target has one, CUDA is not
    # functional (job 2247755). Rebuild the CUDA JLL images here and check again.
    cuda_ok() { "${J[@]}" -e 'using CUDA; CUDA.functional() || exit(3); println(CUDA.name(CUDA.device()), ", runtime ", CUDA.runtime_version()); using Dagger; println(pathof(Dagger))'; }
    if ! cuda_ok; then
        echo "CUDA not functional; rebuilding the CUDA JLL images on $(hostname -s)"
        "$JULIA" --project="$ENV_DIR" -e 'for (u, n) in (("76a88914-d11a-5bdc-97e0-2f5a05c973a2", "CUDA_Runtime_jll"), ("d1e2174e-dfdc-576e-b43e-73b79eb1aca8", "CUDA_Compiler_jll"))
            Base.compilecache(Base.PkgId(Base.UUID(u), n)); println("rebuilt ", n); end'
        cuda_ok || { echo "CUDA still not functional after the rebuild; stopping"; exit 1; }
    fi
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
if [ "$DRY" != "1" ] && ! grep -q 'cuda=true' "$OUT_DIR/smoke.log"; then
    echo "smoke ran without a functional GPU"; grep -m3 -iE 'cuda.jl|error' "$OUT_DIR/smoke.log"; exit 1
fi

# 2. Test matrix with the CUDA tests (a failure is recorded, the job goes on)
echo "== test matrix (CUDA)"; date
SPR=0; grep -qwE 'avx512_fp16|avx512_bf16' /proc/cpuinfo && SPR=1
if [ -n "${DAGGER_MP_JULIA_CPU_TARGET:-}" ]; then TARGETS=("$DAGGER_MP_JULIA_CPU_TARGET")
elif [ "$SPR" = 1 ]; then TARGETS=("x86-64-v4" "sapphirerapids,-avx512fp16,-avx512bf16")
else TARGETS=(""); fi
echo "host avx512_fp16/bf16: $SPR; CPU targets to try: ${TARGETS[*]:-native}"
rc=0
if [ "$DRY" = "1" ]; then echo "(dry run: tests skipped)" > "$OUT_DIR/tests-0w-cuda.log"; else
for t in "${TARGETS[@]}"; do
    rc=0
    if [ -z "$t" ]; then TJ=("${J[@]}"); else TJ=("$JULIA" -C "$t" -t "$THREADS" --project="$ENV_DIR"); fi
    "${TJ[@]}" "$WT/benchmark/run_test_matrix.jl" 0 > "$OUT_DIR/tests-0w-cuda.log" 2>&1 || rc=$?
    echo "tests-0w-cuda target=${t:-native}: exit=$rc" | tee -a "$OUT_DIR/summary.txt"
    if grep -q 'LLVM ERROR' "$OUT_DIR/tests-0w-cuda.log"; then
        cp "$OUT_DIR/tests-0w-cuda.log" "$OUT_DIR/tests-0w-cuda-llvmabort-${t:-native}.log"
        grep -m1 'LLVM ERROR' "$OUT_DIR/tests-0w-cuda.log"
        continue
    fi
    break
done
fi
if [ "$DRY" != "1" ] && grep -q 'CUDA tests skipped' "$OUT_DIR/tests-0w-cuda.log"; then
    echo "tests-0w-cuda: the CUDA tests did not run (no functional GPU in that process)" | tee -a "$OUT_DIR/summary.txt"
    [ "$rc" = 0 ] && rc=99
fi
echo "tests-0w-cuda: exit=$rc" | tee -a "$OUT_DIR/summary.txt"
grep -E 'test matrix,|cholesky_mp_gpu|Test Failed|Error During' "$OUT_DIR/tests-0w-cuda.log" | head -40 || true

# 3. Memory over 20 calls (I5): pool kept across calls (Step 3 behavior, for
# the diagnosis), then the default, with version records off and on
echo "== memory"; date
for run in "keep false" "drain false" "drain true"; do
    set -- $run
    tag="mem-$N-$T-pool_$1-cache_$2"
    keep=0; [ "$1" = keep ] && keep=1
    with_peak "$tag" env DAGGER_MP_POOL_KEEP=$keep "${J[@]}" "$DAGGER_MP_SCRIPTS/mp_gpu_memory.jl" \
        "$OUT_DIR/$tag.csv" "$N" "$T" "$CALLS" 1e-6 shadow_cache=$2 > "$OUT_DIR/$tag.log" 2>&1
    grep -E '^call +(1|2|10|19|20) |growth|leak|ERROR' "$OUT_DIR/$tag.log" | cut -c1-300 || true
    if [ "$DRY" != "1" ] && grep -q 'cuda=false' "$OUT_DIR/$tag.log"; then
        echo "$tag: ran without a functional GPU; memory runs stopped" | tee -a "$OUT_DIR/summary.txt"; exit 1
    fi
done
if [ "${DAGGER_MP_MEM_TILE256:-0}" = "1" ]; then
    tag="mem-$N256-$T256-tiles256"
    with_peak "$tag" "${J[@]}" "$DAGGER_MP_SCRIPTS/mp_gpu_memory.jl" \
        "$OUT_DIR/$tag.csv" "$N256" "$T256" 1 1e-6 > "$OUT_DIR/$tag.log" 2>&1
    tail -5 "$OUT_DIR/$tag.log"
fi
echo "== done"; date
cat "$OUT_DIR/summary.txt"
