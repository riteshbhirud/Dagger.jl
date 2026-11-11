#!/bin/bash
# Bandwidth study (Step 4) on one GPU: nsys timelines of one factorization at
# n=32768, tile 4096, for Float64 (`cholesky!`), mixed (`cholesky_mp!` at
# 1e-4 and 1e-6) and the kernel-only floor; `nsys stats` reports per run and
# a summary table (benchmark/nsys_summarize.py). ncu runs one counter probe:
# if counters need privileges it records that and stops there.
#
#   sbatch -p gpu-preempt-highvram --gres=gpu:a100:1 --constraint=a100-80g \
#     --export=ALL,DAGGER_MP_COMMIT=<sha>,DAGGER_MP_SCRIPTS=<snapshot> benchmark/bandwidth_nsys.sbatch
#   (and the same with --gres=gpu:h100:1)
#SBATCH --job-name=dagger_mp_bandwidth
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

: "${DAGGER_MP_COMMIT:?set DAGGER_MP_COMMIT}"
: "${DAGGER_MP_SCRIPTS:?set DAGGER_MP_SCRIPTS (snapshot of the driver scripts)}"
SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
JULIA="${DAGGER_MP_JULIA:-julia}"
SHORT="${DAGGER_MP_COMMIT:0:8}"
WT="$(dirname "$SRC")/Dagger.jl-run-$SHORT"
ENV_DIR="${DAGGER_MP_ENV:-$(dirname "$SRC")/envs/mp_cuda_$SHORT}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$SRC/logs"

hostname; date
module list 2>&1 || true
command -v "$JULIA" && "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
# nsys/ncu from the CUDA module, found in a subshell so the module's libraries
# do not reach Julia (CUDA.jl uses its own artifacts)
NSYS="${DAGGER_MP_NSYS:-$(module load cuda/12.8 >/dev/null 2>&1; command -v nsys)}"
NCU="${DAGGER_MP_NCU:-$(module load cuda/12.8 >/dev/null 2>&1; command -v ncu)}"
echo "nsys=$NSYS ncu=$NCU"; "$NSYS" --version

if [ ! -d "$WT" ]; then
    git -C "$SRC" worktree add --detach "$WT" "$DAGGER_MP_COMMIT"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$(git -C "$SRC" rev-parse "$DAGGER_MP_COMMIT")" ] || {
    echo "worktree $WT is not at $DAGGER_MP_COMMIT"; exit 1; }
git -C "$WT" log --oneline -1
[ -f "$ENV_DIR/Manifest.toml" ] || "$JULIA" "$WT/benchmark/mp_env_setup.jl" "$ENV_DIR" cuda
OUT_DIR="$WT/benchmark/results/$(hostname -s)-bandwidth-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT_DIR"
cp -r "$DAGGER_MP_SCRIPTS" "$OUT_DIR/scripts"
# The driver includes mp_floor_lib.jl from its own directory
cp "$WT/benchmark/mp_floor_lib.jl" "$OUT_DIR/scripts/" 2>/dev/null || cp "$DAGGER_MP_SCRIPTS/mp_floor_lib.jl" "$OUT_DIR/scripts/"
S="$OUT_DIR/scripts"
echo "results: $OUT_DIR"

export JULIA_NUM_THREADS="$THREADS" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DAGGER_CUDA_TASK_POOL=1
J=("$JULIA" -t "$THREADS" --project="$ENV_DIR")
DRY="${DAGGER_MP_DRYRUN:-0}"
if [ "$DRY" = "1" ]; then N=1024; T=256; SN=512; ST=128; else N=32768; T=4096; SN=8192; ST=2048; fi

profile() {   # profile <tag> <variant> <n> <tile> <accuracy>
    local tag="$1"; shift
    local rc=0
    "$NSYS" profile -o "$OUT_DIR/$tag" --force-overwrite=true -t cuda --cuda-memory-usage=false \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        "${J[@]}" "$S/mp_bandwidth.jl" "$@" > "$OUT_DIR/$tag.log" 2>&1 || rc=$?
    grep -E 'variant=|ERROR' "$OUT_DIR/$tag.log" | head -5 || true
    if [ -f "$OUT_DIR/$tag.nsys-rep" ]; then
        "$NSYS" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
            --format csv --output "$OUT_DIR/$tag" "$OUT_DIR/$tag.nsys-rep" > "$OUT_DIR/$tag.stats.log" 2>&1 || rc=$?
    else
        rc=${rc:-1}; [ "$rc" = 0 ] && rc=1
    fi
    echo "$tag: exit=$rc" | tee -a "$OUT_DIR/summary.txt"
    return $rc
}

# 1. Smoke: one small profiled run must produce a report, or nothing else runs
echo "== smoke"; date
profile smoke mp "$SN" "$ST" 1e-4 || { echo "smoke failed"; tail -40 "$OUT_DIR/smoke.log"; tail -20 "$OUT_DIR/smoke.stats.log" 2>/dev/null; exit 1; }
python3 "$S/nsys_summarize.py" "$OUT_DIR/smoke"

# 2. ncu: one counter probe
echo "== ncu probe"; date
rc=0
"$NCU" --target-processes all --metrics sm__cycles_elapsed.avg -c 1 \
    "${J[@]}" -e 'using CUDA; a = CUDA.ones(1024); a .+= 1; CUDA.synchronize()' > "$OUT_DIR/ncu_probe.log" 2>&1 || rc=$?
if grep -q 'ERR_NVGPUCTRPERM' "$OUT_DIR/ncu_probe.log"; then
    echo "ncu: counters need privileges (ERR_NVGPUCTRPERM); ncu skipped" | tee -a "$OUT_DIR/summary.txt"
else
    echo "ncu: probe exit=$rc (see ncu_probe.log)" | tee -a "$OUT_DIR/summary.txt"
fi

# 3. The study
echo "== profiles"; date
for run in "f64 f64 1e-4" "mp_1e-4 mp 1e-4" "mp_1e-6 mp 1e-6" "floor_1e-4 floor 1e-4"; do
    set -- $run
    profile "$1-$N-$T" "$2" "$N" "$T" "$3" || true
done
python3 "$S/nsys_summarize.py" "$OUT_DIR"/f64-$N-$T "$OUT_DIR"/mp_1e-4-$N-$T "$OUT_DIR"/mp_1e-6-$N-$T "$OUT_DIR"/floor_1e-4-$N-$T \
    | tee "$OUT_DIR/summary.md"
grep -h 'variant=' "$OUT_DIR"/*-$N-$T.log | tee -a "$OUT_DIR/summary.md"
echo "== done"; date
cat "$OUT_DIR/summary.txt"
