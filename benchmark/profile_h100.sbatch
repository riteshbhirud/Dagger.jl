#!/bin/bash
# H100 tile-2048 diagnosis: one nsys-profiled cholesky_mp! call each for
# same-driver Float64 (lattice=(Float64,)) and mixed, n=32768, tile 2048,
# accuracy 1e-6, CUDA task pool on, after one warm-up call at the same size
# (benchmark/mp_profile.jl). The per-kernel trace is split by
# benchmark/nsys_trace_split.py into BLAS, conversion, copy and other kernels,
# copies by direction, and GPU idle.
#   sbatch -p gpu-highvram,gpu-preempt-highvram --gres=gpu:h100:1 \
#     --export=ALL,DAGGER_MP_WT=..,DAGGER_MP_ENV=..,DAGGER_MP_SCRIPTS=.. benchmark/profile_h100.sbatch
#SBATCH --job-name=dagger_profile2048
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
N="${PROFILE_N:-32768}"; T="${PROFILE_TILE:-2048}"; ACC="${PROFILE_ACC:-1e-6}"
hostname; date; module list 2>&1 || true; command -v "$JULIA"; "$JULIA" --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
git -C "$WT" log --oneline -1; git -C "$WT" status --short | head -5
# nsys from the CUDA module, found in a subshell so its libraries do not reach Julia
NSYS="${DAGGER_MP_NSYS:-$(module load cuda/12.8 >/dev/null 2>&1; command -v nsys)}"
[ -x "$NSYS" ] || { echo "nsys not available on $(hostname -s)"; exit 2; }
echo "nsys=$NSYS"; "$NSYS" --version
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DAGGER_CUDA_TASK_POOL=1 JULIA_NUM_THREADS="$THREADS"
J=("$JULIA" -t "$THREADS" --project="$ENV_DIR")
"${J[@]}" -e 'using CUDA; CUDA.functional() || exit(3); println("CUDA ok: ", CUDA.name(CUDA.device()))' || { echo "CUDA not functional; stopping"; exit 1; }
OUT="$WT/benchmark/results/$(hostname -s)-profile2048-${SLURM_JOB_ID:-local}"; mkdir -p "$OUT"; cp -r "$SCRIPTS" "$OUT/scripts"
echo "results: $OUT"
prof() {   # prof <tag> <variant> <n> <tile> <accuracy>
    local tag="$1"; shift; local rc=0
    "$NSYS" profile -o "$OUT/$tag" --force-overwrite=true -t cuda,nvtx --cuda-memory-usage=false \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        "${J[@]}" "$SCRIPTS/mp_profile.jl" "$@" > "$OUT/$tag.log" 2>&1 || rc=$?
    grep -E 'seconds=|ERROR|NVTX' "$OUT/$tag.log" | head -5 || true
    [ -f "$OUT/$tag.nsys-rep" ] || { echo "$tag: no report (exit $rc)"; tail -30 "$OUT/$tag.log"; return 1; }
    "$NSYS" stats --report cuda_gpu_trace,cuda_gpu_kern_sum,nvtx_sum --format csv --output "$OUT/$tag" \
        "$OUT/$tag.nsys-rep" > "$OUT/$tag.stats.log" 2>&1 || { echo "$tag: nsys stats failed"; tail -20 "$OUT/$tag.stats.log"; return 1; }
    echo "$tag: exit=$rc" | tee -a "$OUT/summary.txt"
}
wall() { grep -oP "variant=\S+ seconds=\K[0-9.]+" "$OUT/$1.log"; }
echo "== smoke"; date
prof smoke mp 8192 2048 1e-4 || { echo "smoke failed"; exit 1; }
python3 "$SCRIPTS/nsys_trace_split.py" "smoke=$OUT/smoke,$(wall smoke)"
echo "== profiles"; date
prof f64_same mp_f64 "$N" "$T" "$ACC"
prof mixed mp "$N" "$T" "$ACC"
python3 "$SCRIPTS/nsys_trace_split.py" "same-driver Float64=$OUT/f64_same,$(wall f64_same)" "mixed=$OUT/mixed,$(wall mixed)" | tee "$OUT/split.md"
echo "== done"; date
