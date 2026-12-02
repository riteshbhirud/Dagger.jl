#!/bin/bash
# Sapphire Rapids host-codegen crash ("LLVM ERROR: Do not know how to soft
# promote this operator's operand!", seen in cholesky_mp.jl on the A100 nodes,
# whose CPUs are Sapphire Rapids). CPU only:
#  1. op probes: each Float16/BFloat16 operation the mixed-precision host code
#     uses, in its own process (a crash aborts the process), at each -C target;
#  2. cholesky_mp.jl at each -C target;
#  3. the full test matrix (0 workers) at the first target from the preferred
#     list that passed step 2.
#
#   sbatch -p cpu --constraint=sapphirerapids benchmark/cpu_flagprobe.sbatch   (from Dagger.jl/)
#SBATCH --job-name=dagger_mp_flagprobe
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail

SRC="${DAGGER_MP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
ENV_DIR="${DAGGER_MP_ENV:?set DAGGER_MP_ENV to an environment without CUDA (see gpu_validate.sbatch)}"
JULIA="${DAGGER_MP_JULIA:-julia}"
THREADS="${SLURM_CPUS_PER_TASK:-4}"
OUT="$SRC/benchmark/results/tests-2026-11/flagprobe-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT" "$SRC/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS="$THREADS"

hostname; date
module list 2>&1 || true
command -v "$JULIA"; "$JULIA" --version
lscpu | grep -E 'Model name' || true
for f in avx512_fp16 avx512_bf16 amx_bf16; do
    grep -qw "$f" /proc/cpuinfo && echo "cpu flag $f: yes" || echo "cpu flag $f: no"
done | tee "$OUT/cpuflags.txt"
git -C "$SRC" log --oneline -1; git -C "$SRC" status --short | head -20
echo "results: $OUT"

# Targets: "" is the default (native). Preferred order for the fix (step 3):
# the user's two candidates first.
TARGETS=("" "sapphirerapids,-avx512fp16" "x86-64-v4" "sapphirerapids,-avx512bf16" "sapphirerapids,-avx512fp16,-avx512bf16")
PREFERRED=("sapphirerapids,-avx512fp16" "x86-64-v4" "sapphirerapids,-avx512bf16" "sapphirerapids,-avx512fp16,-avx512bf16")
tag() { [ -z "$1" ] && echo native || echo "$1" | tr ',' '_' | tr -d '+'; }
jl() {   # jl <target> <args...>
    local t="$1"; shift
    if [ -z "$t" ]; then "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$@"; else "$JULIA" -C "$t" -t "$THREADS" --project="$ENV_DIR" "$@"; fi
}

# 1. Op probes (BFloat16s and Base only; fast)
OPS=(
  "Float16(x)"            "Float64(Float16(x))"
  "BFloat16(x)"           "BFloat16(Float32(x))"     "Float64(BFloat16(x))"
  "BFloat16(x) * BFloat16(x) + BFloat16(x)"         "Float16(x) * Float16(x) + Float16(x)"
  "BFloat16.(M)"          "Float16.(M)"              "Float64.(BFloat16.(M))"
  "BFloat16.(M) * BFloat16.(M)"                      "Float16.(M) * Float16.(M)"
  "muladd.(BFloat16.(M), BFloat16.(M), BFloat16.(M))"
  "sum(abs2, BFloat16.(M))"                          "sum(abs2, Float16.(M))"
  "maximum(abs, BFloat16.(M))"                       "Float32.(BFloat16.(M))"
)
echo "target,op,exit" > "$OUT/ops.csv"
echo "== op probes"; date
for t in "${TARGETS[@]}"; do
    for op in "${OPS[@]}"; do
        rc=0
        jl "$t" -e "using BFloat16s; x = 0.3141592653589793; M = rand(64, 64); r = $op; println(\"ok \", typeof(r))" \
            > "$OUT/op.log" 2>&1 || rc=$?
        echo "\"$(tag "$t")\",\"$op\",$rc" >> "$OUT/ops.csv"
        if [ $rc -ne 0 ]; then
            echo "-- $(tag "$t"): $op -> exit $rc"; grep -m2 -E 'LLVM ERROR|ERROR' "$OUT/op.log" || true
            cp "$OUT/op.log" "$OUT/op-$(tag "$t")-fail-$(echo "$op" | tr -c 'A-Za-z0-9' '_' | cut -c1-40).log"
        fi
    done
done
rm -f "$OUT/op.log"
echo "failing op probes:"; awk -F, '$NF != 0' "$OUT/ops.csv"

# 2. cholesky_mp.jl at each target (the file that crashed)
echo "== cholesky_mp.jl per target"; date
declare -A PASS
for t in "${TARGETS[@]}"; do
    rc=0; T0=$(date +%s)
    DAGGER_TEST_FILES=cholesky_mp.jl jl "$t" "$SRC/benchmark/run_test_matrix.jl" 0 > "$OUT/cholesky_mp-$(tag "$t").log" 2>&1 || rc=$?
    PASS["$(tag "$t")"]=$rc
    echo "$(tag "$t"): exit=$rc $(( $(date +%s) - T0 ))s $(grep -m1 -E 'LLVM ERROR' "$OUT/cholesky_mp-$(tag "$t").log" || true)" | tee -a "$OUT/summary.txt"
    grep -E '^Test Summary|mixed-precision test matrix' -A2 "$OUT/cholesky_mp-$(tag "$t").log" | tail -3 || true
done

# 3. Full matrix at the first preferred target that passed
CHOSEN=""
for t in "${PREFERRED[@]}"; do
    if [ "${PASS[$(tag "$t")]:-1}" = 0 ]; then CHOSEN="$t"; break; fi
done
if [ -z "$CHOSEN" ]; then
    echo "no preferred target passed cholesky_mp.jl" | tee -a "$OUT/summary.txt"; exit 1
fi
echo "== full matrix (0 workers) at -C $CHOSEN"; date
rc=0
jl "$CHOSEN" "$SRC/benchmark/run_test_matrix.jl" 0 > "$OUT/matrix-0w-$(tag "$CHOSEN").log" 2>&1 || rc=$?
echo "chosen=$CHOSEN full-matrix-0w: exit=$rc" | tee -a "$OUT/summary.txt"
tail -8 "$OUT/matrix-0w-$(tag "$CHOSEN").log"
echo "== done"; date
cat "$OUT/summary.txt"
