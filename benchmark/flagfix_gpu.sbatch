#!/bin/bash
# GPU tests for the design-notes fixes: the Float32 math-mode test on the code
# before the flag 12 fix (expected to fail), then the full test matrix with the
# CUDA tests on the fixed code.
#   sbatch -p ... --gres=gpu:a100:1 --export=ALL,FIX_BEFORE_WT=..,FIX_BEFORE_ENV=..,FIX_AFTER_WT=..,FIX_AFTER_ENV=.. benchmark/flagfix_gpu.sbatch
#SBATCH --job-name=dagger_flagfix_gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -euo pipefail
JULIA="${DAGGER_MP_JULIA:-julia}"; THREADS="${SLURM_CPUS_PER_TASK:-16}"
hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv; "$JULIA" --version
CT=(); grep -qwE 'avx512_fp16|avx512_bf16' /proc/cpuinfo && CT=(-C x86-64-v4)
echo "cpu target: ${CT[*]:-native}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DAGGER_CUDA_TASK_POOL=1
OUT="$FIX_AFTER_WT/benchmark/results/$(hostname -s)-flagfix-${SLURM_JOB_ID:-local}"; mkdir -p "$OUT"
for e in "$FIX_BEFORE_ENV" "$FIX_AFTER_ENV"; do
    "$JULIA" --project="$e" -e 'using CUDA; CUDA.functional() || exit(3); println("CUDA ok: ", CUDA.name(CUDA.device()))' \
        || { echo "CUDA not functional with $e; stopping"; exit 1; }
done
echo "== before the fix ($(git -C "$FIX_BEFORE_WT" log --oneline -1))"; date
rc=0; (cd "$FIX_BEFORE_WT" && DAGGER_TEST_FILES=core.jl "$JULIA" "${CT[@]}" -t "$THREADS" --project="$FIX_BEFORE_ENV" \
    benchmark/run_test_matrix.jl 0) > "$OUT/before.log" 2>&1 || rc=$?
echo "before: exit=$rc"; grep -E "Float32 products ignore|Test Summary" -A1 "$OUT/before.log" | grep -v "^--" | tail -6 || true
grep -A2 "Float32 products ignore the task's math mode: Test Failed" "$OUT/before.log" | grep Expression || true
echo "== after the fix ($(git -C "$FIX_AFTER_WT" log --oneline -1))"; date
rc=0; (cd "$FIX_AFTER_WT" && "$JULIA" "${CT[@]}" -t "$THREADS" --project="$FIX_AFTER_ENV" \
    benchmark/run_test_matrix.jl 0) > "$OUT/after.log" 2>&1 || rc=$?
echo "after: exit=$rc"; grep -E "test matrix,|cholesky_mp_gpu|Float32 products|Test Failed|Error During" "$OUT/after.log" | head -20 || true
echo "results in $OUT"; date
