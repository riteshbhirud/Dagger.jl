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
# Float16) plus f64_emulated; B2 runs pass 1 only. Pass 4 (DAGGER_MP_PASSES=4)
# is the November lattice, Float64/BFloat16/Float16. Pass 5 is pass 4 plus
# mp_f64 ("f64-same-driver": gemm_mp! with lattice=(Float64,)), with the
# per-row task/copy trace on (DAGGER_MP_TRACE=1). Every run starts with a
# smoke run at n=4096. DAGGER_MP_SCRIPTS (default <worktree>/benchmark) is
# where the driver scripts come from: a snapshot taken at submit time, so
# driver changes need no new commit.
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
# DAGGER_MP_WT: a prepared worktree at that commit plus a recorded patch
WT="${DAGGER_MP_WT:-$(dirname "$SRC")/Dagger.jl-run-$SHORT}"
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
OUT_DIR="$WT/benchmark/results/$(hostname -s)-jobB$NGPU-$(date +%Y%m%d-%H%M%S)${SLURM_JOB_ID:+-$SLURM_JOB_ID}"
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
SCRIPTS="${DAGGER_MP_SCRIPTS:-$WT/benchmark}"
echo "scripts: $SCRIPTS"; [ "$SCRIPTS" = "$WT/benchmark" ] || cp -r "$SCRIPTS" "$OUT_DIR/scripts"
run() { "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$SCRIPTS/jobB_gemm.jl" "$CSV"; }

# CUDA must be functional before anything runs. Precompiled images are kept
# per CPU target in the shared depot, and one made on a node without a driver
# makes CUDA report "precompiled without an NVIDIA driver present" on every
# later GPU node with that CPU type (job 2247755). If so, rebuild the CUDA
# JLLs' images here, on the GPU node, and check again.
cuda_ok() { "$JULIA" --project="$ENV_DIR" -e 'using CUDA; CUDA.functional() || exit(3); println("CUDA ok: ", CUDA.name(CUDA.device()), " runtime ", CUDA.runtime_version())'; }
if ! cuda_ok; then
    echo "CUDA not functional; rebuilding the CUDA JLL images on $(hostname -s)"
    "$JULIA" --project="$ENV_DIR" -e 'for (u, n) in (("76a88914-d11a-5bdc-97e0-2f5a05c973a2", "CUDA_Runtime_jll"), ("d1e2174e-dfdc-576e-b43e-73b79eb1aca8", "CUDA_Compiler_jll"))
        Base.compilecache(Base.PkgId(Base.UUID(u), n)); println("rebuilt ", n); end'
    cuda_ok || { echo "CUDA still not functional after the rebuild; stopping"; exit 1; }
fi

# Smoke run (about 2 minutes): pass 4's variants at a small size, into its
# own CSV; any error row stops the job before the grid
SMOKE="$OUT_DIR/smoke.csv"
DAGGER_MP_NS=4096 DAGGER_MP_TILES=1024 DAGGER_MP_ACCS=1e-6 DAGGER_MP_REPS=1 DAGGER_MP_PROFILE=0 \
DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_VARIANTS=f64,mp_f64_bias,mp_bias,mp,mp_cache,mp_f64 DAGGER_MP_TRACE=1 \
    "$JULIA" -t "$THREADS" --project="$ENV_DIR" "$SCRIPTS/jobB_gemm.jl" "$SMOKE"
if grep -q ',error' "$SMOKE" || grep -q 'floor precision maps differ' "$SMOKE"; then
    echo "smoke run failed; stopping before the full grid"; cat "$SMOKE"; exit 1
fi

# DAGGER_MP_PASSES selects passes (':'-separated), default 1:2:3; pass 1
# includes the f64/f32 baselines the others are compared against. Pass 4 is
# the November lattice (Float64, BFloat16, Float16) on any number of GPUs.
PASSES=":${DAGGER_MP_PASSES:-1:2:3}:"
if [[ "$PASSES" == *:1:* ]]; then
    DAGGER_MP_LATTICE=f64,f32,tf32,bf16,f16 DAGGER_MP_VARIANTS=f64,f32,mp,mp_cache run
fi
if [ "$NGPU" = 1 ] && [[ "$PASSES" == *:2:* ]]; then
    DAGGER_MP_LATTICE=f64,f16 DAGGER_MP_VARIANTS=f64,mp,mp_cache run
fi
if [ "$NGPU" = 1 ] && [[ "$PASSES" == *:3:* ]]; then
    CUBLAS_EMULATION_STRATEGY=eager DAGGER_MP_VARIANTS=f64_emulated run
fi
if [[ "$PASSES" == *:4:* ]]; then
    DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_VARIANTS=f64,mp,mp_cache run
fi
if [[ "$PASSES" == *:8:* ]]; then   # several GPUs, one process, bias off and on
    DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_TRACE=1 DAGGER_MP_VARIANTS=f64,mp_f64,mp_f64_bias,mp,mp_bias run
    grep -h OFF_SOURCE "$OUT_DIR"/*_trace.csv && echo "FLAG: demotions off their source GPU" || echo "no off-source demotion"
    "$JULIA" "$SCRIPTS/jobB_report.jl" "$CSV" || true; echo "results in $OUT_DIR"; date; exit 0
fi
if [[ "$PASSES" == *:9:* ]]; then   # one GPU with kernel floors (the bias has no effect there)
    DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_PROFILE=0 DAGGER_MP_VARIANTS=f64,mp_f64,mp run
    "$JULIA" "$SCRIPTS/jobB_report.jl" "$CSV" || true; echo "results in $OUT_DIR"; date; exit 0
fi
if [[ "$PASSES" == *:6:* ]]; then
    # Pass 5 with the locality bias off (default) and on, twice, each in its
    # own process: placement differs between processes
    for rep in 1 2; do
        CSV="$OUT_DIR/jobB_gemm_p$rep.csv"
        DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_TRACE=1 \
            DAGGER_MP_VARIANTS=f64,f64_bias,mp_f64,mp_f64_bias,mp,mp_bias,mp_cache,mp_cache_bias run
        "$JULIA" "$SCRIPTS/jobB_report.jl" "$CSV" || true
    done
    # Bias sweep, same-driver Float64 only, one process per value
    for b in 0.5 0.6 0.75 0.9 1.0; do
        CSV="$OUT_DIR/sweep_bias$b.csv"
        DAGGER_MP_LOCALITY_BIAS=$b DAGGER_MP_TILES=2048 DAGGER_MP_ACCS=1e-4 DAGGER_MP_LATTICE=f64,bf16,f16 \
            DAGGER_MP_TRACE=1 DAGGER_MP_VARIANTS=mp_f64_bias run
    done
    grep -h OFF_SOURCE "$OUT_DIR"/*_trace.csv && echo "FLAG: demotions off their source GPU" || echo "no off-source demotion"
    echo "results in $OUT_DIR"; date; exit 0
fi
if [[ "$PASSES" == *:5:* ]]; then
    DAGGER_MP_LATTICE=f64,bf16,f16 DAGGER_MP_VARIANTS=f64,mp_f64,mp,mp_cache DAGGER_MP_TRACE=1 run
fi

"$JULIA" "$SCRIPTS/jobB_report.jl" "$CSV"
if [ ! -f "$PLOTS_ENV/Manifest.toml" ]; then
    "$JULIA" --project="$PLOTS_ENV" -e 'using Pkg; Pkg.add("CairoMakie")'
fi
"$JULIA" --project="$PLOTS_ENV" "$SCRIPTS/jobB_figures.jl" "$CSV" || echo "figures failed (results are intact)"
echo "results in $OUT_DIR"
date
