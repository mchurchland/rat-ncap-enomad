#!/usr/bin/env bash
#SBATCH --job-name=rat-enomad-5h
#SBATCH --partition=normal
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
export PILOT_ALLOCATION_START="$(date +%s)"
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.12-gcc-13.4.0
source .venv/bin/activate
export REPO_ROOT="$PWD/rat-ncap"
export PYTHONPATH="$PWD/vendor:$REPO_ROOT/libs:$REPO_ROOT/libs3/tonic:$REPO_ROOT/projects/rodent:$REPO_ROOT/projects/rodent/train"
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_LOG_COMPILES=1 OMP_NUM_THREADS=8
export MPLCONFIGDIR="$PWD/.matplotlib-$SLURM_JOB_ID"
mkdir -p "results/$SLURM_JOB_ID-metadata"
uv pip freeze --python .venv/bin/python > "results/$SLURM_JOB_ID-metadata/packages.txt"
sha256sum experiment.py evaluator.py nomad_bridge.py config.json > "results/$SLURM_JOB_ID-metadata/code-sha256.txt"
nvidia-smi -q > "results/$SLURM_JOB_ID-metadata/hardware.txt"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "results/$SLURM_JOB_ID-metadata/gpu.csv" &
monitor_pid=$!
python -u experiment.py &
worker_pid=$!
trap 'kill -USR1 "$worker_pid" 2>/dev/null || true' USR1 TERM
set +e
wait "$worker_pid"
code=$?
if kill -0 "$worker_pid" 2>/dev/null; then wait "$worker_pid";code=$?;fi
kill "$monitor_pid" 2>/dev/null || true
python summarize.py "results/$SLURM_JOB_ID"
exit "$code"
