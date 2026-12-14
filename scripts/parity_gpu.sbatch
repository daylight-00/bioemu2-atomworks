#!/usr/bin/env bash
#SBATCH --job-name=be2-parity
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

# Submit from the repository root. A precision argument also runs 6LYZ.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
source reproducibility/env.sh
set -u
: "${BE2_CHECKPOINT:?Set BE2_CHECKPOINT or cache the locked preview first}"
if (( $# > 1 )) || [[ $# == 1 && $1 != 32-true && $1 != bf16-mixed ]]; then
    echo "Usage: sbatch scripts/parity_gpu.sbatch [32-true|bf16-mixed]" >&2
    exit 2
fi

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
unset BIOEMU2_EMBEDS_CACHE
python -m pytest -q -m gpu tests/test_model.py
if (( $# )); then
    python scripts/measure_output_parity.py "$1"
fi
