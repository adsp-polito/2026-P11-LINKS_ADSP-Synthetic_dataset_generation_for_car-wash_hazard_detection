#!/bin/bash

#SBATCH --job-name=validation
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/validation_%j.out
#SBATCH --error=outputs/validation_%j.err

set -euo pipefail

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

source .venv-analysis/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi

python -u scripts/validation/validate_run.py "$@"

nvidia-smi
