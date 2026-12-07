#!/bin/bash

#SBATCH --job-name=vehicle_analysis_v3
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/analysis/vehicle_analysis_v3_%j.out
#SBATCH --error=outputs/analysis/vehicle_analysis_v3_%j.err

set -euo pipefail

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

source .venv-analysis/bin/activate

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

nvidia-smi

python -u scripts/analysis/vehicle_analysis_v3.py

nvidia-smi