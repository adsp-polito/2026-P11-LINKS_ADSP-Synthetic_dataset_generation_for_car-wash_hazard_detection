#!/bin/bash

#SBATCH --job-name=label-run
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=outputs/labelling/label_run_%j.out
#SBATCH --error=outputs/labelling/label_run_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

source .venv-sam3/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi

python -u scripts/labelling/label_run.py "$@"

nvidia-smi
