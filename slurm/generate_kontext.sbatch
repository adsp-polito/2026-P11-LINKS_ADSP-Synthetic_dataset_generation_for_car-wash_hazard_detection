#!/bin/bash

#SBATCH --job-name=kontext
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/kontext_%j.out
#SBATCH --error=outputs/kontext_%j.err

set -e

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

export CARWASH_OUTPUT_ROOT="${CARWASH_OUTPUT_ROOT:-$PWD/outputs}"

source .venv-kontext/bin/activate

export HF_HUB_OFFLINE=1

IMAGE=${1:?Specify image}
POV=${2:?Specify POV}
HAZARD=${3:?Specify hazard}

shift 3

echo "Hostname: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

nvidia-smi

python -u scripts/kontext/generate.py \
    --image "$IMAGE" \
    --pov "$POV" \
    --hazard "$HAZARD" \
    "$@"
    
echo "End: $(date)"
