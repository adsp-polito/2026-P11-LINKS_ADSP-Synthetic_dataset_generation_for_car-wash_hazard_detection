#!/bin/bash

#SBATCH --job-name=rigit-opt
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/rigit_opt_%j.out
#SBATCH --error=outputs/rigit_opt_%j.err

set -e

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

export CARWASH_OUTPUT_ROOT="${CARWASH_OUTPUT_ROOT:-$PWD/outputs}"

source .venv/bin/activate

export HF_HUB_OFFLINE=1

SCENE=${1:-test2_rear_door_90}
STEPS=${2:-8}

export RIGIT_PRECISION=${3:-fp32}
export RIGIT_RUN="${RIGIT_PRECISION}_optimized"

echo "================================================"
echo "RIGIT OPTIMIZATION TEST"
echo "================================================"

echo "Hostname: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Scene: $SCENE"
echo "Steps: $STEPS"
echo "Precision: $RIGIT_PRECISION"
echo "Start: $(date)"

nvidia-smi

EMBEDDINGS="$CARWASH_OUTPUT_ROOT/rigit_smoke/$SCENE/prompt_embeds.pt"

if [ ! -f "$EMBEDDINGS" ]; then

    echo "Generating FP32 prompt embeddings"

    python -u scripts/common/encode.py \
        --stage encode \
        --scene "$SCENE"

else

    echo "Using existing prompt embeddings"

fi

python -u scripts/common/generate.py \
    --stage generate \
    --scene "$SCENE" \
    --steps "$STEPS"

echo "End: $(date)"
