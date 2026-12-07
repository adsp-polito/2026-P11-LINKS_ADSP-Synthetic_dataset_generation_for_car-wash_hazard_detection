#!/bin/bash

#SBATCH --job-name=geometry
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/geometry_%j.out
#SBATCH --error=outputs/geometry_%j.err

set -e

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

export CARWASH_OUTPUT_ROOT="${CARWASH_OUTPUT_ROOT:-$PWD/outputs}"

source .venv-geometry/bin/activate

export HF_HUB_OFFLINE=1

IMAGE=${1:?Specify an input image}
TARGET=${2:?Specify a target component}

echo "Image: $IMAGE"
echo "Target: $TARGET"
echo "Hostname: $(hostname)"

python -u scripts/common/segment.py \
    --image "$IMAGE" \
    --target "$TARGET"

python -u scripts/common/geometry.py \
    --image "$IMAGE"

echo "GEOMETRY PREPARATION COMPLETED"
