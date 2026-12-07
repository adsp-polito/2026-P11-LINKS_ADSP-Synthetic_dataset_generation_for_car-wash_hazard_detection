#!/bin/bash

#SBATCH --job-name=rigit-pipeline
#SBATCH --partition=RTX
#SBATCH --nodelist=baldur
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/rigit_pipeline_%j.out
#SBATCH --error=outputs/rigit_pipeline_%j.err

set -e

cd "${CARWASH_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"

export CARWASH_OUTPUT_ROOT="${CARWASH_OUTPUT_ROOT:-$PWD/outputs}"

IMAGE=${1:?Specify image stem}
POV=${2:?Specify POV}
HAZARD=${3:?Specify hazard}
ANGLE=${4:?Specify angle}
FRONT=${5:?Specify front direction}
STEPS=${6:-8}
PRECISION=${7:-fp16}
OPEN_SCALE=${8:-1.0}

export HF_HUB_OFFLINE=1

SCENE="${IMAGE}_${HAZARD%_open}_${ANGLE}_polygon"

echo "Image: $IMAGE"
echo "POV: $POV"
echo "Hazard: $HAZARD"
echo "Angle: $ANGLE"
echo "Front direction: $FRONT"
echo "Scene: $SCENE"

# 1. Check geometry

test -s "$CARWASH_OUTPUT_ROOT/geometry/$IMAGE/geometry.npz"
test -s "$CARWASH_OUTPUT_ROOT/geometry/$IMAGE/labels.json"

# 2. Rigging

source .venv-geometry/bin/activate

python -u "scripts/rigging/$POV/door.py" \
    --image "$IMAGE" \
    --hazard "$HAZARD" \
    --angle "$ANGLE" \
    --front "$FRONT" \
    --viewpoint "$POV" \
    --open-scale "$OPEN_SCALE"

deactivate

# 3. Verify RigIt inputs

for FILE in \
    input.png \
    source_wireframe.png \
    articulated_wireframe.png \
    edit_prompt.txt
do
    test -s "$CARWASH_OUTPUT_ROOT/rigit_inputs/$SCENE/$FILE"
done

# 4. Generation

bash slurm/generate_rigit.sbatch \
    "$SCENE" \
    "$STEPS" \
    "$PRECISION"

# 5. Compositing

echo "STARTING COMPOSITING"

source .venv-geometry/bin/activate

python -u scripts/common/composite.py \
    --scene "$SCENE" \
    --run "${PRECISION}_optimized" \
    --steps "$STEPS" \
    --margin 6 \
    --feather 3

deactivate

echo "RIGIT PIPELINE COMPLETED"
