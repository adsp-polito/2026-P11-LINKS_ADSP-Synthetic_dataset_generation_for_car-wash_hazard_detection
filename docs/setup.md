# Setup and execution

The pipeline was developed on a Slurm-based GPU cluster.

The repository contains the pipeline code, configuration,
tests and experiment documentation. Model weights, datasets
and Python environments must be prepared locally.

## Local resources

| Path | Content |
| --- | --- |
| `datasets/compcars/raw/` | CompCars images and metadata |
| `models/` | Geometry and generation model weights |
| `models-analysis/` | Qwen2.5-VL weights |
| `kontext_models/` | FLUX.1 Kontext weights |
| `RigIT/` | External RigIt implementation |
| `MoGe2/` | External MoGe implementation |

Follow the original projects' installation instructions
and licence requirements.

## Python environments

Different stages use separate environments to avoid
dependency conflicts.

| Environment | Purpose |
| --- | --- |
| `.venv-analysis` | Qwen metadata enrichment and validation |
| `.venv-geometry` | YOLO, MoGe-2, rigging and compositing |
| `.venv` | RigIt generation |
| `.venv-kontext` | FLUX.1 Kontext generation |

On the development cluster, the generation models use two
GPUs when necessary because of GPU memory constraints.

The Slurm partition, node selection and resource requests
may need to be adapted to a different cluster.

Complete dependency lockfiles and a fresh-install test
are still needed for installation on a new machine.

## Running the pipeline

Run the following commands from the repository root,
after preparing the required environments and models.

### 1. Dataset index

Prepare the CompCars metadata index.

```bash
python scripts/analysis/compcars_metadata.py
```

### 2. Preprocessing

Select images, enrich vehicle metadata, check hazard
eligibility and build the generation manifest.

```bash
sbatch slurm/preprocess.sbatch --run pilot --samples 25 --seed 43
```

Wait for preprocessing to finish before starting generation.

### 3. Generation

Start the pipeline controller.

```bash
python run_auto.py --run pilot --queue-limit 8 --interval 60
```

The controller manages geometry preparation, generation
jobs, state reconciliation and supported retries.

Run metadata and output images are stored separately
for each run.

The controller also exports completed generation jobs.

### 4. Validation

Once the generation export is available:

```bash
mkdir -p metadata/validation/runs

sbatch slurm/validate_run.sbatch \
    --export exports/pilot \
    --output metadata/validation/runs/pilot.jsonl
```

The output contains the validation decisions and the
individual model responses.

The export contains technically completed generations,
not necessarily valid images.

### 5. Labelling and final export

SAM 3 labelling and annotated dataset export are not
yet integrated.

## Resuming a run

The pipeline keeps a record of submitted jobs and
their outputs.

Use the same run name when continuing an interrupted
run. Do not start multiple controllers for the same run.

Jobs requiring manual review should be inspected before
another attempt is submitted.

## Tests

```bash
python -m pytest -q tests/
```

These tests check the state and resume logic without
running the generation models.

## Data and licences

Do not commit source images, generated images, model
weights, virtual environments or local run metadata.

External code and models remain subject to their own
licence terms.

## SAM 3 labelling

The labelling environment uses Python 3.12, PyTorch 2.7.1,
Torchvision 0.22.1, CUDA 12.6 and Transformers 5.6.2.

The SAM 3 checkpoint is stored locally in
`models-analysis/sam3/`. Access must be requested from
Hugging Face.

After validation, run:

```bash
sbatch slurm/label_run.sbatch --export exports/pilot --validation metadata/validation/runs/pilot.jsonl --output outputs/labelling/pilot
```

The script saves binary masks, overlays and a JSONL report.
Previously processed samples are skipped.

Final annotated dataset export is not yet implemented.
