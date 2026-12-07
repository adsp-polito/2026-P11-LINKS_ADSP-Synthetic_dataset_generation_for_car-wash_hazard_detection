# data

Inputs for the pipeline.

**No images are stored in this repository.** CompCars is licensed for non-commercial research only and does not allow redistribution.

| Path | Content | In git? |
| --- | --- | --- |
| `datasets/compcars/raw/` | CompCars photos and metadata | No |
| `configs/` | Hazard rules, editing prompts and generation parameters | Yes |
| `metadata/original/` | Index of the original dataset | No |
| `metadata/runs/` | Selected images, enriched metadata and generation manifests | No |

## Enriched metadata

CompCars metadata is incomplete, so Qwen2.5-VL-7B fills in the missing information where possible.

| Field | Example |
| --- | --- |
| Viewpoint | Front 3/4 |
| Front direction | Left |
| Body type | Sedan |
| Side doors | 4 |
| Rear opening | Trunk |

These fields decide which hazards are possible on each photo and which editor is used.

## Preprocessing

The preprocessing stage is managed by `preprocess.py`.

1. Build an index from the CompCars images and metadata.
2. Select a subset of images across different viewpoints and body types.
3. Enrich the metadata with Qwen2.5-VL-7B.
4. Resolve missing or inconsistent vehicle information.
5. Check which hazards are feasible.
6. Build a generation manifest and assign an editor to each job.

The rules and editing prompts are stored in [configs](../configs). The implementation is in [scripts/analysis](../scripts/analysis).

Once the dataset index and the required environment are ready, a pilot run can be prepared from the repository root:

```bash
sbatch slurm/preprocess.sbatch --run pilot --samples 25 --seed 43
```

Each run has its own metadata directory. The generated manifest is passed to the generation stage.

Earlier vehicle analysis experiments are documented in the [notebooks](../notebooks) folder.
