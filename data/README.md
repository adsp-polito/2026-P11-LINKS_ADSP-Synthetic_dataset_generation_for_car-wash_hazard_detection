# data

Inputs for the pipeline.

**No images are stored in this repository.** CompCars is licensed for non-commercial research only and does not allow redistribution, and the full dataset is about 20 GB.

| Folder | Content | In git? |
| --- | --- | --- |
| `raw/` | CompCars photos, downloaded locally | No |
| `prompts/` | One entry per hazard class: target class and editing instruction | Yes |
| `manifests/` | Lists of the source photos selected for each class and viewpoint, with their enriched metadata | Yes |

## Enriched metadata

CompCars metadata is incomplete, so [generation](../src/generation) first completes it with Qwen2.5-VL-7B. Each photo gets these fields:

| Field | Example |
| --- | --- |
| Viewpoint | Front 3/4 |
| Front direction | Left |
| Body type | Sedan |
| Side doors | 4 |
| Rear opening | Trunk |

These fields decide which hazards are possible on each photo and which editor is used.

Download steps will be added with the first code.
