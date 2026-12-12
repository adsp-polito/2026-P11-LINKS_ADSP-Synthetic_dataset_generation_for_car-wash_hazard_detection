# notebooks

Pilot experiments, model comparisons and design decisions.

| Notebook | Content |
| --- | --- |
| [Vehicle analysis](01_vehicle_analysis_experiments.ipynb) | Earlier Qwen metadata enrichment approaches |
| [Generation](02_generation_experiments.ipynb) | Door geometry, Kontext compositing and batch inference |
| [Validation benchmark](03_validation_benchmark.ipynb) | Human annotations, development and test results |
| [Validation experiments](04_validation_experiments.ipynb) | Local validation, image similarity, hybrid rules and Qwen3 |
| [Labelling](05_labelling_experiments.ipynb) | SAM 3 prompts, mask selection and IoU benchmark |

These notebooks preserve the experiments that led to the
current implementation.

Historical scripts are included as documented source code.
They are not intended to run directly, since they depend on
local models, datasets and computing environments.

The operational pipeline is implemented separately.
The final course notebook will be added when the full
pipeline is complete.
