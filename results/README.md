# results

Evaluation outputs that show whether the pipeline meets its targets.

| Report | Target | Status |
| --- | --- | --- |
| Pass rate per class | At least 50% of each class's images pass validation | Met on the 50-image pilot (84%, see below) |
| Agreement with human review | At least 80% on a sample | 78.12% on the held-out test set (target not met) |
| Mask quality | At least 90% of masks reach IoU 0.5 against a hand-labelled sample | 91.67% on the preliminary benchmark |

## Checkpoint #2 pilot

50 CompCars photos, one opening hazard each, checked by hand.

| Hazard | Valid | Invalid | Valid rate |
| --- | ---: | ---: | ---: |
| Open hood | 9 | 2 | 82% |
| Open front door | 11 | 1 | 92% |
| Open rear door | 9 | 3 | 75% |
| Open trunk | 6 | 1 | 86% |
| Open tailgate | 7 | 1 | 88% |
| **Total** | **42** | **8** | **84%** |

These are manual decisions on a small sample. The pass rate will be measured again with automatic validation on more images.

Commit the reports and their configuration. Generated images stay out of git.


## Automatic validation benchmark

A separate benchmark of 79 completed generations was
reviewed by hand.

| Human decision | Images |
| --- | ---: |
| Accepted | 54 |
| Rejected | 22 |
| Review | 3 |
| Total | 79 |

The benchmark was divided into 47 development samples
and 32 held-out test samples. Images derived from the
same original photo were kept in the same split.

### Development experiments

| Method | Agreement |
| --- | ---: |
| Qwen2.5-VL V1 | 70.21% |
| Qwen2.5-VL V2 | 23.40% |
| Qwen V2 without input suitability check | 63.83% |
| Hybrid validation | 63.83% |
| Qwen V1 with quantitative guard | 68.09% |

Qwen V1 was selected before evaluating the held-out test set.

### Held-out test results

Rows are human decisions. Columns are automatic decisions.

| Human decision | Accepted | Rejected | Review |
| --- | ---: | ---: | ---: |
| Accepted | 21 | 1 | 0 |
| Rejected | 5 | 4 | 0 |
| Review | 1 | 0 | 0 |

| Metric | Result |
| --- | ---: |
| Agreement | 25/32 (78.12%) |
| Acceptance precision | 21/27 (77.78%) |
| Valid images accepted | 21/22 (95.45%) |
| Invalid images accepted | 5/9 (55.56%) |
| Mean inference time | 3.24 s |

The agreement is close to the project target, but does
not reach 80%. The small benchmark limits the conclusions
that can be drawn about performance on larger datasets.

Human quality assurance is still needed before the generated
images are included in the final annotated dataset.

See the [validation notebooks](../notebooks) for the
experimental approaches and archived implementations.

## Labelling benchmark

SAM 3 was evaluated against manually annotated component masks.

| Hazard | Samples | IoU >= 0.5 | Mean IoU |
| --- | ---: | ---: | ---: |
| Front door | 4 | 4 | 0.9347 |
| Rear door | 4 | 3 | 0.6357 |
| Hood | 1 | 1 | 0.9778 |
| Tailgate | 3 | 3 | 0.9280 |
| Total | 12 | 11 | 0.8370 |

The success rate is 91.67%, above the 90% target on this
sample. The unresolved rear door counts as a failure.

The benchmark covers six original vehicles and four classes.
Further evaluation on a larger sample is needed.
