# results

Evaluation outputs that show whether the pipeline meets its targets.

| Report | Target | Status at Checkpoint #3 |
| --- | --- | --- |
| Accepted rate per class | At least 50% of each class's images show the right hazard without altering the car | Met: lowest class 62.0% (tailgate), 71.9% overall |
| Agreement with human review | At least 75% on a sample (80% at Checkpoints #1 and #2) | Met: 79.3% on 242 images |
| Mask quality | At least 90% of masks reach IoU 0.5 against manually annotated masks | Met: 95.65% on 50 images, mean IoU 0.901 |

## Checkpoint #3

### Generation

| Hazard | Accepted | Not accepted | Accepted rate |
| --- | ---: | ---: | ---: |
| Open hood | 36 | 14 | 72.0% |
| Open front door | 36 | 9 | 80.0% |
| Open rear door | 34 | 13 | 72.3% |
| Open trunk | 37 | 13 | 74.0% |
| Open tailgate | 31 | 19 | 62.0% |
| **Total** | **174** | **68** | **71.9%** |

### Validation

Benchmark: 242 generated images, reviewed by 3 people as valid or invalid. Validator: InternVL 3.5 with generator-specific guards (see [validation](../src/validation)).

| Metric | Result |
| --- | ---: |
| Human-AI agreement | 79.3% |
| Precision | 81.0% |
| Recall | 93.1% |
| F1-score | 86.6% |

### Labelling

Out of 200 validated images, 180 were labelled automatically (90%). On 50 images with manual reference masks, 95.65% of the SAM 3 masks reach IoU 0.5, with a mean IoU of 0.901.

### End-to-end

| Planned | Generated | Accepted by validation | Labelled | Yield |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 242 | 200 | 180 | 72% |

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

These are manual decisions on a small sample. See [Checkpoint #3](#checkpoint-3) for the results on 242 images.

Commit the reports and their configuration. Generated images stay out of git.


## First validator benchmark (Qwen2.5-VL, after Checkpoint #2)

Before the Checkpoint #3 validator, a first benchmark of 79
completed generations was reviewed by hand.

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
