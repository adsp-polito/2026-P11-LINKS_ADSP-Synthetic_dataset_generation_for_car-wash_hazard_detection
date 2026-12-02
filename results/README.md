# results

Evaluation outputs that show whether the pipeline meets its targets.

| Report | Target | Status |
| --- | --- | --- |
| Pass rate per class | At least 50% of each class's images pass validation | Met on the 50-image pilot (84%, see below) |
| Agreement with human review | At least 80% on a sample | Not measured yet |
| Mask quality | At least 90% of masks reach IoU 0.5 against a hand-labelled sample | Not measured yet |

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
