# labelling

Segments the requested hazard in generated images using SAM 3.

> **Status: implemented and evaluated on a preliminary benchmark.**

## How it works

1. Read the images accepted by the validation stage.
2. Segment the main vehicle.
3. Segment the requested component using hazard-specific prompts.
4. Discard masks with less than 80% overlap with the vehicle.
5. Accept a unique candidate or flag ambiguous cases for review.

The model runs in FP32 on a single RTX 2080 Ti.

## Benchmark results

| Hazard | Samples | IoU >= 0.5 | Mean IoU |
| --- | ---: | ---: | ---: |
| Front door | 4 | 4 | 0.9347 |
| Rear door | 4 | 3 | 0.6357 |
| Hood | 1 | 1 | 0.9778 |
| Tailgate | 3 | 3 | 0.9280 |
| Total | 12 | 11 | 0.8370 |

The observed success rate is 91.67%, above the 90% target.
The unresolved sample is counted as a failure.

The benchmark covers six original vehicles and four hazard
classes. Further evaluation, including trunk openings, is needed.

## Limitations

A unique mask does not guarantee that the requested hazard
is present. Generation quality must be checked separately.
