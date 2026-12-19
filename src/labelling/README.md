# labelling

Segments the requested hazard in validated images with [SAM 3](https://github.com/facebookresearch/sam3).

> **Status: done for Checkpoint #3.** 180 of 200 validated
> images were labelled automatically, and 95.65% of the masks
> reach IoU 0.5 against manual masks. The code is on the
> `feature/labelling` branch, not yet merged.

| | |
| --- | --- |
| **Input** | A validated image and its known hazard class |
| **Output** | The final hazard annotation: segmentation mask and class |
| **Check** | Tests linked to R2. KPI: at least 90% of masks reach IoU 0.5 against manually annotated masks |

## How it works

1. Read the images accepted by [validation](../validation).
2. Use the known hazard class as the SAM 3 prompt: the pipeline already knows which hazard it asked for.
3. Segment the main vehicle, then the requested component.
4. Select the mask: discard masks that do not overlap the main vehicle, so parts of cars in the background are not labelled.
5. Accept a unique candidate as the final hazard annotation, or flag ambiguous cases for review.

## Checkpoint #3 results

Out of 200 validated images, 180 were labelled automatically
(90%), without manual intervention. The other 20 were flagged
for review or had no valid mask.

| Hazard | Labelled |
| --- | ---: |
| Open hood | 41 |
| Open trunk | 41 |
| Open tailgate | 37 |
| Open front door | 35 |
| Open rear door | 26 |
| **Total** | **180** |

Of the 20 images not labelled, 9 are rear doors, 4 tailgates and 3 trunks; the other 4 are front doors and hoods.

| Mask quality check | Result |
| --- | ---: |
| Sample | 50 images with manual reference masks |
| Masks with IoU ≥ 0.5 | 95.65% |
| Mean IoU | 0.901 |

The KPI is met.

## Limitations

A unique mask does not guarantee that the requested hazard is
present. That is checked by [validation](../validation), whose
precision is 81%, so a few labelled images can still be ones
a reviewer would reject.
