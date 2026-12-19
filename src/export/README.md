# export

Collects generated images and their metadata for the following
stages of the pipeline.

> **Status: generation export implemented.** The final
> annotated dataset was produced for Checkpoint #3, but its
> export code is not yet in this repository.

## Generation export

The script `export_generations.py` collects completed generation
jobs into a separate directory.

| | |
| --- | --- |
| **Input** | Generation state and output images |
| **Output** | Original images, generated images, CSV index and HTML gallery |
| **Check** | Output images must exist and be readable |

Each original image is copied once, even when several hazards
are generated from it.

The index records the source image, requested hazard, viewpoint,
editor and generation status. It is used by the validation stage.

A completed generation is not necessarily a valid generation.
Image quality is checked separately by
[validation](../validation).

## Final dataset export

This stage collects images, segmentation masks, hazard
classes and metadata after [labelling](../labelling).

For Checkpoint #3 it produced 180 samples. Each sample
contains the synthetic image, the hazard class, the
segmentation mask, the bounding box and the metadata.

| Hazard | Samples |
| --- | ---: |
| Open hood | 41 |
| Open trunk | 41 |
| Open tailgate | 37 |
| Open front door | 35 |
| Open rear door | 26 |
| **Total** | **180** |

The R3 checks, annotation consistency and loading in a
training pipeline, are still to be done.

| | |
| --- | --- |
| **Input** | Accepted images, masks and metadata |
| **Output** | Annotated synthetic dataset |
| **Owner** | To be assigned |
| **Check** | R3: annotation consistency and compatibility with the target training pipeline |

Generated images and local metadata are not committed to git.
