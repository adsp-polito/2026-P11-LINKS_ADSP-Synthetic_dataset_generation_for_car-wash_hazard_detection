# export

Collects generated images and their metadata for the following
stages of the pipeline.

> **Status: partially implemented.** The generation export is
> available. The final annotated dataset export will follow
> labelling.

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

This stage will collect images, segmentation masks, hazard
classes and metadata after [labelling](../labelling).

| | |
| --- | --- |
| **Input** | Accepted images, masks and metadata |
| **Output** | Annotated synthetic dataset |
| **Owner** | To be assigned |
| **Check** | R3: annotation consistency and compatibility with the target training pipeline |

Generated images and local metadata are not committed to git.
