# labelling

Adds one segmentation mask and class to each accepted image with [SAM 3](https://github.com/facebookresearch/sam3).

> **Status: next step.** Not started. It follows automatic [validation](../validation).

SAM 3 segments an object from a text prompt, so the hazard class (for example "open hood") can be the prompt. The pipeline already knows which hazard each image should contain, so no manual labelling is needed.

| | |
| --- | --- |
| **Input** | An accepted image and its hazard class |
| **Output** | A segmentation mask and class for the hazard |
| **Owner** | To be assigned |
| **Check** | Tests linked to R2. KPI: at least 90% of masks reach IoU 0.5 against a hand-labelled sample |

To measure the KPI, we will hand-label the hazard in a sample of accepted images and compare those masks with SAM 3's.
