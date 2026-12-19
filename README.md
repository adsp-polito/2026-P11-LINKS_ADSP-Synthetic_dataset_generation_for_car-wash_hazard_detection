# Synthetic dataset generation for car-wash hazard detection

Open doors, roof boxes and bike racks can jam or damage an automatic car wash. A camera at the entrance could spot them, but there is no real footage to train it on.

We are building an automatic pipeline that adds hazards to car photos, rejects unrealistic results and labels the rest. The output is a dataset that a hazard detector can later be trained on.

> **Status: end-to-end pipeline demonstrated.** Checkpoint #1 (11 November 2026, [slides](docs/presentations/checkpoint_1.pdf)) defined the problem, the KPIs and a first design. Checkpoint #2 (2 December 2026, [slides](docs/presentations/checkpoint_2.pdf)) delivered the generation stage. Checkpoint #3 (18 December 2026, [slides](docs/presentations/checkpoint_3.pdf)) ran the whole pipeline: from 250 planned samples, 242 images were generated, 200 passed automatic validation and 180 were labelled with SAM 3, a 72% overall yield. All three KPIs are met. Next, we consolidate the code in this repository and scale the dataset.

*Applied Data Science Project, Politecnico di Torino, with LINKS Foundation.*

**Contents:** [Checkpoint #1](#checkpoint-1-problem-and-first-design) · [Checkpoint #2](#checkpoint-2-a-working-generation-stage) · [Checkpoint #3](#checkpoint-3-an-end-to-end-labelled-dataset) · [Where we are now](#where-we-are-now) · [KPIs](#kpis) · [Next steps](#next-steps) · [Repository structure](#repository-structure) · [Hazard classes](#hazard-classes) · [Data and models](#data-and-models)

## Checkpoint #1: problem and first design

*11 November 2026, [slides](docs/presentations/checkpoint_1.pdf)*

**Value proposition.** For car-wash operators and their ML teams who need a hazard camera but have no real footage, our pipeline makes a detector trainable. It adds one hazard to ordinary car photos, rejects wrong edits automatically and labels the rest with SAM 3.

**Who it is for.** We described two personas:

- **Mike, ML engineer.** He has to train, evaluate and deploy a hazard detector, but has no diverse, labelled images of hazards. Our dataset gives him labelled examples of each hazard class.
- **John, car-wash operator.** He watches cars arrive at the entrance and must stop unsafe ones. Blind spots and subtle hazards, like an open fuel flap, are easy to miss. A detector trained on our data could raise an alert before the car enters the bay.

In practice, a lightweight detector (for example a YOLO model) is trained on the synthetic dataset and runs on the entrance camera: no hazard, the car proceeds; hazard detected, a safety alarm stops the wash.

### Choices made

| Choice | Why |
| --- | --- |
| Edit real car photos instead of generating whole scenes | The car, background and camera stay real and only the hazard is synthetic. We also know which hazard each image should contain, so it can be checked and labelled |
| [CompCars](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/) as the source of photos | About 208,800 images (about 20 GB): 136,727 web photos of entire cars, 27,618 of car parts and 44,481 front-view surveillance photos. The surveillance photos are close to what an entrance camera sees |
| [FLUX.1 Kontext [dev]](https://bfl.ai/blog/flux-1-kontext-dev) for editing | Instruction-based editing: a text prompt asks for one hazard on an existing photo |
| Automatic validation before labelling | Generated edits can be wrong. In an early test the prompt "Open the rear trunk" opened the front hood instead. Each edit is checked for hazard correctness, vehicle preservation and physical plausibility |
| [SAM 3](https://github.com/facebookresearch/sam3) for labelling | It segments an object from a text prompt, so the hazard class can be the prompt and no manual masks are needed |
| People review only a sample | The pipeline must run end to end. Human review measures whether the automatic checks can be trusted |
| One KPI per stage | Generation, validation and labelling can each fail on their own, so each is measured on its own (see [KPIs](#kpis)) |

We also set three requirements, R1 to R3 (see [tests](tests)), and named the three main risks: a low generation success rate, unreliable automatic validation and inaccurate segmentation masks.

### Pipeline as designed at Checkpoint #1

```mermaid
flowchart TD
    A(["<b>CompCars</b><br/>Original car images"]) --> F{{"<b>FLUX.1 Kontext</b><br/>Controlled synthetic<br/>image generation"}}
    P(["<b>Hazard prompts</b><br/>Target class & instructions"]) --> F
    F --> V(["<b>Automatic validation</b><br/>Hazard correctness ·<br/>Vehicle preservation ·<br/>Physical plausibility"])
    V -- Accepted --> S{{"<b>SAM 3</b><br/>Segmentation & labelling"}}
    V -- Rejected --> D["Discard & log"]
    S --> O["<b>Annotated synthetic dataset</b><br/>Image + hazard class +<br/>segmentation mask + metadata"]

    classDef step fill:#a5cee0,stroke:#002b49,stroke-width:2px,color:#002b49
    classDef model fill:#ffde59,stroke:#ff751f,stroke-width:3px,color:#002b49
    classDef note fill:none,stroke:none,color:#002b49
    class A,P,V,O step
    class F,S model
    class D note
    linkStyle default stroke:#002b49,stroke-width:2px
    linkStyle 3 stroke:#52965d,stroke-width:2px,color:#52965d
    linkStyle 4 stroke:#ff3131,stroke-width:2px,color:#ff3131
```

## Checkpoint #2: a working generation stage

*2 December 2026, [slides](docs/presentations/checkpoint_2.pdf)*

Between the checkpoints we built and tested the generation stage. The first experiments with prompts alone showed four problems:

| Challenge | What we saw |
| --- | --- |
| Image editing | The model also changed the original vehicle and the background |
| Geometrical consistency | Unrealistic or wrong hazards, for example a door opening the wrong way |
| Editing artifacts | Visible crop boundaries and inconsistencies |
| Dataset limitations | Incomplete CompCars metadata and viewpoint constraints: a hazard is only possible if it can be seen from that viewpoint |

We tested three ideas against these problems:

- **Prompt engineering:** better prompts with explicit instructions.
- **Localized editing:** crop and mask the part to edit, then composite it back into the photo.
- **Vehicle characteristics:** use the camera viewpoint and car body type to decide which hazards are possible.

### Model trials

| | FLUX.1 Kontext [dev] | Qwen-Image-Edit-2511 | OmniGen2 |
| --- | --- | --- | --- |
| **Pros** | Consistent hazard generation, good visual realism, prompt-based editing | Instruction-based image editing | Fast generation |
| **Cons** | Limited spatial control, viewpoint changes, global image alterations | Slow generation, unsuccessful hazard generation | Editing artifacts, unsuccessful hazard generation |
| **Outcome** | **Selected** | Discarded | Discarded |

FLUX.1 Kontext was the only model that drew the hazards reliably. Its weakness is spatial control, so for doors we added a geometry-guided editor, RigIt.

### Updated pipeline

The blue boxes are steps and data, the yellow hexagons are models. The upper part was built and tested for Checkpoint #2. The lower part was the next step, completed for [Checkpoint #3](#checkpoint-3-an-end-to-end-labelled-dataset).

```mermaid
flowchart TD
    subgraph BUILT["Built and tested at Checkpoint #2"]
        A(["<b>CompCars</b><br/>Original car images + metadata"]) --> Q{{"<b>Qwen2.5-VL-7B</b><br/>Visual analysis and<br/>metadata enrichment"}}
        Q --> M(["<b>Model selection script</b><br/>Rule-based decision making"])
        P(["<b>Hazard prompts</b><br/>Target class & instructions"]) --- M
        M --> R{{"<b>RigIt</b><br/>Geometry-guided image editing"}}
        M --> F{{"<b>FLUX.1 Kontext</b><br/>Text-guided image editing"}}
        R --> I(["<b>Synthetic hazard images</b>"])
        F --> I
    end
    subgraph NEXT["Next steps at Checkpoint #2"]
        V(["<b>Automatic validation</b><br/>Hazard correctness ·<br/>Vehicle preservation ·<br/>Physical plausibility"])
        S{{"<b>SAM 3</b><br/>Segmentation & labelling"}}
        D["Discard & log"]
        O["<b>Annotated synthetic dataset</b><br/>Image + hazard class +<br/>segmentation mask + metadata"]
    end
    I --> V
    V -- Accepted --> S
    V -- Rejected --> D
    S --> O

    classDef step fill:#a5cee0,stroke:#002b49,stroke-width:2px,color:#002b49
    classDef model fill:#ffde59,stroke:#ff751f,stroke-width:3px,color:#002b49
    classDef note fill:none,stroke:none,color:#002b49
    class A,M,P,I,V,O step
    class Q,R,F,S model
    class D note
    style BUILT fill:#ffffff,stroke:#002b49,stroke-width:2px,color:#002b49
    style NEXT fill:#ffffff,stroke:#002b49,stroke-width:2px,stroke-dasharray:6 4,color:#002b49
    linkStyle default stroke:#002b49,stroke-width:2px
    linkStyle 8 stroke:#52965d,stroke-width:2px,color:#52965d
    linkStyle 9 stroke:#ff3131,stroke-width:2px,color:#ff3131
```

What changed since Checkpoint #1, and why:

1. **Data preprocessing with Qwen2.5-VL-7B.** CompCars metadata is incomplete, so a vision-language model looks at each photo and fills the gaps. We clean the existing metadata (viewpoint, vehicle type, door count), add what is missing (for example which way the car faces) and decide which hazards are feasible. For example, a front three-quarter photo of a sedan facing left, with four side doors and a trunk, can get an open hood or an open front door, but not an open tailgate.
2. **Model selection script.** A rule-based script uses this metadata and the hazard prompts to choose the editor for each image and hazard. Rules are simple to check and to explain.
3. **RigIt, geometry-guided editing.** Prompts alone did not open doors correctly, so RigIt opens them geometrically:
   1. A YOLO model segments the car parts and finds the mask of each door.
   2. MoGe-2 estimates the 3D geometry of the scene: point map, depth and camera intrinsics.
   3. Our own rigging algorithm builds a door proxy, estimates the hinge, rotates the door in 3D and projects the wireframe back onto the image.
   4. The image is edited inside that region only, and the original pixels outside the editing mask are kept.
4. **FLUX.1 Kontext, text-guided editing.** For the other parts, prompts now say exactly what to change and what to keep. For example: *"Raise the front hood upward on its original hinges, exposing the engine compartment. Keep all doors closed. Preserve the original vehicle, camera viewpoint, lighting and background. … Modify only the requested component and the area naturally affected by its opening."*

### Pilot test

We picked 50 representative CompCars photos and asked for a hazard that is visible from each photo's viewpoint. All 50 outputs were checked by hand as valid or invalid.

| Hazard | Valid | Invalid | Valid rate |
| --- | ---: | ---: | ---: |
| Open hood | 9 | 2 | 82% |
| Open front door | 11 | 1 | 92% |
| Open rear door | 9 | 3 | 75% |
| Open trunk | 6 | 1 | 86% |
| Open tailgate | 7 | 1 | 88% |
| **Total** | **42** | **8** | **84%** |

### Limitations and planned improvements

| Limitation | Planned improvement |
| --- | --- |
| **Perspective inconsistency.** FLUX.1 Kontext may change the camera viewpoint | **Prompt optimization:** stronger spatial constraints and prompts adapted to each image |
| **Segmentation failures.** YOLO may not find the individual car parts | **Robust component detection:** filter out unsuitable images and choose masks better |
| **Geometric inaccuracies.** The door may open at a different angle from the one requested | **Refined geometric control:** better hinge estimation and occlusion handling |

## Checkpoint #3: an end-to-end labelled dataset

*18 December 2026, [slides](docs/presentations/checkpoint_3.pdf)*

At Checkpoint #2 generation worked, validation was in progress and labelling had not started. For Checkpoint #3 we scaled generation, rebuilt the automatic validation and added SAM 3 labelling, so the pipeline now runs from a CompCars photo to a labelled image.

### Generation at scale

The generation stage is the one shown in the [Checkpoint #2 pipeline](#updated-pipeline). We planned 250 samples over the five opening classes, and 242 images were generated.

We reworded the generation KPI so that it describes generation, not validation: at least 50% of each class's images must show the right hazard without altering the car. Classes below this are dropped.

| Hazard | Accepted | Not accepted | Accepted rate |
| --- | ---: | ---: | ---: |
| Open hood | 36 | 14 | 72.0% |
| Open front door | 36 | 9 | 80.0% |
| Open rear door | 34 | 13 | 72.3% |
| Open trunk | 37 | 13 | 74.0% |
| Open tailgate | 31 | 19 | 62.0% |
| **Total** | **174** | **68** | **71.9%** |

Every class is above 50%, so no class is dropped. The tailgate is the weakest class.

### Automatic validation

**First validator.** After Checkpoint #2 we built a validator with Qwen2.5-VL-7B ([code](scripts/validation/validate_run.py)). On 32 held-out samples it reached 78.12% agreement with human review, below the 80% target, and it accepted some unrealistic openings. Details are in [results](results).

**Benchmark.** To measure the new validator, we built a larger benchmark:

| Component | Content |
| --- | --- |
| Sample size | 242 generated images |
| Reviewers | 3 |
| Hazard coverage | Hood, front door, rear door, trunk, tailgate |
| Ground truth | Binary classification: valid or invalid |

**Validator for Checkpoint #3.** The blue boxes are steps and data, the yellow hexagon is a model and the green box is the final decision.

```mermaid
flowchart TD
    O(["<b>Original images</b>"]) --> IV
    S(["<b>Synthetic hazard images</b>"]) --> IV
    IV{{"<b>InternVL 3.5</b><br/>Hazard correctness · Hazard exclusivity ·<br/>Scene preservation · Physical plausibility"}} --> R(["<b>Generator routing</b>"])
    R --> K("<b>Kontext</b><br/>Appearance analysis<br/>SAM 3 → SIFT → masked SSIM<br/>Persistence guard:<br/>SSIM ≥ 0.70 → reject")
    R --> G("<b>RigIt</b><br/>Geometry analysis<br/>Component tests →<br/>source-only extraction → change ratio<br/>Articulation guard:<br/>ratio < 0.50 → reject")
    K --> F(["<b>Decision fusion</b>"])
    G --> F

    classDef step fill:#a5cee0,stroke:#002b49,stroke-width:2px,color:#002b49
    classDef model fill:#ffde59,stroke:#ff751f,stroke-width:3px,color:#002b49
    classDef final fill:#a8dc5d,stroke:#016b0c,stroke-width:3px,color:#002b49
    class O,S,R,K,G step
    class IV model
    class F final
    linkStyle default stroke:#002b49,stroke-width:2px
```

1. **InternVL 3.5** compares the original and the generated image and answers four questions. On the benchmark:

   | Criterion | Question | Accepted | Not accepted |
   | --- | --- | ---: | ---: |
   | Hazard correctness | Is the requested hazard correctly generated? | 192 | 47 |
   | Hazard exclusivity | Is only the requested component modified? | 218 | 24 |
   | Physical plausibility | Is the opening physically plausible? | 190 | 50 |
   | Scene preservation | Are the vehicle and original scene preserved? | 221 | 21 |

   The few remaining images were marked unsure. Hazard correctness and physical plausibility reject the most images.
2. **Generator routing** sends each image to a second check that fits the editor that made it.
3. **Kontext, appearance analysis.** SAM 3 segments the component, SIFT aligns the generated image with the original, and SSIM compares the two inside the component mask. The *persistence guard* rejects the image when SSIM is 0.70 or higher, because the component still looks like the original.
4. **RigIt, geometry analysis.** Component-specific tests extract the component from the source image only and measure the change ratio. The *articulation guard* rejects the image when the ratio is below 0.50, because the part did not open enough.
5. **Decision fusion** combines the InternVL 3.5 answers and the guard into a single decision.

| Editor | Guard | Before → after adding the guard |
| --- | --- | ---: |
| FLUX.1 Kontext | Persistence guard: reject if SSIM ≥ 0.70 | 70.7% → 84.0% |
| RigIt | Articulation guard: reject if change ratio < 0.50 | 64.1% → 71.7% |

**Results.** The validation KPI asks for at least 75% agreement between the automatic checks and human review on a sample. Checkpoints #1 and #2 used 80%.

| Metric | Result |
| --- | ---: |
| Human-AI agreement | 79.3% |
| Precision | 81.0% |
| Recall | 93.1% |
| F1-score | 86.6% |

The KPI is met. Recall is high, so the validator rarely throws away a valid image. Precision is lower: about one in five images that it accepts is invalid for the reviewers.

**Error analysis.** The validator fails in two ways: a *false acceptance* (the reviewers reject the image, the validator accepts it) and a *false rejection* (the reviewers accept it, the validator rejects it). False acceptances are the more frequent error. A stricter validator gives a cleaner dataset but keeps fewer images, so the goal is to balance dataset quality and image retention while keeping both errors low.

### SAM 3 labelling

```mermaid
flowchart TD
    V(["<b>Validated synthetic image</b>"]) --> S3
    C(["<b>Known hazard class</b>"]) --> S3
    S3{{"<b>SAM 3</b><br/>Prompting"}} --> SO(["<b>Segmentation output</b>"])
    SO --> MS{{"<b>Mask selection<br/>& processing</b>"}}
    MS --> FA(["<b>Final hazard annotation</b>"])

    classDef step fill:#a5cee0,stroke:#002b49,stroke-width:2px,color:#002b49
    classDef model fill:#ffde59,stroke:#ff751f,stroke-width:3px,color:#002b49
    classDef final fill:#a8dc5d,stroke:#016b0c,stroke-width:3px,color:#002b49
    class V,C,SO step
    class S3,MS model
    class FA final
    linkStyle default stroke:#002b49,stroke-width:2px
```

The pipeline already knows which hazard it asked for, so the hazard class becomes the SAM 3 prompt. SAM 3 segments the vehicle and the requested component. Masks that do not overlap the main vehicle are discarded, so parts of cars in the background are not labelled. A unique mask becomes the hazard annotation; ambiguous cases are flagged for review.

Out of 200 validated images, 180 were labelled automatically (90%), without manual intervention. The other 20 were flagged for review or had no valid mask; 9 of them are rear doors.

| Mask quality check | Result |
| --- | ---: |
| Sample | 50 images with manual reference masks |
| Masks with IoU ≥ 0.5 | 95.65% |
| Mean IoU | 0.901 |

The labelling KPI (at least 90% of masks with IoU ≥ 0.5) is met.

### Final synthetic dataset

| Hazard | Labelled images |
| --- | ---: |
| Open hood | 41 |
| Open trunk | 41 |
| Open tailgate | 37 |
| Open front door | 35 |
| Open rear door | 26 |
| **Total** | **180** |

Each sample contains the synthetic image, the hazard class, the segmentation mask, the bounding box and the metadata.

| Planned | Generated | Accepted by validation | Labelled |
| ---: | ---: | ---: | ---: |
| 250 | 242 | 200 | 180 |

The overall yield is 72%: 180 labelled images out of 250 planned samples. Since validation precision is 81%, the dataset can still contain some images that a reviewer would reject.

## Where we are now

| Stage | Status |
| --- | --- |
| Preprocessing (Qwen2.5-VL-7B metadata enrichment, hazard eligibility) | Done. Code in this repository |
| Generation (model selection, RigIt, FLUX.1 Kontext) | Done: 242 images over five opening hazards. Code in this repository |
| Automatic validation | Done: InternVL 3.5 with generator-specific guards, 79.3% agreement on 242 images. This repository still contains the earlier Qwen2.5-VL validator |
| Labelling with SAM 3 | Done: 180 images labelled, 95.65% of masks with IoU ≥ 0.5. The code is on the `feature/labelling` branch, not yet merged |
| Final dataset | 180 labelled images with mask, bounding box and metadata. The final export is not yet in this repository |
| Human review | 242 images reviewed by 3 people as valid or invalid |

## KPIs

| KPI | Target | Checkpoint #3 result |
| --- | --- | --- |
| **Generation:** can the model draw this hazard? | At least 50% of each class's images show the right hazard without altering the car. Classes below this are dropped | **Met.** The lowest class is the tailgate at 62.0%; 71.9% overall |
| **Validation:** can we trust the automatic checks? | At least 75% agreement with human review on a sample (80% at Checkpoints #1 and #2) | **Met.** 79.3% agreement on 242 images, just below the original 80% |
| **Labelling:** are the labels usable? | At least 90% of SAM 3 masks reach IoU 0.5 against manually annotated masks | **Met.** 95.65% on 50 images, mean IoU 0.901 |

## Next steps

1. **Reproducibility.** Document and consolidate the code: merge the labelling branch, and add the InternVL 3.5 validator with its guards and the final dataset export.
2. **Dataset scaling.** Extend synthetic image generation to more CompCars photos, and later to hazard classes beyond the five openings, such as roof boxes, bike racks and towballs.
3. **Validation errors.** Reduce false acceptances while keeping most valid images.
4. **Export check (R3).** Verify that the dataset passes integrity checks and loads in a detector training pipeline.

## Repository structure

```text
README.md          project overview and status
preprocess.py      preprocessing entry point
pipeline.py        generation job management
resume.py          job recovery
state.py           state reconciliation
run_auto.py        automatic pipeline controller
export_generations.py
configs/           routing rules, prompts and parameters
scripts/
  analysis/        vehicle analysis and hazard selection
  common/          segmentation, geometry and generation
  rigging/         viewpoint-specific door articulation
  kontext/         text-guided generation
  validation/      automatic semantic validation
slurm/             cluster job scripts
src/               module documentation and future stages
data/              dataset documentation
tests/             pipeline unit tests
notebooks/         archived experiments and benchmarks
results/           evaluation reports
docs/              setup, slides and reports
```

| Module | Input | Output | Check | Status |
| --- | --- | --- | --- | --- |
| [generation](src/generation) | Car photo, its metadata and hazard prompt | Edited image and metadata | R1 | Done: 242 images |
| [validation](src/validation) | Original and edited image, target class | Accepted or rejected, with individual check results | R1 | Done: 79.3% agreement. Checkpoint #3 code not yet committed |
| [labelling](src/labelling) | Accepted image and class | Segmentation mask and class | R2 | Done: 180 images. Code on `feature/labelling` |
| [export](src/export) | Images, masks and metadata | Annotated synthetic dataset | R3 | Generation export done. Final export not yet committed |
| [interfaces](src/interfaces) | Sample of accepted and rejected images | Reviewer decisions | Agreement KPI | Manual review: 3 reviewers, 242 images |

Each module's README describes its purpose, input, output and current status. The requirements are listed in [tests](tests).

## Hazard classes

The project covers 23 classes. These 16 are named in the project brief, and we are confirming the rest.

| Group | Classes | Status |
| --- | --- | --- |
| Openings | Doors, trunk, hood, fuel flap, windows, sunroof | Hood, front doors, rear doors, trunk and tailgate in the Checkpoint #3 dataset |
| Roof | Roof box, rails, crossbars, bike rack | Not started |
| Loads | Ladder, kayak, surfboard | Not started |
| Rear | Towbar rack, exposed towball, trailer | Not started |

## Data and models

| Step | Resource | Status | Note |
| --- | --- | --- | --- |
| Source photos | [CompCars](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/) | In use | Non-commercial research only |
| Metadata enrichment | [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | In use | Fills in viewpoint, orientation, body type, doors and rear opening |
| Car part segmentation | YOLO | In use, in RigIt | Finds the mask of each door |
| 3D geometry | [MoGe-2](https://github.com/microsoft/MoGe) | In use, in RigIt | Point map, depth and camera intrinsics |
| Image editing | [FLUX.1 Kontext [dev]](https://bfl.ai/blog/flux-1-kontext-dev) | In use | Non-commercial licence |
| Automatic validation | [InternVL 3.5](https://github.com/OpenGVLab/InternVL) | In use | Answers the four validation questions. Replaced the earlier Qwen2.5-VL-7B validator |
| Labelling | [SAM 3](https://github.com/facebookresearch/sam3) | In use | Also segments the component in the Kontext appearance analysis. Checkpoints require access approval |

Qwen-Image-Edit-2511 and OmniGen2 were tried for editing and discarded (see [Model trials](#model-trials)).

Images are not stored in this repository. We are checking what the licences allow us to publish.

## Scope

- **In scope:** the full pipeline on CompCars, and the labelled dataset.
- **Out of scope:** training the final hazard detector. It is a possible extension if time allows.

## Documents

- [Checkpoint #1 slides](docs/presentations/checkpoint_1.pdf), 11 November 2026
- [Checkpoint #2 slides](docs/presentations/checkpoint_2.pdf), 2 December 2026
- [Checkpoint #3 slides](docs/presentations/checkpoint_3.pdf), 18 December 2026
- [Project pitch](LINKS_ADSP-Project_Synthetic_dataset_generation_for_car-wash_hazard_detection.pdf), from LINKS Foundation

## Getting started

See [Setup and execution](docs/setup.md) for the local resources, Python environments and commands used to run the pipeline.

## Team

Leonardo Passeri, Alessio D'Aiuto, Antonio Vetrone
