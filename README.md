# Synthetic dataset generation for car-wash hazard detection

Open doors, roof boxes and bike racks can jam or damage an automatic car wash. A camera at the entrance could spot them, but there is no real footage to train it on.

We are building an automatic pipeline that adds hazards to car photos, rejects unrealistic results and labels the rest. The output is a dataset that a hazard detector can later be trained on.

> **Status: development phase.** Checkpoint #1 (11 November 2026, [slides](docs/presentations/checkpoint_1.pdf)) defined the problem, the KPIs and a first design. Checkpoint #2 (2 December 2026, [slides](docs/presentations/checkpoint_2.pdf)) delivered the generation stage. On a pilot of 50 CompCars photos and five opening hazards, 84% of the edits passed a manual check, so the generation KPI is met on this sample. Generation and automatic validation are now implemented. The validation benchmark reached 78.12% agreement with human review on 32 held-out samples. SAM 3 labelling is implemented. Final dataset export and larger-scale evaluation are next.

*Applied Data Science Project, Politecnico di Torino, with LINKS Foundation.*

**Contents:** [Checkpoint #1](#checkpoint-1-problem-and-first-design) · [Checkpoint #2](#checkpoint-2-a-working-generation-stage) · [Where we are now](#where-we-are-now) · [KPIs](#kpis) · [Next steps](#next-steps) · [Repository structure](#repository-structure) · [Hazard classes](#hazard-classes) · [Data and models](#data-and-models)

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

The blue boxes are steps and data, the yellow hexagons are models. The upper part was built and tested for Checkpoint #2. The lower part is the next step.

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
    subgraph NEXT["Next steps"]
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

## Where we are now

| Stage | Status |
| --- | --- |
| Data preprocessing (Qwen2.5-VL-7B metadata enrichment, hazard eligibility) | Done for the pilot |
| Generation (model selection, RigIt, FLUX.1 Kontext) | Done for the pilot: 50 images, five opening hazards |
| Human check of the outputs | Done by hand on the 50 pilot images |
| Automatic validation | Implemented and evaluated: 78.12% test agreement |
| Labelling with SAM 3 | Implemented: 91.67% on a preliminary mask benchmark |
| Generation export | Implemented: images, CSV index and HTML gallery |
| Export of the annotated dataset | Not started |
| Code in this repository | Preprocessing, generation, orchestration, validation and workflow tests |

## Automatic validation

We compare the original and generated images using
Qwen2.5-VL-7B. The model checks the requested hazard,
additional unwanted openings, physical plausibility
and scene preservation.

The method was selected using 47 development samples
and evaluated on 32 held-out samples, grouped by
original image ID.

| Metric | Test result |
| --- | ---: |
| Agreement with human review | 78.12% |
| Acceptance precision | 77.78% |
| Mean inference time | 3.24 s |

The agreement is slightly below the 80% target.
The validator is useful for screening, but still accepts
some unrealistic generations.

See [validation](src/validation), [results](results)
and [notebooks](notebooks) for further details.


## Automatic labelling

SAM 3 segments the requested component in images accepted
by the validation stage. Vehicle filtering removes masks
belonging to background vehicles. Ambiguous predictions
are flagged for review.

The preliminary benchmark achieved 91.67% of masks with
IoU >= 0.5, with a mean IoU of 0.8370.

See [labelling](src/labelling) and [results](results).

## KPIs

| KPI | Target | Status |
| --- | --- | --- |
| **Generation:** can the model draw this hazard? | At least 50% of each class's images pass validation. Classes below this are dropped | **Met on the pilot sample.** 42 of 50 images (84%) passed, and every class is above 50% (lowest: open rear door, 75%). This was measured on a small sample, by manual check and on five classes only. It must be confirmed with automatic validation on more images |
| **Validation:** can we trust the automatic checks? | At least 80% agreement with human review on a sample | **78.12% agreement (25/32).** The target is not met on the held-out test set. Further evaluation and human quality assurance are needed |
| **Labelling:** are the labels usable? | At least 90% of SAM 3 masks reach IoU 0.5 against a hand-labelled sample | **91.67% (11/12).** Target met on the preliminary benchmark |

## Next steps

1. **Automatic validation.** Evaluate the implemented validator on a larger sample and improve rejection of unrealistic generations.
2. **Labelling.** Extend the mask benchmark to more images and all supported classes.
3. **Export.** Check annotation consistency and write the dataset in a format a detector can load (R3).
4. **Scale up.** Run the pipeline on many more CompCars photos than the 50 of the pilot, and add hazard classes beyond the five openings tested so far, such as roof boxes, bike racks and towballs.
5. **Improve generation.** Prompt optimization, robust component detection and refined geometric control, as listed above.
6. **Integration.** Complete setup documentation, dependency management and end-to-end testing.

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
| [generation](src/generation) | Car photo, its metadata and hazard prompt | Edited image and metadata | R1 | Pilot done |
| [validation](src/validation) | Original and edited image, target class | Accepted, rejected or review, with individual check results | R1 | Implemented and benchmarked |
| [labelling](src/labelling) | Accepted image and class | Segmentation mask and class | R2 | Implemented and evaluated |
| [export](src/export) | Images, masks and metadata | Annotated synthetic dataset | R3 | Next |
| [interfaces](src/interfaces) | Sample of accepted and rejected images | Reviewer decisions | Agreement KPI | Manual for now |

Each module's README describes its purpose, input, output and current status. The requirements are listed in [tests](tests).

## Hazard classes

The project covers 23 classes. These 16 are named in the project brief, and we are confirming the rest.

| Group | Classes | Status |
| --- | --- | --- |
| Openings | Doors, trunk, hood, fuel flap, windows, sunroof | Front doors, rear doors, trunk, tailgate and hood tested in the pilot |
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
| Labelling | [SAM 3](https://github.com/facebookresearch/sam3) | Next | Checkpoints require access approval |

Qwen-Image-Edit-2511 and OmniGen2 were tried for editing and discarded (see [Model trials](#model-trials)).

Images are not stored in this repository. We are checking what the licences allow us to publish.

## Scope

- **In scope:** the full pipeline on CompCars, and the labelled dataset.
- **Out of scope:** training the final hazard detector. It is a possible extension if time allows.

## Documents

- [Checkpoint #1 slides](docs/presentations/checkpoint_1.pdf), 11 November 2026
- [Checkpoint #2 slides](docs/presentations/checkpoint_2.pdf), 2 December 2026
- [Project pitch](LINKS_ADSP-Project_Synthetic_dataset_generation_for_car-wash_hazard_detection.pdf), from LINKS Foundation

## Getting started

See [Setup and execution](docs/setup.md) for the local resources, Python environments and commands used to run the pipeline.

## Team

Leonardo Passeri, Alessio D'Aiuto, Antonio Vetrone
