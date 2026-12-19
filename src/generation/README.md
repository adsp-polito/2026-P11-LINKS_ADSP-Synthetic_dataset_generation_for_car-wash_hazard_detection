# generation

Adds one hazard to a car photo.

> **Status: done.** Piloted for Checkpoint #2 on 50 CompCars photos (84% passed a manual check), then run for Checkpoint #3 on 242 images over five opening hazards (71.9% accepted, every class above 50%). The implementation is available in the scripts folder.

| | |
| --- | --- |
| **Input** | A CompCars photo with its metadata, and a hazard prompt (target class and instruction) |
| **Output** | The edited image and its metadata: source photo, enriched metadata, hazard class, editor used, prompt, seed, model version |
| **Owner** | To be assigned |
| **Check** | Tests linked to R1. KPI: at least 50% of each class's images show the right hazard without altering the car |

## How it works

1. **Metadata enrichment.** [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) looks at the photo and completes the CompCars metadata: viewpoint, which way the car faces, body type, number of side doors and type of rear opening (trunk or tailgate).
2. **Hazard eligibility.** Only hazards that can be seen from that viewpoint, and that exist on that body type, are allowed.
3. **Model selection.** A rule-based script chooses the editor for each image and hazard.
4. **Editing**, with one of two editors:
   - **RigIt, geometry-guided.** For doors, where prompts alone were not reliable. A YOLO model segments the door, [MoGe-2](https://github.com/microsoft/MoGe) estimates depth, a point map and camera intrinsics, and our rigging algorithm estimates the hinge and rotates a door proxy in 3D. The image is then edited only inside the projected region, and the original pixels outside the editing mask are kept.
   - **[FLUX.1 Kontext [dev]](https://bfl.ai/blog/flux-1-kontext-dev), text-guided.** For the other parts. Each prompt names the part to change and lists what must not change: the other parts, the vehicle, the camera position and framing, lighting and background.

Qwen-Image-Edit-2511 and OmniGen2 were also tried and discarded: they often failed to draw the hazard, and were slow or left editing artifacts.

## Pilot results

| Hazard | Valid | Invalid | Valid rate |
| --- | ---: | ---: | ---: |
| Open hood | 9 | 2 | 82% |
| Open front door | 11 | 1 | 92% |
| Open rear door | 9 | 3 | 75% |
| Open trunk | 6 | 1 | 86% |
| Open tailgate | 7 | 1 | 88% |
| **Total** | **42** | **8** | **84%** |

Every class is above the 50% target. The sample is small and was checked by hand, so the result must be confirmed with automatic [validation](../validation) on more images.

## Checkpoint #3 results

250 samples were planned and 242 images were generated.

| Hazard | Accepted | Not accepted | Accepted rate |
| --- | ---: | ---: | ---: |
| Open hood | 36 | 14 | 72.0% |
| Open front door | 36 | 9 | 80.0% |
| Open rear door | 34 | 13 | 72.3% |
| Open trunk | 37 | 13 | 74.0% |
| Open tailgate | 31 | 19 | 62.0% |
| **Total** | **174** | **68** | **71.9%** |

Every class is above the 50% target, so no class is dropped. The tailgate is the weakest class.

## Known limitations

| Limitation | Planned improvement |
| --- | --- |
| FLUX.1 Kontext may change the camera viewpoint | Stronger spatial constraints and prompts adapted to each image |
| YOLO may not find the individual car parts | Filter out unsuitable images and choose masks better |
| The door may open at a different angle from the one requested | Better hinge estimation and occlusion handling |


## Implementation

The generation stage uses two editors. RigIt handles door
openings, while FLUX.1 Kontext handles the hood, trunk and
tailgate.

The editor is selected according to the vehicle metadata,
viewpoint and requested hazard.

| Script | Purpose |
| --- | --- |
| `scripts/common/segment.py` | Car part segmentation with YOLO |
| `scripts/common/geometry.py` | Scene geometry estimation with MoGe-2 |
| `scripts/common/encode.py` | Text embeddings for RigIt |
| `scripts/common/generate.py` | RigIt image generation |
| `scripts/common/composite.py` | Restore unchanged image regions |
| `scripts/rigging/` | Viewpoint-specific door articulation |
| `scripts/kontext/generate.py` | Prompt-based image editing |

### RigIt

The door mask and estimated 3D geometry are used to build a
polygon-based proxy of the door. The proxy is rotated around
an estimated hinge and projected back onto the image.

The resulting wireframes guide RigIt during generation.
A final compositing step preserves the original pixels
outside the editing mask.

The default opening angles depend on the viewpoint.

| Viewpoint | Front door | Rear door |
| --- | ---: | ---: |
| Front 3/4 | 45 degrees | 30 degrees |
| Side | 60 degrees | 60 degrees |
| Rear 3/4 | 45 degrees | 45 degrees |

### FLUX.1 Kontext

Kontext edits the original image using a text instruction.
It is used for openings that are not currently handled by
our geometry-guided pipeline.

Unlike RigIt, the selected Kontext workflow does not apply
a final mask-based compositing step. Unwanted changes to
the vehicle or scene remain a known limitation.

## Execution

Generation jobs are submitted through Slurm.
The job scripts are available in [slurm](../../slurm).

Prompts, routing rules and generation parameters are stored
in [configs](../../configs).

The earlier geometry, compositing and batch inference
experiments are documented in the
[generation notebook](../../notebooks/02_generation_experiments.ipynb).
