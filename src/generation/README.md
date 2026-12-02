# generation

Adds one hazard to a car photo.

> **Status: pilot done.** Built and tested for Checkpoint #2 on 50 CompCars photos and five opening hazards. 84% of the outputs passed a manual check. The code is not in this folder yet.

| | |
| --- | --- |
| **Input** | A CompCars photo with its metadata, and a hazard prompt (target class and instruction) |
| **Output** | The edited image and its metadata: source photo, enriched metadata, hazard class, editor used, prompt, seed, model version |
| **Owner** | To be assigned |
| **Check** | Tests linked to R1. KPI: at least 50% of each class's images pass validation |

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

## Known limitations

| Limitation | Planned improvement |
| --- | --- |
| FLUX.1 Kontext may change the camera viewpoint | Stronger spatial constraints and prompts adapted to each image |
| YOLO may not find the individual car parts | Filter out unsuitable images and choose masks better |
| The door may open at a different angle from the one requested | Better hinge estimation and occlusion handling |
