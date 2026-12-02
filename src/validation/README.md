# validation

Rejects edits that are wrong or unrealistic before they are labelled.

> **Status: next step.** Not built yet. In the Checkpoint #2 pilot, the 50 generated images were checked by hand instead.

It checks three things:

| Check | Question | Failures seen so far |
| --- | --- | --- |
| Hazard correctness | Is the requested hazard present, on the right part? | "Open the rear trunk" opened the front hood instead |
| Vehicle preservation | Is the rest of the car, and the background, unchanged? | The editor changed other parts of the car, the background or the camera viewpoint |
| Physical plausibility | Could this happen on a real car? | Doors opening the wrong way or at the wrong angle, crop boundaries and other artifacts |

| | |
| --- | --- |
| **Input** | The original and edited image, and the target class |
| **Output** | Accept or reject, with a score for each check. Rejected images are logged per class |
| **Owner** | To be assigned |
| **Check** | Tests linked to R1. KPI: at least 80% agreement with human review on a sample |

The 50 manual decisions from the pilot (42 valid, 8 invalid) are a first reference set to compare the automatic checks with.
