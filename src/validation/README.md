# validation

Checks generated images before they are labelled.

> **Status: done for Checkpoint #3.** The validator uses
> InternVL 3.5 with generator-specific guards. It reached 79.3%
> agreement with human review on 242 images, above the 75%
> target. Its code is not yet in this repository: the script
> committed here is the earlier Qwen2.5-VL validator.

| | |
| --- | --- |
| **Input** | Original image, generated image, requested hazard and the editor that made it |
| **Output** | Accepted or rejected, with individual check results |
| **Model** | InternVL 3.5, with SAM 3 for the Kontext guard |
| **Check** | At least 75% agreement with human review on a sample (80% at Checkpoints #1 and #2) |

## How it works

1. **InternVL 3.5** compares the original and the generated image and answers four questions.

   | Check | Question |
   | --- | --- |
   | Hazard correctness | Is the requested hazard correctly generated? |
   | Hazard exclusivity | Is only the requested component modified? |
   | Physical plausibility | Is the opening physically plausible? |
   | Scene preservation | Are the vehicle and original scene preserved? |

2. **Generator routing** sends each image to a second check that fits the editor that made it.
3. **Kontext, appearance analysis.** SAM 3 segments the component, SIFT aligns the generated image with the original, and SSIM compares them inside the component mask. The *persistence guard* rejects the image when SSIM is 0.70 or higher: the component still looks like the original.
4. **RigIt, geometry analysis.** Component-specific tests extract the component from the source image only and measure the change ratio. The *articulation guard* rejects the image when the ratio is below 0.50: the part did not open enough.
5. **Decision fusion** combines the InternVL 3.5 answers and the guard into one decision.

| Editor | Guard | Before → after adding the guard |
| --- | --- | ---: |
| FLUX.1 Kontext | Persistence guard: reject if SSIM ≥ 0.70 | 70.7% → 84.0% |
| RigIt | Articulation guard: reject if change ratio < 0.50 | 64.1% → 71.7% |

## Benchmark

| Component | Content |
| --- | --- |
| Sample size | 242 generated images |
| Reviewers | 3 |
| Hazard coverage | Hood, front door, rear door, trunk, tailgate |
| Ground truth | Binary classification: valid or invalid |

InternVL 3.5 answers on the benchmark:

| Check | Accepted | Not accepted |
| --- | ---: | ---: |
| Scene preservation | 221 | 21 |
| Hazard exclusivity | 218 | 24 |
| Physical plausibility | 190 | 50 |
| Hazard correctness | 192 | 47 |

The few remaining images were marked unsure.

## Results

| Metric | Result |
| --- | ---: |
| Human-AI agreement | 79.3% |
| Precision | 81.0% |
| Recall | 93.1% |
| F1-score | 86.6% |

Recall is high, so the validator rarely rejects a valid image.
Precision is lower: about one in five accepted images is
invalid for the reviewers.

## Error analysis

| Error | Reviewers | Validator | Effect |
| --- | --- | --- | --- |
| False acceptance | Rejected | Accepted | A wrong image reaches the dataset |
| False rejection | Accepted | Rejected | A good image is lost |

False acceptances are the more frequent error. A stricter
validator gives a cleaner dataset but keeps fewer images, so
the next step is to reduce false acceptances while keeping
most valid images.

## Earlier version: Qwen2.5-VL-7B

After Checkpoint #2 we built a first validator with
Qwen2.5-VL-7B. It answered the same four questions with yes,
no or uncertain, and sent images with an uncertain answer to
review.

It was evaluated on 79 manually reviewed images, split into
47 development and 32 test samples, grouped by original
image ID.

| Metric | Development | Test |
| --- | ---: | ---: |
| Agreement with human review | 70.21% | 78.12% |
| Acceptance precision | 72.50% | 77.78% |
| Mean inference time | 3.19 s | 3.24 s |

It stayed below the 80% target and accepted some unrealistic
openings. The Checkpoint #3 validator above replaced it.

Its script is
[scripts/validation/validate_run.py](../../scripts/validation/validate_run.py).
It reads the generation export, writes the individual
decisions to a JSONL file and can skip samples already
processed when resuming a run.

Further results and experiments are available in
[results](../../results) and [notebooks](../../notebooks).
