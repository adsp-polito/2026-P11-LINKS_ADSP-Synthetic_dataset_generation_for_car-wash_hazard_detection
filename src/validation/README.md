# validation

Checks generated images before they are labelled.

> **Status: implemented and tested on a pilot benchmark.**
> The agreement with human review is 78.12% on the held-out
> test set, slightly below the 80% target.

| | |
| --- | --- |
| **Input** | Original image, generated image and requested hazard |
| **Output** | Accepted, rejected or review, with individual check results |
| **Model** | Qwen2.5-VL-7B |
| **Check** | At least 80% agreement with human review |

## How it works

The model compares the original and generated images and
answers four questions.

| Check | Question |
| --- | --- |
| Hazard correctness | Is the requested component open? |
| Hazard exclusivity | Are there any unwanted additional openings? |
| Physical plausibility | Is the opening realistic and free from significant artifacts? |
| Scene preservation | Are the vehicle, viewpoint and background preserved? |

Each answer is yes, no or uncertain.

- Accepted: all four answers are yes.
- Rejected: at least one answer is no.
- Review: no negative answers, but at least one uncertain answer.

## Benchmark

We manually reviewed 79 generated images. The benchmark was
split into 47 development samples and 32 test samples,
grouped by original image ID to avoid overlap.

| Metric | Development | Test |
| --- | ---: | ---: |
| Agreement with human review | 70.21% | 78.12% |
| Acceptance precision | 72.50% | 77.78% |
| Mean inference time | 3.19 s | 3.24 s |

We also tested local crops, quantitative image similarity,
hybrid decision rules and Qwen3-VL Thinking.

The first Qwen2.5-VL approach was retained because it gave
the best overall development agreement among the tested
configurations while keeping inference simple and fast.

## Execution

The operational validator is
[scripts/validation/validate_run.py](../../scripts/validation/validate_run.py).

It reads the generation export and writes the individual
decisions to a JSONL file. Previously processed samples
can be skipped when resuming an existing validation run.

## Limitations

The current validator can accept unrealistic openings.
The benchmark is small and the 80% target has not been reached.

Automatic validation is therefore a screening step, not
a replacement for human quality assurance.

Further results and experiments are available in
[results](../../results) and [notebooks](../../notebooks).
