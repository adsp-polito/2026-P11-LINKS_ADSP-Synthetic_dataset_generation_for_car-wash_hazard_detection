# tests

Each test is linked to a functional requirement, so a passing test is evidence that the requirement is met.

| ID | Requirement | Acceptance | Status |
| --- | --- | --- | --- |
| R1 | **Generate hazard scenarios.** The system generates synthetic images of hazards such as open doors, hoods and trunks | Generated images are reviewed to verify that the requested hazards are clearly represented | Checkpoint #3: 242 images reviewed by 3 people, 71.9% accepted, every class above 50%. Workflow unit tests available; visual quality assessed separately |
| R2 | **Generate labelled annotations.** The system produces segmentation masks and labels for the safety-critical objects in each image | A reviewer verifies that masks and labels match the corresponding objects | Checkpoint #3: 180 images labelled. On 50 images with manual masks, 95.65% of masks reach IoU 0.5 (mean IoU 0.901). No automated tests yet |
| R3 | **Validate and export the dataset.** The system checks annotation consistency and exports the images and labels | The dataset passes integrity checks and loads in the target training pipeline | A 180-sample dataset was assembled. Integrity checks and loading in a training pipeline are not yet tested |

Name test files after the requirement they cover, for example `test_r1_generation.py`.


## Pipeline unit tests

| Test file | Purpose |
| --- | --- |
| `test_state.py` | Generation state and output verification |
| `test_resume.py` | Job recovery and submission logic |

Run the tests from the repository root:

```bash
python -m pytest -q tests/
```

These tests check pipeline behaviour. They do not measure
visual generation quality or segmentation accuracy.

See [results](../results) for the empirical evaluation.
