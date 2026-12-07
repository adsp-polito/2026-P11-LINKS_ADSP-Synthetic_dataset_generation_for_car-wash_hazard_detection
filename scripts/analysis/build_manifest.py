
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

import argparse

cli = argparse.ArgumentParser()

cli.add_argument(
    "--input",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_eligible.jsonl",
)

cli.add_argument(
    "--output",
    type=Path,
    default=ROOT / "metadata/manifests/generation_test.jsonl",
)

cli_args = cli.parse_args()


INPUT = ROOT / cli_args.input

OUTPUT = ROOT / cli_args.output
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


rows = [
    json.loads(line)
    for line in INPUT.read_text().splitlines()
    if line.strip()
]

jobs = []

for row in rows:

    metadata = row["predictions"]

    image_path = ROOT / row["image_path"]

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    for candidate in row["hazard_eligibility"]:

        if candidate["status"] != "eligible":
            continue

        hazard = candidate["hazard"]

        job = {
            "job_id": f"{row['image_id']}__{hazard}",
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "pov": metadata["pov"],
            "front_direction": metadata["front_direction"],
            "body_type": metadata["body_type"],
            "rear_opening_type": metadata["rear_opening_type"],
            "side_door_count": metadata["side_door_count"],
            "hazard": hazard,
            "model": candidate["model"],
            "status": "pending",
        }

        jobs.append(job)


# Validate unique job IDs

job_ids = {job["job_id"] for job in jobs}

assert len(job_ids) == len(jobs), "Duplicate jobs"


# Save manifest

if OUTPUT.exists():
    raise FileExistsError(
        f"Manifest already exists: {OUTPUT}"
    )

with OUTPUT.open("w", encoding="utf-8") as file:

    for job in jobs:
        file.write(json.dumps(job) + "\n")


# Report

print("TOTAL JOBS:", len(jobs))

print("\nUNIQUE IMAGES:")
print(len({job["image_id"] for job in jobs}))

print("\nMODEL DISTRIBUTION:")
print(Counter(job["model"] for job in jobs))

print("\nHAZARD DISTRIBUTION:")
print(Counter(job["hazard"] for job in jobs))

print("\nPOV DISTRIBUTION:")
print(Counter(job["pov"] for job in jobs))

print("\nSTATUS:")
print(Counter(job["status"] for job in jobs))

print("\nOutput:", OUTPUT)
