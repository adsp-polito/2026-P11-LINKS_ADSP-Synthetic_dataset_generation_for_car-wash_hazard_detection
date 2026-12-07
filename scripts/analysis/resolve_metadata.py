
import json

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

import argparse

cli = argparse.ArgumentParser()

cli.add_argument(
    "--input",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_v3.jsonl",
)

cli.add_argument(
    "--output",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_resolved.jsonl",
)

cli_args = cli.parse_args()


INPUT = ROOT / cli_args.input
OUTPUT = ROOT / cli_args.output
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

RULES = json.loads(
    (ROOT / "configs/rear_opening_rules.json").read_text()
)

rows = [
    json.loads(line)
    for line in INPUT.read_text().splitlines()
    if line.strip()
]

rear_counts = Counter()
body_counts = Counter()
rear_pov_counts = Counter()

with OUTPUT.open("w", encoding="utf-8") as file:

    for row in rows:

        predictions = row["predictions"]
        sources = row["sources"]

        body_type = predictions["body_type"]
        pov = row["compcars"]["pov"]

        # Preserve the original Qwen prediction
        row["original_rear_prediction"] = (
            predictions.get("rear_opening_type")
        )

        # Resolve rear opening from body type
        rear_type = RULES.get(body_type, "unknown")

        predictions["rear_opening_type"] = rear_type
        sources["rear_opening_type"] = "body_type_rule"

        # Orientation for straight viewpoints
        if pov in {"front", "rear"}:
            predictions["front_direction"] = "not_applicable"
            sources["front_direction"] = "rule"

        # Rear opening compatibility
        if rear_type == "unknown":
            rear_status = "needs_review"

        elif rear_type == "pickup_tailgate":
            rear_status = "not_supported"

        else:
            rear_status = "resolved_by_rule"

        row["rear_opening_status"] = rear_status

        file.write(json.dumps(row) + "\n")

        body_counts[body_type] += 1
        rear_counts[rear_type] += 1

        if pov in {"rear", "rear_3q"}:
            rear_pov_counts[rear_type] += 1

        print(
            row["image_id"],
            "|", body_type,
            "|", rear_type,
            "|", rear_status
        )

print("\nTOTAL:", len(rows))

print("\nBODY TYPES:")
print(body_counts)

print("\nREAR OPENING TYPES:")
print(rear_counts)

print("\nREAR OPENINGS FOR REAR AND REAR_3Q:")
print(rear_pov_counts)

print("\nOutput:", OUTPUT)
