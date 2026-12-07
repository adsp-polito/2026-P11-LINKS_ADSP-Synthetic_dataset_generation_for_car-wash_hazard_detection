
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

import argparse

cli = argparse.ArgumentParser()

cli.add_argument(
    "--input",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_resolved.jsonl",
)

cli.add_argument(
    "--output",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_eligible.jsonl",
)

cli_args = cli.parse_args()


INPUT = ROOT / cli_args.input
OUTPUT = ROOT / cli_args.output
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

POV_RULES = json.loads(
    (ROOT / "configs/pov_hazards.json").read_text()
)

MODEL_RULES = json.loads(
    (ROOT / "configs/hazard_models.json").read_text()
)


# 1. MODEL ROUTING

def select_model(pov, hazard):

    overrides = MODEL_RULES["overrides"].get(pov, {})

    return overrides.get(
        hazard,
        MODEL_RULES["default"].get(hazard)
    )


# 2. HAZARD ELIGIBILITY

def check_hazard(hazard, metadata, model):

    direction = metadata["front_direction"]
    door_count = metadata["side_door_count"]
    rear_type = metadata["rear_opening_type"]
    body_type = metadata["body_type"]

    if hazard in {"trunk_open", "tailgate_open"}:

        if rear_type == "unknown":
            return "needs_review", "Unknown rear opening"

        if rear_type == "pickup_tailgate":
            return "excluded", "Pickup not supported"

        required = hazard.removesuffix("_open")

        if rear_type != required:
            return "excluded", "Incompatible rear opening"

    elif hazard == "front_door_open":

        if door_count is None:
            return "needs_review", "Unknown door count"

        if door_count < 2:
            return "excluded", "Insufficient side doors"

    elif hazard == "rear_door_open":

        if door_count is None:
            return "needs_review", "Unknown door count"

        if door_count == 3:
            return "needs_review", "Asymmetric door layout"

        if door_count < 4:
            return "excluded", "No conventional rear side door"

        if body_type in {"mpv", "minibus"}:
            return "needs_review", "Possible sliding door"

    elif hazard != "hood_open":

        return "needs_review", "Unsupported hazard"

    if model not in {"kontext", "rigit"}:
        return "needs_review", "Unknown generation model"

    if model == "rigit":

        if direction not in {"left", "right"}:
            return "needs_review", "Unknown front direction"

    return "eligible", "Metadata compatible"


# 3. LOAD METADATA

rows = [
    json.loads(line)
    for line in INPUT.read_text().splitlines()
    if line.strip()
]

status_counts = Counter()
hazard_counts = Counter()
model_counts = Counter()

images_with_hazards = 0


# 4. PROCESS IMAGES

with OUTPUT.open("w", encoding="utf-8") as file:

    for row in rows:

        metadata = row["predictions"]
        pov = metadata["pov"]

        candidates = POV_RULES[pov]["hazards"]

        results = []

        for hazard in candidates:

            model = select_model(pov, hazard)

            status, reason = check_hazard(
                hazard,
                metadata,
                model
            )

            result = {
                "hazard": hazard,
                "model": model,
                "status": status,
                "reason": reason,
            }

            results.append(result)

            status_counts[status] += 1

            if status == "eligible":
                hazard_counts[hazard] += 1
                model_counts[model] += 1

        row["hazard_eligibility"] = results

        row["eligible_hazards"] = [
            r["hazard"]
            for r in results
            if r["status"] == "eligible"
        ]

        if row["eligible_hazards"]:
            images_with_hazards += 1

        file.write(json.dumps(row) + "\n")

        print(
            row["image_id"],
            "|", pov,
            "|", row["eligible_hazards"]
        )


# 5. REPORT

print("\nTOTAL IMAGES:", len(rows))

print("IMAGES WITH ELIGIBLE HAZARDS:", images_with_hazards)

print("\nSTATUS DISTRIBUTION:")
print(status_counts)

print("\nELIGIBLE HAZARDS:")
print(hazard_counts)

print("\nMODEL DISTRIBUTION:")
print(model_counts)

print("\nTOTAL GENERATION CANDIDATES:")
print(sum(hazard_counts.values()))

print("\nOutput:", OUTPUT)
