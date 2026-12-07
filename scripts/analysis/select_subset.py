
import csv
import random

from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

import argparse

cli = argparse.ArgumentParser()

cli.add_argument(
    "--input",
    type=Path,
    default=ROOT / "metadata/original/compcars_index.csv",
)

cli.add_argument(
    "--output",
    type=Path,
    default=ROOT / "metadata/subsets/qwen_test.csv",
)

cli.add_argument("--seed", type=int, default=42)

cli.add_argument("--samples", type=int, default=100)

cli_args = cli.parse_args()

if cli_args.samples < 5 or cli_args.samples % 5 != 0:
    cli.error("--samples must be a positive multiple of 5")


INPUT = ROOT / cli_args.input

OUTPUT = ROOT / cli_args.output
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

SEED = cli_args.seed

rng = random.Random(SEED)

POVS = [
    "front",
    "front_3q",
    "side",
    "rear_3q",
    "rear",
]

QUOTAS = {
    "unknown": 6,
    "sedan": 2,
    "hatchback": 2,
    "suv": 2,
    "pickup": 2,
    "fastback": 2,
    "station_wagon": 2,
    "other": 2,
}


# ==========================================================
# 1. LOAD ORIGINAL INDEX
# ==========================================================

with INPUT.open(newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    fields = reader.fieldnames

    rows = [
        row for row in reader
        if row["analysis_status"] == "pending"
        and row["pov"] in POVS
    ]

rng.shuffle(rows)


# ==========================================================
# 2. SELECT BALANCED SUBSET
# ==========================================================

selected = []

for pov in POVS:

    pool = [
        row for row in rows
        if row["pov"] == pov
    ]

    used_models = set()

    per_pov = cli_args.samples // len(POVS)
    total_weight = sum(QUOTAS.values())

    quotas = {
        key: per_pov * weight // total_weight
        for key, weight in QUOTAS.items()
    }

    remaining = per_pov - sum(quotas.values())

    if remaining:
        keys = list(QUOTAS)
        rng.shuffle(keys)

        keys.sort(
            key=lambda key: (
                per_pov * QUOTAS[key] % total_weight
            ),
            reverse=True,
        )

        for key in keys[:remaining]:
            quotas[key] += 1

    for body_type, count in quotas.items():

        if count == 0:
            continue

        if body_type == "other":

            candidates = [
                row for row in pool
                if row["body_type"] not in QUOTAS
            ]

        else:

            candidates = [
                row for row in pool
                if row["body_type"] == body_type
            ]

        group = []

        for row in candidates:

            model_key = (
                row["make_id"],
                row["model_id"],
            )

            # Prefer different vehicle models
            if model_key in used_models:
                continue

            group.append(row)
            used_models.add(model_key)

            if len(group) == count:
                break

        if len(group) != count:

            raise RuntimeError(
                f"Insufficient samples: "
                f"{pov}/{body_type}: "
                f"{len(group)}/{count}"
            )

        selected.extend(group)


# ==========================================================
# 3. VALIDATE SUBSET
# ==========================================================

assert len(selected) == cli_args.samples

assert len({
    row["image_id"] for row in selected
}) == len(selected)


# ==========================================================
# 4. SAVE CSV
# ==========================================================

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields,
    )

    writer.writeheader()
    writer.writerows(selected)


# ==========================================================
# 5. REPORT
# ==========================================================

print("Selected images:", len(selected))

print("\nPOV distribution:")

for key, value in Counter(
    row["pov"] for row in selected
).items():
    print(key, value)

print("\nBody type distribution:")

for key, value in Counter(
    row["body_type"] for row in selected
).items():
    print(key, value)

print("\nOutput:", OUTPUT)
