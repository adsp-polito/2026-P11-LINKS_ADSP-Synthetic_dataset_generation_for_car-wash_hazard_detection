import csv
import json
from collections import Counter
from pathlib import Path

from scipy.io import loadmat


# ==========================================================
# 1. PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/compcars/raw/data"

IMAGE_DIR = DATASET / "image"
LABEL_DIR = DATASET / "label"
MISC_DIR = DATASET / "misc"

OUTPUT = ROOT / "metadata/original"
OUTPUT.mkdir(parents=True, exist_ok=True)

INDEX = OUTPUT / "compcars_index.csv"


# ==========================================================
# 2. VIEWPOINT MAPPING
# ==========================================================

POV_MAP = {
    -1: "unknown",
    1: "front",
    2: "rear",
    3: "side",
    4: "front_3q",
    5: "rear_3q",
}


# ==========================================================
# 3. LOAD CAR TYPES
# ==========================================================

type_data = loadmat(
    MISC_DIR / "car_type.mat",
    squeeze_me=True,
)

BODY_TYPES = {}

for i, name in enumerate(type_data["types"], start=1):

    normalized = str(name).strip().lower()
    normalized = normalized.replace(" ", "_")

    if normalized == "estate":
        normalized = "station_wagon"

    BODY_TYPES[i] = normalized

BODY_TYPES[0] = "unknown"


# ==========================================================
# 4. LOAD MAKE AND MODEL NAMES
# ==========================================================

name_data = loadmat(
    MISC_DIR / "make_model_name.mat",
    squeeze_me=True,
)


def build_name_map(values):

    return {
        i: value.strip()
        for i, value in enumerate(values, start=1)
        if isinstance(value, str) and value.strip()
    }


MAKE_NAMES = build_name_map(
    name_data["make_names"]
)

MODEL_NAMES = build_name_map(
    name_data["model_names"]
)


# ==========================================================
# 5. LOAD MODEL ATTRIBUTES
# ==========================================================

ATTRIBUTES = {}

with (MISC_DIR / "attributes.txt").open() as file:

    next(file)

    for line in file:

        values = line.split()

        if not values:
            continue

        if len(values) != 6:
            raise ValueError(f"Invalid attributes: {line}")

        model_id = int(values[0])
        door_number = int(values[3])
        type_id = int(values[5])

        ATTRIBUTES[model_id] = {
            "door_number": door_number or None,
            "body_type_id": type_id,
            "body_type": BODY_TYPES.get(
                type_id, "unknown"
            ),
        }


# ==========================================================
# 6. CSV STRUCTURE
# ==========================================================

FIELDS = [
    "image_id",
    "image_path",
    "label_path",
    "make_id",
    "model_id",
    "make_name",
    "model_name",
    "year",
    "pov_id",
    "pov",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "body_type_id",
    "body_type",
    "door_number",
    "front_direction",
    "rear_opening_type",
    "side_door_count",
    "eligible_hazards",
    "analysis_status",
]


# ==========================================================
# 7. BUILD DATASET INDEX
# ==========================================================

pov_counts = Counter()
body_counts = Counter()
status_counts = Counter()

errors = []

total = 0

temporary_index = INDEX.with_suffix(".csv.tmp")

with temporary_index.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=FIELDS,
    )

    writer.writeheader()

    for image in sorted(IMAGE_DIR.rglob("*.jpg")):

        relative = image.relative_to(IMAGE_DIR)

        if len(relative.parts) != 4:
            errors.append({
                "image": str(relative),
                "error": "Invalid image path",
            })
            continue

        make, model, year, filename = relative.parts

        make_id = int(make)
        model_id = int(model)

        # Unique ID across the dataset
        image_id = (
            f"{make}_{model}_{year}_{image.stem}"
        )

        label = (
            LABEL_DIR / relative
        ).with_suffix(".txt")

        pov_id = None
        pov = "unknown"
        bbox = [None] * 4

        status = "pending"

        try:

            lines = label.read_text().splitlines()

            pov_id = int(lines[0])
            pov = POV_MAP.get(pov_id, "unknown")

            if int(lines[1]) != 1:
                raise ValueError("Expected one bbox")

            bbox = list(map(int, lines[2].split()))

            if len(bbox) != 4:
                raise ValueError("Invalid bbox length")

            x1, y1, x2, y2 = bbox

            if not (1 <= x1 < x2 and 1 <= y1 < y2):
                raise ValueError("Invalid bbox coordinates")

            if pov == "unknown":
                status = "needs_review"

        except (OSError, ValueError, IndexError) as error:

            status = "needs_review"

            errors.append({
                "image_id": image_id,
                "error": str(error),
            })

            bbox = [None] * 4

        attrs = ATTRIBUTES.get(model_id, {})

        body_type = attrs.get(
            "body_type", "unknown"
        )

        row = {
            "image_id": image_id,
            "image_path": str(image.relative_to(ROOT)),
            "label_path": str(label.relative_to(ROOT)),
            "make_id": make_id,
            "model_id": model_id,
            "make_name": MAKE_NAMES.get(make_id, ""),
            "model_name": MODEL_NAMES.get(model_id, ""),
            "year": year,
            "pov_id": pov_id,
            "pov": pov,
            "bbox_x1": bbox[0],
            "bbox_y1": bbox[1],
            "bbox_x2": bbox[2],
            "bbox_y2": bbox[3],
            "body_type_id": attrs.get("body_type_id", 0),
            "body_type": body_type,
            "door_number": attrs.get("door_number"),
            "front_direction": "",
            "rear_opening_type": "",
            "side_door_count": "",
            "eligible_hazards": "",
            "analysis_status": status,
        }

        writer.writerow(row)

        pov_counts[pov] += 1
        body_counts[body_type] += 1
        status_counts[status] += 1

        total += 1

        if total % 10000 == 0:
            print(
                f"Indexed {total} images",
                flush=True,
            )

temporary_index.replace(INDEX)


# ==========================================================
# 8. SAVE DATASET STATISTICS
# ==========================================================

statistics = {
    "total_images": total,
    "pov_distribution": dict(pov_counts),
    "body_type_distribution": dict(body_counts),
    "analysis_status": dict(status_counts),
    "annotation_errors": len(errors),
}

(OUTPUT / "statistics.json").write_text(
    json.dumps(statistics, indent=4)
)

(OUTPUT / "index_errors.json").write_text(
    json.dumps(errors, indent=4)
)


# ==========================================================
# 9. REPORT
# ==========================================================

print("\n" + "=" * 60)
print("COMPCARS INDEX COMPLETED")
print("=" * 60)

print(json.dumps(statistics, indent=4))

print("\nIndex:", INDEX)
