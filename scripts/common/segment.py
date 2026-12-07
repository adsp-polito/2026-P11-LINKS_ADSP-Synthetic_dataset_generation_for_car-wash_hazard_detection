
import argparse
import json
import time

import cv2
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

import os

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

MODEL = ROOT / "models/yolo-carparts/best.pt"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    default="inputs/test2.jpg",
)

parser.add_argument(
    "--target",
    default="rear_door",
    choices=[
        "rear_door",
        "front_door",
        "hood",
        "trunk",
        "back_left_door",
        "back_right_door",
        "front_left_door",
        "front_right_door",
        "all_doors",
    ],
)

args = parser.parse_args()

INPUT = ROOT / args.image

OUTPUT = OUTPUT_ROOT / "geometry" / INPUT.stem
MASK_DIR = OUTPUT / "masks"

MASK_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = {
    "rear_door": [
        "back_left_door",
        "back_right_door",
    ],
    "front_door": [
        "front_left_door",
        "front_right_door",
    ],
    "hood": ["hood"],
    "trunk": ["trunk", "tailgate"],
}

target_classes = TARGET_CLASSES.get(
    args.target,
    [args.target],
)

start = time.perf_counter()

# ==========================================================
# LOAD IMAGE
# ==========================================================

image = ImageOps.exif_transpose(
    Image.open(INPUT)
).convert("RGB")

image.save(OUTPUT / "original.png")

width, height = image.size

# ==========================================================
# YOLO INFERENCE
# ==========================================================

print("Loading YOLO...")

model = YOLO(str(MODEL))

result = model.predict(
    source=image,
    device=0,
    imgsz=1280,
    conf=0.15,
    retina_masks=True,
    half=False,
    verbose=False,
)[0]

cv2.imwrite(
    str(OUTPUT / "labeled.png"),
    result.plot(),
)

if result.masks is None:
    raise RuntimeError("No segmentation masks detected")

# ==========================================================
# SAVE MASKS
# ==========================================================

components = []

for i, box in enumerate(result.boxes):

    class_id = int(box.cls.item())
    label = model.names[class_id]
    confidence = float(box.conf.item())

    mask = result.masks.data[i].cpu().numpy()

    mask = (
        (mask > 0.5).astype(np.uint8) * 255
    )

    if mask.shape != (height, width):
        raise RuntimeError("Mask resolution mismatch")

    mask_name = f"{label}_{i}.png"

    Image.fromarray(mask).save(
        MASK_DIR / mask_name
    )

    component = {
        "instance_id": i,
        "label": label,
        "confidence": confidence,
        "bbox": box.xyxy[0].cpu().tolist(),
        "mask": f"masks/{mask_name}",
    }

    components.append(component)

    print(f"{label}: {confidence:.3f}")

# ==========================================================
# SELECT TARGET
# ==========================================================

candidates = [
    component
    for component in components
    if component["label"] in target_classes
]

metadata = {
    "image": INPUT.name,
    "width": width,
    "height": height,
    "components": components,
}

(OUTPUT / "labels.json").write_text(
    json.dumps(metadata, indent=4)
)

if args.target == "all_doors":

    door_labels = {
        "front_left_door",
        "front_right_door",
        "back_left_door",
        "back_right_door",
    }

    saved_labels = json.loads(
        (OUTPUT / "labels.json").read_text()
    )

    doors = [
        c for c in saved_labels["components"]
        if c["label"] in door_labels
    ]

    if not doors:
        raise RuntimeError("No doors detected")

    combined_mask = np.zeros(
        (height, width),
        dtype=bool
    )

    for door in doors:

        door_mask = np.array(
            Image.open(
                OUTPUT / door["mask"]
            ).convert("L")
        ) > 127

        combined_mask |= door_mask

    Image.fromarray(
        combined_mask.astype(np.uint8) * 255
    ).save(OUTPUT / "target_mask.png")

    (OUTPUT / "target.json").write_text(
        json.dumps({
            "label": "all_doors",
            "mask": "target_mask.png",
            "components": doors,
        }, indent=4)
    )

    print("Detected doors:", len(doors))
    print("Shared segmentation completed")

    raise SystemExit(0)

if not candidates:
    raise RuntimeError(
        f"Target not detected: {args.target}"
    )

target = max(
    candidates,
    key=lambda x: x["confidence"],
)

mask = Image.open(
    OUTPUT / target["mask"]
).convert("L")

mask.save(
    OUTPUT / "target_mask.png"
)

(OUTPUT / "target.json").write_text(
    json.dumps(target, indent=4)
)

# ==========================================================
# SAVE OVERLAY
# ==========================================================

overlay = np.array(image).copy()

selected = np.array(mask) > 127

overlay[selected] = (
    0.6 * overlay[selected]
    + 0.4 * np.array([0, 255, 0])
).astype(np.uint8)

Image.fromarray(overlay).save(
    OUTPUT / "target_overlay.png"
)

print("\n" + "=" * 60)
print("YOLO SEGMENTATION COMPLETED")
print("=" * 60)

print("Target:", target["label"])
print("Confidence:", target["confidence"])
print("Mask pixels:", int(selected.sum()))
print(f"Elapsed: {time.perf_counter() - start:.2f} s")
print("Output:", OUTPUT)
