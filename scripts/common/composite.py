
import argparse
import json
import time

import cv2
import numpy as np

from pathlib import Path
from PIL import Image

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

import os

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--scene",
    default="test2_rear_door_90",
)

parser.add_argument(
    "--run",
    default="fp16_optimized",
)

parser.add_argument(
    "--steps",
    type=int,
    default=8,
)

parser.add_argument(
    "--margin",
    type=int,
    default=12,
)

parser.add_argument(
    "--feather",
    type=int,
    default=6,
)

parser.add_argument(
    "--protect-front",
    action="store_true",
)

args = parser.parse_args()

if not 0 < args.feather <= args.margin:
    raise ValueError("Require 0 < feather <= margin")

SCENE = OUTPUT_ROOT / "rigit_inputs" / args.scene

GENERATED = (
    OUTPUT_ROOT / "rigit_benchmark"
    / args.scene
    / args.run
    / f"generated_{args.steps}_steps.png"
)

OUTPUT = (
    OUTPUT_ROOT / "compositing"
    / args.scene
    / args.run
    / f"steps{args.steps}_m{args.margin}_f{args.feather}"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

# ==========================================================
# 1. LOAD RIGGING METADATA
# ==========================================================

metadata = json.loads(
    (SCENE / "rigging.json").read_text()
)

IMAGE_ID = metadata["image"]

GEOMETRY = (
    OUTPUT_ROOT / "geometry" / IMAGE_ID
)

W, H = metadata["original_size"]

new_w, new_h = metadata["resized_size"]

pad_x, pad_y = metadata["padding"]

print("=" * 60)
print("HAZARD COMPOSITING")
print("=" * 60)

print("Original resolution:", W, H)
print("Resized resolution:", new_w, new_h)
print("Padding:", pad_x, pad_y)

# ==========================================================
# 2. LOAD ORIGINAL AND GENERATED IMAGE
# ==========================================================

original = Image.open(
    GEOMETRY / "original.png"
).convert("RGB")

generated = Image.open(
    GENERATED
).convert("RGB")

source_wireframe = Image.open(
    SCENE / "source_wireframe.png"
).convert("L")

target_wireframe = Image.open(
    SCENE / "articulated_wireframe.png"
).convert("L")

assert original.size == (W, H)

assert generated.size == source_wireframe.size
assert generated.size == target_wireframe.size

crop_box = (
    pad_x,
    pad_y,
    pad_x + new_w,
    pad_y + new_h,
)

if (
    crop_box[2] > generated.width
    or crop_box[3] > generated.height
):
    raise RuntimeError("Invalid crop coordinates")

# ==========================================================
# 3. REMOVE PADDING
# ==========================================================

generated_cropped = generated.crop(crop_box)

generated_cropped = generated_cropped.resize(
    (W, H),
    Image.Resampling.LANCZOS,
)

generated_cropped.save(
    OUTPUT / "generated_unpadded.png"
)

original.save(
    OUTPUT / "original.png"
)

print("Padding removed")

# ==========================================================
# 4. BUILD MASK FROM BOTH WIREFRAMES
# ==========================================================

source = np.array(source_wireframe)
target = np.array(target_wireframe)

wireframe_union = (
    (source > 0) | (target > 0)
).astype(np.uint8) * 255

coordinates = cv2.findNonZero(
    wireframe_union
)

if coordinates is None:
    raise RuntimeError("Empty wireframe")

# Convex hull of the original and articulated boxes

hull = cv2.convexHull(coordinates)

region = np.zeros_like(
    wireframe_union
)

cv2.fillConvexPoly(
    region,
    hull,
    255,
)

Image.fromarray(region).save(
    OUTPUT / "wireframe_region.png"
)

# Remove padding from mask and restore original size

region = Image.fromarray(region)

region = region.crop(crop_box)

region = region.resize(
    (W, H),
    Image.Resampling.NEAREST,
)

core_mask = np.array(region) > 0

# ==========================================================
# 5. INCLUDE ORIGINAL YOLO MASK
# ==========================================================

yolo_mask = Image.open(
    SCENE / "target_mask.png"
).convert("L")

assert yolo_mask.size == (W, H)

core_mask |= np.array(yolo_mask) > 127

core_mask = (
    core_mask.astype(np.uint8) * 255
)

Image.fromarray(core_mask).save(
    OUTPUT / "core_mask.png"
)

# ==========================================================
# 6. EXPAND THE EDITING REGION
# ==========================================================

# Parameters refer to the RigIt canvas.
# Convert them to the original image resolution.

scale = max(
    W / new_w,
    H / new_h,
)

margin = max(
    1,
    round(args.margin * scale),
)

feather = max(
    1,
    round(args.feather * scale),
)

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (2 * margin + 1, 2 * margin + 1),
)

expanded_mask = cv2.dilate(
    core_mask,
    kernel,
)

# ==========================================================
# PROTECT FRONT DOOR
# ==========================================================

if args.protect_front:

    labels = json.loads(
        (GEOMETRY / "labels.json").read_text()
    )

    target = json.loads(
        (GEOMETRY / "target.json").read_text()
    )

    front_label = target["label"].replace(
        "back_", "front_", 1
    )

    candidates = [
        c for c in labels["components"]
        if c["label"] == front_label and c.get("mask")
    ]

    if not candidates:
        raise RuntimeError("Front door mask not found")

    front_component = max(
        candidates,
        key=lambda c: c["confidence"],
    )

    front_mask = np.array(
        Image.open(
            GEOMETRY / front_component["mask"]
        ).convert("L")
    ) > 127

    assert front_mask.shape == (H, W)

    core_mask[front_mask] = 0
    expanded_mask[front_mask] = 0

    Image.fromarray(
        front_mask.astype(np.uint8) * 255
    ).save(OUTPUT / "protected_mask.png")

    print("Front door protected:", front_label)

Image.fromarray(expanded_mask).save(
    OUTPUT / "expanded_mask.png"
)

# ==========================================================
# 7. FEATHER THE MASK BOUNDARY
# ==========================================================

# Distance transform creates a smooth transition
# inside the expanded mask, never outside it.

distance = cv2.distanceTransform(
    expanded_mask,
    cv2.DIST_L2,
    5,
)

alpha = np.clip(
    distance / feather,
    0.0,
    1.0,
)

alpha = np.maximum(
    alpha,
    core_mask.astype(np.float32) / 255.0,
)

alpha[expanded_mask == 0] = 0.0

alpha_image = np.round(
    alpha * 255
).astype(np.uint8)

Image.fromarray(alpha_image).save(
    OUTPUT / "blend_mask.png"
)

# ==========================================================
# 8. COMPOSITE GENERATED HAZARD
# ==========================================================

original_np = np.array(original)

generated_np = np.array(
    generated_cropped
)

alpha_rgb = alpha[..., None]

final = np.round(
    generated_np.astype(np.float32) * alpha_rgb
    + original_np.astype(np.float32)
    * (1.0 - alpha_rgb)
).clip(
    0, 255
).astype(np.uint8)

# Explicitly restore pixels outside editing region

outside = expanded_mask == 0

final[outside] = original_np[outside]

Image.fromarray(final).save(
    OUTPUT / "final.png"
)

# ==========================================================
# 9. SAVE DEBUG OVERLAY
# ==========================================================

overlay = original_np.copy()

selected = expanded_mask > 0

overlay[selected] = (
    0.65 * original_np[selected]
    + 0.35 * np.array([0, 255, 0])
).astype(np.uint8)

Image.fromarray(overlay).save(
    OUTPUT / "mask_overlay.png"
)

# ==========================================================
# 10. SAVE LOCAL CROP FOR INSPECTION
# ==========================================================

x, y, width, height = cv2.boundingRect(
    expanded_mask
)

roi = (
    x,
    y,
    x + width,
    y + height,
)

original.crop(roi).save(
    OUTPUT / "crop_original.png"
)

generated_cropped.crop(roi).save(
    OUTPUT / "crop_generated.png"
)

Image.fromarray(final).crop(roi).save(
    OUTPUT / "crop_final.png"
)

# ==========================================================
# 11. VERIFY IMAGE PRESERVATION
# ==========================================================

changed = np.any(
    final != original_np,
    axis=-1,
)

changed_outside = int(
    np.count_nonzero(changed & outside)
)

changed_percentage = (
    100 * changed.sum() / (W * H)
)

region_percentage = (
    100 * selected.sum() / (W * H)
)

assert changed_outside == 0

report = {
    "scene": args.scene,
    "run": args.run,
    "steps": args.steps,
    "original_resolution": [W, H],
    "margin": margin,
    "feather": feather,
    "editing_region_percentage": float(
        region_percentage
    ),
    "changed_pixels_percentage": float(
        changed_percentage
    ),
    "changed_pixels_outside_mask": changed_outside,
    "preserved_pixels_percentage": float(
        100 - changed_percentage
    ),
}

(OUTPUT / "report.json").write_text(
    json.dumps(report, indent=4)
)

# ==========================================================
# 12. REPORT
# ==========================================================

print("\n" + "=" * 60)
print("COMPOSITING COMPLETED")
print("=" * 60)

print(f"Editing region: {region_percentage:.2f}%")
print(f"Changed pixels: {changed_percentage:.2f}%")

print(
    f"Preserved pixels: "
    f"{100 - changed_percentage:.2f}%"
)

print(
    "Changed pixels outside mask:",
    changed_outside,
)

print(
    f"Elapsed: "
    f"{time.perf_counter() - start:.2f} s"
)

print("Final image:", OUTPUT / "final.png")
