
import argparse
import sys
import time

import torch
import numpy as np

from pathlib import Path
from PIL import Image
from matplotlib import colormaps

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

import os

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

sys.path.insert(
    0,
    str(ROOT / "MoGe2"),
)

from moge.model.v2 import MoGeModel

MODEL = ROOT / "models/moge-2/model.pt"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    default="inputs/test2.jpg",
)

args = parser.parse_args()

IMAGE_ID = Path(args.image).stem

OUTPUT = OUTPUT_ROOT / "geometry" / IMAGE_ID

DEVICE = torch.device("cuda:0")

start = time.perf_counter()

# ==========================================================
# LOAD IMAGE AND YOLO MASK
# ==========================================================

image = Image.open(
    OUTPUT / "original.png"
).convert("RGB")

mask = Image.open(
    OUTPUT / "target_mask.png"
).convert("L")

rgb = np.array(image)

target_mask = np.array(mask) > 127

assert target_mask.shape == rgb.shape[:2]

# ==========================================================
# LOAD MOGE-2
# ==========================================================

print("Loading MoGe-2...")

model = MoGeModel.from_pretrained(
    str(MODEL)
).to(
    device=DEVICE,
    dtype=torch.float32,
).eval()

tensor = torch.from_numpy(
    rgb.copy()
).to(
    device=DEVICE,
    dtype=torch.float32,
)

tensor = tensor.permute(2, 0, 1) / 255.0

# ==========================================================
# GEOMETRY INFERENCE
# ==========================================================

print("Estimating 3D geometry...")

with torch.inference_mode():

    result = model.infer(
        tensor,
        resolution_level=5,
        force_projection=True,
        apply_mask=True,
        use_fp16=False,
    )

points = result["points"].cpu().numpy()
depth = result["depth"].cpu().numpy()
intrinsics = result["intrinsics"].cpu().numpy()

valid = result["mask"].cpu().numpy().astype(bool)

valid &= np.isfinite(points).all(axis=-1)
valid &= np.isfinite(depth)
valid &= depth > 0

# ==========================================================
# EXTRACT TARGET POINTS
# ==========================================================

target_valid = target_mask & valid

target_points = points[target_valid]

target_colors = rgb[target_valid]

target_pixels_yx = np.argwhere(target_valid)

if len(target_points) < 100:

    raise RuntimeError(
        "Insufficient valid 3D points"
    )

# ==========================================================
# SAVE GEOMETRY
# ==========================================================

np.savez_compressed(
    OUTPUT / "geometry.npz",
    points=points,
    depth=depth,
    intrinsics=intrinsics,
    valid_mask=valid,
    target_mask=target_mask,
    target_points=target_points,
    target_pixels_yx=target_pixels_yx,
)

if "normal" in result:

    np.save(
        OUTPUT / "normals.npy",
        result["normal"].cpu().numpy(),
    )

# ==========================================================
# SAVE DEPTH VISUALIZATION
# ==========================================================

low, high = np.percentile(
    depth[valid],
    [2, 98],
)

normalized = np.zeros_like(
    depth,
    dtype=np.float32,
)

normalized[valid] = np.clip(
    (depth[valid] - low)
    / max(high - low, 1e-6),
    0,
    1,
)

depth_rgb = (
    colormaps["turbo"](
        1.0 - normalized
    )[..., :3] * 255
).astype(np.uint8)

depth_rgb[~valid] = 0

Image.fromarray(depth_rgb).save(
    OUTPUT / "depth.png"
)

target_depth = depth_rgb.copy()
target_depth[~target_valid] = 0

Image.fromarray(target_depth).save(
    OUTPUT / "target_depth.png"
)

# ==========================================================
# EXPORT TARGET POINT CLOUD
# ==========================================================

with open(
    OUTPUT / "target_cloud.ply",
    "w",
) as file:

    file.write(
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(target_points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    for point, color in zip(
        target_points,
        target_colors,
    ):

        x, y, z = point
        r, g, b = color

        file.write(
            f"{x:.6f} {y:.6f} {z:.6f} "
            f"{r} {g} {b}\n"
        )

# ==========================================================
# REPORT
# ==========================================================

print("\n" + "=" * 60)
print("MOGE-2 GEOMETRY COMPLETED")
print("=" * 60)

print("Image resolution:", image.size)
print("Point map shape:", points.shape)
print("Camera intrinsics:\n", intrinsics)
print("Target points:", len(target_points))

print(
    "Valid target coverage:",
    f"{target_valid.sum() / target_mask.sum():.2%}",
)

print(
    "Median target depth:",
    np.median(target_points[:, 2]),
)

print(
    "Peak VRAM:",
    torch.cuda.max_memory_allocated(0) / 1024**3,
    "GiB",
)

print(f"Elapsed: {time.perf_counter() - start:.2f} s")

print("Output:", OUTPUT)
