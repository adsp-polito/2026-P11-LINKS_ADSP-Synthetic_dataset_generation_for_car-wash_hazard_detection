
import argparse
import json

import numpy as np
import cv2

from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[3]

import os

OUTPUT_ROOT = ROOT / os.environ.get(
    "CARWASH_OUTPUT_ROOT", "outputs"
)

parser = argparse.ArgumentParser()

parser.add_argument("--image", default="test2")
parser.add_argument("--angle", type=float, default=45)
parser.add_argument(
    "--front",
    choices=["left", "right"],
    default="left",
)

parser.add_argument(
    "--epsilon",
    type=float,
    default=0.015,
)
parser.add_argument(
    "--open-scale",
    type=float,
    default=1.0,
)

parser.add_argument(
    "--hinge",
    nargs=4,
    type=float,
    default=None,
    metavar=("X1", "Y1", "X2", "Y2"),
)

parser.add_argument(
    "--viewpoint",
    choices=["side", "front_3q", "rear_3q"],
    default="side",
)

parser.add_argument(
    "--hazard",
    required=True,
    choices=[
        "front_door_open",
        "rear_door_open",
    ],
)

parser.add_argument("--output-dir", type=Path, default=None)

args = parser.parse_args()

INPUT = OUTPUT_ROOT / "geometry" / args.image

SCENE = (
    f"{args.image}_"
    f"{args.hazard.removesuffix('_open')}_"
    f"{args.angle:g}_polygon"
)

OUTPUT = args.output_dir or (OUTPUT_ROOT / "rigit_inputs" / SCENE)

OUTPUT.mkdir(parents=True, exist_ok=True)

SIZE = 512
LINE_WIDTH = 3

# Approximate door thickness relative to its width
THICKNESS_RATIO = 0.0

# ==========================================================
# 1. LOAD GEOMETRY
# ==========================================================

data = np.load(INPUT / "geometry.npz")

points = data["points"].astype(np.float64)

intrinsics = data["intrinsics"].astype(np.float64)

mask = data["target_mask"].astype(bool)

valid = data["valid_mask"].astype(bool)

valid &= np.isfinite(points).all(axis=-1)

valid &= points[..., 2] > 0

image = Image.open(
    INPUT / "original.png"
).convert("RGB")

W, H = image.size

assert points.shape == (H, W, 3)
assert mask.shape == (H, W)

labels = json.loads(
    (INPUT / "labels.json").read_text()
)

target_labels = {
    "front_door_open": [
        "front_left_door",
        "front_right_door",
    ],
    "rear_door_open": [
        "back_left_door",
        "back_right_door",
    ],
}

candidates = [
    c for c in labels["components"]
    if c["label"] in target_labels[args.hazard]
    and c.get("mask")
]

if not candidates:
    raise RuntimeError(
        f"No component found for {args.hazard}"
    )

target_component = max(
    candidates,
    key=lambda c: c["confidence"],
)

target_label = target_component["label"]

mask = np.array(
    Image.open(
        INPUT / target_component["mask"]
    ).convert("L")
) > 127

assert mask.shape == valid.shape

Image.fromarray(
    mask.astype(np.uint8) * 255
).save(OUTPUT / "target_mask.png")

print("Selected component:", target_label)
print("Confidence:", target_component["confidence"])

selected = mask & valid

target_points = points[selected]

if len(target_points) < 100:
    raise RuntimeError("Insufficient valid points")

ys, xs = np.where(selected)

print("Image size:", W, H)
print("Target points:", len(target_points))

# ==========================================================
# 2. FIT THE DOOR PLANE
# ==========================================================

# Prefer the opaque body panel over reflective windows.

y_min, y_max = np.percentile(ys, [48, 90])

pixel_y = np.indices((H, W))[0]

body_mask = (
    selected
    & (pixel_y >= y_min)
    & (pixel_y <= y_max)
)

fit_points = points[body_mask]

if len(fit_points) < 100:
    raise RuntimeError("Insufficient body panel points")

# Robust plane fitting with iterative outlier rejection.

for _ in range(3):

    center = fit_points.mean(axis=0)

    _, _, vh = np.linalg.svd(
        fit_points - center,
        full_matrices=False,
    )

    normal = vh[-1]

    distances = np.abs(
        (fit_points - center) @ normal
    )

    threshold = np.percentile(distances, 80)

    fit_points = fit_points[
        distances <= threshold + 1e-8
    ]

center = fit_points.mean(axis=0)

_, _, vh = np.linalg.svd(
    fit_points - center,
    full_matrices=False,
)

normal = vh[-1]

normal /= np.linalg.norm(normal)

# Make the normal face the camera.

if np.dot(normal, center) > 0:
    normal = -normal



# ==========================================================
# 3. DEFINE LOCAL DOOR AXES
# ==========================================================

# MoGe camera coordinates:
# X = right, Y = down, Z = forward

vertical = np.array([0., 1., 0.])

vertical -= np.dot(vertical, normal) * normal

vertical /= np.linalg.norm(vertical)

horizontal = np.cross(vertical, normal)

horizontal /= np.linalg.norm(horizontal)

if horizontal[0] < 0:
    horizontal = -horizontal

basis = np.column_stack([
    horizontal,
    vertical,
    normal,
])

# ==========================================================
# 4. PROJECT MASK POINTS ONTO THE DOOR PLANE
# ==========================================================

# This reduces depth distortions caused by the windows.

rays = target_points / target_points[:, 2:3]

denominator = rays @ normal

good = np.abs(denominator) > 1e-6

rays = rays[good]

scale = (
    np.dot(center, normal)
    / denominator[good]
)

good = scale > 0

plane_points = rays[good] * scale[good, None]

if len(plane_points) < 100:
    raise RuntimeError("Invalid plane projection")

local_points = (
    plane_points - center
) @ basis

x0, x1 = np.percentile(
    local_points[:, 0],
    [0.5, 99.5],
)

y0, y1 = np.percentile(
    local_points[:, 1],
    [0.5, 99.5],
)

door_width = x1 - x0
door_height = y1 - y0

thickness = door_width * THICKNESS_RATIO

print("Estimated width:", door_width)
print("Estimated height:", door_height)
print("Assumed thickness:", thickness)


# ==========================================================
# 5. BUILD MASK-BASED POLYGON PROXY
# ==========================================================

binary_mask = mask.astype(np.uint8) * 255

contours, _ = cv2.findContours(
    binary_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE,
)

if not contours:
    raise RuntimeError("No mask contour found")

contour = max(contours, key=cv2.contourArea)

# Remove small irregularities using a convex hull.

hull = cv2.convexHull(contour)

perimeter = cv2.arcLength(hull, True)

epsilon = args.epsilon * perimeter

polygon = cv2.approxPolyDP(
    contour,
    epsilon,
    True,
).reshape(-1, 2).astype(np.float64)

N = len(polygon)

if N < 3:
    raise RuntimeError("Invalid polygon")

print("Polygon vertices:", N)

# ==========================================================
# PROJECT POLYGON VERTICES ONTO THE 3D DOOR PLANE
# ==========================================================

K = np.diag([W, H, 1.0]) @ intrinsics

K_inv = np.linalg.inv(K)

pixel_coordinates = np.column_stack([
    polygon + 0.5,
    np.ones(N),
])

rays = pixel_coordinates @ K_inv.T

denominator = rays @ normal

if np.any(np.abs(denominator) < 1e-8):
    raise RuntimeError("Invalid plane intersection")

distances = (
    np.dot(center, normal)
    / denominator
)

if np.any(distances <= 0):
    raise RuntimeError("Polygon behind camera")

front_vertices = (
    rays * distances[:, None]
)

# ==========================================================
# ADD THICKNESS TO THE POLYGON
# ==========================================================

back_vertices = (
    front_vertices - normal * thickness
)

vertices = np.vstack([
    front_vertices,
    back_vertices,
])

# ==========================================================
# BUILD POLYGON EDGES
# ==========================================================

EDGES = []

for i in range(N):

    j = (i + 1) % N

    # Exterior surface
    EDGES.append((i, j))

    # Interior surface
    EDGES.append((i + N, j + N))

    # Thickness connections
    EDGES.append((i, i + N))

print("3D vertices:", len(vertices))
print("Wireframe edges:", len(EDGES))

# ==========================================================
# 6. ESTIMATE HINGE FROM DOOR BODY
# ==========================================================

top_y = polygon[:, 1].min()
bottom_y = polygon[:, 1].max()

mask_height = bottom_y - top_y

# Exclude the window and the bottom extremity.

if args.hazard == "front_door_open":

    # Exclude the inclined window edge
    y_start = int(np.ceil(top_y + 0.48 * mask_height))
    y_end = int(np.floor(top_y + 0.90 * mask_height))

elif args.hazard == "rear_door_open":

    # Use the entire front edge of the rear door
    y_start = int(np.ceil(top_y))
    y_end = int(np.floor(bottom_y))

print("Hinge estimation range:", y_start, y_end)

# Use only the largest connected contour.

body_mask = np.zeros((H, W), dtype=np.uint8)

cv2.drawContours(
    body_mask,
    [contour],
    -1,
    255,
    thickness=cv2.FILLED,
)

# Collect the frontmost pixel of each row.

edge_points = []

for y in range(y_start, y_end + 1):

    row_xs = np.where(body_mask[y] > 0)[0]

    if len(row_xs) == 0:
        continue

    if args.front == "left":
        x = row_xs.min()
    else:
        x = row_xs.max()

    edge_points.append([x, y])

edge_points = np.array(
    edge_points,
    dtype=np.float32,
)

if len(edge_points) < 10:
    raise RuntimeError(
        "Insufficient hinge edge points"
    )

# Robust line fitting.

vx, vy, x0, y0 = cv2.fitLine(
    edge_points,
    cv2.DIST_HUBER,
    0,
    0.01,
    0.01,
).flatten()

if abs(vy) < 1e-6:
    raise RuntimeError("Invalid hinge direction")

# Define the two hinge endpoints in image space.

x_top = x0 + (y_start - y0) * vx / vy
x_bottom = x0 + (y_end - y0) * vx / vy

hinge_pixels = np.array([
    [x_top, y_start],
    [x_bottom, y_end],
])

# Project hinge endpoints onto the 3D door plane.

hinge_rays = np.column_stack([
    hinge_pixels + 0.5,
    np.ones(2),
]) @ K_inv.T

hinge_denominator = hinge_rays @ normal

if np.any(np.abs(hinge_denominator) < 1e-8):
    raise RuntimeError("Invalid hinge projection")

hinge_distances = (
    np.dot(center, normal)
    / hinge_denominator
)

if np.any(hinge_distances <= 0):
    raise RuntimeError("Hinge behind camera")

hinge_points = (
    hinge_rays * hinge_distances[:, None]
)

hinge_top = hinge_points[0]
hinge_bottom = hinge_points[1]

hinge = (hinge_top + hinge_bottom) / 2

axis = hinge_bottom - hinge_top

axis_length = np.linalg.norm(axis)

if axis_length < 1e-6:
    raise RuntimeError("Invalid hinge axis")

axis /= axis_length


# Estimate hinge directly from the polygon front edge

if args.hazard in ("front_door_open", "rear_door_open"):

    candidates = []

    for i in range(N):

        j = (i + 1) % N

        p1 = polygon[i]
        p2 = polygon[j]

        dx = abs(p2[0] - p1[0])
        dy = abs(p2[1] - p1[1])

        mid_x = (p1[0] + p2[0]) / 2
        mid_y = (p1[1] + p2[1]) / 2

        if args.hazard == "front_door_open":

            if dy < 0.25 * mask_height:
                continue

            if dx > 0.5 * dy:
                continue

            if mid_y < top_y + 0.50 * mask_height:
                continue

        else:

            # Rear door: select the full front edge
            if dy < 0.70 * mask_height:
                continue

            if dx > 0.5 * dy:
                continue

        candidates.append((mid_x, i, j))

    # Rear door: use the full front edge,
# even if it consists of multiple polygon segments.

    if args.hazard == "rear_door_open":

        upper_indices = np.where(
            polygon[:, 1] <= top_y + 0.15 * mask_height
        )[0]

        lower_indices = np.where(
            polygon[:, 1] >= bottom_y - 0.15 * mask_height
        )[0]

        if args.front == "left":

            i = upper_indices[
                np.argmin(polygon[upper_indices, 0])
            ]

            j = lower_indices[
                np.argmin(polygon[lower_indices, 0])
            ]

        else:

            i = upper_indices[
                np.argmax(polygon[upper_indices, 0])
            ]

            j = lower_indices[
                np.argmax(polygon[lower_indices, 0])
            ]

        mid_x = (polygon[i, 0] + polygon[j, 0]) / 2

        candidates = [(mid_x, i, j)]

        print("Rear door hinge: FULL EDGE ENDPOINTS")

    if candidates:
        # Select the frontmost eligible edge

        if args.front == "left":
            _, i, j = min(candidates)
        else:
            _, i, j = max(candidates)

        # Order endpoints from top to bottom

        if polygon[i, 1] > polygon[j, 1]:
            i, j = j, i

        hinge_top = front_vertices[i].copy()
        hinge_bottom = front_vertices[j].copy()

        hinge = (hinge_top + hinge_bottom) / 2

        axis = hinge_bottom - hinge_top
        axis_length = np.linalg.norm(axis)

        if axis_length < 1e-6:
            raise RuntimeError("Invalid hinge axis")

        axis /= axis_length
        hinge_pixels = polygon[[i, j]].copy()
        hinge_mode = "exact_polygon_edge"

    else:
        # Keep the robust fit computed above.
        if args.hazard != "front_door_open":
            raise RuntimeError("No suitable hinge edge found")

        fitted_x = x0 + (edge_points[:, 1] - y0) * vx / vy
        residual = np.abs(edge_points[:, 0] - fitted_x)
        mask_width = max(float(np.ptp(polygon[:, 0])), 1.0)

        if (
            not np.isfinite(hinge_points).all()
            or np.percentile(residual, 90) > 0.12 * mask_width
            or abs(np.dot(axis, vertical)) < 0.7
            or np.any(hinge_pixels[:, 0] < 0)
            or np.any(hinge_pixels[:, 0] >= W)
        ):
            raise RuntimeError("Unreliable robust hinge estimate")

        hinge_mode = "robust_body_edge"

print("Hinge mode:", hinge_mode)
print("Hinge pixels:", hinge_pixels)
print("Hinge top:", hinge_top)
print("Hinge bottom:", hinge_bottom)
print("Hinge axis:", axis)


# ==========================================================
# 7. ROTATE THE DOOR
# ==========================================================

def rotate_box(angle):

    rotation = Rotation.from_rotvec(
        axis * np.deg2rad(angle)
    )

    return (
        rotation.apply(vertices - hinge)
        + hinge
    )

positive = rotate_box(args.angle)
negative = rotate_box(-args.angle)

# Select the direction that moves the door outward,
# toward the visible exterior of the car.

positive_score = np.dot(
    positive.mean(axis=0) - vertices.mean(axis=0),
    normal,
)

negative_score = np.dot(
    negative.mean(axis=0) - vertices.mean(axis=0),
    normal,
)

if positive_score > negative_score:

    articulated = positive
    signed_angle = args.angle

else:

    articulated = negative
    signed_angle = -args.angle

# ==========================================================
# 7B. OPTIONALLY SCALE THE OPEN DOOR
# ==========================================================
# ==========================================================
# 7B. SCALE OPEN DOOR WHILE PRESERVING HINGE
# ==========================================================

if not 0 < args.open_scale <= 1.0:
    raise ValueError("Invalid open scale")

if args.open_scale != 1.0:

    # Width direction perpendicular to the hinge axis
    width_axis = np.cross(axis, normal)
    width_axis /= np.linalg.norm(width_axis)

    # Scale the original geometry relative to the hinge
    relative = vertices - hinge

    width_component = relative @ width_axis

    scaled_relative = relative + (
        (args.open_scale - 1.0)
        * width_component[:, None]
        * width_axis[None, :]
    )

    # Rotate the scaled geometry
    rotation = Rotation.from_rotvec(
        axis * np.deg2rad(signed_angle)
    )

    articulated = (
        rotation.apply(scaled_relative)
        + hinge
    )

    print("Applied open door scale:", args.open_scale)


print("Signed rotation:", signed_angle)

# Verify that the rotation axis remains fixed.

rotation = Rotation.from_rotvec(
    axis * np.deg2rad(signed_angle)
)

axis_points = np.stack([
    hinge_top,
    hinge_bottom,
])

rotated_axis = (
    rotation.apply(axis_points - hinge)
    + hinge
)

axis_error = np.max(
    np.linalg.norm(
        rotated_axis - axis_points,
        axis=1,
    )
)

print("Axis displacement:", axis_error)

assert axis_error < 1e-6, \
    "Hinge axis moved during rotation"

# Verify that rigid rotation preserves geometry.

if args.open_scale == 1.0:

    source_distances = np.linalg.norm(
        vertices - hinge,
        axis=1,
    )

    target_distances = np.linalg.norm(
        articulated - hinge,
        axis=1,
    )

    rigid_error = np.max(np.abs(
        source_distances - target_distances
    ))

    print("Rigid rotation error:", rigid_error)

    assert rigid_error < 1e-6, \
        "Door geometry changed during rotation"

# Verify the actual 3D rotation angle

relative_source = front_vertices - hinge
relative_target = articulated[:N] - hinge

# Remove the component parallel to the hinge axis
radial_source = (
    relative_source
    - (relative_source @ axis)[:, None] * axis
)

radial_target = (
    relative_target
    - (relative_target @ axis)[:, None] * axis
)

# Select the vertex farthest from the hinge
idx = np.argmax(
    np.linalg.norm(radial_source, axis=1)
)

u = radial_source[idx]
v = radial_target[idx]

actual_angle = np.degrees(
    np.arctan2(
        np.dot(axis, np.cross(u, v)),
        np.dot(u, v),
    )
)

print("Requested angle:", args.angle)
print("Signed angle:", signed_angle)
print("Actual 3D rotation:", actual_angle)

# ==========================================================
# 8. PROJECT 3D POINTS INTO THE ORIGINAL IMAGE
# ==========================================================

# MoGe returns normalized camera intrinsics.

K = np.diag([W, H, 1.0]) @ intrinsics

def project(vertices_3d):

    if np.any(vertices_3d[:, 2] <= 0):
        raise RuntimeError("Point behind camera")

    homogeneous = vertices_3d @ K.T

    return (
        homogeneous[:, :2]
        / homogeneous[:, 2:3]
    )

source_uv = project(vertices)

target_uv = project(articulated)

outside = (
    (target_uv[:, 0] < 0)
    | (target_uv[:, 0] >= W)
    | (target_uv[:, 1] < 0)
    | (target_uv[:, 1] >= H)
)

print(
    "Articulated vertices outside image:",
    int(outside.sum()),
    "/",
    len(target_uv),
)

if outside.any():
    print("WARNING: Articulated polygon exceeds image boundaries")

hinge_uv = project(
    np.stack([hinge_top, hinge_bottom])
)

# Check the camera projection convention.

sample = target_points[::100]

sample_uv = project(sample)

expected_uv = np.column_stack([
    xs[::100] + 0.5,
    ys[::100] + 0.5,
])

projection_error = np.linalg.norm(
    sample_uv - expected_uv,
    axis=1,
)

print(
    "Median projection error (px):",
    np.median(projection_error),
)

if np.median(projection_error) > 2:
    raise RuntimeError("Camera projection mismatch")

# ==========================================================
# 9. PREPARE 512x512 INPUT WITHOUT STRETCHING
# ==========================================================

resize_scale = min(SIZE / W, SIZE / H)

new_w = round(W * resize_scale)
new_h = round(H * resize_scale)

pad_x = (SIZE - new_w) // 2
pad_y = (SIZE - new_h) // 2

resized = np.array(
    image.resize(
        (new_w, new_h),
        Image.Resampling.LANCZOS,
    )
)

canvas = np.pad(
    resized,
    (
        (pad_y, SIZE - new_h - pad_y),
        (pad_x, SIZE - new_w - pad_x),
        (0, 0),
    ),
    mode="edge",
)

def to_canvas(uv):

    uv = uv * np.array([
        new_w / W,
        new_h / H,
    ])

    uv += np.array([pad_x, pad_y])

    return np.round(uv).astype(int)

source_uv = to_canvas(source_uv)
target_uv = to_canvas(target_uv)
hinge_uv = to_canvas(hinge_uv)

# ==========================================================
# 10. DRAW GRAYSCALE WIREFRAMES
# ==========================================================

def draw_wireframe(uv):

    frame = np.zeros(
        (SIZE, SIZE),
        dtype=np.uint8,
    )

    for a, b in EDGES:

        cv2.line(
            frame,
            tuple(uv[a]),
            tuple(uv[b]),
            color=255,
            thickness=LINE_WIDTH,
            lineType=cv2.LINE_AA,
        )

    return frame

source_frame = draw_wireframe(source_uv)

target_frame = draw_wireframe(target_uv)

Image.fromarray(canvas).save(
    OUTPUT / "input.png"
)

Image.fromarray(source_frame).save(
    OUTPUT / "source_wireframe.png"
)

Image.fromarray(target_frame).save(
    OUTPUT / "articulated_wireframe.png"
)

# RigIt conditioning:
# R = original, G = articulated, B = empty

condition = np.stack([
    source_frame,
    target_frame,
    np.zeros_like(source_frame),
], axis=-1)

Image.fromarray(condition).save(
    OUTPUT / "wireframe_condition.png"
)

# ==========================================================
# 11. DRAW DEBUG OVERLAY
# ==========================================================

overlay = canvas.copy()

for a, b in EDGES:

    cv2.line(
        overlay,
        tuple(source_uv[a]),
        tuple(source_uv[b]),
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.line(
        overlay,
        tuple(target_uv[a]),
        tuple(target_uv[b]),
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

cv2.line(
    overlay,
    tuple(hinge_uv[0]),
    tuple(hinge_uv[1]),
    (255, 255, 0),
    3,
    cv2.LINE_AA,
)

Image.fromarray(overlay).save(
    OUTPUT / "wireframe_overlay.png"
)

# ==========================================================
# 12. SAVE VIEWPOINT-SPECIFIC RIGIT PROMPT
# ==========================================================
prompts = json.loads(
    (ROOT / "configs/prompts.json").read_text()
)

prompt = prompts[args.viewpoint][args.hazard]

(OUTPUT / "edit_prompt.txt").write_text(
    prompt,
    encoding="utf-8",
)

print("Viewpoint:", args.viewpoint)
print("Prompt:", prompt)

# ==========================================================
# 13. SAVE METADATA
# ==========================================================

metadata = {
    "image": args.image,
    "front_direction": args.front,
    "angle": args.angle,
    "signed_angle": signed_angle,
    "original_size": [W, H],
    "resized_size": [new_w, new_h],
    "padding": [pad_x, pad_y],
    "door_width": float(door_width),
    "door_height": float(door_height),
    "door_thickness": float(thickness),
    "hinge_mode": hinge_mode,
    "hinge": hinge.tolist(),
    "axis": axis.tolist(),
    "normal": normal.tolist(),
    "source_vertices": vertices.tolist(),
    "articulated_vertices": articulated.tolist(),
    "projection_error_px": float(
        np.median(projection_error)
    ),
    "hazard": args.hazard,
    "target_label": target_label,
    "viewpoint": args.viewpoint,
    "proxy": "polygon",
}

(OUTPUT / "rigging.json").write_text(
    json.dumps(metadata, indent=4)
)

print("\n" + "=" * 60)
print("WIREFRAME GENERATION COMPLETED")
print("=" * 60)

print("Opening angle:", args.angle)
print("Front direction:", args.front)
print("Scene:", SCENE)
print("Output:", OUTPUT)
