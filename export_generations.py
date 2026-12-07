"""Export generated images and their original counterparts."""

import argparse
import csv
import re
import shutil
import tempfile

from html import escape
from pathlib import Path

from state import read_jsonl, verify_output


ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()

parser.add_argument(
    "--state",
    type=Path,
    default=ROOT / "metadata/manifests/state.jsonl",
)

parser.add_argument("--output", type=Path, required=True)

args = parser.parse_args()

destination = ROOT / args.output

if destination.exists():
    raise SystemExit(f"Export already exists: {destination}")

jobs = [
    job for job in read_jsonl(args.state)
    if job["status"] == "completed"
]

fields = [
    "job_id",
    "image_id",
    "original_path",
    "generated_path",
    "source_original_path",
    "source_generated_path",
    "viewpoint",
    "hazard",
    "model",
    "body_type",
    "front_direction",
    "slurm_job_id",
    "generation_status",
    "validation_status",
]


def safe_name(value):
    value = str(value)

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"Invalid identifier: {value}")

    return value


destination.parent.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(
    dir=destination.parent,
    prefix=".export_",
) as temporary:

    staging = Path(temporary) / "dataset"
    (staging / "originals").mkdir(parents=True)
    (staging / "generated").mkdir()

    rows = []
    originals = {}
    seen_jobs = set()

    for job in jobs:

        image_id = safe_name(job["image_id"])
        job_id = safe_name(job["job_id"])

        if job_id in seen_jobs:
            raise ValueError(f"Duplicate job: {job_id}")

        seen_jobs.add(job_id)

        original = ROOT / job["image_path"]
        generated = ROOT / job["output_path"]

        if not verify_output(generated):
            raise RuntimeError(f"Invalid output: {generated}")

        original_path = (
            Path("originals")
            / f"{image_id}{original.suffix.lower()}"
        )

        generated_path = (
            Path("generated")
            / f"{job_id}{generated.suffix.lower()}"
        )

        if image_id not in originals:

            if not verify_output(original):
                raise RuntimeError(f"Invalid original: {original}")

            shutil.copy2(original, staging / original_path)
            originals[image_id] = original.resolve()

        elif originals[image_id] != original.resolve():
            raise ValueError(f"Image ID collision: {image_id}")

        shutil.copy2(generated, staging / generated_path)

        rows.append({
            "job_id": job_id,
            "image_id": image_id,
            "original_path": original_path.as_posix(),
            "generated_path": generated_path.as_posix(),
            "source_original_path": str(original),
            "source_generated_path": str(generated),
            "viewpoint": job["pov"],
            "hazard": job["hazard"],
            "model": job["model"],
            "body_type": job.get("body_type", ""),
            "front_direction": job.get("front_direction", ""),
            "slurm_job_id": job.get("slurm_job_id", ""),
            "generation_status": job["status"],
            "validation_status": job.get(
                "validation_status", "pending"
            ),
        })

    # CSV index
    with (staging / "index.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # HTML comparison gallery
    with (staging / "gallery.html").open(
        "w", encoding="utf-8"
    ) as file:

        file.write("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Carwash Hazard Dataset</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #f3f4f6;
    margin: 24px auto;
    max-width: 1200px;
    padding: 0 16px;
}
.card {
    background: white;
    padding: 20px;
    margin-bottom: 20px;
    border-radius: 8px;
}
.pair {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
}
img {
    width: 100%;
    height: 320px;
    object-fit: contain;
    background: #eee;
}
small {
    color: #555;
    overflow-wrap: anywhere;
}
</style>
</head>
<body>
<h1>Carwash Hazard Dataset</h1>
""")

        file.write(f"<p>Generated images: {len(rows)}</p>")

        for row in rows:

            hazard = escape(row["hazard"])
            model = escape(row["model"])
            pov = escape(row["viewpoint"])

            original = escape(row["original_path"])
            generated = escape(row["generated_path"])

            file.write(f"""
<div class="card">
<h2>{hazard} | {model} | {pov}</h2>
<small>{escape(row['job_id'])}</small>
<div class="pair">
<div>
<h3>Original</h3>
<a href="{original}">
<img src="{original}" loading="lazy">
</a>
</div>
<div>
<h3>Generated</h3>
<a href="{generated}">
<img src="{generated}" loading="lazy">
</a>
</div>
</div>
<p>Validation: {escape(row['validation_status'])}</p>
</div>
""")

        file.write("</body></html>")

    # Publish only after a successful export.
    if destination.exists():
        raise FileExistsError(destination)

    staging.rename(destination)

print("=" * 60)
print("EXPORT COMPLETED")
print("=" * 60)
print("Original images:", len(originals))
print("Generated images:", len(rows))
print("CSV:", destination / "index.csv")
print("Gallery:", destination / "gallery.html")
