"""Automated preprocessing for synthetic hazard generation."""

import argparse
import csv
import fcntl
import json
import re
import subprocess
import sys
import tempfile

from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts/analysis"

parser = argparse.ArgumentParser()

parser.add_argument("--run", required=True)
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--prepare-only", action="store_true")

args = parser.parse_args()

if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
    parser.error("Invalid run name")

if args.samples < 5 or args.samples % 5:
    parser.error("--samples must be a positive multiple of 5")

run = ROOT / "metadata/runs" / args.run
run.mkdir(parents=True, exist_ok=True)

lock = (run / ".preprocess.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

config = {
    "run": args.run,
    "samples": args.samples,
    "seed": args.seed,
}

config_path = run / "config.json"

if config_path.exists():
    if json.loads(config_path.read_text()) != config:
        raise RuntimeError("Run configuration mismatch")
else:
    config_path.write_text(json.dumps(config, indent=2))


def execute(script, source, destination, extra=None):

    command = [
        sys.executable,
        str(SCRIPTS / script),
        "--input", str(source),
        "--output", str(destination),
        *(extra or []),
    ]

    print("\nRUNNING:", script, flush=True)

    subprocess.run(command, cwd=ROOT, check=True)


def atomic_stage(script, source, destination, extra=None):

    if destination.exists():
        print("REUSE:", destination.name)
        return

    with tempfile.TemporaryDirectory(dir=run) as tmp:

        temporary = Path(tmp) / destination.name

        execute(script, source, temporary, extra)

        if not temporary.is_file():
            raise RuntimeError(f"Missing output: {temporary}")

        temporary.rename(destination)


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def check_images(records, expected):

    ids = [row["image_id"] for row in records]

    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise RuntimeError("Incomplete or inconsistent image records")


index = ROOT / "metadata/original/compcars_index.csv"

subset = run / "subset.csv"
enriched = run / "enriched.jsonl"
resolved = run / "resolved.jsonl"
eligible = run / "eligible.jsonl"
manifest = run / "manifest.jsonl"


# 1. Subset selection

atomic_stage(
    "select_subset.py",
    index,
    subset,
    [
        "--samples", str(args.samples),
        "--seed", str(args.seed),
    ],
)

with subset.open(newline="") as file:
    rows = list(csv.DictReader(file))

expected = {row["image_id"] for row in rows}

if len(rows) != args.samples or len(expected) != args.samples:
    raise RuntimeError("Invalid subset")

if args.prepare_only:
    print("SUBSET READY:", subset)
    raise SystemExit(0)


# 2. Qwen enrichment

records = read_jsonl(enriched) if enriched.exists() else []

ids = [row["image_id"] for row in records]

if len(ids) != len(set(ids)) or not set(ids).issubset(expected):
    raise RuntimeError("Invalid Qwen checkpoint")

if set(ids) != expected:
    execute(
        "vehicle_analysis_v3.py",
        subset,
        enriched,
    )
else:
    print("REUSE: enriched.jsonl")

check_images(read_jsonl(enriched), expected)


# 3. Metadata resolution

atomic_stage(
    "resolve_metadata.py",
    enriched,
    resolved,
)

check_images(read_jsonl(resolved), expected)


# 4. Hazard eligibility

atomic_stage(
    "hazard_eligibility.py",
    resolved,
    eligible,
)

check_images(read_jsonl(eligible), expected)


# 5. Generation manifest

atomic_stage(
    "build_manifest.py",
    eligible,
    manifest,
)

jobs = read_jsonl(manifest)

if len(jobs) != len({j["job_id"] for j in jobs}):
    raise RuntimeError("Duplicate generation jobs")

if not all(j["image_id"] in expected for j in jobs):
    raise RuntimeError("Unexpected manifest image")

# Do not overwrite an existing attempt registry.

(run / "attempts.jsonl").touch(exist_ok=True)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)
print("Input images:", len(rows))
print("Generation jobs:", len(jobs))
print("Run directory:", run)
print("Manifest:", manifest)
