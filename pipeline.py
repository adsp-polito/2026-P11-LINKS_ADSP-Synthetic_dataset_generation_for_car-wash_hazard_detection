
import argparse
import os
import re
import fcntl
import getpass
import json
import shlex
import subprocess

from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parent

MANIFEST = ROOT / "metadata/manifests/generation_test.jsonl"

RECEIPTS = ROOT / "metadata/manifests/smoke_submissions.jsonl"

PARAMS = json.loads(
    (ROOT / "configs/parameters.json").read_text()
)

MODEL_RULES = json.loads(
    (ROOT / "configs/hazard_models.json").read_text()
)


# 1. CLI

parser = argparse.ArgumentParser()

parser.add_argument("--smoke", action="store_true")
parser.add_argument("--submit", action="store_true")
parser.add_argument("--batch", action="store_true")
parser.add_argument(
    "--queue-limit",
    type=int,
    default=None,
    help="Maximum number of active jobs for this user"
)

parser.add_argument("--manifest", type=Path, default=MANIFEST)
parser.add_argument("--receipts", type=Path, default=RECEIPTS)

parser.add_argument("--resume", action="store_true")
parser.add_argument("--max-retries", type=int, default=2)

parser.add_argument("--run", type=str, default=None)

args = parser.parse_args()

OUTPUT_ROOT = Path("outputs")

if args.run is not None:

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
        parser.error("Invalid run name")

    if not args.resume:
        parser.error("--run requires --resume")

if args.max_retries < 0:
    parser.error("--max-retries must be non-negative")

if args.resume:

    if args.smoke or args.batch:
        parser.error("--resume is a separate execution mode")

    if args.manifest != MANIFEST or args.receipts != RECEIPTS:
        parser.error("--resume uses the unified registry")

    registry = ROOT / "metadata/manifests"

    if args.run is not None:
        registry = ROOT / "metadata/runs" / args.run
        OUTPUT_ROOT = Path("outputs/runs") / args.run

    args.manifest = registry / "manifest.jsonl"
    args.receipts = registry / "attempts.jsonl"

    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")

    if not args.receipts.is_file():
        parser.error(f"Attempts not found: {args.receipts}")

    if args.queue_limit is None:
        args.queue_limit = 8

if args.queue_limit is not None and args.queue_limit < 1:
    parser.error("--queue-limit must be positive")

MANIFEST = ROOT / args.manifest
RECEIPTS = ROOT / args.receipts

os.environ["CARWASH_OUTPUT_ROOT"] = str(ROOT / OUTPUT_ROOT)

# Initially allow only smoke test submissions
if args.smoke and args.batch:
    parser.error("Choose either --smoke or --batch")

if args.submit and not (args.smoke or args.batch or args.resume):
    parser.error("Specify --smoke, --batch or --resume")

if args.batch:
    if MANIFEST == ROOT / "metadata/manifests/generation_test.jsonl":
        parser.error("Specify a dedicated batch manifest")

    if RECEIPTS == ROOT / "metadata/manifests/smoke_submissions.jsonl":
        parser.error("Specify dedicated batch receipts")


# 2. LOAD MANIFEST

if args.resume:

    from resume import prepare_resume, run_resume

    jobs, histories, states, resume_lock = prepare_resume(
        ROOT, MANIFEST, RECEIPTS, args.max_retries
    )

else:

    jobs = [
        json.loads(line)
        for line in MANIFEST.read_text().splitlines()
        if line.strip()
    ]

    jobs = [
        job for job in jobs
        if job["status"] == "pending"
    ]

if not jobs:
    print("No pending generation jobs")
    raise SystemExit(0)

assert len(jobs) == len({
    job["job_id"] for job in jobs
}), "Duplicate job IDs"


# 3. VALIDATE INPUTS

stems = {}

for job in jobs:

    path = ROOT / job["image_path"]

    if not path.is_file():
        raise FileNotFoundError(path)

    stem = path.stem

    previous = stems.setdefault(stem, job["image_id"])

    if previous != job["image_id"]:
        raise RuntimeError(f"Image stem collision: {stem}")

    pov = job["pov"]
    hazard = job["hazard"]

    expected_model = MODEL_RULES["overrides"].get(
        pov, {}
    ).get(
        hazard,
        MODEL_RULES["default"].get(hazard)
    )

    if job["model"] != expected_model:
        raise ValueError(f"Model mismatch: {job['job_id']}")

    if job["model"] not in {"kontext", "rigit"}:
        raise ValueError("Unsupported model")

    if job["model"] == "rigit":

        if job["front_direction"] not in {"left", "right"}:
            raise ValueError("Invalid front direction")

        script = ROOT / f"scripts/rigging/{pov}/door.py"

        if not script.is_file():
            raise FileNotFoundError(script)


# 4. SMOKE TEST SELECTION

if args.smoke:

    grouped = defaultdict(list)

    for job in jobs:
        if job["model"] == "rigit":
            grouped[job["image_id"]].append(job)

    # Select both doors from the same side-view image
    pair = next(
        group for group in grouped.values()
        if group[0]["pov"] == "side"
        and {
            "front_door_open",
            "rear_door_open"
        }.issubset({j["hazard"] for j in group})
    )

    smoke = [
        next(
            j for j in jobs
            if j["hazard"] == "hood_open"
            and j["pov"] == "front"
        ),
        *pair,
        next(
            j for j in jobs
            if j["hazard"] == "trunk_open"
        ),
        next(
            j for j in jobs
            if j["hazard"] == "tailgate_open"
        ),
    ]

    jobs = smoke

    assert len(jobs) == 5


# 5. GROUP RIGIT JOBS BY IMAGE

geometry_groups = defaultdict(list)

for job in jobs:

    if job["model"] == "rigit":
        geometry_groups[job["image_id"]].append(job)


# 6. BUILD SLURM COMMANDS

def build_command(kind, script, arguments):

    hardware = PARAMS["hardware"][kind]

    script_path = ROOT / script

    if not script_path.is_file():
        raise FileNotFoundError(script_path)

    log_options = []

    if args.run is not None:
        logs = ROOT / OUTPUT_ROOT / "logs"

        log_options = [
            f"--output={logs}/{kind}_%j.out",
            f"--error={logs}/{kind}_%j.err",
        ]

    return [
        "sbatch",
        "--parsable",
        f"--export=ALL,CARWASH_OUTPUT_ROOT={ROOT / OUTPUT_ROOT}",
        *log_options,
        f"--gres=gpu:2080_ti:{hardware['gpus']}",
        f"--cpus-per-task={hardware['cpus']}",
        f"--mem={hardware['ram_gib']}G",
        script,
        *map(str, arguments),
    ]


plan = []

# Geometry: one job per image

for image_id, group in geometry_groups.items():

    first = group[0]

    image = first["image_path"]
    stem = Path(image).stem

    target = "all_doors"

    command = build_command(
        "geometry",
        "slurm/prepare_geometry.sbatch",
        [image, target],
    )

    plan.append({
        "key": f"geometry:{image_id}",
        "kind": "geometry",
        "dependency": None,
        "command": command,
        "output_root": str(OUTPUT_ROOT),
        "fresh_paths": [
            f"{OUTPUT_ROOT}/geometry/{stem}"
        ],
    })


# Generation jobs

for job in jobs:

    kind = job["model"]
    pov = job["pov"]
    hazard = job["hazard"]

    dependency = None
    fresh_paths = []

    if kind == "kontext":

        command = build_command(
            "kontext",
            "slurm/generate_kontext.sbatch",
            [job["image_path"], pov, hazard],
        )

    else:

        stem = Path(job["image_path"]).stem

        angle = PARAMS["rigging"]["baseline_angles"][pov][hazard]
        angle = f"{angle:g}"

        scene = (
            f"{stem}_"
            f"{hazard.removesuffix('_open')}_"
            f"{angle}_polygon"
        )

        command = build_command(
            "rigit",
            "slurm/run_rigit.sbatch",
            [
                stem,
                pov,
                hazard,
                angle,
                job["front_direction"],
                PARAMS["rigit"]["steps"],
                PARAMS["rigit"]["precision"],
                PARAMS["rigging"]["open_scale"],
            ],
        )

        dependency = f"geometry:{job['image_id']}"
        command.insert(1, "--kill-on-invalid-dep=yes")

        fresh_paths = [
            f"{OUTPUT_ROOT}/rigit_inputs/{scene}",
            f"{OUTPUT_ROOT}/rigit_smoke/{scene}",
            f"{OUTPUT_ROOT}/rigit_benchmark/{scene}",
            f"{OUTPUT_ROOT}/compositing/{scene}",
        ]

    plan.append({
        "key": job["job_id"],
        "kind": kind,
        "dependency": dependency,
        "command": command,
        "output_root": str(OUTPUT_ROOT),
        "fresh_paths": fresh_paths,
    })


if args.resume:

    print("Output root:", ROOT / OUTPUT_ROOT)

    if args.submit and args.run is not None:
        (ROOT / OUTPUT_ROOT / "logs").mkdir(
            parents=True, exist_ok=True
        )

    run_resume(
        ROOT, plan, jobs, histories, states,
        RECEIPTS, PARAMS, args.queue_limit,
        args.max_retries, args.submit,
    )

    raise SystemExit(0)


# 7. PRINT PLAN

print("=" * 60)
print("CARWASH V2 PIPELINE")
print("=" * 60)

print("Mode:", "SUBMIT" if args.submit else "DRY RUN")
print("Smoke test:", args.smoke)

print("\nGeneration jobs:", len(jobs))
print("Geometry jobs:", len(geometry_groups))
print("Total Slurm jobs:", len(plan))

print("\nJob distribution:")
print(Counter(item["kind"] for item in plan))

print("\nSELECTED IMAGES")

for job in jobs:

    print(
        job["image_path"],
        "|", job["hazard"],
        "|", job["model"],
        "|", job["front_direction"],
    )

print("\nEXECUTION PLAN")

for item in plan:

    command = item["command"].copy()

    if item["dependency"]:

        command.insert(
            1,
            f"--dependency=afterok:<{item['dependency']}>"
        )

    print("\nJob:", item["key"])
    print(shlex.join(command))


# 8. DRY RUN EXIT

if not args.submit:
    print("\nDRY RUN COMPLETED")
    print("No jobs submitted")
    raise SystemExit(0)


# 9. PREVENT ACCIDENTAL OVERWRITES

RECEIPTS.parent.mkdir(parents=True, exist_ok=True)

lock_file = RECEIPTS.with_suffix(
    RECEIPTS.suffix + ".lock"
).open("a")

try:
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(
        "Another submission process is using these receipts"
    )

submitted = {}

if RECEIPTS.exists():

    for line in RECEIPTS.read_text().splitlines():

        if line.strip():
            record = json.loads(line)

            submitted[record["job_id"]] = str(
                record["slurm_job_id"]
            )

print("Previously submitted:", len(submitted))

for item in plan:

    if item["key"] in submitted:
        continue

    for path in item["fresh_paths"]:

        if (ROOT / path).exists():
            raise FileExistsError(path)


# 10. SUBMIT JOBS

slots = None

if args.queue_limit is not None:
    queued = subprocess.check_output(
        ["squeue", "-h", "-u", getpass.getuser(), "-o", "%i"],
        text=True,
    )

    active = len([
        line for line in queued.splitlines()
        if line.strip()
    ])

    slots = max(0, args.queue_limit - active)

    print("Available submission slots:", slots)

with RECEIPTS.open("a", encoding="utf-8") as file:

    for item in plan:

        if item["key"] in submitted:
            print("Skipping:", item["key"])
            continue

        if slots == 0:
            print("Queue limit reached; remaining jobs deferred")
            break

        command = item["command"].copy()

        if item["dependency"]:

            parent_id = submitted.get(item["dependency"])

            if parent_id is None:
                print("Deferred (geometry not submitted):", item["key"])
                continue

            accounting = subprocess.check_output([
                "sacct",
                "-j", parent_id,
                "-X", "-n", "-P",
                "--format=JobIDRaw,State,ExitCode",
            ], text=True)

            rows = [
                line.split("|")
                for line in accounting.splitlines()
            ]

            state, exit_code = next(
                (
                    (r[1], r[2])
                    for r in rows
                    if len(r) >= 3 and r[0] == parent_id
                ),
                ("UNKNOWN", "")
            )

            parent = next(
                p for p in plan
                if p["key"] == item["dependency"]
            )

            geometry = ROOT / parent["fresh_paths"][0]

            if state == "COMPLETED" and exit_code == "0:0":

                required = [
                    geometry / "geometry.npz",
                    geometry / "labels.json",
                    geometry / "original.png",
                ]

                if not all(
                    p.is_file() and p.stat().st_size > 0
                    for p in required
                ):
                    print("Submission failed:", item["key"])
                    print("Geometry files missing")
                    raise SystemExit(1)

                command = [
                    c for c in command
                    if c != "--kill-on-invalid-dep=yes"
                ]

                print("Reusing completed geometry:", parent_id)

            elif args.queue_limit is not None and state in {
                "UNKNOWN", "PENDING", "RUNNING",
                "COMPLETING", "CONFIGURING"
            }:
                print("Deferred (waiting for geometry):", item["key"])
                continue

            elif state in {
                "PENDING", "RUNNING", "COMPLETING",
                "CONFIGURING"
            }:

                command.insert(
                    1,
                    f"--dependency=afterok:{parent_id}"
                )

            else:

                print("Submission failed:", item["key"])
                print("Geometry job:", parent_id, state)
                raise SystemExit(1)

        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            print("Submission failed:", item["key"])
            print(result.stderr)
            print("Previous submissions preserved")
            raise SystemExit(1)

        slurm_id = result.stdout.strip().split(";")[0]

        if not slurm_id.isdigit():
            raise RuntimeError(
                f"Invalid Slurm job ID: {result.stdout}"
            )

        submitted[item["key"]] = slurm_id

        record = {
            "job_id": item["key"],
            "slurm_job_id": slurm_id,
            "kind": item["kind"],
            "status": "submitted",
            "dependency": item["dependency"],
            "command": command,
        }

        file.write(json.dumps(record) + "\n")
        file.flush()

        if slots is not None:
            slots -= 1

        print(
            "Submitted:",
            item["key"],
            "->",
            slurm_id,
        )

remaining = sum(
    item["key"] not in submitted for item in plan
)

print("\nSUBMISSION PASS COMPLETED")
print("Unsubmitted jobs in current plan:", remaining)
print("Slurm jobs registered:", len(submitted))
print("Receipts:", RECEIPTS)
