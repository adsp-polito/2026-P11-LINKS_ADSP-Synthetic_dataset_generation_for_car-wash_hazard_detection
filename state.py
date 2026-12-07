"""Persistent generation state and Slurm reconciliation."""

import argparse
import json
import os
import subprocess
import tempfile

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent

QUEUED = {
    "PENDING", "CONFIGURING", "REQUEUED", "RESIZING"
}

RUNNING = {
    "RUNNING", "COMPLETING", "STAGE_OUT", "SUSPENDED"
}

TRANSIENT = {
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"
}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_jsonl(path, records):
    """Atomically save a JSONL snapshot."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as file:

            temporary = Path(file.name)

            for record in records:
                file.write(json.dumps(record) + "\n")

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)

    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def load_attempts(paths):
    """Group attempts by generation ID, in receipt order."""

    attempts = defaultdict(dict)

    for path in paths:
        for record in read_jsonl(path):

            if record.get("kind") == "geometry":
                continue

            job_id = record["job_id"]
            slurm_id = str(record["slurm_job_id"])

            previous = attempts[job_id].pop(slurm_id, {})

            attempts[job_id][slurm_id] = {
                **previous,
                **record,
            }

    return {
        job_id: list(records.values())
        for job_id, records in attempts.items()
    }


def query_slurm(job_ids):
    """Retrieve scheduler states in bounded groups."""

    ids = sorted(set(map(str, job_ids)))
    states = {}

    for start in range(0, len(ids), 200):

        batch = ids[start:start + 200]

        result = subprocess.check_output([
            "sacct",
            "-j", ",".join(batch),
            "-X", "-n", "-P",
            "--format=JobIDRaw,State,ExitCode",
        ], text=True)

        for line in result.splitlines():

            fields = line.strip().split("|")

            if len(fields) >= 3:
                states[fields[0]] = (
                    fields[1],
                    fields[2],
                )

    return states


def verify_output(path):
    """Check that the output is a readable image."""

    if not path:
        return False

    path = Path(path)

    if not path.is_file() or path.stat().st_size == 0:
        return False

    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            image.load()

        return True

    except (OSError, ValueError, SyntaxError):
        return False


def reconcile(manifest, attempts, states, root, max_retries=2):

    records = []

    for job in manifest:

        record = dict(job)
        history = attempts.get(job["job_id"], [])

        record["attempt_count"] = len(history)
        record["validation_status"] = "pending"
        record["status"] = "pending"

        if not history:
            records.append(record)
            continue

        latest = history[-1]
        slurm_id = str(latest["slurm_job_id"])

        raw_state, exit_code = states.get(
            slurm_id, ("UNKNOWN", "")
        )

        state = raw_state.split()[0].rstrip("+")

        record.update({
            "slurm_job_id": slurm_id,
            "slurm_state": raw_state,
            "exit_code": exit_code,
        })

        if state in QUEUED:

            record["status"] = "submitted"

        elif state in RUNNING:

            record["status"] = "running"

        elif state == "COMPLETED" and exit_code == "0:0":

            output = latest.get("output_path")

            if output and verify_output(root / output):

                record["status"] = "completed"
                record["output_path"] = output

            else:

                record["status"] = "needs_review"
                record["reason"] = "Missing or unreadable output"

        elif state in TRANSIENT:

            record["status"] = (
                "retry"
                if len(history) <= max_retries
                else "failed"
            )

            record["reason"] = raw_state

        elif state in {
            "UNKNOWN", "CANCELLED", "TIMEOUT",
            "OUT_OF_MEMORY", "COMPLETED"
        }:

            record["status"] = "needs_review"
            record["reason"] = raw_state

        else:

            record["status"] = "failed"
            record["reason"] = raw_state

        records.append(record)

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", type=Path, required=True)

    parser.add_argument(
        "--receipts",
        type=Path,
        nargs="+",
        required=True,
    )

    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--max-retries", type=int, default=2)

    args = parser.parse_args()

    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")

    manifest = read_jsonl(args.manifest)

    if len(manifest) != len({
        job["job_id"] for job in manifest
    }):
        raise ValueError("Duplicate manifest job IDs")

    attempts = load_attempts(args.receipts)

    latest_ids = [
        str(history[-1]["slurm_job_id"])
        for job_id, history in attempts.items()
        if history
    ]

    states = query_slurm(latest_ids)

    records = reconcile(
        manifest,
        attempts,
        states,
        args.root,
        args.max_retries,
    )

    write_jsonl(args.output, records)

    print("=" * 60)
    print("GENERATION STATE")
    print("=" * 60)

    for status, count in sorted(Counter(
        job["status"] for job in records
    ).items()):
        print(f"{status:15s}: {count}")

    print("\nTotal:", len(records))
    print("State:", args.output)


if __name__ == "__main__":
    main()
