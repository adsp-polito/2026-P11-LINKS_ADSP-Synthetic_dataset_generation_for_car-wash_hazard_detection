"""Safe resume and bounded retry for generation jobs."""

import fcntl
import getpass
import json
import os
import shlex
import subprocess

from collections import Counter
from pathlib import Path

from state import (
    read_jsonl,
    write_jsonl,
    load_attempts,
    query_slurm,
    reconcile,
    TRANSIENT,
)


def normalized_state(value):
    return (value or "UNKNOWN").split()[0].rstrip("+")


def can_start(history, states, root, paths, max_retries):

    if history:
        latest = history[-1]
        slurm_id = str(latest["slurm_job_id"])

        raw_state, _ = states.get(
            slurm_id, ("UNKNOWN", "")
        )

        if normalized_state(raw_state) not in TRANSIENT:
            return False, raw_state

        if len(history) > max_retries:
            return False, "Retry limit reached"

    for path in paths:
        path = root / path

        if path.exists() or path.is_symlink():
            return False, f"Existing output: {path}"

    return True, "Ready"


def prepare_resume(root, manifest, receipts, max_retries):

    lock_path = receipts.with_suffix(
        receipts.suffix + ".lock"
    )

    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    inflight = receipts.with_suffix(".inflight.jsonl")

    if inflight.exists():
        raise RuntimeError(
            f"Unresolved submission: {inflight}"
        )

    jobs = read_jsonl(manifest)

    if len(jobs) != len({j["job_id"] for j in jobs}):
        raise ValueError("Duplicate manifest job IDs")

    attempts = load_attempts([receipts])

    geometry = {}

    for record in read_jsonl(receipts):

        if record.get("kind") == "geometry":
            geometry.setdefault(
                record["job_id"], []
            ).append(record)

    histories = {**attempts, **geometry}

    ids = [
        str(history[-1]["slurm_job_id"])
        for history in histories.values()
        if history
    ]

    states = query_slurm(ids)

    snapshot = reconcile(
        jobs, attempts, states, root, max_retries
    )

    write_jsonl(
        receipts.parent / "state.jsonl",
        snapshot,
    )

    print("CURRENT GENERATION STATE")

    for status, count in sorted(Counter(
        j["status"] for j in snapshot
    ).items()):
        print(f"{status:15s}: {count}")

    selected = [
        j for j in snapshot
        if j["status"] in {"pending", "retry"}
    ]

    print("Eligible generation jobs:", len(selected))

    return selected, histories, states, lock


def output_path(item, job, slurm_id, params):

    if item["kind"] == "geometry":
        return f"{item['fresh_paths'][0]}/geometry.npz"

    if item["kind"] == "kontext":

        stem = Path(job["image_path"]).stem

        return (
            f"{item['output_root']}/{job['pov']}/{stem}/"
            f"{job['hazard']}/kontext/"
            f"{slurm_id}/generated.png"
        )

    precision = params["rigit"]["precision"]
    steps = params["rigit"]["steps"]

    return (
        f"{item['fresh_paths'][-1]}/"
        f"{precision}_optimized/"
        f"steps{steps}_m6_f3/final.png"
    )


def run_resume(
    root, plan, jobs, histories, states,
    receipts, params, queue_limit,
    max_retries, submit,
):

    queued = subprocess.check_output([
        "squeue", "-r", "-h",
        "-u", getpass.getuser(),
        "-o", "%i",
    ], text=True)

    slots = max(0, queue_limit - len(
        queued.splitlines()
    ))

    print("\nAvailable submission slots:", slots)
    print("Mode:", "SUBMIT" if submit else "DRY RUN")

    jobs_by_id = {j["job_id"]: j for j in jobs}

    ready_geometry = set()

    inflight = receipts.with_suffix(".inflight.jsonl")

    submitted = 0

    for item in plan:

        key = item["key"]
        kind = item["kind"]
        history = histories.get(key, [])

        # Reuse completed geometry.
        if kind == "geometry" and history:

            slurm_id = str(history[-1]["slurm_job_id"])

            raw_state, exit_code = states.get(
                slurm_id, ("UNKNOWN", "")
            )

            if (
                normalized_state(raw_state) == "COMPLETED"
                and exit_code == "0:0"
            ):

                folder = root / item["fresh_paths"][0]

                required = [
                    folder / "geometry.npz",
                    folder / "labels.json",
                    folder / "original.png",
                ]

                if all(
                    p.is_file() and p.stat().st_size > 0
                    for p in required
                ):
                    ready_geometry.add(key)
                    print("REUSE:", key)
                else:
                    print("REVIEW: incomplete geometry", key)

                continue

        allowed, reason = can_start(
            history, states, root,
            item["fresh_paths"], max_retries,
        )

        if not allowed:
            print("SKIP:", key, "|", reason)
            continue

        dependency = item["dependency"]

        if dependency and dependency not in ready_geometry:
            print("DEFER:", key, "| Geometry not ready")
            continue

        if slots <= 0:
            print("DEFER:", key, "| Queue limit reached")
            continue

        command = [
            c for c in item["command"]
            if c != "--kill-on-invalid-dep=yes"
        ]

        print("PLAN:", key)
        print(shlex.join(command))

        slots -= 1

        if not submit:
            continue

        # Persist submission intent before contacting Slurm.
        write_jsonl(inflight, [{
            "job_id": key,
            "kind": kind,
            "command": command,
        }])

        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
        )

        if result.returncode:
            raise RuntimeError(result.stderr)

        slurm_id = result.stdout.strip().split(";")[0]

        if not slurm_id.isdigit():
            raise RuntimeError(result.stdout)

        record = {
            "job_id": key,
            "slurm_job_id": slurm_id,
            "kind": kind,
            "status": "submitted",
            "dependency": dependency,
            "command": command,
            "output_root": item["output_root"],
            "output_path": output_path(
                item, jobs_by_id.get(key),
                slurm_id, params,
            ),
        }

        with receipts.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
            file.flush()
            os.fsync(file.fileno())

        inflight.unlink()

        submitted += 1

        print("SUBMITTED:", key, slurm_id)

    print("\nSubmission pass completed")
    print("New Slurm jobs:", submitted)
