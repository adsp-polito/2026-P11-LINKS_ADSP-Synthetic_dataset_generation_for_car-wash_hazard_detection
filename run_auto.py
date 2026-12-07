"""Continuous scheduling and automatic dataset export."""

import argparse
import fcntl
import getpass
import re
import subprocess
import sys
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

from state import read_jsonl


ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()

parser.add_argument("--run", required=True)
parser.add_argument("--queue-limit", type=int, default=8)
parser.add_argument("--interval", type=int, default=60)
parser.add_argument("--max-retries", type=int, default=2)

args = parser.parse_args()

if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
    parser.error("Invalid run name")

if args.queue_limit < 1 or args.interval < 10:
    parser.error("Invalid scheduling parameters")

if args.max_retries < 0:
    parser.error("Invalid retry limit")

run = ROOT / "metadata/runs" / args.run

receipts = run / "attempts.jsonl"
state_path = run / "state.jsonl"

if not receipts.is_file():
    raise FileNotFoundError(receipts)

lock = (run / ".controller.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def execute(script, arguments):

    subprocess.run(
        [sys.executable, str(ROOT / script), *arguments],
        cwd=ROOT,
        check=True,
    )


def active_jobs():

    result = subprocess.check_output([
        "squeue", "-r", "-h",
        "-u", getpass.getuser(),
        "-o", "%i",
    ], text=True)

    return set(result.splitlines())


idle_cycles = 0

try:

    while True:

        print("\n" + "=" * 60, flush=True)
        print(datetime.now().isoformat(), flush=True)
        print("RUN:", args.run, flush=True)
        print("=" * 60, flush=True)

        before = len(read_jsonl(receipts))

        execute("pipeline.py", [
            "--run", args.run,
            "--resume",
            "--submit",
            "--queue-limit", str(args.queue_limit),
            "--max-retries", str(args.max_retries),
        ])

        attempts = read_jsonl(receipts)
        new_attempts = len(attempts) - before

        records = read_jsonl(state_path)

        counts = Counter(j["status"] for j in records)

        active = active_jobs()

        run_ids = {
            str(r["slurm_job_id"]) for r in attempts
        }

        active_run = active & run_ids

        unfinished = sum(
            counts[s] for s in [
                "pending", "retry", "submitted", "running"
            ]
        )

        unknown = [
            j for j in records
            if j.get("slurm_state") == "UNKNOWN"
        ]

        print("\nSTATE:", dict(counts), flush=True)
        print("New submissions:", new_attempts, flush=True)
        print("Active run jobs:", len(active_run), flush=True)

        # The snapshot precedes the latest submission pass.
        # Export only when no new or active jobs remain.

        if (
            unfinished == 0
            and not active_run
            and new_attempts == 0
            and not unknown
        ):

            print("\nGENERATION RUN FINISHED", flush=True)

            destination = ROOT / "exports" / args.run

            if counts["completed"] == 0:
                print("No completed images to export")

            elif destination.exists():
                print("Export already exists:", destination)
                print("No files overwritten")

            else:
                execute("export_generations.py", [
                    "--state", str(state_path),
                    "--output", str(destination),
                ])

            break

        # Stop if the scheduler cannot make progress.

        if (
            not active_run
            and new_attempts == 0
            and len(active) < args.queue_limit
        ):
            idle_cycles += 1
        else:
            idle_cycles = 0

        if idle_cycles >= 3:

            print("\nRUN BLOCKED: manual review required")

            for job in records:
                if job["status"] != "completed":
                    print(
                        job["job_id"],
                        job["status"],
                        job.get("reason", ""),
                    )

            raise SystemExit(2)

        time.sleep(args.interval)

except KeyboardInterrupt:

    print("\nController stopped.")
    print("Existing Slurm jobs remain active.")
    print("Run the same command to resume.")
