import csv
import json
import time
import torch

from pathlib import Path
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info

ROOT = Path(__file__).resolve().parents[2]

MODEL = ROOT / "models-analysis/qwen2.5-vl-7b"
DATA = ROOT / "exports/validation_v1"
META = ROOT / "metadata/validation"

OUTPUT = META / "qwen_dev_v1.jsonl"


import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--export", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--limit", type=int)

args = parser.parse_args()

DATA = args.export.resolve()
OUTPUT = args.output.resolve()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

required = {
    "job_id", "image_id", "hazard",
    "original_path", "generated_path",
}

candidates = []

for path in DATA.glob("*.csv"):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if required.issubset(reader.fieldnames or []):
            candidates.append(path)

if len(candidates) != 1:
    raise RuntimeError(
        f"Expected one generation manifest: {candidates}"
    )

with candidates[0].open(
    encoding="utf-8-sig", newline=""
) as f:
    samples = list(csv.DictReader(f))

if not samples:
    raise RuntimeError("Empty manifest")

for sample in samples:
    sample["sample_id"] = (
        DATA.name + "__" + sample["job_id"]
    )

    for field in ["original_path", "generated_path"]:
        if not (DATA / sample[field]).is_file():
            raise FileNotFoundError(DATA / sample[field])

by_id = {s["sample_id"]: s for s in samples}

assert len(by_id) == len(samples)

processed = set()

if OUTPUT.exists():

    for line in OUTPUT.read_text().splitlines():

        if not line.strip():
            continue

        record = json.loads(line)
        sid = record["sample_id"]

        assert sid in by_id
        assert sid not in processed
        assert record["image_id"] == by_id[sid]["image_id"]
        assert record["hazard"] == by_id[sid]["hazard"]

        processed.add(sid)

samples = [
    s for s in samples
    if s["sample_id"] not in processed
]

if args.limit is not None:

    if args.limit < 1:
        raise ValueError("Limit must be positive")

    samples = samples[:args.limit]

print("Manifest:", candidates[0], flush=True)
print("Already processed:", len(processed), flush=True)
print("Samples to validate:", len(samples), flush=True)

if not samples:
    raise SystemExit(0)

TASKS = {
    "hazard_correct": (
        "Is the requested vehicle component visibly open "
        "in the second image?"
    ),
    "hazard_exclusive": (
        "Are all other vehicle components preserved "
        "without additional unwanted openings?"
    ),
    "physically_plausible": (
        "Is the requested opening physically realistic, "
        "without significant deformation, broken geometry "
        "or visual artifacts?"
    ),
    "scene_preserved": (
        "Apart from the requested opening and its natural "
        "effects, are the vehicle identity, viewpoint, "
        "framing and background preserved?"
    ),
}

print("Loading Qwen...", flush=True)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL),
    dtype=torch.float16,
    device_map="auto",
    max_memory={
        0: "9GiB",
        1: "9GiB",
        "cpu": "24GiB",
    },
    attn_implementation="sdpa",
    local_files_only=True,
)

model.eval()

processor = AutoProcessor.from_pretrained(
    str(MODEL),
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28,
    use_fast=True,
    local_files_only=True,
)

device = model.get_input_embeddings().weight.device


def ask(sample, question):

    hazard = sample["hazard"].replace("_", " ")

    prompt = (
        "You are inspecting a synthetic vehicle image. "
        "The first image is the original. "
        "The second image is the generated result. "
        f"The requested modification is: {hazard}. "
        f"{question} "
        "Answer only yes, no or uncertain. "
        "If the evidence is insufficient, answer uncertain."
    )

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": (
                    DATA / sample["original_path"]
                ).as_uri(),
            },
            {
                "type": "image",
                "image": (
                    DATA / sample["generated_path"]
                ).as_uri(),
            },
            {
                "type": "text",
                "text": prompt,
            },
        ],
    }]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    images, videos = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():

        generated = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
        )

    generated = generated[:, inputs.input_ids.shape[1]:]

    raw = processor.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0]

    value = raw.strip().lower().strip("`\"'. ")

    if value not in {"yes", "no", "uncertain"}:
        value = "uncertain"

    return {
        "value": value,
        "raw": raw,
    }


with OUTPUT.open("a", encoding="utf-8") as file:

    for i, sample in enumerate(samples, start=1):

        start = time.perf_counter()

        results = {
            task: ask(sample, question)
            for task, question in TASKS.items()
        }

        values = [r["value"] for r in results.values()]

        if "no" in values:
            decision = "rejected"

        elif all(v == "yes" for v in values):
            decision = "accepted"

        else:
            decision = "review"

        record = {
            "sample_id": sample["sample_id"],
            "image_id": sample["image_id"],
            "hazard": sample["hazard"],
            "predictions": results,
            "decision": decision,
            "inference_seconds": round(
                time.perf_counter() - start, 2
            ),
        }

        file.write(json.dumps(record) + "\n")
        file.flush()

        print(
            f"[{i}/{len(samples)}]",
            sample["sample_id"],
            values,
            decision,
            flush=True,
        )

print("VALIDATION COMPLETED")
print("Output:", OUTPUT)
