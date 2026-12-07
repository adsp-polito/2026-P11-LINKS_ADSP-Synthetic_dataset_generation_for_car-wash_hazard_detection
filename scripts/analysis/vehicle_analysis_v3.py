
import csv
import json
import time
from pathlib import Path

import torch

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

from qwen_vl_utils import process_vision_info


ROOT = Path(__file__).resolve().parents[2]

import argparse

cli = argparse.ArgumentParser()

cli.add_argument(
    "--input",
    type=Path,
    default=ROOT / "metadata/subsets/qwen_test_v2.csv",
)

cli.add_argument(
    "--output",
    type=Path,
    default=ROOT / "metadata/enriched/qwen_test_v3.jsonl",
)

cli_args = cli.parse_args()


MODEL_PATH = ROOT / "models-analysis/qwen2.5-vl-7b"
SUBSET = ROOT / cli_args.input
OUTPUT = ROOT / cli_args.output
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# 1. CLASSIFICATION TASKS

TASKS = {
    "front_direction": {
        "prompt": (
            "Look at the main car. Is its front bumper "
            "toward the left or right side of the image? "
            "Answer only left, right or unknown."
        ),
        "allowed": ["left", "right", "unknown"],
    },
    "rear_opening_type": {
        "prompt": (
            "Identify how the rear cargo compartment "
            "of the main car opens. "
            "trunk: rear windshield stays fixed. "
            "tailgate: rear windshield lifts with the hatch. "
            "pickup_tailgate: rear panel of a pickup bed. "
            "side_hinged: rear door opens sideways. "
            "If uncertain, answer unknown. "
            "Return only one category."
        ),
        "allowed": [
            "trunk", "tailgate", "pickup_tailgate",
            "side_hinged", "other", "unknown",
        ],
    },
    "body_type": {
        "prompt": (
            "Classify the body style of the main car. "
            "Return only one category: sedan, hatchback, "
            "suv, pickup, fastback, station_wagon, mpv, "
            "crossover, minibus, sports, convertible, "
            "hardtop_convertible, other, unknown."
        ),
        "allowed": [
            "sedan", "hatchback", "suv", "pickup",
            "fastback", "station_wagon", "mpv",
            "crossover", "minibus", "sports",
            "convertible", "hardtop_convertible",
            "other", "unknown",
        ],
    },
    "side_door_count": {
        "prompt": (
            "How many passenger side doors does "
            "the entire vehicle have? "
            "Count doors on both sides. "
            "Exclude the trunk and rear hatch. "
            "Answer only 2, 3, 4, 5, 6 or unknown."
        ),
        "allowed": ["2", "3", "4", "5", "6", "unknown"],
    },
}


# 3. SINGLE QUESTION INFERENCE

def ask(image_path, task_name, context=""):

    task = TASKS[task_name]

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image_path.as_uri(),
                "min_pixels": 256 * 28 * 28,
                "max_pixels": 768 * 28 * 28,
            },
            {
                "type": "text",
                "text": context + task["prompt"],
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
            max_new_tokens=16,
            do_sample=False,
        )

    generated = generated[:, inputs.input_ids.shape[1]:]

    raw = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    value = raw.strip().lower().strip("`\"'. ")
    value = value.replace(" ", "_")

    valid = value in task["allowed"]

    return {
        "value": value if valid else "unknown",
        "raw": raw,
        "valid": valid,
    }


# 4. LOAD SUBSET

with SUBSET.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

processed = set()

if OUTPUT.exists():
    for line in OUTPUT.read_text().splitlines():
        if line.strip():
            processed.add(json.loads(line)["image_id"])


expected = {row["image_id"] for row in rows}

if len(expected) != len(rows):
    raise RuntimeError("Duplicate subset image IDs")

if not processed.issubset(expected):
    raise RuntimeError("Output contains unrelated images")

if processed == expected:
    print("All images already analyzed")
    raise SystemExit(0)

print("Remaining images:", len(expected - processed))

# 2. LOAD MODEL

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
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
    str(MODEL_PATH),
    min_pixels=256 * 28 * 28,
    max_pixels=768 * 28 * 28,
    use_fast=True,
    local_files_only=True,
)

device = model.get_input_embeddings().weight.device


# 5. ANALYSIS

with OUTPUT.open("a", encoding="utf-8") as file:

    for i, row in enumerate(rows, start=1):

        if row["image_id"] in processed:
            continue

        start = time.perf_counter()

        image = ROOT / row["image_path"]
        pov = row["pov"]

        predictions = {}
        sources = {}
        responses = {}

        def classify(field, context=""):
            result = ask(image, field, context)
            responses[field] = result
            predictions[field] = result["value"]
            sources[field] = "qwen"

        # POV: use CompCars
        predictions["pov"] = pov
        sources["pov"] = "compcars"

        # Orientation
        if pov in {"front", "rear"}:
            predictions["front_direction"] = "not_applicable"
            sources["front_direction"] = "rule"
        else:
            classify("front_direction")

        # Body type
        if row["body_type"] != "unknown":
            predictions["body_type"] = row["body_type"]
            sources["body_type"] = "compcars"
        else:
            classify("body_type")

        # Rear opening
        if pov in {"rear", "rear_3q"}:

            context = (
                f"Vehicle model: {row['model_name']}. "
                f"Body style: {predictions['body_type']}. "
            )

            classify("rear_opening_type", context)

        else:
            predictions["rear_opening_type"] = "not_requested"
            sources["rear_opening_type"] = "rule"

        # Side doors
        classify("side_door_count")

        count = predictions["side_door_count"]

        predictions["side_door_count"] = (
            int(count) if count.isdigit() else None
        )

        status = "completed"

        if any(not r["valid"] for r in responses.values()):
            status = "needs_review"

        if any(r["value"] == "unknown" for r in responses.values()):
            status = "needs_review"

        record = {
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "compcars": {
                "pov": pov,
                "body_type": row["body_type"],
                "door_number": row["door_number"],
                "model_name": row["model_name"],
            },
            "predictions": predictions,
            "sources": sources,
            "qwen_responses": responses,
            "analysis_status": status,
            "validation_status": "pending",
            "inference_seconds": round(
                time.perf_counter() - start, 2
            ),
        }

        file.write(json.dumps(record) + "\n")
        file.flush()

        print(
            f"[{i}/{len(rows)}] "
            f"{row['image_id']} | "
            f"{predictions} | "
            f"{status}",
            flush=True,
        )

print("\nANALYSIS V3 COMPLETED")
print("Output:", OUTPUT)
