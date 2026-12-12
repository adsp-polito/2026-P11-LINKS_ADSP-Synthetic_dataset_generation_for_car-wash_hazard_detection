import argparse
import csv
import json
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from transformers import Sam3Model, Sam3Processor

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--export", type=Path, required=True)
parser.add_argument("--validation", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--limit", type=int)
args = parser.parse_args()

DATA = args.export.resolve()
OUTPUT = args.output.resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)

PROMPTS = json.loads(
    (ROOT / "configs/labelling_prompts.json").read_text()
)

MODEL = ROOT / "models-analysis/sam3"
REPORT = OUTPUT / "report.jsonl"

with args.validation.open() as f:
    decisions = {}
    for line in f:
        if line.strip():
            row = json.loads(line)
            decisions[row["sample_id"]] = row["decision"]

with (DATA / "index.csv").open(encoding="utf-8-sig") as f:
    samples = list(csv.DictReader(f))

processed = set()

if REPORT.exists():
    with REPORT.open() as f:
        processed = {
            json.loads(line)["sample_id"]
            for line in f if line.strip()
        }

pending = []

for row in samples:
    sample_id = DATA.name + "__" + row["job_id"]

    if decisions.get(sample_id) != "accepted":
        continue

    if sample_id in processed:
        continue

    row["sample_id"] = sample_id
    pending.append(row)

if args.limit is not None:
    pending = pending[:args.limit]

print("Pending samples:", len(pending))

if not pending:
    raise SystemExit(0)

model = Sam3Model.from_pretrained(
    str(MODEL),
    dtype=torch.float32,
    local_files_only=True,
).to("cuda").eval()

processor = Sam3Processor.from_pretrained(
    str(MODEL),
    local_files_only=True,
)

def segment(image, prompt):
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
    ).to("cuda")

    with torch.inference_mode():
        outputs = model(**inputs)

    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=0.5,
        mask_threshold=0.5,
        target_sizes=[(image.height, image.width)],
    )[0]

    return [
        (m.cpu().numpy().astype(bool).squeeze(), float(s))
        for m, s in zip(result["masks"], result["scores"])
    ]

def save_mask(mask, path):
    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)

def save_overlay(image, mask, path):
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    color = Image.new("RGB", image.size, (255, 0, 0))

    overlay = Image.composite(
        Image.blend(image, color, 0.4),
        image,
        binary,
    )

    overlay.save(path)

def label_sample(sample):

    image = Image.open(
        DATA / sample["generated_path"]
    ).convert("RGB")

    folder = OUTPUT / sample["sample_id"]
    folder.mkdir(exist_ok=True)

    image.save(folder / "generated.png")

    hazard = sample["hazard"]
    cars = segment(image, "car")

    record = {
        "sample_id": sample["sample_id"],
        "image_id": sample["image_id"],
        "hazard": hazard,
        "model": sample["model"],
        "cars_detected": len(cars),
        "attempts": [],
        "mask_path": None,
    }

    if hazard not in PROMPTS:
        record["decision"] = "review"
        record["reason"] = "unsupported_hazard"
        return record

    if not cars:
        record["decision"] = "review"
        record["reason"] = "vehicle_not_detected"
        return record

    target = max(cars, key=lambda x: x[0].sum())[0]

    save_mask(target, folder / "target_car.png")

    retained = []

    for prompt in PROMPTS[hazard]:

        candidates = segment(image, prompt)
        retained = []

        prefix = prompt.replace(" ", "_")

        for i, (mask, score) in enumerate(candidates):

            overlap = float(
                (mask & target).sum() / max(mask.sum(), 1)
            )

            if not mask.any() or overlap < 0.8:
                continue

            name = f"{prefix}_{i}"

            save_mask(mask, folder / f"{name}_mask.png")
            save_overlay(
                image, mask, folder / f"{name}_overlay.png"
            )

            retained.append({
                "mask": mask,
                "score": score,
                "overlap": overlap,
                "name": name,
            })

        record["attempts"].append({
            "prompt": prompt,
            "detected": len(candidates),
            "retained": len(retained),
            "candidates": [
                {k: v for k, v in c.items() if k != "mask"}
                for c in retained
            ],
        })

        if retained:
            record["prompt"] = prompt
            break

    if len(retained) == 1:

        candidate = retained[0]
        mask = candidate["mask"]

        save_mask(mask, folder / "mask.png")
        save_overlay(image, mask, folder / "overlay.png")

        record["decision"] = "accepted"
        record["score"] = candidate["score"]
        record["overlap"] = candidate["overlap"]
        record["mask_path"] = str(
            (folder / "mask.png").relative_to(OUTPUT)
        )

        ys, xs = np.where(mask)

        record["bbox_xyxy"] = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        ]

    elif len(retained) > 1:
        record["decision"] = "review"
        record["reason"] = "multiple_candidates"

    else:
        record["decision"] = "not_detected"
        record["reason"] = "no_valid_candidate"

    return record

with REPORT.open("a", encoding="utf-8") as f:

    for i, sample in enumerate(pending, 1):

        start = time.perf_counter()

        record = label_sample(sample)

        record["inference_seconds"] = round(
            time.perf_counter() - start, 3
        )

        f.write(json.dumps(record) + "\n")
        f.flush()

        print(
            f"[{i}/{len(pending)}]",
            record["hazard"],
            record["decision"],
            record.get("prompt", "-"),
            record["inference_seconds"],
            flush=True,
        )

print("Peak VRAM:", torch.cuda.max_memory_allocated() / 1024**3)
print("Output:", OUTPUT)
print("LABELLING COMPLETED")
