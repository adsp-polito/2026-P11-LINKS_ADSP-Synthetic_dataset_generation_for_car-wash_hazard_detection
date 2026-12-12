import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--benchmark", type=Path, required=True)
parser.add_argument("--predictions", type=Path, required=True)
args = parser.parse_args()

data = args.benchmark.resolve()
root = args.predictions.resolve()

rows = {}
for line in (root / "report.jsonl").read_text().splitlines():
    if line.strip():
        row = json.loads(line)
        sid = row["sample_id"]
        if sid in rows:
            raise ValueError(f"Duplicate prediction: {sid}")
        rows[sid] = row

def load_mask(path):
    with Image.open(path) as image:
        return np.array(image.convert("L")) > 127

scores = []
groups = defaultdict(list)

with (data / "index.csv").open() as f:
    for sample in csv.DictReader(f):
        sid = sample["job_id"]
        key = data.name + "__" + sid
        gt = load_mask(data / "ground_truth" / (sid + ".png"))

        if not gt.any():
            raise ValueError(f"Empty ground truth: {sid}")

        row = rows.get(key, {})
        decision = row.get("decision", "missing")
        iou = 0.0

        if decision == "accepted":
            pred = load_mask(root / row["mask_path"])

            if pred.shape != gt.shape:
                raise ValueError(f"Shape mismatch: {sid}")

            iou = float((pred & gt).sum() / (pred | gt).sum())

        scores.append(iou)
        groups[sample["hazard"]].append(iou)

        print(sid, decision, f"IoU={iou:.4f}")

if not scores:
    raise ValueError("Empty benchmark")

passed = sum(s >= 0.5 for s in scores)

print("\n===== RESULTS =====")
print("Samples:", len(scores))
print("Mean IoU:", round(np.mean(scores), 4))
print("Passed:", passed)
print("KPI:", round(100 * passed / len(scores), 2), "%")

for hazard, values in sorted(groups.items()):
    print(hazard, "mean IoU:", round(np.mean(values), 4))
