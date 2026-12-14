"""Score strictly paired captions and images; save per-prompt data and split aggregates."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

from prepare import read_data
from weights import ROOT

OUT = Path("runs/baseline")
RESULTS = Path("results")


def aggregate(group):
    t = np.array([float(r["seconds"]) for r in group])
    c = np.array([float(r["clip_score"]) for r in group])
    if not (np.isfinite(c).all() and np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("Invalid metrics")
    return {"n": len(group), "mean_s": float(t.mean()), "median_s": float(np.median(t)),
            "p95_s": float(np.percentile(t, 95)), "std_s": float(t.std(ddof=1)),
            "peak_gib": max(int(r["peak_bytes"]) for r in group) / 2**30,
            "clip_mean": float(c.mean()), "clip_std": float(c.std(ddof=1))}


@torch.inference_mode()
def evaluate():
    rows = read_data()
    with (OUT / "timings.csv").open() as f:
        timings = list(csv.DictReader(f))
    by_id = {r["caption_id"]: r for r in timings}
    if len(timings) != len(rows) or set(by_id) != {r["caption_id"] for r in rows}:
        raise ValueError("Need one completed baseline run for each of the 250 prompts")
    model = CLIPModel.from_pretrained(ROOT / "clip", local_files_only=True).float().eval()
    processor = CLIPProcessor.from_pretrained(ROOT / "clip", local_files_only=True, use_fast=False)
    measurements = []
    for row in rows:
        m = by_id[row["caption_id"]]
        if m["split"] != row["split"] or m["seed"] != row["seed"]:
            raise ValueError("Mismatched inputs")
        path = OUT / "images" / f"{row['caption_id']}.png"
        if hashlib.sha256(path.read_bytes()).hexdigest() != m["png_sha256"]:
            raise ValueError(f"PNG checksum mismatch: {path}")
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise ValueError(f"Unexpected size: {path}")
            encoded = processor(text=[row["prompt"]], images=image.convert("RGB"),
                                return_tensors="pt", truncation=True, max_length=77)
        features = model(**encoded)
        cos = F.cosine_similarity(features.image_embeds, features.text_embeds).item()
        measurements.append({**m, "clip_score": round(100 * max(0.0, cos), 6)})
    (RESULTS / "examples").mkdir(exist_ok=True, parents=True)
    for row in rows[:3]:
        name = f"{row['caption_id']}.png"
        shutil.copyfile(OUT / "images" / name, RESULTS / "examples" / name)
    with (RESULTS / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=measurements[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(measurements)
    summary = {k: aggregate([m for m in measurements if m["split"] == k]) for k in ("tune","test")}
    (RESULTS / "config.json").write_bytes((OUT / "config.json").read_bytes())
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
