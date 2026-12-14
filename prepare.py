"""Rebuild the fixed split, without downloading any COCO images."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import urllib.request

SOURCE = "https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/captions_val2017.json"
SHA256 = "afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9"
DATA = Path("data")
SEED = 20261214


def select(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected captions_val2017.json. Check the mirror and revision.")
    source = json.loads(raw)
    # Exactly one caption per image. Sorting before sampling makes the selection auditable.
    first = {}
    for ann in sorted(source["annotations"], key=lambda a: a["id"]):
        first.setdefault(ann["image_id"], ann)
    pool = {}
    for k in sorted(first):
        caption = " ".join(first[k]["caption"].split()).casefold()
        if caption:
            pool.setdefault(caption, k)
    ids = random.Random(SEED).sample(list(pool.values()), 250)
    return [dict(split="tune" if i < 50 else "test", image_id=k, caption_id=first[k]["id"],
                 seed=SEED+i, prompt=" ".join(first[k]["caption"].split())) for i, k in enumerate(ids)]


def read_data():
    rows = []
    for split, count in [("tune", 50), ("test", 200)]:
        with (DATA / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            group = list(csv.DictReader(f))
        if len(group) != count or any(r["split"] != split or not r["prompt"].strip() for r in group):
            raise ValueError(f"Invalid {split} set")
        rows.extend(group)
    for k in ("image_id", "caption_id", "seed", "prompt"):
        if len({r[k].casefold() for r in rows}) != 250:
            raise ValueError(f"Duplicate {k}")
    return rows


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urllib.request.urlopen(SOURCE, timeout=90).read()
    items = select(raw)
    DATA.mkdir(exist_ok=True)
    for split in ("tune", "test"):
        with (DATA / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=items[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in items if r["split"] == split)
    print(f"{len(read_data())} captions from val2017; 50 tune, 200 test")
