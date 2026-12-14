"""Validate the published data and aggregates without downloading model weights."""
import csv
import hashlib
import json
import math
from pathlib import Path

from prepare import read_data

BASE = Path("results")


def records(name):
    with (BASE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def percentile(seq, q):
    values = sorted(seq)
    x = q * (len(values) - 1)
    j = int(x)
    return values[j] + (x - j) * (values[min(j + 1, len(values)-1)] - values[j])


def check():
    rows = read_data()
    ids = {r["caption_id"]: r for r in rows}
    measured = records("metrics.csv")
    config = json.loads((BASE / "config.json").read_text())
    summary = json.loads((BASE / "summary.json").read_text())
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != config["data_sha256"]:
        raise ValueError("Dataset differs from baseline")
    if len(measured) != 250 or {r["caption_id"] for r in measured} != set(ids):
        raise ValueError("Expected 250 unique measured captions")
    images = Path("runs/baseline/images")
    n = 0
    for r in measured:
        key = r["caption_id"]
        if any(r[k] != ids[key][k] for k in ["seed", "split"]):
            raise ValueError(f"Wrong seed or split: {key}")
        if not (0 <= float(r["clip_score"]) <= 100 and float(r["seconds"]) > 0 and int(r["peak_bytes"]) > 0):
            raise ValueError(f"Invalid metric: {key}")
        for folder in [BASE / "examples", images]:
            p = folder / f"{key}.png"
            if p.exists():
                if hashlib.sha256(p.read_bytes()).hexdigest() != r["png_sha256"]:
                    raise ValueError(f"Wrong image: {p}")
                n += 1
    for split, s in summary.items():
        g = [r for r in measured if r["split"] == split]
        t = [float(r["seconds"]) for r in g]
        expected = dict(n=len(g), mean_s=sum(t)/len(t), median_s=percentile(t, .5),
                        p95_s=percentile(t, .95), peak_gib=max(int(r["peak_bytes"]) for r in g)/2**30,
                        clip_mean=sum(float(r["clip_score"]) for r in g)/len(g))
        for k, value in expected.items():
            if not math.isclose(value, s[k], rel_tol=1e-8):
                raise ValueError(f"Incorrect {split}/{k}")
    probe = records("probe.csv")
    expected = {(r["caption_id"], span, i) for r in rows[:5]
                for span in ("4:24", "8:20") for i in range(2,21)}
    if len(probe) != len(expected) or {(r["caption_id"],r["span"],int(r["step"])) for r in probe} != expected:
        raise ValueError("Wrong diagnostic sample")
    if not all(math.isfinite(float(r[k])) for r in probe for k in ("input_rel", "residual_rel")):
        raise ValueError("Non-finite diagnostic signal")
    print(f"OK: 250 unique prompts, two splits, aggregate metrics, {len(probe)} probe rows, {n} PNG checksums")


if __name__ == "__main__":
    check()
