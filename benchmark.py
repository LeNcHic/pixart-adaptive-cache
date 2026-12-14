"""Run complete splits, save aligned PNGs and traces. No scoring during timed calls."""

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from baseline import STEPS, WARMUP, PeakMemory, batch, fingerprint, generate, pipeline
from cache import Policy, installed
from inputs import device_name
from prepare import read_data
from probe import SPANS, modulated, relative

RESULTS = Path("results/stage2")
RUN = Path("runs/stage2")
REFERENCE = Path("runs/baseline/images")


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".tmp").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def freeze(path, obj):
    """Never combine incompatible partial runs or silently change a test choice."""
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != raw:
            raise RuntimeError(f"Configuration changed. Archive the old run first: {path}")
    else:
        path.write_text(raw)


def fixed_grid():
    return {f"f{a}_k{k}": Policy(a, b, k) for a, b in SPANS for k in (2, 3, 4)}


def to_image(img):
    pixels = img[0].float().cpu().permute(1, 2, 0).numpy()
    if not np.isfinite(pixels).all() or np.std(pixels) < 1e-5:
        raise ValueError("Non-finite or blank output")
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def timed(pipe, inputs, device, policy=None):
    sync = getattr(torch, device).synchronize
    sync()
    with PeakMemory(device) as mem:
        t0 = perf_counter()
        if policy is None:
            img = generate(pipe, inputs)
            history = [(True, 0.0, 0.0)] * STEPS
        else:
            with installed(pipe.transformer, policy, STEPS) as group:
                img = generate(pipe, inputs)
                history = group.history
        sync()
        seconds = perf_counter() - t0
    mask = "".join("1" if item[0] else "0" for item in history)
    if mem.peak <= 0 or not mask.startswith("1") or not mask.endswith("1") or "0000" in mask:
        raise RuntimeError("Invalid trace or memory counter")
    stats = {
        "seconds": round(seconds, 6),
        "peak_bytes": mem.peak,
        "driver_bytes": mem.driver or "",
        "samples": mem.samples,
        "mask": mask,
        "skips": mask.count("0"),
        "changes": " ".join(f"{v[1]:.7f}" for v in history),
    }
    return to_image(img), stats


@torch.inference_mode()
def calibrate(pipe, device, rows):
    """Observe both inputs during one complete, uncached trajectory per tuning prompt."""
    path = RESULTS / "calibration.csv"
    records = read_csv(path) if path.exists() else []
    seen = {r["caption_id"] for r in records}
    for i, row in enumerate(rows, 1):
        key = row["caption_id"]
        if row["split"] != "tune":
            raise ValueError("Only tuning data may be used for calibration")
        if key in seen:
            continue
        prev, delta, handles = {}, {a: [] for a, _ in SPANS}, []
        for a, _ in SPANS:

            def observe(module, args, kwargs, a=a, prev=prev, delta=delta):
                u = modulated(module, args[0], kwargs["timestep"])
                if a in prev:
                    delta[a].append(relative(u, prev[a]).item())
                prev[a] = u

            handles.append(
                pipe.transformer.transformer_blocks[a].register_forward_pre_hook(
                    observe, with_kwargs=True
                )
            )
        try:
            img = to_image(generate(pipe, batch(row, device)))
        finally:
            for handle in handles:
                handle.remove()
        with Image.open(REFERENCE / f"{key}.png") as ref:
            if not np.array_equal(img, ref):
                raise RuntimeError(f"Baseline does not match the stored reference: {key}")
        for a, _ in SPANS:
            if len(delta[a]) != STEPS - 1:
                raise RuntimeError("Wrong calibration length")
        records.extend(
            {"caption_id": key, "step": j + 2, "d4": delta[4][j], "d8": delta[8][j]}
            for j in range(STEPS - 1)
        )
        write_csv(path, records)
        if i == 1 or i % 10 == 0:
            print("Calibration", i, flush=True)
    if len(records) != 50 * (STEPS - 1):
        raise RuntimeError("Incomplete calibration")


def run_group(pipe, device, rows, split, name, policy):
    group = [r for r in rows if r["split"] == split]
    folder = RUN / split / name
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / "policy.json", asdict(policy))
    log = folder / "timings.csv"
    entries = read_csv(log) if log.exists() else []
    if [r["caption_id"] for r in entries] != [r["caption_id"] for r in group[: len(entries)]]:
        raise ValueError(f"Inconsistent partial log for {name}")
    if len(entries) == len(group):
        return
    for r in rows[:WARMUP]:
        timed(pipe, batch(r, device), device, policy)
    for row in group[len(entries) :]:
        img, stats = timed(pipe, batch(row, device), device, policy)
        key = row["caption_id"]
        file = folder / f"{key}.png"
        img.save(file)
        entries.append(
            dict(
                split=split,
                config=name,
                caption_id=key,
                seed=row["seed"],
                **stats,
                png_sha256=digest(file),
            )
        )
        write_csv(log, entries)
        if len(entries) == 1 or len(entries) % 25 == 0:
            print(split, name, len(entries), stats["seconds"], stats["mask"], flush=True)


def setup():
    device = device_name()
    rows = read_data()
    meta = json.loads(Path("results/config.json").read_text())
    if json.loads(json.dumps(fingerprint(device, rows))) != meta:
        raise RuntimeError(
            "Different baseline environment. Recompute the baseline before comparing."
        )
    freeze(RESULTS / "environment.json", meta)
    return pipeline(device), device, rows


def first_pass():
    pipe, device, rows = setup()
    controls = []
    for a, b in SPANS:
        row = rows[0]
        image, stats = timed(pipe, batch(row, device), device, Policy(a, b, 1))
        with Image.open(REFERENCE / f"{row['caption_id']}.png") as ref:
            error = int(np.abs(np.asarray(ref, dtype=int) - np.asarray(image, dtype=int)).max())
        print("Control k=1", a, error, flush=True)
        if error or stats["skips"]:
            raise RuntimeError("k=1 changed the image")
        controls.append(
            {"start": a, "stop": b, "caption_id": row["caption_id"], "max_pixel_error": error}
        )
    freeze(RESULTS / "control.json", controls)
    for name, policy in fixed_grid().items():
        run_group(pipe, device, rows, "tune", name, policy)
    calibrate(pipe, device, rows[:50])


if __name__ == "__main__":
    first_pass()
