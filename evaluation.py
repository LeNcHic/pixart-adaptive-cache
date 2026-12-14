"""Pair by caption and seed, score on CPU after generation, report uncertainty by prompt."""

import warnings
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from benchmark import REFERENCE, RESULTS, RUN, digest, read_csv, write_csv
from prepare import read_data
from weights import ROOT


class Quality:
    def __init__(self):
        torch.hub.set_dir(str(ROOT.resolve() / "torch/hub"))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*pretrained.*deprecated.*")
            warnings.filterwarnings("ignore", message="Arguments other than a weight enum.*")
            self.lp = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
        self.model = CLIPModel.from_pretrained(ROOT / "clip", local_files_only=True).float().eval()
        self.processor = CLIPProcessor.from_pretrained(
            ROOT / "clip", local_files_only=True, use_fast=False
        )

    @torch.inference_mode()
    def compare(self, ref, image, prompt):
        if ref.size != (256, 256) or image.size != ref.size:
            raise ValueError("Expected RGB 256x256 pairs")

        def tensor(im):
            return (
                torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float() / 127.5
                - 1
            )

        distance = self.lp(tensor(ref), tensor(image)).item()
        args = self.processor(
            text=[prompt],
            images=image.convert("RGB"),
            return_tensors="pt",
            truncation=True,
            max_length=77,
        )
        enc = self.model(**args)
        cosine = F.cosine_similarity(enc.image_embeds, enc.text_embeds).item()
        if not np.isfinite([distance, cosine]).all():
            raise FloatingPointError("Invalid quality metric")
        return {"lpips": round(distance, 7), "clip_score": round(100 * max(0.0, cosine), 6)}


def reference_rows(split):
    return [r for r in read_csv(Path("results/metrics.csv")) if r["split"] == split]


def score_group(scorer, split, name):
    folder = RUN / split / name
    log = read_csv(folder / "timings.csv")
    reference = reference_rows(split)
    source = [r for r in read_data() if r["split"] == split]
    path = RESULTS / split / f"{name}.csv"
    if path.exists():
        saved = read_csv(path)
        if len(saved) == len(source) and [{k: r[k] for k in log[0]} for r in saved] == log:
            return saved
        raise RuntimeError(f"Scored inputs changed: {name}")
    out = []
    for r, base, item in zip(log, reference, source, strict=True):
        if r["config"] != name or any(
            r[k] != base[k] or r[k] != item[k] for k in ("caption_id", "seed", "split")
        ):
            raise ValueError("Misaligned comparison")
        fn = r["caption_id"] + ".png"
        if digest(REFERENCE / fn) != base["png_sha256"] or digest(folder / fn) != r["png_sha256"]:
            raise ValueError("Image check failed: " + fn)
        with Image.open(REFERENCE / fn) as ref, Image.open(folder / fn) as im:
            quality = scorer.compare(ref, im, item["prompt"])
        out.append({**r, **quality})
    write_csv(path, out)
    return out


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def bootstrap(base, rows):
    rng = np.random.default_rng(20261214)
    idx = rng.integers(0, len(base), size=(1000, len(base)))

    def means(group, k):
        return column(group, k)[idx].mean(axis=1)

    def limits(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    return {
        "speed_ci": limits(means(base, "seconds") / means(rows, "seconds")),
        "clip_delta_ci": limits(means(rows, "clip_score") - means(base, "clip_score")),
        "lpips_ci": limits(means(rows, "lpips")),
    }


def summarize(split, rows=None):
    base = reference_rows(split)
    if rows is None:
        rows = [{**r, "skips": 0, "lpips": 0} for r in base]
    if len(rows) != {"tune": 50, "test": 200}[split] or any(
        r["caption_id"] != b["caption_id"] or r["seed"] != b["seed"] or r["split"] != split
        for r, b in zip(rows, base, strict=True)
    ):
        raise ValueError("Expected paired observations from one complete split")
    times, dist, clip, skips = [
        column(rows, k) for k in ("seconds", "lpips", "clip_score", "skips")
    ]
    delta = clip - column(base, "clip_score")
    if not np.isfinite([times, dist, clip, skips]).all() or times.min() <= 0:
        raise ValueError("Invalid measurements")
    stats = {
        "n": len(rows),
        "seconds": times.mean(),
        "median_s": np.median(times),
        "p95_s": np.percentile(times, 95),
        "speed": column(base, "seconds").mean() / times.mean(),
        "peak": column(rows, "peak_bytes").max() / 2**30,
        "clip": clip.mean(),
        "clip_delta": delta.mean(),
        "lpips": dist.mean(),
        "p95_lpips": np.percentile(dist, 95),
        "skips": skips.mean(),
        "skip_min": int(skips.min()),
        "skip_max": int(skips.max()),
        "quality_ok": bool(dist.mean() <= 0.15 and delta.mean() >= -1),
    }
    if split == "test":
        stats.update(bootstrap(base, rows))
    return stats


def select(scores):
    """Minimize time within quality bounds; otherwise report the least distorted option."""
    good = [name for name, s in scores.items() if s["quality_ok"]]
    if good:
        return min(good, key=lambda name: (scores[name]["seconds"], name))
    return min(scores, key=lambda name: (scores[name]["lpips"], -scores[name]["clip"], name))
