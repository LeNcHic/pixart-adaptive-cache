"""Verify all pairings, gates, summaries, calibration, selection order and CIs offline."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from prepare import read_data
from verify import check as check_baseline

ROOT = Path("results/stage2")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def same(a, b):
    return math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7)


def check_mask(row, p):
    bits = row["mask"]
    changes = list(map(float, row["changes"].split()))
    check(len(bits) == len(changes) == 20 and set(bits) <= {"0", "1"}, "trace shape")
    check(changes[0] == 0 and all(v >= 0 and math.isfinite(v) for v in changes), "invalid signal")
    check(int(row["skips"]) == bits.count("0") and "0000" not in bits, "skip count")
    total = 0
    age = 0
    for i, (mark, v) in enumerate(zip(bits, changes)):
        total += v
        forced = i in (0, 19) or age == 3
        if p["interval"]:
            check(
                not v and (mark == "1") == bool(forced or i % p["interval"] == 0), "fixed schedule"
            )
        else:
            t = p["early"] if i < 10 else p["late"]
            # d is stored with seven decimals, at most four terms contribute.
            if forced or abs(total - t) > 2.1e-7:
                check((mark == "1") == bool(forced or total >= t), "adaptive schedule")
        if mark == "1":
            total = 0
            age = 0
        else:
            age += 1


def best_of(options, stats):
    allowed = [n for n in options if stats[n]["quality_ok"]]
    if allowed:
        return min(allowed, key=lambda n: (stats[n]["seconds"], n))
    return min(options, key=lambda n: (stats[n]["lpips"], -stats[n]["clip"], n))


def check_grid(policies, stats, medians):
    for start, stop in ((4, 24), (8, 20)):
        q = medians[str(start)]
        single = [f"a{start}_q{i}" for i in (1, 2, 3)]
        for i, name in enumerate(single, 1):
            p = policies[name]
            check(p["early"] == p["late"] == i * q and p["interval"] == 0, "single threshold")
        tau = policies[best_of(single, stats)]["early"]
        for phase, early, late in (("early", tau / 2, tau), ("late", tau, tau / 2)):
            p = policies[f"d{start}_{phase}"]
            check((p["early"], p["late"], p["interval"]) == (early, late, 0), "two thresholds")
        for k in (2, 3, 4):
            p = policies[f"f{start}_k{k}"]
            check(p["interval"] == k and p["early"] == p["late"] == 0, "fixed interval")
        for name, p in policies.items():
            if name[1] == str(start):
                check((p["start"], p["stop"]) == (start, stop), "wrong block span")


def verify():
    check_baseline()
    selection = json.loads((ROOT / "selection.json").read_text())
    tests = json.loads((ROOT / "test.json").read_text())
    fixed = json.loads((ROOT / "fixed_choice.json").read_text())
    control = json.loads((ROOT / "control.json").read_text())
    check(len(control) == 2 and all(r["max_pixel_error"] == 0 for r in control), "k=1")
    check(
        json.loads((ROOT / "environment.json").read_text())
        == json.loads(Path("results/config.json").read_text()),
        "baseline environment",
    )
    data = read_data()
    cal = load(ROOT / "calibration.csv")
    check(
        [(r["caption_id"], int(r["step"])) for r in cal]
        == [(r["caption_id"], j) for r in data[:50] for j in range(2, 21)],
        "calibration leakage",
    )
    for a in ("4", "8"):
        check(same(median(float(r["d" + a]) for r in cal), selection["q"][a]), "calibration median")
    all_p = selection["policies"]
    tuning = selection["tune"]
    chosen = selection["winners"]
    check(len(all_p) == 16 and set(tuning) == set(all_p) | {"baseline"}, "tuning grid")
    check(set(tests) == set(chosen.values()) | {"baseline"}, "test choices")
    check(fixed["winner"] == chosen["fixed"] and len(fixed["stats"]) == 6, "first stage selection")
    check(fixed["stats"] == {n: s for n, s in tuning.items() if n.startswith("f")}, "fixed results")
    check_grid(all_p, tuning, selection["q"])
    for key, prefix in [("fixed", "f"), ("single", "a"), ("dual", "d")]:
        options = [n for n in all_p if n.startswith(prefix)]
        check(chosen[key] == best_of(options, tuning), "winner mismatch")
    total = checked = 0
    for split, stats in (("tune", tuning), ("test", tests)):
        ref = [r for r in load(Path("results/metrics.csv")) if r["split"] == split]
        base_sec = np.array([float(r["seconds"]) for r in ref])
        base_clip = np.array([float(r["clip_score"]) for r in ref])
        baseline = stats["baseline"]
        check(
            baseline["n"] == len(ref)
            and same(baseline["seconds"], base_sec.mean())
            and same(baseline["p95_s"], np.percentile(base_sec, 95))
            and same(baseline["peak"], max(int(r["peak_bytes"]) for r in ref) / 2**30)
            and same(baseline["clip"], base_clip.mean())
            and baseline["speed"] == 1
            and baseline["skips"] == baseline["lpips"] == 0,
            "baseline summary",
        )
        for name in stats:
            if name == "baseline":
                continue
            s = stats[name]
            m = load(ROOT / split / (name + ".csv"))
            check(len(m) == len(ref) == s["n"], "wrong sample size")
            for current, base in zip(m, ref, strict=True):
                check(
                    all(current[k] == base[k] for k in ("split", "caption_id", "seed")),
                    "wrong pair",
                )
                check(current["config"] == name, "wrong config")
                check_mask(current, all_p[name])
                check(
                    0 <= float(current["clip_score"]) <= 100
                    and float(current["seconds"]) > 0
                    and 0 <= float(current["lpips"])
                    and int(current["peak_bytes"]) > 0,
                    "bad metric",
                )
                fn = Path("runs/stage2") / split / name / (current["caption_id"] + ".png")
                if fn.exists():
                    check(
                        hashlib.sha256(fn.read_bytes()).hexdigest() == current["png_sha256"],
                        str(fn),
                    )
                    checked += 1
                total += 1
            t, clip, lp, skips = [
                np.array([float(r[k]) for r in m])
                for k in ("seconds", "clip_score", "lpips", "skips")
            ]
            calc = {
                "seconds": t.mean(),
                "median_s": np.median(t),
                "p95_s": np.percentile(t, 95),
                "speed": base_sec.mean() / t.mean(),
                "lpips": lp.mean(),
                "p95_lpips": np.percentile(lp, 95),
                "clip": clip.mean(),
                "clip_delta": (clip - base_clip).mean(),
                "skips": skips.mean(),
                "skip_min": skips.min(),
                "skip_max": skips.max(),
                "peak": max(int(r["peak_bytes"]) for r in m) / 2**30,
            }
            check(all(same(calc[k], s[k]) for k in calc), f"summary {name}")
            check(
                s["quality_ok"] == bool(lp.mean() <= 0.15 and (clip - base_clip).mean() >= -1),
                "bounds",
            )
            if split == "test":
                idx = np.random.default_rng(20261214).integers(0, len(t), (1000, len(t)))
                for k, samples in [
                    ("speed_ci", base_sec[idx].mean(1) / t[idx].mean(1)),
                    ("clip_delta_ci", (clip - base_clip)[idx].mean(1)),
                    ("lpips_ci", lp[idx].mean(1)),
                ]:
                    check(np.allclose(s[k], np.percentile(samples, [2.5, 97.5])), k)
    print(
        f"OK: {total} paired generations, {checked} local cached PNGs, 950 calibration rows, 3 winners"
    )


if __name__ == "__main__":
    verify()
