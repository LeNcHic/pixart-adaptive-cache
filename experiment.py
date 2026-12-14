"""Select on tune only. Run the frozen winners on test once. See README for the protocol."""

from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

from benchmark import (
    REFERENCE,
    RESULTS,
    RUN,
    SPANS,
    Policy,
    first_pass,
    fixed_grid,
    freeze,
    read_csv,
    run_group,
    setup,
)
from evaluation import Quality, score_group, select, summarize


def separate_release(results=RESULTS, run=RUN):
    """A fresh clone includes complete tables but no local generation logs."""
    if not run.exists() and (results / "test.json").is_file():
        run.parent.mkdir(parents=True, exist_ok=True)
        archive = Path(mkdtemp(prefix="published-", dir=run.parent)) / "stage2"
        results.rename(archive)
        print("Archived published tables:", archive, flush=True)


def calibrate_q():
    log = read_csv(RESULTS / "calibration.csv")
    if len(log) != 950:
        raise ValueError("Expected 50 × 19 calibration samples")
    return {a: median(float(r[f"d{a}"]) for r in log) for a, b in SPANS}


def single_grid(q):
    return {
        f"a{a}_q{n}": Policy(a, b, early=n * q[a], late=n * q[a])
        for a, b in SPANS
        for n in (1, 2, 3)
    }


def split_grid(single, scores):
    grid = {}
    for a, b in SPANS:
        best = select({name: scores[name] for name, p in single.items() if p.start == a})
        t = single[best].early
        grid[f"d{a}_early"] = Policy(a, b, early=t / 2, late=t)
        grid[f"d{a}_late"] = Policy(a, b, early=t, late=t / 2)
    return grid


def evaluate(scorer, split, grid):
    summary = {}
    for name in grid:
        scores = score_group(scorer, split, name)
        s = summarize(split, scores)
        print(
            f"{split} {name}: {s['speed']:.3f}x | LPIPS {s['lpips']:.4f} | "
            f"CLIP {s['clip']:.3f} | skips {s['skips']:.2f}",
            flush=True,
        )
        summary[name] = s
    return summary


def generate_grid(context, split, grid):
    for name, policy in grid.items():
        run_group(*context, split, name, policy)


def finish():
    scorer = Quality()
    fixed = fixed_grid()
    first = evaluate(scorer, "tune", fixed)
    fixed_best = select(first)
    freeze(RESULTS / "fixed_choice.json", {"winner": fixed_best, "stats": first})
    print("Best fixed", fixed_best, flush=True)
    q = calibrate_q()
    print("Median changes", q, flush=True)
    context = setup()
    single = single_grid(q)
    generate_grid(context, "tune", single)
    second = evaluate(scorer, "tune", single)
    dual = split_grid(single, second)
    generate_grid(context, "tune", dual)
    third = evaluate(scorer, "tune", dual)
    all_policies = {**fixed, **single, **dual}
    winners = {"fixed": fixed_best, "single": select(second), "dual": select(third)}
    # Persist all choices before opening any cached test image.
    freeze(
        RESULTS / "selection.json",
        {
            "q": q,
            "winners": winners,
            "policies": {n: asdict(p) for n, p in all_policies.items()},
            "tune": {"baseline": summarize("tune"), **first, **second, **third},
        },
    )
    print("Frozen test choices", winners, flush=True)
    final = {name: all_policies[name] for name in winners.values()}
    generate_grid(context, "test", final)
    test = evaluate(scorer, "test", final)
    freeze(RESULTS / "test.json", {"baseline": summarize("test"), **test})


if __name__ == "__main__":
    if not REFERENCE.is_dir() or len(list(REFERENCE.glob("*.png"))) < 250:
        raise SystemExit("Run inputs.py, baseline.py, score.py and probe.py first (see README).")
    separate_release()
    if (
        not (RESULTS / "calibration.csv").exists()
        or len(read_csv(RESULTS / "calibration.csv")) < 950
    ):
        first_pass()
    finish()
