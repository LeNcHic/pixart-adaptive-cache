"""Stage 1 diagnostics. Capture real inputs, then benchmark outside the baseline."""
import csv
import json
from statistics import median
from time import perf_counter

import torch

from baseline import STEPS, batch, generate, pipeline
from inputs import device_name
from prepare import read_data
from score import RESULTS

# Python slices: 4..23 and 8..19, numbering from zero.
SPANS = ((4, 24), (8, 20))
REPEATS = 20


def modulated(block, hidden, timestep):
    """Reproduce exactly the features just before PixArt's first self-attention."""
    params = block.scale_shift_table[None] + timestep.reshape(hidden.shape[0], 6, -1)
    shift, scale = params[:, 0:1], params[:, 1:2]
    return block.norm1(hidden) * (1 + scale) + shift


def relative(now, prev):
    """Keep the larger of the two relative L1 changes (CFG branches)."""
    a, b = now.float(), prev.float()
    return ((a - b).abs().mean((1, 2)) / (b.abs().mean((1, 2)) + 1e-6)).max()


def capture(pipe, inputs):
    records = {span: [] for span in SPANS}
    handles = []
    for span in SPANS:
        a, b = span

        def before(module, args, kwargs, span=span):
            records[span].append([args[0], dict(kwargs)])

        def after(module, args, output, span=span):
            records[span][-1].append(output)

        blocks = pipe.transformer.transformer_blocks
        handles.append(blocks[a].register_forward_pre_hook(before, with_kwargs=True))
        handles.append(blocks[b - 1].register_forward_hook(after))
    try:
        generate(pipe, inputs)
    finally:
        for h in handles:
            h.remove()
    if any(len(entries) != STEPS for entries in records.values()):
        raise RuntimeError("Incorrect number of transformer calls")
    return records


def profile(blocks, span, records, device):
    """Same real input for both paths. Include scalar read and synchronizations."""
    a, b = span
    hidden, kw, _ = records[9]   # step 10
    h0, k0, y0 = records[8]
    prev = modulated(blocks[a], h0, k0["timestep"])
    residual = y0 - h0
    sync = getattr(torch, device).synchronize

    def check():
        current = modulated(blocks[a], hidden, kw["timestep"])
        return relative(current, prev).item()

    def full():
        h = hidden
        for index in range(a, b):
            h = blocks[index](h, **kw)
        return h

    def reuse():
        return hidden + residual

    functions = {"check_ms": check, "full_ms": full, "add_ms": reuse}
    samples = {k: [] for k in functions}
    for i in range(3 + REPEATS):
        for k, fn in functions.items():
            sync()
            start = perf_counter()
            fn()
            sync()
            if i >= 3:
                samples[k].append(1000 * (perf_counter() - start))
    return {k: median(v) for k, v in samples.items()}


@torch.inference_mode()
def main():
    device = device_name()
    pipe = pipeline(device)
    blocks = pipe.transformer.transformer_blocks
    history, costs = [], {}
    for idx, row in enumerate(read_data()[:5]):
        records = capture(pipe, batch(row, device))
        for span in SPANS:
            a, b = span
            label = f"{a}:{b}"
            if idx == 0:
                costs[label] = profile(blocks, span, records[span], device)
            for step, (h, kw, y) in enumerate(records[span], 1):
                u = modulated(blocks[a], h, kw["timestep"])
                residual = y - h
                if step > 1:
                    history.append(dict(caption_id=row["caption_id"], span=label, step=step,
                                        input_rel=relative(u, prev_u).item(),
                                        residual_rel=relative(residual, prev_residual).item()))
                prev_u, prev_residual = u, residual
        del records
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "probe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0], lineterminator="\n")
        w.writeheader()
        w.writerows(history)
    print(json.dumps(costs, indent=2))
    (RESULTS / "cost.json").write_text(json.dumps(costs, indent=2) + "\n")


if __name__ == "__main__":
    main()
