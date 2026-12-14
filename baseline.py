"""PixArt-alpha without caching. Precomputed embeddings only, one image per call."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import diffusers
from diffusers import (AutoencoderKL, DPMSolverMultistepScheduler, PixArtAlphaPipeline,
                       PixArtTransformer2DModel)
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import transformers

from inputs import INPUTS, RUN, device_name, signature
from prepare import read_data
from weights import REVISIONS, ROOT

OUT = RUN / "baseline"
STEPS = 20
WARMUP = 3
GUIDANCE = 4.5


def pipeline(device):
    dtype = torch.float16
    model = PixArtTransformer2DModel.from_pretrained(
        ROOT / "dit/transformer", torch_dtype=dtype, local_files_only=True)
    if len(model.transformer_blocks) != 28 or model.config.sample_size != 32:
        raise ValueError("Expected PixArt-alpha XL/2 256")
    pipe = PixArtAlphaPipeline(
        tokenizer=None, text_encoder=None, transformer=model.eval(),
        vae=AutoencoderKL.from_pretrained(ROOT / "base/vae", variant="fp16",
                                          torch_dtype=dtype, local_files_only=True).eval(),
        scheduler=DPMSolverMultistepScheduler.from_pretrained(ROOT / "base/scheduler",
                                                             local_files_only=True))
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def batch(row, device):
    path = INPUTS / f"{row['caption_id']}.safetensors"
    with safe_open(path, framework="pt") as f:
        if f.metadata()["signature"] != signature(row):
            raise ValueError(f"Stale inputs for {path}")
        inputs = {k: f.get_tensor(k) for k in f.keys()}
    inputs.update(load_file(INPUTS / "negative.safetensors"))
    return {k: v.to(device) for k, v in inputs.items()}


def generate(pipe, inputs):
    return pipe(**inputs, negative_prompt=None, height=256, width=256, guidance_scale=GUIDANCE,
                num_inference_steps=STEPS, use_resolution_binning=False, clean_caption=False,
                output_type="pt").images


class PeakMemory:
    """CUDA has an exact PyTorch counter. Metal exposes current allocation only."""
    def __init__(self, device):
        self.device = device
        self.stop = Event()
        self.peak = self.driver = self.samples = 0

    def sample(self):
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        self.driver = max(self.driver, torch.mps.driver_allocated_memory())
        self.samples += 1

    def monitor(self):
        while not self.stop.wait(0.002):
            self.sample()

    def __enter__(self):
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        else:
            self.sample()
            self.thread = Thread(target=self.monitor, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.device == "cuda":
            self.peak = torch.cuda.max_memory_allocated()
        else:
            self.stop.set()
            self.thread.join()
            self.sample()


def fingerprint(device, rows):
    chip = (torch.cuda.get_device_name() if device == "cuda" else
            subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip())
    return dict(device=device, chip=chip, platform=platform.platform(), python=platform.python_version(),
                torch=str(torch.__version__), diffusers=diffusers.__version__, transformers=transformers.__version__,
                models=REVISIONS, steps=STEPS, guidance=GUIDANCE, batch_size=1, warmup=WARMUP,
                image_size=256, precision="fp16", scheduler="DPM-Solver++ 2M", cache=False,
                memory="allocated_peak_cuda" if device == "cuda" else "allocated_sampled_mps_2ms",
                data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())


@torch.inference_mode()
def run(limit=None):
    device = device_name()
    sync = getattr(torch, device).synchronize
    rows = read_data()
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    meta = OUT / "config.json"
    config = json.dumps(fingerprint(device, rows), indent=2)
    if meta.exists() and meta.read_text() != config:
        raise ValueError("Incompatible baseline folder. Move the old run before continuing.")
    meta.write_text(config)
    log = OUT / "timings.csv"
    done = set()
    if log.exists():
        with log.open() as f:
            done = {r["caption_id"] for r in csv.DictReader(f)}
    pending = [r for r in rows[:limit] if r["caption_id"] not in done]
    if not pending:
        return
    pipe = pipeline(device)
    print("Warm-up:", WARMUP, "images on", device, flush=True)
    for row in rows[:WARMUP]:
        generate(pipe, batch(row, device))
    sync()
    for i, row in enumerate(pending, 1):
        inputs = batch(row, device)
        sync()
        with PeakMemory(device) as mem:
            t0 = perf_counter()
            img = generate(pipe, inputs)
            sync()
            dt = perf_counter() - t0
        # Pixel conversion, saving and CLIP are outside the timing interval.
        pixels = img[0].float().cpu().permute(1, 2, 0).numpy()
        del img, inputs
        if not np.isfinite(pixels).all() or np.std(pixels) < 1e-5 or not mem.peak:
            raise RuntimeError(f"Bad output for {row['caption_id']}")
        filename = OUT / "images" / f"{row['caption_id']}.png"
        Image.fromarray((pixels * 255).round().astype(np.uint8)).save(filename)
        result = dict(split=row["split"], caption_id=row["caption_id"], seed=row["seed"],
                      seconds=round(dt, 6), peak_bytes=mem.peak, driver_bytes=mem.driver or "",
                      samples=mem.samples, png_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
        with log.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=result.keys(), lineterminator="\n")
            if f.tell() == 0:
                w.writeheader()
            w.writerow(result)
        if i < 4 or i % 10 == 0:
            print(f"{i}/{len(pending)}: {dt:.3f} s, {mem.peak / 2**30:.3f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    run(parser.parse_args().limit)
