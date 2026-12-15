"""First pass: encode COCO once. The process exits before generation starts."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import T5EncoderModel, T5Tokenizer

from prepare import read_data
from weights import ROOT, REVISIONS

RUN = Path("runs")
INPUTS = RUN / "inputs"


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("The benchmark needs CUDA or Apple Metal (MPS).")


def signature(row):
    return hashlib.sha256(json.dumps([row, REVISIONS['base'], 120], sort_keys=True).encode()).hexdigest()


def initial_noise(seed):
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, 4, 32, 32), generator=rng).half()


def text_encoder(device):
    tok = T5Tokenizer.from_pretrained(ROOT / "base/tokenizer", local_files_only=True)
    model = T5EncoderModel.from_pretrained(
        ROOT / "base/text_encoder", variant="fp16", dtype=torch.float16,
        use_safetensors=True, local_files_only=True,
    ).eval().to(device)
    print("Encoding on", device, "dtype", model.dtype, flush=True)

    @torch.inference_mode()
    def embedding(text):
        # Same preprocessing as PixArtAlphaPipeline(clean_caption=False).
        x = tok(text.lower().strip(), max_length=120, padding="max_length",
                truncation=True, return_tensors="pt").to(device)
        emb = model(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state.cpu()
        if not torch.isfinite(emb).all() or emb.shape != (1, 120, 4096):
            raise RuntimeError("Invalid T5 embedding")
        return emb.contiguous(), x.attention_mask.cpu().contiguous()

    return embedding


@torch.inference_mode()
def encode(limit=None):
    rows = read_data()[:limit]
    device = device_name()
    INPUTS.mkdir(exist_ok=True, parents=True)
    embedding = text_encoder(device)
    neg, neg_mask = embedding("")
    save_file({"negative_prompt_embeds": neg, "negative_prompt_attention_mask": neg_mask},
              INPUTS / "negative.safetensors")
    for i, row in enumerate(rows, 1):
        target = INPUTS / f"{row['caption_id']}.safetensors"
        emb, mask = embedding(row["prompt"])
        tensors = {"prompt_embeds": emb, "prompt_attention_mask": mask,
                   "latents": initial_noise(row["seed"])}
        save_file(tensors, target, metadata={"signature": signature(row)})
        if i == 1 or i % 10 == 0:
            print(f"T5 {i}/{len(rows)}", flush=True)
    print("All inputs saved. Exit to release T5.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    encode(parser.parse_args().limit)
