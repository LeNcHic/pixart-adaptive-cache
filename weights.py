"""Download only the components used by the experiment. No model code is executed."""
import hashlib
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REVISIONS = {
    "base": ("PixArt-alpha/PixArt-XL-2-512x512", "50f702106901db6d0f8b67eb88e814c56ded2692"),
    "dit": ("PixArt-alpha/PixArt-XL-2-256x256", "5943a94f78ebef0bcd04b6ea85d888220d696836"),
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
}
ROOT = Path("weights")
FILES = {
    "base": ["tokenizer/added_tokens.json", "tokenizer/special_tokens_map.json",
             "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
             "text_encoder/config.json", "text_encoder/model.safetensors.index.fp16.json",
             "text_encoder/model.fp16-00001-of-00002.safetensors",
             "text_encoder/model.fp16-00002-of-00002.safetensors",
             "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
             "scheduler/scheduler_config.json"],
    "dit": ["transformer/config.json", "transformer/diffusion_pytorch_model.safetensors"],
    "clip": ["config.json", "merges.txt", "preprocessor_config.json", "pytorch_model.bin",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"],
}


def download(job):
    key, name, meta = job
    repo, sha = REVISIONS[key]
    dst = ROOT / key / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = meta["size"]
    if dst.exists() and dst.stat().st_size == size:
        return
    part = dst.with_suffix(dst.suffix + ".part")
    url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"
    attempt = 0
    while attempt < 6:
        start = part.stat().st_size if part.exists() else 0
        if start == size:
            break
        try:
            end = min(size, start + 128 * 1024**2) - 1
            headers = {"Range": f"bytes={start}-{end}"} if start or end+1 < size else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                    raise IOError("Server returned a wrong offset")
                with part.open("ab" if start and r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1024 ** 2):
                        f.write(chunk)
            if part.stat().st_size <= start:
                raise IOError("No progress downloading " + name)
            attempt = 0
            if part.stat().st_size == size:
                break
        except requests.RequestException as err:
            print(name, type(err).__name__, "retry", attempt + 1, flush=True)
            time.sleep(2 ** attempt)
            attempt += 1
    if not part.exists() or part.stat().st_size != size:
        raise IOError(f"Incomplete download: {name}")
    if "lfs" in meta:
        with part.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != meta["lfs"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    elif hashlib.sha1(f"blob {size}\0".encode() + part.read_bytes()).hexdigest() != meta["blobId"]:
        raise ValueError(f"Git hash mismatch for {name}")
    os.replace(part, dst)
    print(dst, size, flush=True)


def main():
    jobs = []
    session = requests.Session()
    retries = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    for key, (repo, sha) in REVISIONS.items():
        r = session.get(f"https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true", timeout=30)
        r.raise_for_status()
        meta = {entry["rfilename"]: entry for entry in r.json()["siblings"]}
        jobs.extend((key, name, meta[name]) for name in FILES[key])
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, jobs))


if __name__ == "__main__":
    main()
