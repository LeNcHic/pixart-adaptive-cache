"""Local defense demo. python demo.py for live generation, --export for a static copy."""

import argparse
import base64
import csv
import json
import secrets
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from prepare import read_data

ROOT = Path("results/stage2")
LABELS = {
    "baseline": "Без кэша",
    "fixed": "По расписанию",
    "single": "Один порог",
    "dual": "Два порога",
}
RANKS = ["Минимум LPIPS", "Пара № 100 из 200", "Пара № 180 из 200", "Максимум LPIPS"]


def png(data):
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def records(path):
    with path.open(encoding="utf8") as f:
        return {r["caption_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}


def setup_data():
    decision = json.loads((ROOT / "selection.json").read_text())
    stats = json.loads((ROOT / "test.json").read_text())
    configs = {
        "baseline": "baseline",
        **{k: decision["winners"][k] for k in ("fixed", "single", "dual")},
    }
    details = {}
    for kind, name in configs.items():
        p = decision["policies"].get(name)
        if not p:
            desc = "Все 28 блоков на каждом шаге"
        else:
            params = f"k = {p['interval']}" if p["interval"] else f"τ = {p['early']:.4f}"
            if p["early"] != p["late"]:
                params = f"τ = {p['early']:.4f} / {p['late']:.4f}"
            desc = f"Блоки {p['start']}–{p['stop'] - 1}, {params.replace('.', ',')}"
        details[kind] = {"label": LABELS[kind], "desc": desc, "policy": p, "stats": stats[name]}
    return details, configs


def archive(allow_missing=False):
    methods, names = setup_data()
    tables = {
        k: records(Path("results/metrics.csv") if k == "baseline" else ROOT / "test" / f"{n}.csv")
        for k, n in names.items()
    }
    items = {r["caption_id"]: r for r in read_data() if r["split"] == "test"}
    order = sorted(tables["dual"], key=lambda k: float(tables["dual"][k]["lpips"]))
    examples = []
    for rank, label in zip((0, 99, 179, 199), RANKS):
        key = order[rank]
        images = {}
        for k, name in names.items():
            row = tables[k][key]
            folder = (
                Path("runs/baseline/images") if k == "baseline" else Path("runs/stage2/test") / name
            )
            file = folder / f"{key}.png"
            if not file.exists() and allow_missing:
                images = {}
                break
            if not file.exists():
                raise FileNotFoundError(
                    "For archived mode run experiment.py first, or run python demo.py for live mode."
                )
            images[k] = {
                "image": png(file.read_bytes()),
                "mask": row.get("mask", "1" * 20),
                "seconds": float(row["seconds"]),
                "peak_bytes": int(row["peak_bytes"]),
                "clip_score": float(row["clip_score"]),
                "lpips": float(row.get("lpips", 0)),
                "changes": [float(v) for v in row.get("changes", "").split()],
            }
        examples.append({"row": items[key], "label": label, "images": images})
    return {"methods": methods, "examples": examples}


def parse_request(body, count):
    index = body["index"]
    if type(index) is not int or not 0 <= index < count:
        raise ValueError()
    if "prompt" not in body:
        return index, None
    text = body["prompt"]
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 240:
        raise ValueError()
    text.encode("utf-8")
    return index, text.strip()


class Live:
    def __init__(self):
        import torch

        from benchmark import WARMUP, batch, generate, pipeline
        from evaluation import Quality
        from inputs import device_name

        self.device = device_name()
        self.pipe = pipeline(self.device)
        self.scorer = Quality()
        with torch.inference_mode():
            for row in read_data()[:WARMUP]:
                generate(self.pipe, batch(row, self.device))
            getattr(torch, self.device).synchronize()

    def run(self, row, methods, prompt=None):
        from benchmark import batch, timed
        from cache import Policy

        # Keep the scene's noise and empty CFG branch. Only the text changes.
        inputs = batch(row, self.device)
        if prompt is not None:
            from inputs import text_encoder

            # Use local CPU weights once, outside the four generation timers.
            embeds, mask = text_encoder("cpu")(prompt)
            inputs["prompt_embeds"] = embeds.to(self.device)
            inputs["prompt_attention_mask"] = mask.to(self.device)
        else:
            prompt = row["prompt"]

        out = {}
        for kind, spec in methods.items():
            policy = Policy(**spec["policy"]) if spec["policy"] else None
            print(kind, row["caption_id"], flush=True)
            im, m = timed(self.pipe, inputs, self.device, policy)
            if policy is None:
                ref = im
            buffer = BytesIO()
            im.save(buffer, format="PNG")
            m["changes"] = [float(x) for x in m["changes"].split()]
            out[kind] = dict(
                image=png(buffer.getvalue()), **m, **self.scorer.compare(ref, im, prompt)
            )
        return out


def page(data, token=""):
    payload = json.dumps(dict(**data, token=token), ensure_ascii=False).replace("<", "\\u003c")
    return Path("demo.html").read_text(encoding="utf-8").replace("/*PAYLOAD*/", payload).encode()


def serve(data, port, preview, open_browser=False):
    token = "" if preview else secrets.token_urlsafe(24)
    runner = None
    if not preview:
        print("Loading PixArt and warming up...", flush=True)
        runner = Live()
        for example in data["examples"]:
            if not example["images"]:
                example["images"] = runner.run(example["row"], data["methods"])
                example["local"] = True
    html = page(data, token)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if urlsplit(self.path).path == "/":
                return self.reply(200, html, "text/html")
            self.reply(404, b"{}")

        def do_POST(self):
            if (
                not runner
                or self.path != "/generate"
                or self.headers.get("X-Demo-Token") != token
                or self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}
            ):
                return self.reply(403, b"{}")
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 4096:
                    raise ValueError()
                index, prompt = parse_request(json.loads(self.rfile.read(size)), len(data["examples"]))
            except (ValueError, TypeError, KeyError):
                return self.reply(400, b"{}")
            try:
                result = runner.run(data["examples"][index]["row"], data["methods"], prompt)
                self.reply(200, json.dumps(result, allow_nan=False).encode())
            except Exception:  # noqa: BLE001 - keep the UI available if inference fails.
                traceback.print_exc()
                self.reply(500, b"{}")

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Ready: http://127.0.0.1:{port}   (Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true", help="Open the browser after warmup")
    parser.add_argument("--preview", action="store_true", help="Use only archived results")
    parser.add_argument("--export", type=Path, help="Save a self-contained offline HTML preview")
    args = parser.parse_args()
    data = archive(allow_missing=not (args.preview or args.export))
    if args.export:
        args.export.parent.mkdir(exist_ok=True, parents=True)
        args.export.write_bytes(page(data))
    else:
        serve(data, args.port, args.preview, args.open)
