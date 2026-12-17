"""
PaintGPT v2 Local CPU Web GUI Server.

Zero external web-framework dependencies (uses Python stdlib ThreadingHTTPServer).
Runs Stage-1 (BK-SDM-Tiny LoRA-r64 merged @ 384 + TAESD) and Stage-2 (plan_vectorizer.py
or diff_vectorizer.py) strictly on CPU, and serves renderer/drawing.js directly to the
browser so the native version-1 vector painting renders crisply as live SVG!

Usage:
  .venv/bin/python paintgpt/web_app.py --port 7860 --cpu-threads 8
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderTiny, DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from paintgpt.diff_vectorizer import DiffVectorizerConfig, vectorize_image_diff  # noqa: E402
from paintgpt.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


class PaintGPTEngine:
    def __init__(self, unet_dir: str, base_model: str = "nota-ai/bk-sdm-tiny", cpu_threads: int = 8):
        self.unet_dir = unet_dir
        self.base_model = base_model
        self.cpu_threads = cpu_threads
        self.device = torch.device("cpu")
        self.pipe = None
        self.ready = False
        self.load_error = None
        self.load_time_s = 0.0
        self._lock = threading.Lock()

    def load(self):
        t0 = time.perf_counter()
        try:
            torch.set_num_threads(self.cpu_threads)
            print(f"[PaintGPT CPU] Loading merged UNet from {self.unet_dir} (threads={self.cpu_threads})...", flush=True)
            unet = UNet2DConditionModel.from_pretrained(self.unet_dir, torch_dtype=torch.float32)
            pipe = StableDiffusionPipeline.from_pretrained(
                self.base_model,
                unet=unet,
                torch_dtype=torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
            )
            pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32)
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
            pipe.set_progress_bar_config(disable=True)
            pipe = pipe.to(self.device)
            self.pipe = pipe
            self.load_time_s = round(time.perf_counter() - t0, 2)
            self.ready = True
            print(f"[PaintGPT CPU] Ready in {self.load_time_s}s on CPU ({self.cpu_threads} threads).", flush=True)
        except Exception as e:
            self.load_error = str(e)
            print(f"[PaintGPT CPU] Load failed: {e}", flush=True)

    def generate(self, prompt: str, mode: str = "sharp", steps: int = 12, cfg: float = 7.5, seed: int = 2026):
        if not self.ready or self.pipe is None:
            raise RuntimeError(self.load_error or "Model is still loading on CPU, please wait a few seconds.")
        with self._lock:
            t0 = time.perf_counter()
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            with torch.inference_mode():
                plan_pil = self.pipe(
                    prompt=prompt,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    height=384,
                    width=384,
                    generator=gen,
                ).images[0]
            t1 = time.perf_counter()

            arr = np.asarray(plan_pil, dtype=np.float32) / 255.0
            if mode == "fast":
                arr_256 = np.asarray(plan_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                doc, v_stats = vectorize_image(arr_256, VectorizerConfig(target_strokes=512))
            elif mode == "pure_cpu":
                # Lighter step counts for practical CPU differentiable pure-brushstroke mode
                dcfg = DiffVectorizerConfig(
                    n_broad=80, broad_steps=35,
                    n_mid=140, mid_steps=35,
                    n_fine=180, fine_steps=35,
                    n_micro=260, micro_steps=40,
                )
                doc, v_stats = vectorize_image_diff(arr, device=self.device, cfg=dcfg)
            else:  # "sharp" (default Det-900 @ 384px)
                doc, v_stats = vectorize_image(arr, VectorizerConfig(target_strokes=900))
            t2 = time.perf_counter()

            buf = io.BytesIO()
            plan_pil.save(buf, format="PNG")
            plan_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            return {
                "doc": doc,
                "plan_png_b64": plan_b64,
                "timings": {
                    "stage1_s": round(t1 - t0, 2),
                    "stage2_s": round(t2 - t1, 2),
                    "total_s": round(t2 - t0, 2),
                },
                "stats": {
                    "n_strokes": len(doc["strokes"]),
                    "json_kb": round(len(json.dumps(doc)) / 1024.0, 1),
                    "mode": mode,
                    "seed": int(seed),
                    "steps": int(steps),
                    "cfg": float(cfg),
                    "device": f"CPU ({self.cpu_threads} threads)",
                },
            }


def make_handler(engine: PaintGPTEngine, web_dir: Path, renderer_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_bytes(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, obj: dict):
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", (web_dir / "index.html").read_bytes())
                return
            if path == "/renderer/drawing.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", (renderer_dir / "drawing.js").read_bytes())
                return
            if path == "/api/status":
                self._send_json(200, {
                    "ready": engine.ready,
                    "error": engine.load_error,
                    "device": f"CPU ({engine.cpu_threads} threads)",
                    "load_time_s": engine.load_time_s,
                })
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/generate":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Please enter a prompt."})
                    return
                mode = str(body.get("mode", "sharp"))
                steps = max(4, min(30, int(body.get("steps", 12))))
                cfg = max(1.0, min(15.0, float(body.get("cfg", 7.5))))
                seed = int(body.get("seed", 2026))
                result = engine.generate(prompt=prompt, mode=mode, steps=steps, cfg=cfg, seed=seed)
                self._send_json(200, result)
            except Exception as e:
                self._send_json(500, {"error": str(e)})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-dir", default=str(REPO_ROOT / "models" / "v2" / "unet_merged_best"))
    ap.add_argument("--base-model", default="nota-ai/bk-sdm-tiny")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu-threads", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    engine = PaintGPTEngine(args.unet_dir, base_model=args.base_model, cpu_threads=args.cpu_threads)
    threading.Thread(target=engine.load, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, REPO_ROOT / "web", REPO_ROOT / "renderer"))
    print(f"[PaintGPT CPU GUI] Listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
