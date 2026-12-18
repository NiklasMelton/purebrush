"""
PureBrush Local CPU Web Studio Server.

Zero external web-framework dependencies (uses Python stdlib ThreadingHTTPServer).
Runs Stage-1 (BK-SDM-Tiny LoRA-merged @ 384 + TAESD) and Stage-2 (pure-brushstroke
differentiable vectorizer with C++17 CPU acceleration, or optional fast hybrid vectorizer)
strictly on CPU, and serves renderer/drawing.js directly to the browser so the native
version-1 vector painting streams live 1-by-1 as SVG.

Usage:
  .venv/bin/python purebrush/web_app.py --port 7860 --cpu-threads 8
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
from diffusers import AutoencoderTiny, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from purebrush.diff_vectorizer import DiffVectorizerConfig, vectorize_image_diff  # noqa: E402
from purebrush.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


def _from_pretrained_local_first(cls, *args, **kwargs):
    try:
        return cls.from_pretrained(*args, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(*args, **kwargs)


class PureBrushEngine:
    def __init__(self, unet_dir: str, base_model: str = "Lykon/dreamshaper-8", cpu_threads: int = 8):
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
            print(f"[PureBrush CPU] Loading merged UNet from {self.unet_dir} (threads={self.cpu_threads})...", flush=True)
            unet = UNet2DConditionModel.from_pretrained(self.unet_dir, torch_dtype=torch.float32)
            tokenizer = _from_pretrained_local_first(CLIPTokenizer, self.base_model, subfolder="tokenizer")
            try:
                text_encoder = _from_pretrained_local_first(CLIPTextModel, self.base_model, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32)
            except Exception:
                text_encoder = _from_pretrained_local_first(CLIPTextModel, self.base_model, subfolder="text_encoder", torch_dtype=torch.float32)
            vae = _from_pretrained_local_first(AutoencoderTiny, "madebyollin/taesd", torch_dtype=torch.float32)
            scheduler = _from_pretrained_local_first(DDIMScheduler, self.base_model, subfolder="scheduler", timestep_spacing="trailing")
            pipe = StableDiffusionPipeline(
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                unet=unet,
                scheduler=scheduler,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
            pipe.set_progress_bar_config(disable=True)
            pipe = pipe.to(self.device)
            self.pipe = pipe
            self.load_time_s = round(time.perf_counter() - t0, 2)
            self.ready = True
            print(f"[PureBrush CPU] Ready in {self.load_time_s}s on CPU ({self.cpu_threads} threads).", flush=True)
        except Exception as e:
            self.load_error = str(e)
            print(f"[PureBrush CPU] Load failed: {e}", flush=True)

    def _pil_to_b64(self, pil_im: Image.Image) -> str:
        buf = io.BytesIO()
        pil_im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def generate(self, prompt: str, mode: str = "pure_cpu", steps: int = 8, cfg: float = 1.0, seed: int = 2026, emit=None):
        if not self.ready or self.pipe is None:
            raise RuntimeError(self.load_error or "Model is still loading on CPU, please wait a few seconds.")
        with self._lock:
            t0 = time.perf_counter()
            gen = torch.Generator(device="cpu").manual_seed(int(seed))

            def on_step_end(pipe, step_idx, timestep, callback_kwargs):
                if emit is not None:
                    cur_s = step_idx + 1
                    payload = {"phase": f"Stage 1: Planning scene ({cur_s}/{int(steps)})", "step": cur_s, "total_steps": int(steps)}
                    # Decode lightweight TAESD preview every 2 steps (~30ms on CPU)
                    if cur_s % 2 == 0 or cur_s == int(steps):
                        lat = callback_kwargs.get("latents")
                        if lat is not None:
                            with torch.inference_mode():
                                dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0]
                                img = ((dec[0].clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
                                payload["preview_b64"] = self._pil_to_b64(Image.fromarray(img, mode="RGB"))
                    emit("progress", payload)
                return callback_kwargs

            with torch.inference_mode():
                plan_pil = self.pipe(
                    prompt=prompt,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    height=512,
                    width=512,
                    generator=gen,
                    callback_on_step_end=on_step_end if emit is not None else None,
                    callback_on_step_end_tensor_inputs=["latents"],
                ).images[0]
            t1 = time.perf_counter()

            plan_b64 = self._pil_to_b64(plan_pil)
            if emit is not None:
                emit("plan", {"plan_png_b64": plan_b64, "stage1_s": round(t1 - t0, 2)})

            def on_strokes(batch, phase_label):
                if emit is not None and batch:
                    emit("strokes", {"strokes": batch, "phase": phase_label})

            def on_progress(msg):
                if emit is not None:
                    emit("progress", {"phase": msg})

            arr = np.asarray(plan_pil, dtype=np.float32) / 255.0
            if mode == "fast":
                arr_256 = np.asarray(plan_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                doc, v_stats = vectorize_image(arr_256, VectorizerConfig(target_strokes=512), on_strokes=on_strokes)
            elif mode == "pure_cpu":
                doc, v_stats = vectorize_image_diff(
                    arr, device=self.device, cfg=DiffVectorizerConfig(),
                    on_strokes=on_strokes, on_progress=on_progress,
                )
            else:  # "sharp" (default Det-900 @ 384px)
                doc, v_stats = vectorize_image(arr, VectorizerConfig(target_strokes=900), on_strokes=on_strokes)
            t2 = time.perf_counter()

            result = {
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
            if emit is not None:
                emit("done", result)
            return result


def make_handler(engine: PureBrushEngine, web_dir: Path, renderer_dir: Path):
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
            if path not in ("/api/generate", "/api/generate_stream"):
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Please enter a prompt."})
                    return
                mode = str(body.get("mode", "pure_cpu"))
                steps = max(4, min(30, int(body.get("steps", 8))))
                cfg = max(1.0, min(15.0, float(body.get("cfg", 1.0))))
                seed = int(body.get("seed", 2026))

                if path == "/api/generate":
                    result = engine.generate(prompt=prompt, mode=mode, steps=steps, cfg=cfg, seed=seed)
                    self._send_json(200, result)
                    return

                # SSE live streaming response
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(event_name: str, payload: dict):
                    msg = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()

                try:
                    engine.generate(prompt=prompt, mode=mode, steps=steps, cfg=cfg, seed=seed, emit=emit)
                except Exception as e:
                    emit("error", {"error": str(e)})
            except Exception as e:
                try:
                    self._send_json(500, {"error": str(e)})
                except Exception:
                    pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-dir", default=str(REPO_ROOT / "models" / "purebrush-unet"))
    ap.add_argument("--base-model", default="Lykon/dreamshaper-8")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu-threads", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    engine = PureBrushEngine(args.unet_dir, base_model=args.base_model, cpu_threads=args.cpu_threads)
    threading.Thread(target=engine.load, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, REPO_ROOT / "web", REPO_ROOT / "renderer"))
    print(f"[PureBrush CPU GUI] Listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
