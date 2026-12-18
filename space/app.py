"""
PureBrush Cloud Stage-1 Server (for Hugging Face Spaces — Free CPU Basic tier).

Serves Stage-1 visual planning (DreamShaper-8 + Hyper-SD 8-step LoRA @ 512x512 + TAESD)
over a tiny CORS-enabled HTTP API so visitors on GitHub Pages can paint with 0 MB local
download while Stage-2 pure-brushstroke vectorization runs live in their browser.

Endpoints:
  GET  /health   -> {"ready": bool, "error": str|null, "load_time_s": float, "device": str}
  POST /api/plan -> JSON {prompt, steps=8, cfg=1.0, seed=2026} -> image/png (+ X-Stage1-Seconds)
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import threading
import time

import torch
from diffusers import AutoencoderTiny, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import CLIPTextModel, CLIPTokenizer


@torch.no_grad()
def merge_kohya_lora_into_unet(unet: UNet2DConditionModel, lora_path: str, scale: float = 1.0) -> int:
    sd = load_file(lora_path)
    mod_map = {name.replace(".", "_"): mod for name, mod in unet.named_modules()}
    prefixes = sorted({k.rsplit(".lora_down.weight", 1)[0] for k in sd if k.endswith(".lora_down.weight")})
    merged = 0
    for pfx in prefixes:
        if not pfx.startswith("lora_unet_"):
            continue
        key = pfx[len("lora_unet_"):]
        mod = mod_map.get(key)
        if mod is None:
            continue
        down = sd[f"{pfx}.lora_down.weight"].float()
        up = sd[f"{pfx}.lora_up.weight"].float()
        rank = down.shape[0]
        alpha = float(sd[f"{pfx}.alpha"].item()) if f"{pfx}.alpha" in sd else float(rank)
        factor = scale * (alpha / float(rank))
        if down.ndim == 2:
            delta = (up @ down) * factor
        elif down.ndim == 4:
            delta = torch.einsum("orxy,rihw->oihw", up, down) * factor
        else:
            continue
        mod.weight.data.add_(delta.to(dtype=mod.weight.dtype, device=mod.weight.device))
        merged += 1
    return merged


def _from_pretrained_local_first(cls, *args, **kwargs):
    try:
        return cls.from_pretrained(*args, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(*args, **kwargs)


class CloudPlannerEngine:
    def __init__(self, unet_dir: str = "", cpu_threads: int = 0):
        self.unet_dir = unet_dir
        self.cpu_threads = cpu_threads or max(2, min(8, os.cpu_count() or 2))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.pipe = None
        self.ready = False
        self.load_error = None
        self.load_time_s = 0.0
        self._lock = threading.Lock()

    def load(self):
        t0 = time.perf_counter()
        try:
            if self.device.type == "cpu":
                torch.set_num_threads(self.cpu_threads)
            base_model = "Lykon/dreamshaper-8"
            print(f"[PureBrush Cloud] Loading Stage-1 on {self.device} (threads={self.cpu_threads})...", flush=True)

            if self.unet_dir and os.path.isdir(self.unet_dir):
                unet = UNet2DConditionModel.from_pretrained(self.unet_dir, torch_dtype=self.dtype)
            else:
                unet = _from_pretrained_local_first(
                    UNet2DConditionModel, base_model, subfolder="unet", variant="fp16", torch_dtype=torch.float32
                )
                lora_path = hf_hub_download("ByteDance/Hyper-SD", "Hyper-SD15-8steps-lora.safetensors")
                n = merge_kohya_lora_into_unet(unet, lora_path, scale=1.0)
                print(f"[PureBrush Cloud] Merged Hyper-SD 8-step LoRA ({n} layers).", flush=True)
                unet = unet.to(dtype=self.dtype)

            tokenizer = _from_pretrained_local_first(CLIPTokenizer, base_model, subfolder="tokenizer")
            try:
                text_encoder = _from_pretrained_local_first(
                    CLIPTextModel, base_model, subfolder="text_encoder", variant="fp16", torch_dtype=self.dtype
                )
            except Exception:
                text_encoder = _from_pretrained_local_first(
                    CLIPTextModel, base_model, subfolder="text_encoder", torch_dtype=self.dtype
                )
            vae = _from_pretrained_local_first(AutoencoderTiny, "madebyollin/taesd", torch_dtype=self.dtype)
            scheduler = _from_pretrained_local_first(
                DDIMScheduler, base_model, subfolder="scheduler", timestep_spacing="trailing"
            )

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
            self.pipe = pipe.to(self.device)
            self.load_time_s = round(time.perf_counter() - t0, 2)
            self.ready = True
            print(f"[PureBrush Cloud] Ready in {self.load_time_s}s on {self.device}.", flush=True)
        except Exception as e:
            self.load_error = str(e)
            print(f"[PureBrush Cloud] Load failed: {e}", flush=True)

    def generate_plan_png(self, prompt: str, steps: int = 8, cfg: float = 1.0, seed: int = 2026) -> tuple[bytes, float]:
        if not self.ready or self.pipe is None:
            raise RuntimeError(self.load_error or "Cloud server is still waking up and loading weights. Please retry in a few seconds.")
        with self._lock:
            t0 = time.perf_counter()
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            with torch.inference_mode():
                im = self.pipe(
                    prompt=prompt,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    height=512,
                    width=512,
                    generator=gen,
                ).images[0]
            stage1_s = round(time.perf_counter() - t0, 2)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue(), stage1_s


def make_handler(engine: CloudPlannerEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _cors_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Expose-Headers", "X-Stage1-Seconds, X-Device")

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors_headers()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/health", "/api/status"):
                self._send_json(200, {
                    "service": "purebrush-cloud-stage1",
                    "ready": engine.ready,
                    "error": engine.load_error,
                    "load_time_s": engine.load_time_s,
                    "device": f"{engine.device.type.upper()} ({engine.cpu_threads} threads)" if engine.device.type == "cpu" else "CUDA GPU",
                    "model": "DreamShaper-8 + Hyper-SD 8-step (512x512)",
                })
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/plan":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Please enter a prompt."})
                    return
                steps = max(4, min(16, int(body.get("steps", 8))))
                cfg = max(1.0, min(8.0, float(body.get("cfg", 1.0))))
                seed = int(body.get("seed", 2026))

                png_bytes, stage1_s = engine.generate_plan_png(prompt=prompt, steps=steps, cfg=cfg, seed=seed)
                self.send_response(200)
                self._cors_headers()
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.send_header("X-Stage1-Seconds", str(stage1_s))
                self.send_header("X-Device", "HF Cloud CPU" if engine.device.type == "cpu" else "HF Cloud GPU")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(png_bytes)
            except Exception as e:
                code = 503 if not engine.ready else 500
                self._send_json(code, {"error": str(e)})

    return Handler


def main():
    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "0.0.0.0")
    unet_dir = os.environ.get("PUREBRUSH_UNET_DIR", "")
    cpu_threads = int(os.environ.get("CPU_THREADS", "0"))

    engine = CloudPlannerEngine(unet_dir=unet_dir, cpu_threads=cpu_threads)
    threading.Thread(target=engine.load, daemon=True).start()

    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"[PureBrush Cloud] Listening on http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
