"""Upload Local WebGPU weights (NiklasMelton/purebrush-onnx) and optionally deploy the HF Cloud Space (--with-space, requires HF PRO)."""
import argparse
from pathlib import Path
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = REPO_ROOT / "space"
ONNX_DIR = REPO_ROOT / "models" / "purebrush-onnx"

SPACE_REPO = "NiklasMelton/purebrush-server"
MODEL_REPO = "NiklasMelton/purebrush-onnx"

MODEL_FILES = [
    "manifest.json",
    "text_encoder.onnx",
    "text_encoder.onnx_data.pgq",
    "text_encoder_int8.onnx_data.pgq",
    "taesd_decoder.onnx",
    "unet.onnx",
    "unet_q4.onnx_data.pgq",
    "unet.onnx_data.pgq",
    "unet_int8.onnx_data.pgq",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-space", action="store_true", help="Also deploy Docker Space (requires HF PRO)")
    args = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name') or who.get('fullname')}", flush=True)

    # 1. Upload 816 MB Mixed PGQ weights for Local WebGPU mode (100% free on HF Hub)
    print(f"\nUploading 816 MB Mixed PGQ weights -> https://huggingface.co/{MODEL_REPO}", flush=True)
    api.create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True)
    model_card = SPACE_DIR / "MODEL_CARD.md"
    if model_card.exists():
        print("  [0] Uploading README.md (model card & Open RAIL-M / MIT license notices)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(model_card),
            path_in_repo="README.md",
            repo_id=MODEL_REPO,
            repo_type="model",
            commit_message="Add model card and upstream Open RAIL-M / RAIL++-M / MIT license notices",
        )
    for idx, name in enumerate(MODEL_FILES, 1):
        p = ONNX_DIR / name
        print(f"  [{idx}/{len(MODEL_FILES)}] Uploading {name} ({p.stat().st_size / 1e6:.2f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=name,
            repo_id=MODEL_REPO,
            repo_type="model",
            commit_message=f"Update {name} (DreamShaper-8 + Hyper-SD 8-step Mixed PGQ)",
        )

    # 2. Optional Docker Space (requires HF PRO)
    if args.with_space:
        print(f"\nDeploying HF Docker Space -> https://huggingface.co/spaces/{SPACE_REPO}", flush=True)
        api.create_repo(repo_id=SPACE_REPO, repo_type="space", space_sdk="docker", exist_ok=True)
        for name in ("README.md", "Dockerfile", "requirements.txt", "app.py"):
            api.upload_file(
                path_or_fileobj=str(SPACE_DIR / name),
                path_in_repo=name,
                repo_id=SPACE_REPO,
                repo_type="space",
                commit_message=f"Deploy {name} for PureBrush Cloud Stage-1 server",
            )
        print("  Space live at: https://niklasmelton-purebrush-server.hf.space", flush=True)

    print("\nHugging Face upload complete!", flush=True)


if __name__ == "__main__":
    main()
