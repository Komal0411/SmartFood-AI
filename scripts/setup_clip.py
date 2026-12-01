"""Download the CLIP vision encoder (89 MB) used at runtime.

The text side is precomputed into models/clip/text_embeds.npz and ships with the
project, so this is the only large file you need. Runtime then requires just
onnxruntime - no PyTorch, no transformers.

    pip install -r requirements-clip.txt
    python scripts/setup_clip.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Xenova/clip-vit-base-patch32"
VISION_FILE = "vision_model_quantized.onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(ROOT / "models" / "clip"))
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("huggingface_hub is required: pip install -r requirements-clip.txt")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / VISION_FILE

    if destination.exists():
        print(f"already present: {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"downloading {VISION_FILE} from {args.repo} ...")
    cached = hf_hub_download(repo_id=args.repo, filename=f"onnx/{VISION_FILE}")
    shutil.copy(cached, destination)
    print(f"saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")

    if not (out_dir / "text_embeds.npz").exists():
        print("\nwarning: text_embeds.npz is missing. Run scripts/build_clip_embeddings.py.")
    print("\nCLIP backend is ready. Start the app and check GET /api/health.")


if __name__ == "__main__":
    main()
