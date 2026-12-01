"""Build the CLIP text embeddings that ship with the app.

CLIP scores an image against a *text description*. Encoding those descriptions
needs the text encoder and a BPE tokenizer, which drags in PyTorch and
transformers - far too heavy to load on every request, and too much for a small
machine. So it is done once here and the result is saved as a small .npz that the
app loads in milliseconds.

    pip install -r requirements-clip-build.txt
    python scripts/build_clip_embeddings.py

Outputs models/clip/text_embeds.npz containing the ingredient keys, the prompt
text used, and a (n_labels, 512) float32 embedding matrix.

Re-run this whenever you edit data/ingredients.json or data/clip_prompts.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO = "Xenova/clip-vit-base-patch32"
TEXT_FILE = "text_model_quantized.onnx"
BATCH = 8  # small batches keep peak memory low enough for a 2 GB machine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(ROOT / "models" / "clip"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--include-all", action="store_true",
                        help="also build labels for ingredients with no descriptor (spices, "
                             "salt, sugar - visually indistinguishable, so excluded by default)")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ingredients = json.loads((data_dir / "ingredients.json").read_text(encoding="utf-8"))["ingredients"]
    prompt_cfg = json.loads((data_dir / "clip_prompts.json").read_text(encoding="utf-8"))
    descriptors = prompt_cfg["prompts"]
    templates = prompt_cfg.get("templates", ["a photo of {}"])

    # Spices, salt, sugar and refined flour are pantry items you would never
    # photograph to judge freshness, and adding them to the label set only dilutes
    # the softmax for real food. They stay resolvable in the pantry, just not as
    # CLIP classes.
    keys = list(ingredients) if args.include_all else [k for k in ingredients if k in descriptors]
    skipped = [k for k in ingredients if k not in keys]
    if skipped:
        print(f"excluding {len(skipped)} ingredient(s) with no visual descriptor: {skipped}")
    labels = [descriptors[k] for k in keys]

    print(f"downloading text encoder + tokenizer from {args.repo}")
    text_model = hf_hub_download(repo_id=args.repo, filename=f"onnx/{TEXT_FILE}")
    tokenizer_files = {}
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                 "special_tokens_map.json", "config.json"):
        tokenizer_files[name] = hf_hub_download(repo_id=args.repo, filename=name)

    from transformers import CLIPTokenizer
    import onnxruntime as ort

    tokenizer = CLIPTokenizer.from_pretrained(str(Path(tokenizer_files["tokenizer.json"]).parent))
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(text_model, options, providers=["CPUExecutionProvider"])

    def encode(prompts: list[str]) -> np.ndarray:
        chunks = []
        for start in range(0, len(prompts), BATCH):
            batch = prompts[start:start + BATCH]
            encoded = tokenizer(
                batch, padding="max_length", max_length=77, truncation=True, return_tensors="np"
            )
            chunks.append(
                session.run(None, {"input_ids": encoded["input_ids"].astype(np.int64)})[0]
            )
        matrix = np.concatenate(chunks)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    # Average over prompt templates: one phrasing is noisy, a couple is steadier.
    per_template = []
    for template in templates:
        prompts = [template.format(label) for label in labels]
        print(f"  encoding {len(prompts)} prompts for template: {template!r}")
        per_template.append(encode(prompts))
    embeddings = np.mean(per_template, axis=0)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings.astype(np.float32)

    primary_prompts = [templates[0].format(label) for label in labels]
    out = out_dir / "text_embeds.npz"
    np.savez_compressed(
        out,
        keys=np.array(keys),
        prompts=np.array(primary_prompts),
        embeddings=embeddings,
        model=np.array(args.repo),
    )
    print(f"\nwrote {out} ({out.stat().st_size / 1024:.0f} KB), embeddings {embeddings.shape}")
    print("now run: python scripts/setup_clip.py   # downloads the vision encoder")


if __name__ == "__main__":
    main()
