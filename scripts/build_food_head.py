"""Train a food classifier head on the ibrahimdaud/raw-food-recognition dataset.

The pipeline has three stages, each runnable on its own so a long job can be
resumed across sessions:

    python scripts/build_food_head.py embed  --limit 2000     # CLIP embeddings -> work/
    python scripts/build_food_head.py train                   # linear head + evaluation
    python scripts/build_food_head.py report

Why a linear head on frozen CLIP features rather than fine-tuning a CNN:

* the CLIP image encoder is already trained on 400M image-text pairs, and a linear
  probe on its features beats zero-shot by a wide margin on any labelled set;
* it trains in seconds on a CPU and needs no GPU;
* it fits in the memory this project actually has (2 GB), where a PyTorch
  fine-tune of even MobileNet does not;
* the artefact is a 512 x N matrix - 170 KB for 84 classes - that loads instantly
  and cannot destabilise the rest of the pipeline.

The head replaces the *ranking* step only. The rest of the app (segmentation,
freshness, nutrition, recipes) is untouched.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORK = Path("/scratch/work")
DS_DIR = WORK / "ds"
JPG_DIR = WORK / "ds_jpg"
EMB_DIR = WORK / "emb"
HEAD_DIR = ROOT / "models" / "head"

IMAGE_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# The dataset carries a few spelling variants of the same food; merge them so the
# head is not asked to separate classes that are identical.
LABEL_ALIASES = {
    "vanilla_yoghurt": "vanilla_yogurt",
    "strawberry_yoghurt": "strawberry_yogurt",
    "blueberry_soyghurt": "blueberry_soy_yogurt",
    "vanilla_soyghurt": "vanilla_soy_yogurt",
    "oatghurt": "oat_yogurt",
    "soyghurt": "soy_yogurt",
    "eggplant": "brinjal",
    "corn": "sweet_corn",
    "chili_pepper": "green_chilli",
    "jalapeno": "green_chilli",
    "satsuma": "orange",
    "mandarin": "orange",
    "cantaloupe": "melon",
}

# The head is a *raw food* classifier, so the juice / yoghurt / milk classes in the
# dataset are excluded outright rather than learned and then ignored.
EXCLUDED = {
    "apple_juice", "orange_juice", "grapefruit_juice", "mandarin_juice",
    "red_grapefruit_juice", "golden_grapefruit_juice", "mixed_juice",
    "orange_red_grapefruit_juice", "soy_milk", "oat_milk", "milk",
    "yoghurt", "vanilla_yogurt", "natural_yogurt", "strawberry_yogurt",
    "blueberry_soy_yogurt", "vanilla_soy_yogurt", "oat_yogurt", "soy_yogurt",
    "sour_cream", "sour_milk", "natural_low_fat_yogurt",
}


def canonical(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def shard_paths(split: str) -> list[str]:
    return sorted(glob.glob(str(DS_DIR / f"{split}-*.parquet")))


# ------------------------------------------------------------- stage: prepare
def stage_prepare(split: str, limit: int, batch_size: int) -> None:
    """Decode parquet images to small JPEGs on disk.

    Deliberately a separate process from embedding: pyarrow and onnxruntime
    together need more than the 2 GB this machine has, and the ONNX session dies
    with std::bad_alloc when both are resident. Splitting them costs one disk
    round-trip and removes the problem entirely.
    """
    out_dir = JPG_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_file = JPG_DIR / f"{split}_labels.jsonl"

    done = sum(1 for _ in open(labels_file, encoding="utf-8")) if labels_file.exists() else 0
    if limit and done >= limit:
        print(f"{split}: already prepared {done}")
        return

    started = time.time()
    written = done
    with open(labels_file, "a", encoding="utf-8") as fh:
        for path in shard_paths(split):
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", "label"]):
                images = batch.column("image").to_pylist()
                batch_labels = batch.column("label").to_pylist()
                for rec, label in zip(images, batch_labels):
                    if written >= done and (not limit or written < limit):
                        try:
                            im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
                            im.thumbnail((320, 320))
                            name = f"{written:06d}.jpg"
                            im.save(out_dir / name, quality=88)
                            fh.write(json.dumps({"file": name, "label": canonical(label)}) + "\n")
                            written += 1
                        except Exception:
                            continue
                    elif written < done:
                        written += 1
                    else:
                        break
                if limit and written >= limit:
                    break
                if time.time() - started > 250:
                    break
            if limit and written >= limit:
                break
            if time.time() - started > 250:
                break
    print(f"{split}: {written} images prepared ({time.time() - started:.0f}s)")


# --------------------------------------------------------------- stage: embed
def preprocess_batch(images: list[Image.Image]) -> np.ndarray:
    """Exactly the preprocessing ClipZeroShot uses at inference time."""
    import cv2

    out = np.empty((len(images), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for i, im in enumerate(images):
        rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        scale = IMAGE_SIZE / min(h, w)
        resized = cv2.resize(
            rgb,
            (max(IMAGE_SIZE, int(round(w * scale))), max(IMAGE_SIZE, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        h2, w2 = resized.shape[:2]
        top, left = (h2 - IMAGE_SIZE) // 2, (w2 - IMAGE_SIZE) // 2
        crop = resized[top:top + IMAGE_SIZE, left:left + IMAGE_SIZE].astype(np.float32) / 255.0
        out[i] = ((crop - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)
    return out


def stage_embed(split: str, limit: int, batch_size: int) -> None:
    import onnxruntime as ort

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    vectors_path = EMB_DIR / f"{split}_vectors.npy"
    labels_path = EMB_DIR / f"{split}_labels.npy"

    entries = [json.loads(line) for line in open(JPG_DIR / f"{split}_labels.jsonl", encoding="utf-8")]
    if limit:
        entries = entries[:limit]

    if vectors_path.exists() and labels_path.exists():
        vectors = np.load(vectors_path)
        labels = list(np.load(labels_path, allow_pickle=True))
        print(f"resuming from {len(labels)} embedded")
    else:
        vectors = np.zeros((0, 512), dtype=np.float16)
        labels = []

    remaining = entries[len(labels):]
    if not remaining:
        print(f"{split}: nothing left to embed ({len(labels)} done)")
        return

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ROOT / "models" / "clip" / "vision_model_quantized.onnx"),
        options, providers=["CPUExecutionProvider"],
    )

    started = time.time()
    new_vectors: list[np.ndarray] = []
    new_labels: list[str] = []
    for start in range(0, len(remaining), batch_size):
        chunk = remaining[start:start + batch_size]
        images = []
        for entry in chunk:
            try:
                images.append(Image.open(JPG_DIR / split / entry["file"]))
            except Exception:
                images.append(Image.new("RGB", (224, 224)))
        batch = preprocess_batch(images)
        out = session.run(None, {"pixel_values": batch})[0]
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        new_vectors.append(out.astype(np.float16))
        new_labels.extend(e["label"] for e in chunk)
        if time.time() - started > 230:
            break

    if new_vectors:
        stacked = np.vstack(new_vectors)
        vectors = np.vstack([vectors, stacked]) if len(vectors) else stacked
        labels.extend(new_labels)
        np.save(vectors_path, vectors)
        np.save(labels_path, np.array(labels, dtype=object))

    elapsed = time.time() - started
    print(f"{split}: +{len(new_labels)} in {elapsed:.0f}s "
          f"({elapsed / max(len(new_labels), 1) * 1000:.0f} ms/image) | total {len(labels)}")


# --------------------------------------------------------------- stage: train
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def stage_train(epochs: int, lr: float, weight_decay: float, min_per_class: int = 8) -> None:
    train_x = np.load(EMB_DIR / "train_vectors.npy").astype(np.float32)
    train_y_raw = np.load(EMB_DIR / "train_labels.npy", allow_pickle=True)
    val_x = np.load(EMB_DIR / "val_vectors.npy").astype(np.float32)
    val_y_raw = np.load(EMB_DIR / "val_labels.npy", allow_pickle=True)

    counts = Counter(train_y_raw)
    keep = {label for label, n in counts.items() if n >= min_per_class and label not in EXCLUDED}
    dropped = sorted({l for l in counts if l not in keep})
    print(f"kept {len(keep)} classes, dropped {len(dropped)}: {dropped[:10]}{'...' if len(dropped) > 10 else ''}")
    train_mask = np.array([l in keep for l in train_y_raw])
    train_x, train_y_raw = train_x[train_mask], train_y_raw[train_mask]

    classes = sorted(keep)
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[l] for l in train_y_raw])

    val_mask = np.array([l in keep for l in val_y_raw])
    val_x_kept, val_y_kept = val_x[val_mask], val_y_raw[val_mask]
    y_val = np.array([index[l] for l in val_y_kept])

    print(f"train {train_x.shape[0]} images | val {val_x_kept.shape[0]} | {len(classes)} classes")

    rng = np.random.default_rng(0)
    w = np.zeros((train_x.shape[1], len(classes)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_b = np.zeros_like(b); v_b = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    n = train_x.shape[0]

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, 256):
            idx = order[start:start + 256]
            xb, yb = train_x[idx], y[idx]
            probs = softmax(xb @ w + b)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_w = xb.T @ probs / len(yb) + weight_decay * w
            grad_b = probs.mean(axis=0)

            step += 1
            for param, grad, m, v in ((w, grad_w, m_w, v_w), (b, grad_b, m_b, v_b)):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                mhat = m / (1 - beta1 ** step)
                vhat = v / (1 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)

        if epoch % 5 == 0 or epoch == epochs:
            train_acc = (np.argmax(train_x @ w + b, axis=1) == y).mean()
            val_acc = (np.argmax(val_x_kept @ w + b, axis=1) == y_val).mean()
            print(f"  epoch {epoch:3d}  train {train_acc:.3f}  val {val_acc:.3f}")

    val_acc = (np.argmax(val_x_kept @ w + b, axis=1) == y_val).mean()
    print(f"\nhead top-1 on validation: {val_acc:.1%}  ({len(val_y_kept)} images, {len(classes)} classes)")

    HEAD_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        HEAD_DIR / "food_head.npz",
        classes=np.array(classes),
        weights=w.astype(np.float16),
        bias=b.astype(np.float16),
        val_accuracy=np.array([val_acc], dtype=np.float32),
        train_size=np.array([train_x.shape[0]], dtype=np.int32),
        source=np.array(["ibrahimdaud/raw-food-recognition"]),
    )
    size = (HEAD_DIR / "food_head.npz").stat().st_size
    print(f"saved {HEAD_DIR / 'food_head.npz'} ({size / 1024:.0f} KB)")

    # per-class accuracy, so weak classes are visible rather than hidden in the mean
    predictions = np.argmax(val_x_kept @ w + b, axis=1)
    per_class = {}
    for label in classes:
        mask = val_y_kept == label
        if mask.sum():
            per_class[label] = float((predictions[mask] == y_val[mask]).mean())
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:8]
    print("weakest classes:", [(k, round(v, 2)) for k, v in worst])
    (HEAD_DIR / "head_report.json").write_text(json.dumps({
        "val_accuracy": float(val_acc),
        "classes": len(classes),
        "train_images": int(train_x.shape[0]),
        "val_images": int(len(val_y_kept)),
        "per_class_accuracy": {k: round(v, 3) for k, v in sorted(per_class.items())},
        "source_dataset": "ibrahimdaud/raw-food-recognition",
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--split", default="train", choices=["train", "validation"])
    prepare.add_argument("--limit", type=int, default=0)
    prepare.add_argument("--batch-size", type=int, default=16)

    embed = sub.add_parser("embed")
    embed.add_argument("--split", default="train", choices=["train", "validation", "val"])
    embed.add_argument("--limit", type=int, default=0)
    embed.add_argument("--batch-size", type=int, default=16)

    train = sub.add_parser("train")
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--lr", type=float, default=0.02)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--min-per-class", type=int, default=8)

    sub.add_parser("report")
    args = parser.parse_args()

    if args.stage == "prepare":
        stage_prepare(args.split, args.limit, args.batch_size)
    elif args.stage == "embed":
        split = "val" if args.split == "validation" else args.split
        stage_embed(args.split, args.limit, args.batch_size)
        if args.split == "validation":
            import shutil
            for suffix in ("_vectors.npy", "_labels.npy"):
                src = EMB_DIR / f"validation{suffix}"
                if src.exists():
                    shutil.copy(src, EMB_DIR / f"val{suffix}")
    elif args.stage == "train":
        stage_train(args.epochs, args.lr, args.weight_decay, args.min_per_class)
    else:
        report = HEAD_DIR / "head_report.json"
        print(report.read_text(encoding="utf-8") if report.exists() else "no head trained yet")


if __name__ == "__main__":
    main()
