"""Measure the identifier against real photographs.

    python scripts/evaluate_classifier.py --data eval_data

Expects one folder per true class, folder name = ingredient key:

    eval_data/
        paneer/  *.jpg
        egg/     *.jpg
        apple/   *.jpg

Fetch a starter set with ``scripts/fetch_eval_images.py``, or point ``--data`` at a
real dataset (Fruits-360, Food-101) to get numbers that mean something. Small
hand-collected sets are useful for spotting specific confusions, not for claiming
accuracy.

Reports top-1 and top-k accuracy, a confusion table, and every miss with its
runner-ups so you can see whether the right answer was at least in the shortlist.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodai.classifier import FoodIdentifier  # noqa: E402
from foodai.clip_classifier import ClipZeroShot  # noqa: E402
from foodai.imageio import ImageDecodeError, decode_image, downscale, segment_produce  # noqa: E402
from foodai.store import DataStore  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="eval_data")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--backend", default="auto", choices=["auto", "clip", "heuristic"],
                        help="auto uses CLIP when its files are present")
    args = parser.parse_args()

    root = Path(args.data)
    if not root.is_dir():
        raise SystemExit(f"no such directory: {root}")

    store = DataStore(args.data_dir)
    clip = ClipZeroShot(ROOT / "models" / "clip", enabled=args.backend in ("auto", "clip"))
    identifier = FoodIdentifier(store, None, clip=clip)
    print(f"backend: {identifier.active_backend}")

    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        true_key = store.resolve(folder.name) or folder.name
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                bgr = downscale(decode_image(path.read_bytes()))
            except ImageDecodeError as exc:
                print(f"  skip {path.name}: {exc}")
                continue
            seg = segment_produce(bgr)
            result = identifier.identify(bgr, seg["mask"], seg["components"])
            shortlist = [result["key"]] + [a["key"] for a in result["alternatives"]]
            rows.append({
                "true": true_key,
                "file": f"{folder.name}/{path.name}",
                "pred": result["key"],
                "confidence": result["confidence"],
                "shortlist": shortlist,
                "items": result.get("items_detected", 1),
                "seg": seg["method"],
            })

    if not rows:
        raise SystemExit("no images found")

    total = len(rows)
    top1 = sum(1 for r in rows if r["pred"] == r["true"])
    topk = sum(1 for r in rows if r["true"] in r["shortlist"][: args.top_k])

    print(f"\n{total} images, {len({r['true'] for r in rows})} classes")
    print(f"top-1 accuracy: {top1}/{total} = {top1 / total:.1%}")
    print(f"top-{args.top_k} accuracy: {topk}/{total} = {topk / total:.1%}\n")

    print(f"{'true':<12} {'predicted':<14} {'conf':>5}  {'items':>5}  file")
    print("-" * 78)
    for r in rows:
        flag = "" if r["pred"] == r["true"] else "  <- miss"
        print(f"{r['true']:<12} {r['pred']:<14} {r['confidence']:>5.2f}  {r['items']:>5}  {r['file']}{flag}")

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        confusion[r["true"]][r["pred"]] += 1
    print("\nconfusion (true -> predicted):")
    for true_key, preds in sorted(confusion.items()):
        pairs = ", ".join(f"{k} x{v}" for k, v in sorted(preds.items(), key=lambda kv: -kv[1]))
        print(f"  {true_key:<12} {pairs}")

    misses = [r for r in rows if r["pred"] != r["true"]]
    if misses:
        print("\nmisses, with runner-ups:")
        for r in misses:
            print(f"  {r['file']}: got {r['pred']} ({r['confidence']:.2f}), "
                  f"shortlist {r['shortlist'][:args.top_k]}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
