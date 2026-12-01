"""Convert a saved Keras model to ONNX so the app can run it without TensorFlow.

    pip install tf2onnx onnxruntime
    python scripts/export_to_onnx.py models/freshness.keras models/freshness.onnx

The app prefers .onnx when present because onnxruntime starts in milliseconds and
does not pull a 500 MB TensorFlow install into the serving image.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keras_model")
    parser.add_argument("onnx_out")
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    import tensorflow as tf
    import tf2onnx

    src = Path(args.keras_model)
    if not src.exists():
        raise SystemExit(f"not found: {src}")

    model = tf.keras.models.load_model(str(src))
    spec = (tf.TensorSpec((None, args.img_size, args.img_size, 3), tf.float32, name="input"),)
    out = Path(args.onnx_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_keras(model, input_signature=spec, output_path=str(out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
