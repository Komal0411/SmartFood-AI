"""Train a fresh-vs-spoiled image classifier with transfer learning.

Expected dataset layout (any of these work):

    data/freshness/
        fresh/   *.jpg
        rotten/  *.jpg

    data/freshness/
        train/fresh/...  train/rotten/...
        val/fresh/...    val/rotten/...

    data/freshness/
        train/{fresh,rotten}/...
        test/{fresh,rotten}/...

Datasets that fit this shape:
  * Kaggle "Food Freshness Dataset" (13 produce types, Fresh/ and Rotten/)
  * Kaggle "Freshness44" (22 types, 53,616 images, fresh/rotten labels)
  * Kaggle "Food Fresh Detection" (fruit, vegetable, meat, dairy, bread)
  * Mendeley "Spoiled and fresh fruit inspection dataset" (8 fruits, 16,000 images)

Usage:
    python scripts/train_freshness_model.py --data data/freshness --epochs 8 --fine-tune-epochs 6

Outputs:
    models/freshness.keras          Keras model (loaded automatically by the app)
    models/freshness_classes.json   class order, so inference maps indices correctly
    models/freshness.onnx           only if --export-onnx and tf2onnx are available

Then optionally:
    python scripts/export_to_onnx.py models/freshness.keras models/freshness.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMG_SIZE = 224


def build_generators(data_dir: Path, img_size: int, batch_size: int, val_split: float):
    import tensorflow as tf

    train_dir, val_dir = data_dir, None
    for candidate in ("train", "training"):
        if (data_dir / candidate).is_dir():
            train_dir = data_dir / candidate
            break
    for candidate in ("val", "valid", "validation", "test", "testing"):
        if (data_dir / candidate).is_dir():
            val_dir = data_dir / candidate
            break

    common = dict(
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    )
    if val_dir:
        train = tf.keras.utils.image_dataset_from_directory(train_dir, shuffle=True, seed=42, **common)
        val = tf.keras.utils.image_dataset_from_directory(val_dir, shuffle=False, **common)
        class_names = train.class_names
    else:
        train = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=val_split, subset="training", seed=42, shuffle=True, **common
        )
        val = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=val_split, subset="validation", seed=42, shuffle=True, **common
        )
        class_names = train.class_names

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomBrightness(0.18),  # lighting varies wildly in user photos
        tf.keras.layers.RandomContrast(0.15),
    ])
    train = train.map(lambda x, y: (augment(x, training=True), y)).prefetch(tf.data.AUTOTUNE)
    val = val.prefetch(tf.data.AUTOTUNE)
    return train, val, class_names


def build_model(num_classes: int, img_size: int):
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model, base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="dataset root directory")
    parser.add_argument("--out", default="models/freshness.keras")
    parser.add_argument("--epochs", type=int, default=8, help="head-only epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=6, help="full fine-tune epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        raise SystemExit(f"dataset directory not found: {data_dir}")

    train, val, class_names = build_generators(data_dir, args.img_size, args.batch_size, args.val_split)
    print(f"classes: {class_names}")

    model, base = build_model(len(class_names), args.img_size)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ]

    print("\n== phase 1: train the head with the backbone frozen ==")
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune_epochs > 0:
        print("\n== phase 2: unfreeze the top of the backbone and fine-tune ==")
        base.trainable = True
        # Keep BatchNorm frozen: fine-tuning it on a small dataset wrecks accuracy.
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        model.fit(train, validation_data=val, epochs=args.fine_tune_epochs, callbacks=callbacks)

    loss, accuracy, auc = model.evaluate(val, verbose=0)
    print(f"\nvalidation: accuracy {accuracy:.3f}, AUC {auc:.3f}, loss {loss:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    with open(out.parent / "freshness_classes.json", "w", encoding="utf-8") as fh:
        json.dump({"classes": class_names}, fh, indent=2)
    print(f"saved {out} and {out.parent / 'freshness_classes.json'}")

    if args.export_onnx:
        try:
            import tf2onnx

            spec = (tf.TensorSpec((None, args.img_size, args.img_size, 3), tf.float32, name="input"),)
            tf2onnx.convert.from_keras(model, input_signature=spec, output_path=str(out.with_suffix(".onnx")))
            print(f"exported {out.with_suffix('.onnx')}")
        except ImportError:
            print("tf2onnx not installed; skipped ONNX export (pip install tf2onnx).")


if __name__ == "__main__":
    main()
