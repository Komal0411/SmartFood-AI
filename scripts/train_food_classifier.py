"""Train a food-type classifier (which food is this?) with transfer learning.

The directory name of each class must match a key in data/ingredients.json, or the
app cannot look up nutrition and shelf life for it. The script tells you which
classes it could not map.

Expected layout:

    data/food_type/
        tomato/   *.jpg
        potato/   *.jpg
        spinach/  *.jpg
        ...

Datasets that fit this shape:
  * Kaggle "Fruits 360" - 90+ fruit classes, ~90k images (folder per fruit)
  * Kaggle "Food-101" - 101 dish classes, 101k images (folder per dish)
  * UEC Food-256 - 256 Japanese/Asian dish categories
  * Mendeley "FoodClass: Fruit, Vegetable, Meat, Fish" - 85,012 images, 21 subcategories
  * Hugging Face "Project-AgML/FruitVision_quality_classification" for quality, not type

Usage:
    python scripts/train_food_classifier.py --data data/food_type --epochs 8 --fine-tune-epochs 6

Outputs:
    models/food_classifier.keras
    models/food_classes.json      class order used at inference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMG_SIZE = 224


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="ImageFolder root: one subfolder per class")
    parser.add_argument("--out", default="models/food_classifier.keras")
    parser.add_argument("--ingredients", default="data/ingredients.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        raise SystemExit(f"dataset directory not found: {data_dir}")

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    common = dict(
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        preprocessing_function=preprocess,
    )
    train = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=args.val_split, subset="training", seed=42, shuffle=True, **common
    )
    val = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=args.val_split, subset="validation", seed=42, shuffle=True, **common
    )
    class_names = train.class_names
    print(f"{len(class_names)} classes")

    # Sanity check against the app's ingredient table.
    ingredients_file = Path(args.ingredients)
    if ingredients_file.exists():
        with open(ingredients_file, "r", encoding="utf-8") as fh:
            known = set(json.load(fh)["ingredients"].keys())
        unmapped = [c for c in class_names if c not in known]
        if unmapped:
            print(
                "WARNING: these class folders are not ingredient keys, so the app will not find "
                f"nutrition or shelf life for them: {unmapped}"
            )
            print("Rename the folders, or add matching entries to data/ingredients.json.")

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.15),
    ])
    train = train.map(lambda x, y: (augment(x, training=True), y)).prefetch(tf.data.AUTOTUNE)
    val = val.prefetch(tf.data.AUTOTUNE)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(args.img_size, args.img_size, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(args.img_size, args.img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ]

    print("\n== phase 1: frozen backbone ==")
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune_epochs > 0:
        print("\n== phase 2: fine-tune top of the backbone ==")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")],
        )
        model.fit(train, validation_data=val, epochs=args.fine_tune_epochs, callbacks=callbacks)

    metrics = model.evaluate(val, verbose=0, return_dict=True)
    print("\nvalidation:", {k: round(float(v), 4) for k, v in metrics.items()})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    with open(out.parent / "food_classes.json", "w", encoding="utf-8") as fh:
        json.dump({"classes": class_names}, fh, indent=2)
    print(f"saved {out} and {out.parent / 'food_classes.json'}")

    if args.export_onnx:
        try:
            import tf2onnx

            spec = (tf.TensorSpec((None, args.img_size, args.img_size, 3), tf.float32, name="input"),)
            tf2onnx.convert.from_keras(model, input_signature=spec, output_path=str(out.with_suffix(".onnx")))
            print(f"exported {out.with_suffix('.onnx')}")
        except ImportError:
            print("tf2onnx not installed; skipped ONNX export.")


if __name__ == "__main__":
    main()
