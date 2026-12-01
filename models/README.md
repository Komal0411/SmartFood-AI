# Trained weights go here

The app runs without anything in this directory. Drop files in and they are
picked up automatically on the next start; `GET /api/health` tells you what is live.

## Freshness model (fresh vs spoiled)

```
models/freshness.onnx            or  models/freshness.keras
models/freshness_classes.json        {"classes": ["fresh", "rotten"]}
```

Trained with `scripts/train_freshness_model.py`. When present, its probability is
blended 65/35 with the handcrafted CV score.

## Food-type model (which food is this)

```
models/food_classifier.onnx      or  models/food_classifier.keras
models/food_classes.json             {"classes": ["tomato", "potato", "spinach", ...]}
```

Trained with `scripts/train_food_classifier.py`. Class names must match keys in
`data/ingredients.json`, otherwise nutrition and shelf life cannot be looked up.

## Format note

`.onnx` is preferred at serving time: onnxruntime starts in milliseconds and does
not drag a 500 MB TensorFlow install into the container. Convert with
`scripts/export_to_onnx.py`.
