"""Optional trained freshness classifier (fresh vs spoiled).

Drop a model at ``models/freshness.onnx`` or ``models/freshness.keras`` plus a
``models/freshness_classes.json`` like ``{"classes": ["fresh", "rotten"]}`` and
this loader picks it up. Without it the app runs on the handcrafted CV scorer
alone, which is the intended default for a machine with no GPU and no weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

CNN_INPUT = 224


class FreshnessModel:
    def __init__(self, model_path: str | Path | None = None) -> None:
        self.path = Path(model_path) if model_path else None
        self.classes: list[str] = ["fresh", "rotten"]
        self.kind: str | None = None
        self._session = None
        self._model = None
        self._input_name = None
        if self.path and self.path.exists():
            self._load(self.path)

    @property
    def available(self) -> bool:
        return self._session is not None or self._model is not None

    def _load(self, path: Path) -> None:
        classes_file = path.parent / "freshness_classes.json"
        if classes_file.exists():
            with open(classes_file, "r", encoding="utf-8") as fh:
                self.classes = json.load(fh).get("classes", self.classes)
        try:
            if path.suffix == ".onnx":
                import onnxruntime as ort

                self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self.kind = "onnx"
            elif path.suffix in {".keras", ".h5"}:
                import tensorflow as tf

                self._model = tf.keras.models.load_model(str(path))
                self.kind = "keras"
            print(f"[freshness] loaded {path.name} ({self.kind})")
        except Exception as exc:  # noqa: BLE001
            print(f"[freshness] could not load {path.name}: {exc}. Using CV heuristics only.")

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (CNN_INPUT, CNN_INPUT), interpolation=cv2.INTER_AREA)
        return np.expand_dims(rgb.astype(np.float32) / 127.5 - 1.0, axis=0)

    def probability_fresh(self, bgr: np.ndarray) -> float | None:
        """Return P(fresh) in 0..1, or None if no model is loaded."""
        if not self.available:
            return None
        batch = self._preprocess(bgr)
        if self._session is not None:
            probs = np.asarray(self._session.run(None, {self._input_name: batch})[0][0])
        else:
            probs = np.asarray(self._model.predict(batch, verbose=0))[0]

        probs = probs.astype(np.float64).ravel()
        if probs.size == 1:  # single sigmoid output
            p = float(probs[0])
            return p if self.classes[0].lower().startswith("fresh") else 1.0 - p
        if probs.max() > 1.0 or probs.min() < 0.0:
            probs = np.exp(probs - probs.max())
            probs = probs / probs.sum()
        fresh_idx = next(
            (i for i, c in enumerate(self.classes) if "fresh" in c.lower() and "not" not in c.lower()),
            0,
        )
        return float(probs[fresh_idx])
