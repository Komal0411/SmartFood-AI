"""Linear classification head trained on CLIP embeddings.

Trained by ``scripts/build_food_head.py`` on the ibrahimdaud/raw-food-recognition
dataset: 55 produce classes, 87.2% top-1 on held-out images, against 65.9% for
zero-shot CLIP on the same images. The artefact is a 512 x 55 matrix plus a bias
vector - 53 KB - so it loads instantly and ships with the project.

It sits in front of the text-embedding classifier: same frozen image encoder, a
learned decision boundary instead of a text description. Memory from confirmed
corrections still applies on top.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class FoodHead:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.available = False
        self.classes: list[str] = []
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.val_accuracy: float | None = None
        self.source = ""
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with np.load(self.path, allow_pickle=True) as data:
                self.classes = [str(c) for c in data["classes"]]
                self.weights = np.asarray(data["weights"], dtype=np.float32)
                self.bias = np.asarray(data["bias"], dtype=np.float32)
                if "val_accuracy" in data:
                    self.val_accuracy = float(np.asarray(data["val_accuracy"]).ravel()[0])
                if "source" in data:
                    self.source = str(np.asarray(data["source"]).ravel()[0])
            self.available = self.weights is not None and self.weights.shape[1] == len(self.classes)
        except Exception as exc:  # noqa: BLE001 - a corrupt head must not stop the app
            print(f"[head] could not read {self.path.name}: {exc}")
            self.available = False

    def probabilities(self, embedding: np.ndarray) -> np.ndarray:
        """Softmax over the trained classes for one image embedding."""
        if not self.available:
            return np.zeros(0, dtype=np.float32)
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        logits = self.weights.T @ vec + self.bias
        logits -= logits.max()
        exp = np.exp(logits)
        return (exp / exp.sum()).astype(np.float32)

    def describe(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "classes": len(self.classes),
            "val_accuracy": self.val_accuracy,
            "source": self.source,
        }
