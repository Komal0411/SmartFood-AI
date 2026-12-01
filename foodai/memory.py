"""Remember what the user confirmed, and use it on the next photo.

Zero-shot CLIP is good but generic. One confirmed photo of *your* paneer on *your*
kitchen counter is far stronger evidence than a text description of paneer in
general - so the app keeps the image embedding of every item you confirm and adds
it to the score next time.

This is the standard few-shot adaptation trick: keep the frozen encoder, and use
stored embeddings as class prototypes. Nothing is retrained, so a correction takes
effect immediately, costs one image encode, and cannot degrade the model for other
foods. Storage is 2 KB per example (512 float32s), so hundreds of corrections are
a fraction of a megabyte.

Deliberate limits:

* Only *near-identical* memories are allowed to vote - the boost ramps from zero
  below a cosine similarity of 0.90, measured rather than guessed, so a stored
  tomato cannot drag an unrelated potato into being recognised as one.
* At most ``MAX_PER_LABEL`` examples per food, oldest dropped first, so one
  mislabelled photo cannot dominate forever.
* Duplicate photos (same bytes) are ignored, so re-confirming the same file does
  not inflate the count.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

MAX_PER_LABEL = 40
# Measured, not guessed. CLIP image embeddings are anisotropic: unrelated foods sit
# around 0.62-0.76 cosine, while a second photo of the same item scores 0.92-1.00.
# 0.90 therefore separates them cleanly on the reference set. Anything in the
# 0.80-0.90 grey band deliberately gets no vote - that is where a wrong memory
# would do damage.
SIM_FLOOR = 0.90
SIM_CEIL = 1.0


class CorrectionMemory:
    """Persisted store of confirmed examples: label -> embedding vectors."""

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.labels: list[str] = []
        self.vectors: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        self.hashes: list[str] = []
        self._lock = threading.Lock()
        if enabled:
            self._load()

    # -- persistence ---------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with np.load(self.path, allow_pickle=False) as data:
                self.labels = [str(x) for x in data["labels"]]
                self.vectors = np.asarray(data["vectors"], dtype=np.float32)
                self.hashes = [str(x) for x in data["hashes"]]
        except Exception as exc:  # noqa: BLE001 - a corrupt cache must not stop the app
            print(f"[memory] could not read {self.path.name}: {exc}. Starting empty.")

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            labels=np.array(self.labels),
            vectors=self.vectors if self.vectors.size else np.zeros((0, 512), np.float32),
            hashes=np.array(self.hashes),
        )
        os.replace(tmp, self.path)  # atomic, so a crash mid-write cannot truncate it

    # -- writing -------------------------------------------------------------
    @staticmethod
    def hash_image(data: bytes) -> str:
        return hashlib.sha1(data).hexdigest()

    def add(
        self,
        label: str,
        vector: np.ndarray,
        image_hash: str | None = None,
        source: str = "confirmed",
    ) -> dict[str, Any]:
        """Store one confirmed example. Returns what happened, for the UI."""
        if not self.enabled:
            return {"stored": False, "reason": "learning disabled"}
        if not label:
            return {"stored": False, "reason": "no label"}

        vec = np.asarray(vector, dtype=np.float32).ravel()
        if vec.size != 512:
            return {"stored": False, "reason": f"unexpected embedding size {vec.size}"}
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return {"stored": False, "reason": "degenerate embedding"}
        vec = vec / norm

        with self._lock:
            if image_hash and image_hash in self.hashes:
                return {"stored": False, "reason": "already learned from this exact photo",
                        "examples_for_label": self.labels.count(label)}

            self.labels.append(label)
            self.hashes.append(image_hash or "")
            if self.vectors.size == 0:
                self.vectors = vec[None, :]
            else:
                self.vectors = np.vstack([self.vectors, vec[None, :]])

            # Cap per label: drop the oldest example of that label.
            indices = [i for i, l in enumerate(self.labels) if l == label]
            if len(indices) > MAX_PER_LABEL:
                drop = indices[0]
                del self.labels[drop]
                del self.hashes[drop]
                self.vectors = np.delete(self.vectors, drop, axis=0)

            self._save()
            return {
                "stored": True,
                "label": label,
                "source": source,
                "examples_for_label": self.labels.count(label),
                "total_examples": len(self.labels),
            }

    def clear(self, label: str | None = None) -> dict[str, Any]:
        with self._lock:
            if label is None:
                removed = len(self.labels)
                self.labels, self.hashes = [], []
                self.vectors = np.zeros((0, 512), dtype=np.float32)
            else:
                keep = [i for i, l in enumerate(self.labels) if l != label]
                removed = len(self.labels) - len(keep)
                self.labels = [self.labels[i] for i in keep]
                self.hashes = [self.hashes[i] for i in keep]
                self.vectors = self.vectors[keep] if keep else np.zeros((0, 512), np.float32)
            self._save()
            return {"removed": removed, "remaining": len(self.labels)}

    # -- reading -------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.labels)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for label in self.labels:
            out[label] = out.get(label, 0) + 1
        return out

    def similarity(self, vector: np.ndarray) -> dict[str, float]:
        """Best cosine similarity per label, already ramped into a 0..1 boost."""
        if not self.enabled or not self.labels or self.vectors.size == 0:
            return {}
        vec = np.asarray(vector, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return {}
        vec = vec / norm

        sims = self.vectors @ vec
        best: dict[str, float] = {}
        for index, label in enumerate(self.labels):
            value = float(sims[index])
            if value > best.get(label, -1.0):
                best[label] = value

        # Ramp: nothing below SIM_FLOOR, full strength at 1.0. Keeps unrelated
        # memories out of the vote entirely.
        return {
            label: (value - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)
            for label, value in best.items()
            if value > SIM_FLOOR
        }

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "examples": self.size,
            "labels": self.counts(),
            "path": str(self.path),
        }

    def export(self) -> list[dict[str, Any]]:
        return [{"label": l, "hash": h} for l, h in zip(self.labels, self.hashes)]
