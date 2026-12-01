"""CLIP zero-shot food identification.

Why CLIP rather than YOLO or an ImageNet classifier: YOLO's classification heads
are trained on ImageNet's 1000 classes, which contain no paneer, no toor dal, no
raw mutton - so for a project built around an Indian kitchen they simply cannot
express the answers. CLIP is trained on image-text pairs, so the label set is
whatever you write down. That means it covers all 62 ingredients here, including
the ones no public classifier has a class for.

How it runs: a quantised ONNX CLIP vision encoder (89 MB) plus precomputed text
embeddings shipped as a 130 KB .npz. Runtime needs only onnxruntime - no PyTorch,
no transformers, about 200 MB resident instead of 1.2 GB, which matters on a
2 GB box where the full float32 model cannot even load.

Text embeddings are built offline by scripts/build_clip_embeddings.py from
data/clip_prompts.json. Re-run it whenever you change the ingredient list.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_SIZE = 224
# CLIP's own temperature (logit_scale = exp(4.6052)); used to turn cosine
# similarities into probabilities.
LOGIT_SCALE = 100.0
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

VISION_FILE = "vision_model_quantized.onnx"
EMBEDS_FILE = "text_embeds.npz"
# How much a remembered example can shift the ranking. The memory score is already
# ramped to 0..1 (see foodai/memory.py), so this is the maximum added similarity.
MEMORY_WEIGHT = 0.60



class ClipZeroShot:
    def __init__(
        self,
        model_dir: str | Path,
        enabled: bool = True,
        use_mask_crop: bool = False,
        memory: Any = None,
        head: Any = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.memory = memory
        # A trained linear head, if present, replaces the text-similarity ranking.
        self.head = head
        # Cropping to the segmented food sounds right but measured worse (6/7 vs 7/7
        # on the reference set): CLIP uses surrounding context - a mat, a pan, a
        # board - as evidence, and a tight crop of a white block looks like tofu.
        self.use_mask_crop = use_mask_crop
        self.keys: list[str] = []
        self.prompts: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.model_name = "unknown"
        self._session = None
        if enabled:
            self._load()

    @property
    def available(self) -> bool:
        return self._session is not None and self.embeddings is not None

    def _load(self) -> None:
        vision_path = self.model_dir / VISION_FILE
        embeds_path = self.model_dir / EMBEDS_FILE

        if not embeds_path.exists():
            print(f"[clip] {embeds_path} missing - run scripts/build_clip_embeddings.py")
            return
        if not vision_path.exists():
            print(f"[clip] {vision_path} missing - run scripts/setup_clip.py")
            return

        try:
            data = np.load(embeds_path, allow_pickle=True)
            self.keys = [str(k) for k in data["keys"]]
            self.prompts = [str(p) for p in data["prompts"]]
            self.embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            self.model_name = str(data["model"]) if "model" in data else "clip"
        except Exception as exc:  # noqa: BLE001
            print(f"[clip] could not read {embeds_path.name}: {exc}")
            return

        try:
            import onnxruntime as ort  # optional dependency

            options = ort.SessionOptions()
            # Keep memory flat and predictable; the arena otherwise over-allocates
            # on small machines and can fail a 9 MB request while holding GBs.
            options.enable_cpu_mem_arena = False
            options.intra_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(vision_path), options, providers=["CPUExecutionProvider"]
            )
            print(f"[clip] loaded {self.model_name} ({len(self.keys)} labels)")
        except Exception as exc:  # noqa: BLE001
            print(f"[clip] could not load {vision_path.name}: {exc}")
            self._session = None

    # -- preprocessing -------------------------------------------------------
    @staticmethod
    def _crop_to_subject(bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Trim to the food region so the background does not vote.

        A plate, a bamboo mat or a pan contributes a lot of pixels; cropping to the
        segmented food makes the encoder look at the food itself.
        """
        if mask is None or mask.sum() < 500:
            return bgr
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y0, y1 = np.where(rows)[0][[0, -1]]
        x0, x1 = np.where(cols)[0][[0, -1]]
        h, w = bgr.shape[:2]
        margin_y = int((y1 - y0) * 0.08)
        margin_x = int((x1 - x0) * 0.08)
        y0, y1 = max(0, y0 - margin_y), min(h, y1 + margin_y + 1)
        x0, x1 = max(0, x0 - margin_x), min(w, x1 + margin_x + 1)
        if (y1 - y0) * (x1 - x0) < 0.04 * h * w:
            return bgr
        return bgr[y0:y1, x0:x1]

    @staticmethod
    def _preprocess(bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = IMAGE_SIZE / min(h, w)
        resized = cv2.resize(
            rgb,
            (max(IMAGE_SIZE, int(round(w * scale))), max(IMAGE_SIZE, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        h2, w2 = resized.shape[:2]
        top = (h2 - IMAGE_SIZE) // 2
        left = (w2 - IMAGE_SIZE) // 2
        crop = resized[top:top + IMAGE_SIZE, left:left + IMAGE_SIZE].astype(np.float32) / 255.0
        crop = (crop - CLIP_MEAN) / CLIP_STD
        return crop.transpose(2, 0, 1)[None].astype(np.float32)

    # -- inference -----------------------------------------------------------
    def embed_image(self, bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | None:
        """The 512-d image embedding. Also what gets stored when a user confirms."""
        if not self.available:
            return None
        try:
            subject = self._crop_to_subject(bgr, mask) if self.use_mask_crop else bgr
            vector = self._session.run(None, {"pixel_values": self._preprocess(subject)})[0][0]
            return vector / (np.linalg.norm(vector) + 1e-8)
        except Exception as exc:  # noqa: BLE001
            print(f"[clip] embedding failed: {exc}")
            return None

    def classify(
        self,
        bgr: np.ndarray,
        mask: np.ndarray | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]] | None:
        """Return the top-k ingredients with probabilities, or None if unavailable."""
        if not self.available:
            return None
        try:
            image_embed = self.embed_image(bgr, mask)
            if image_embed is None:
                return None

            # ---- trained head: a learned boundary beats a text description ----
            if self.head is not None and getattr(self.head, "available", False):
                return self._classify_with_head(image_embed)

            text_similarities = self.embeddings @ image_embed

            # Remembered confirmations add to the text evidence rather than
            # replacing it, so a single confirmed photo nudges the ranking without
            # being able to overrule the language model on an unrelated image.
            memory_boost = {}
            if self.memory is not None and getattr(self.memory, "enabled", False):
                memory_boost = self.memory.similarity(image_embed)

            similarities = text_similarities.copy()
            if memory_boost:
                similarities = similarities + np.array(
                    [MEMORY_WEIGHT * memory_boost.get(k, 0.0) for k in self.keys],
                    dtype=np.float32,
                )

            # Rank on the combined evidence, but report the *language model's* own
            # probability. Mixing the boost into the softmax saturates it at 1.00
            # from a single example, which overstates certainty; keeping the two
            # numbers separate means "the model thought 0.30, your own example
            # settled it" is visible rather than hidden.
            text_logits = text_similarities * LOGIT_SCALE
            text_logits -= text_logits.max()
            text_probabilities = np.exp(text_logits)
            text_probabilities /= text_probabilities.sum()

            counts = self.memory.counts() if self.memory is not None else {}
            order = np.argsort(-similarities)[:top_k]
            text_order = np.argsort(-text_similarities)[:top_k]
            return [
                {
                    "key": self.keys[i],
                    "prompt": self.prompts[i],
                    "confidence": float(text_probabilities[i]),
                    "similarity": float(text_similarities[i]),
                    "memory_similarity": round(float(memory_boost.get(self.keys[i], 0.0)), 3),
                    "memory_examples": int(counts.get(self.keys[i], 0)),
                    "ranked_by_memory": bool(i != text_order[0]),
                }
                for i in order
            ]
        except Exception as exc:  # noqa: BLE001
            print(f"[clip] inference failed: {exc}")
            return None

    def _classify_with_head(self, image_embed: np.ndarray, top_k: int = 4) -> list[dict[str, Any]]:
        classes = self.head.classes
        probabilities = self.head.probabilities(image_embed)
        counts = self.memory.counts() if self.memory is not None else {}

        boost = np.zeros(len(classes), dtype=np.float32)
        if self.memory is not None and getattr(self.memory, "enabled", False):
            memory_map = self.memory.similarity(image_embed)
            if memory_map:
                boost = np.array([MEMORY_WEIGHT * memory_map.get(c, 0.0) for c in classes],
                                 dtype=np.float32)

        combined = probabilities + boost
        order = np.argsort(-combined)[:top_k]
        best_by_model = int(np.argmax(probabilities))
        return [
            {
                "key": classes[i],
                "prompt": "",
                "confidence": float(probabilities[i]),
                "similarity": float(probabilities[i]),
                "memory_similarity": round(float(boost[i] / MEMORY_WEIGHT), 3) if MEMORY_WEIGHT else 0.0,
                "memory_examples": int(counts.get(classes[i], 0)),
                "ranked_by_memory": bool(i != best_by_model),
            }
            for i in order
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "model": self.model_name,
            "labels": len(self.keys),
            "model_dir": str(self.model_dir),
            "mask_crop": self.use_mask_crop,
            "memory": self.memory.describe() if self.memory is not None else {"enabled": False},
            "head": self.head.describe() if self.head is not None else {"available": False},
        }


def load_prompt_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
