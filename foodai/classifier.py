"""Food identification.

Two paths, in order of preference:

1. A trained CNN exported to ``models/food_classifier.onnx`` (or ``.keras``).
   Train one with ``scripts/train_food_classifier.py``. This is the accurate path,
   and the only one that will ever handle mixed dishes.
2. A handcrafted scorer that needs no weights and no downloads. It compares four
   things against the priors in ``data/visual_profiles.json``:

     colour    mean hue / saturation / brightness, with per-class brightness and
               saturation ceilings so a bright red apple cannot match a prawn;
     texture   roughness and local contrast against the class's texture hint
               (smooth, grainy, crumbly, leafy, ...);
     shape     circularity, solidity, extent and aspect ratio, but only for the
               foods where shape is actually diagnostic (an egg is oval, a slab of
               paneer is a slab, a carrot is a stick);
     voting    when the photo holds several items, each is scored separately and
               the scores are combined by area, instead of averaging a red apple
               and a green apple into one colour that matches nothing.

Be honest about this path. It is a candidate generator, not an oracle: on a mixed
dish or an unusual photo it will be wrong, which is why every result carries a
confidence, an ``ambiguous`` flag, the runner-up list, and a one-click override in
the UI. Run ``scripts/evaluate_classifier.py`` on real photos to see where it stands.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .clip_classifier import ClipZeroShot
from .features import extract_features
from .store import DataStore

PRODUCE_CLASSES = {
    "leafy", "berry", "soft_fruit", "hard_produce", "root", "mushroom",
}

CNN_INPUT = 224

# Expected texture statistics per ``texture`` hint in visual_profiles.json.
# Ranges come from measuring real photographs, not from theory.
TEXTURE_BANDS: dict[str, dict[str, tuple[float, float]]] = {
    "smooth":  {"roughness": (0.015, 0.13), "local_std": (0.004, 0.060)},
    "glossy":  {"roughness": (0.020, 0.14), "gloss_ratio": (0.030, 1.00)},
    "dimpled": {"roughness": (0.060, 0.22)},
    "grainy":  {"roughness": (0.120, 0.40)},
    "ridged":  {"roughness": (0.100, 0.40)},
    "leafy":   {"roughness": (0.080, 0.45), "solidity": (0.25, 0.90)},
    "crumbly": {"roughness": (0.080, 0.42), "local_std": (0.040, 0.30)},
    "fibrous": {"roughness": (0.060, 0.35)},
    "papery":  {"roughness": (0.040, 0.30)},
    "porous":  {"roughness": (0.100, 0.45)},
    "powdery": {"roughness": (0.030, 0.26)},
    "flaky":   {"roughness": (0.060, 0.35)},
    "knobbly": {"roughness": (0.080, 0.40), "solidity": (0.35, 0.92)},
    "seeded":  {"roughness": (0.050, 0.28)},
}

SOFT_WIDTH = {"roughness": 0.05, "local_std": 0.03, "solidity": 0.15, "gloss_ratio": 0.10}

# Shape priors, only where geometry really does separate the classes.
SHAPE_PRIORS: dict[str, dict[str, tuple[float, float]]] = {
    "egg":         {"circularity": (0.72, 1.00), "solidity": (0.90, 1.00), "aspect": (0.55, 1.45)},
    "paneer":      {"extent": (0.62, 1.00), "circularity": (0.30, 0.86)},
    "tofu":        {"extent": (0.60, 1.00), "circularity": (0.30, 0.86)},
    "cheese":      {"extent": (0.55, 1.00)},
    "apple":       {"circularity": (0.78, 1.00), "solidity": (0.90, 1.00), "aspect": (0.78, 1.28)},
    "strawberry":  {"aspect": (0.55, 1.05), "solidity": (0.72, 0.96), "circularity": (0.50, 0.90)},
    "orange":      {"circularity": (0.80, 1.00), "aspect": (0.82, 1.22)},
    "tomato":      {"circularity": (0.70, 1.00)},
    "lemon":       {"circularity": (0.55, 0.92)},
    "potato":      {"circularity": (0.52, 0.95)},
    "brinjal":     {"aspect": (0.40, 1.10)},
    "banana":      {"aspect": (0.18, 0.70)},
    "carrot":      {"aspect": (0.15, 0.60)},
    "cucumber":    {"aspect": (0.18, 0.65)},
    "bottle_gourd": {"aspect": (0.28, 0.78)},
    "okra":        {"aspect": (0.12, 0.55)},
    "cauliflower": {"circularity": (0.35, 0.86)},
    "broccoli":    {"circularity": (0.28, 0.86)},
    "spinach":     {"circularity": (0.18, 0.76)},
}

SHORTLIST_SIZE = 8


def _band(value: float, bounds: tuple[float, float], soft: float) -> float:
    """1.0 inside the expected band, decaying smoothly outside it."""
    lo, hi = bounds
    if lo <= value <= hi:
        return 1.0
    distance = (lo - value) if value < lo else (value - hi)
    return float(math.exp(-0.5 * (distance / max(soft, 1e-6)) ** 2))


class FoodIdentifier:
    def __init__(
        self,
        store: DataStore,
        model_path: str | Path | None = None,
        clip: ClipZeroShot | None = None,
    ) -> None:
        self.store = store
        self.clip = clip
        self.model_path = Path(model_path) if model_path else None
        self.method = "colour-texture-shape heuristic"
        self.classes: list[str] = []
        self._session = None
        self._keras_model = None
        self._input_name = None
        if self.model_path and self.model_path.exists():
            self._load_cnn(self.model_path)

    # -- model loading -------------------------------------------------------
    def _load_cnn(self, path: Path) -> None:
        classes_file = path.parent / "food_classes.json"
        if classes_file.exists():
            with open(classes_file, "r", encoding="utf-8") as fh:
                self.classes = json.load(fh)["classes"]
        else:
            print(f"[classifier] {classes_file.name} missing; CNN path disabled.")
            return

        try:
            if path.suffix == ".onnx":
                import onnxruntime as ort  # optional dependency

                self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self.method = "cnn-onnx"
            elif path.suffix in {".keras", ".h5"}:
                import tensorflow as tf  # optional dependency

                self._keras_model = tf.keras.models.load_model(str(path))
                self.method = "cnn-keras"
            else:
                print(f"[classifier] unsupported model format: {path.suffix}")
        except Exception as exc:  # noqa: BLE001 - a missing optional dep must not crash the app
            print(f"[classifier] could not load {path.name}: {exc}. Falling back to heuristics.")

    @property
    def active_backend(self) -> str:
        """Which engine will actually answer: trained CNN, CLIP, or the heuristic."""
        if self._session is not None or self._keras_model is not None:
            return self.method
        if self.clip is not None and self.clip.available:
            head = getattr(self.clip, "head", None)
            if head is not None and getattr(head, "available", False):
                return f"clip + trained head ({len(head.classes)} classes)"
            return f"clip-zero-shot ({self.clip.model_name})"
        return "colour-texture-shape heuristic"

    # -- public API ----------------------------------------------------------
    def identify(
        self,
        bgr: np.ndarray,
        mask: np.ndarray,
        components: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        # Best first: a model trained on your own classes, then zero-shot CLIP,
        # then the handcrafted scorer as the always-available floor.
        if self._session is not None or self._keras_model is not None:
            try:
                return self._identify_cnn(bgr)
            except Exception as exc:  # noqa: BLE001
                print(f"[classifier] CNN inference failed ({exc}); trying CLIP.")

        if self.clip is not None and self.clip.available:
            result = self._identify_clip(bgr, mask, components)
            if result is not None:
                return result

        return self._identify_heuristic(bgr, mask, components)

    # -- CLIP zero-shot path -------------------------------------------------
    def _identify_clip(
        self,
        bgr: np.ndarray,
        mask: np.ndarray,
        components: list[np.ndarray] | None = None,
    ) -> dict[str, Any] | None:
        candidates = self.clip.classify(bgr, mask, top_k=4)
        if not candidates:
            return None

        best = self._describe(candidates[0]["key"], candidates[0]["confidence"])
        best["alternatives"] = [
            self._describe(c["key"], c["confidence"]) for c in candidates[1:]
        ]
        head = getattr(self.clip, "head", None)
        if head is not None and getattr(head, "available", False):
            best["method"] = f"clip+trained-head ({len(head.classes)} classes)"
        else:
            best["method"] = f"clip-zero-shot ({self.clip.model_name})"
        best["prompt"] = candidates[0]["prompt"]
        best["memory_examples"] = int(candidates[0].get("memory_examples", 0))
        best["memory_similarity"] = round(float(candidates[0].get("memory_similarity", 0.0)), 3)
        # "supported" means a stored example of this exact food is close enough to
        # have boosted the score; "known" just means you have confirmed this food
        # before. Both are reasons to stop asking.
        best["memory_supported"] = bool(candidates[0].get("memory_similarity", 0.0) > 0)
        best["known_food"] = best["memory_examples"] > 0
        best["ranked_by_memory"] = bool(candidates[0].get("ranked_by_memory", False))

        first = candidates[0]["confidence"]
        second = candidates[1]["confidence"] if len(candidates) > 1 else 0.0
        margin = first - second
        # A remembered example of this exact food is the strongest evidence we
        # have, so it also loosens the "are you sure?" threshold.
        threshold = 0.03 if best["known_food"] else 0.05
        best["ambiguous"] = margin < threshold
        # Uncalibrated by nature: a wrong zero-shot answer can score 0.40. Asking
        # once for anything under 0.35 turns that guess into permanent knowledge,
        # which is the whole point of the memory - and it stops the nagging after
        # the first correction.
        best["low_confidence"] = first < 0.35
        best["items_detected"] = len([m for m in (components or []) if m.sum() > 200]) or 1
        best["confidence_note"] = self._clip_note(
            first, best["ambiguous"], best["memory_examples"], best["ranked_by_memory"]
        )
        return best

    @staticmethod
    def _clip_note(confidence: float, ambiguous: bool, memory_examples: int = 0,
                   ranked_by_memory: bool = False) -> str:
        if ranked_by_memory and memory_examples:
            return (f"Your own confirmed example of this food is a closer match than the "
                    f"language model's best guess, so it won on {memory_examples} stored "
                    "example(s).")
        if memory_examples:
            return (f"Recognised with help from {memory_examples} example(s) you confirmed "
                    "earlier, so this is your own food rather than a generic description.")
        if ambiguous:
            return ("Two candidates scored almost the same. Pick the right one below and "
                    "everything is recalculated.")
        if confidence >= 0.30:
            return "Confident match from a pretrained vision-language model."
        if confidence >= 0.20:
            return "Reasonable match. Correct it below if it looks wrong."
        return ("Weak match. This photo may be unclear, mixed, or a food the label set "
                "does not describe well - confirm the item below.")

    def describe_choice(self, key: str, confidence: float = 1.0) -> dict[str, Any]:
        return self._describe(key, confidence)

    def describe_key(self, key: str, confidence: float = 1.0) -> dict[str, Any]:
        """Build the same result shape for a user-supplied identification."""
        return self._describe(key, confidence)

    # -- CNN path ------------------------------------------------------------
    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (CNN_INPUT, CNN_INPUT), interpolation=cv2.INTER_AREA)
        return np.expand_dims(rgb.astype(np.float32) / 127.5 - 1.0, axis=0)

    def _identify_cnn(self, bgr: np.ndarray) -> dict[str, Any]:
        batch = self._preprocess(bgr)
        if self._session is not None:
            probs = self._session.run(None, {self._input_name: batch})[0][0]
        else:
            probs = np.asarray(self._keras_model.predict(batch, verbose=0))[0]

        probs = np.asarray(probs, dtype=np.float64).ravel()
        if probs.size != len(self.classes):
            raise ValueError(
                f"model returned {probs.size} scores but food_classes.json lists {len(self.classes)}"
            )
        if probs.max() > 1.0 or probs.min() < 0.0:
            probs = np.exp(probs - probs.max())
            probs = probs / probs.sum()

        order = np.argsort(probs)[::-1]
        top = self._describe(self.classes[order[0]], float(probs[order[0]]))
        top["alternatives"] = [self._describe(self.classes[i], float(probs[i])) for i in order[1:4]]
        top["method"] = self.method
        top["ambiguous"] = bool(len(order) > 1 and probs[order[0]] - probs[order[1]] < 0.10)
        top["low_confidence"] = top["confidence"] < 0.45
        return top

    # -- heuristic path ------------------------------------------------------
    def _identify_heuristic(
        self,
        bgr: np.ndarray,
        mask: np.ndarray,
        components: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        masks = [m for m in (components or []) if m.sum() > 200]
        if len(masks) < 2:
            masks = [mask]
            item_count = 1
        else:
            item_count = len(masks)

        totals: dict[str, float] = {}
        weight_sum = 0.0
        for item_mask in masks:
            area = float(item_mask.sum())
            scores = self._score_all(bgr, item_mask)
            for key, value in scores.items():
                totals[key] = totals.get(key, 0.0) + area * value
            weight_sum += area

        scores = {k: v / max(weight_sum, 1e-6) for k, v in totals.items()}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:4]
        raw = np.array([s for _, s in ranked], dtype=np.float64)
        # Sharpening temperature: raw scores cluster near 1, so stretch the gaps.
        weights = np.exp((raw - raw.max()) / 0.05)
        probs = weights / weights.sum()

        best_key = ranked[0][0]
        result = self._describe(best_key, float(probs[0]))
        result["alternatives"] = [
            self._describe(k, float(p)) for p, (k, _score) in zip(probs[1:], ranked[1:])
        ]
        result["method"] = self.method
        result["ambiguous"] = bool(len(probs) > 1 and probs[0] - probs[1] < 0.12)
        result["low_confidence"] = bool(probs[0] < 0.45)
        result["items_detected"] = item_count
        result["confidence_note"] = self._confidence_note(float(probs[0]), result["ambiguous"])
        return result

    @staticmethod
    def _confidence_note(confidence: float, ambiguous: bool) -> str:
        if confidence >= 0.65 and not ambiguous:
            return "Confident match on colour, texture and shape."
        if confidence >= 0.45:
            return ("Plausible match, but the runner-up is close. Check the alternatives "
                    "or correct it below.")
        return ("Low confidence. This heuristic cannot reliably tell similar-looking foods "
                "apart - confirm the item below and the freshness score and recipes will use it.")

    def _score_all(self, bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        """Score every candidate class against one item region.

        Two stages, because the two kinds of evidence behave differently:

        * **Shortlist** on colour and texture. These are available for every class,
          so the comparison is fair. Hue matching is deliberately sharp (sigma is
          a fraction of the stated tolerance) and wide-tolerance classes are
          discounted, otherwise 61 overlapping profiles all score ~0.99 and the
          ranking is noise.
        * **Adjudicate** the shortlist with shape, as a multiplier rather than an
          additive term. A missing shape prior is neutral (0.6), not a free pass -
          that asymmetry is what let classes with no prior win everything.
        """
        feats = extract_features(bgr, mask)
        hue = feats["mean_hue_deg"]
        sat = feats["mean_sat"]
        val = feats["mean_val"]

        shortlist: dict[str, float] = {}
        for key, profile in self.store.visual_profiles.items():
            if key not in self.store.ingredients:
                continue

            targets = profile["hue_deg"]
            targets = targets if isinstance(targets, list) else [targets]
            tol = max(float(profile["hue_tol"]), 1.0)
            sigma = max(6.0, tol / 1.6)
            hue_score = max(
                float(np.exp(-0.5 * (_hue_delta(hue, float(t)) / sigma) ** 2)) for t in targets
            )
            # Discount classes whose colour is simply not diagnostic (an apple can
            # be red, yellow or green; turmeric is always the same yellow).
            hue_score *= 60.0 / (60.0 + tol)

            sat_score = _ceiling_score(sat, float(profile["sat_min"]), profile.get("sat_max"), 0.12)
            val_score = _ceiling_score(val, float(profile["val_min"]), profile.get("val_max"), 0.12)
            colour = 0.62 * hue_score + 0.20 * sat_score + 0.18 * val_score

            band_set = TEXTURE_BANDS.get(profile.get("texture", ""))
            texture = 0.5
            if band_set:
                sub = [_band(feats[name], bounds, SOFT_WIDTH.get(name, 0.05))
                       for name, bounds in band_set.items() if name in feats]
                if sub:
                    texture = float(np.mean(sub))

            shortlist[key] = 0.80 * colour + 0.20 * texture

        top = sorted(shortlist.items(), key=lambda kv: kv[1], reverse=True)[:SHORTLIST_SIZE]
        scores: dict[str, float] = {}
        for key, base in top:
            priors = SHAPE_PRIORS.get(key)
            if priors:
                sub = [_band(feats[name], bounds, 0.12)
                       for name, bounds in priors.items() if name in feats]
                shape = float(np.mean(sub)) if sub else 0.6
            else:
                shape = 0.6  # neutral: shape is not diagnostic for this food
            scores[key] = base * (0.70 + 0.30 * shape)
        return scores

    def _describe(self, key: str, confidence: float) -> dict[str, Any]:
        row = self.store.ingredient(key) or {}
        perish = row.get("perish_class", "hard_produce")
        return {
            "key": key,
            "name": row.get("name", key.replace("_", " ").title()),
            "confidence": round(float(confidence), 3),
            "perish_class": perish,
            "perish_class_label": self.store.perish_class(perish).get("label", perish),
            "is_produce": perish in PRODUCE_CLASSES,
            "nutrition_per_100g": row.get("nutrition_per_100g", {}),
            "shelf_life_days": row.get("shelf_life_days"),
            "notes": row.get("notes", ""),
        }


def _ceiling_score(value: float, floor: float, ceiling: float | None, soft: float) -> float:
    """1.0 when ``value`` is at or above ``floor`` and not above ``ceiling``."""
    score = 1.0 if value >= floor else float(math.exp(-0.5 * ((floor - value) / soft) ** 2))
    if ceiling is not None and value > float(ceiling):
        score *= float(math.exp(-0.5 * ((value - float(ceiling)) / soft) ** 2))
    return score


def _hue_delta(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return float(min(d, 360.0 - d))
