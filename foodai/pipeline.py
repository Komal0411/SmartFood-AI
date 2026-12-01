"""The one function the web layer calls: image bytes in, full analysis out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import nutrition as nut
from .classifier import FoodIdentifier
from .clip_classifier import ClipZeroShot
from .food_head import FoodHead
from .freshness import analyze as analyze_freshness, estimate_shelf_life
from .freshness_model import FreshnessModel
from .imageio import decode_image, downscale, segment_produce
from .memory import CorrectionMemory
from .recommender import RecipeBook
from .sensory import SensoryChecks
from .store import DataStore

DISCLAIMER = (
    "Screening aid only. Freshness is estimated from a single photograph and cannot detect "
    "odour, internal spoilage or bacterial contamination. Diet and nutrition figures are "
    "approximate reference values, not medical advice - check with a doctor or dietitian for "
    "any clinical condition."
)


@dataclass
class AnalyzeOptions:
    diet: str | None = None
    goal: str = "any"
    max_time: int | None = None
    difficulty: str | None = None
    exclude_allergens: list[str] = field(default_factory=list)
    extra_ingredients: list[str] = field(default_factory=list)
    # Confirmed identification supplied by the user. When set and resolvable the
    # classifier is skipped entirely - a person looking at the food beats any
    # handcrafted heuristic, and the freshness score depends on knowing the item.
    ingredient: str | None = None
    # Sensory answers: {check_id: option_index}. Identity answers decide the item;
    # freshness answers adjust the score. See foodai/sensory.py.
    answers: dict[str, int] = field(default_factory=dict)
    limit: int = 12
    reference_grams: float = 100.0


class FoodAnalyzer:
    def __init__(
        self,
        data_dir: str,
        food_model: str | None = None,
        freshness_model: str | None = None,
        clip_dir: str | None = None,
        classifier_backend: str = "auto",
        memory_path: str | None = None,
        learn_from_corrections: bool = True,
        head_path: str | None = None,
    ) -> None:
        self.store = DataStore(data_dir)
        self.memory = CorrectionMemory(
            memory_path or "models/learned/memory.npz",
            enabled=learn_from_corrections and classifier_backend in ("auto", "clip"),
        )
        self.head = FoodHead(head_path or "models/head/food_head.npz")
        self.clip = ClipZeroShot(
            clip_dir or "models/clip",
            enabled=classifier_backend in ("auto", "clip"),
            memory=self.memory,
            head=self.head if self.head.available else None,
        )
        self.identifier = FoodIdentifier(self.store, food_model, clip=self.clip)
        self.freshness_model = FreshnessModel(freshness_model)
        self.book = RecipeBook(self.store)
        self.sensory = SensoryChecks(data_dir)

    # -- capability report ---------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
        return {
            "food_identifier": self.identifier.active_backend,
            "clip": self.clip.describe(),
            "food_head": self.head.describe(),
            "memory": self.memory.describe(),
            "freshness_model": self.freshness_model.kind or "none (heuristic CV only)",
            "data": self.store.stats(),
        }

    # -- main entry point ----------------------------------------------------
    def analyze_bytes(self, data: bytes, options: AnalyzeOptions | None = None) -> dict[str, Any]:
        opts = options or AnalyzeOptions()

        bgr = downscale(decode_image(data))
        seg = segment_produce(bgr)
        mask = seg["mask"]

        confirmed = self.store.resolve(opts.ingredient) if opts.ingredient else None
        identification_source = "confirmed"

        # An answered identity question ("which dal is this?") settles the item
        # better than any classifier, so it takes precedence.
        if not confirmed:
            identity_key = self.sensory.resolve_identity(opts.answers)
            if identity_key and self.store.ingredient(identity_key):
                confirmed = identity_key
                identification_source = "sensory"

        if confirmed:
            detected = self.identifier.describe_key(confirmed, 1.0)
            detected.update({
                "method": "user-supplied" if identification_source == "confirmed" else "sensory-check",
                "ambiguous": False,
                "low_confidence": False,
                "alternatives": [],
                "items_detected": 1,
                "confidence_note": "Identification confirmed by you, so it is used as fact.",
            })
        else:
            detected = self.identifier.identify(bgr, mask, seg.get("components"))
            identification_source = "automatic"

        ingredient = self.store.ingredient(detected["key"])
        ref_hue = self.store.ref_hue(detected["key"])
        if detected["confidence"] < 0.25:
            # Too unsure to anchor colour drift on a reference hue.
            ingredient_for_weights = ingredient
            ref_hue = None
        else:
            ingredient_for_weights = ingredient

        model_prob = self.freshness_model.probability_fresh(bgr)
        fresh = analyze_freshness(
            bgr,
            mask,
            seg,
            ingredient=ingredient_for_weights,
            ref_hue_deg=ref_hue,
            model_probability=model_prob,
            class_confidence=detected["confidence"],
        )

        # -- sensory checks: what the photo cannot tell us --------------------
        sensory = self.sensory.apply(opts.answers, detected["key"], fresh)
        if sensory["answered"] or sensory["overridden_by_senses"]:
            fresh["score"] = sensory["score_after"]
            fresh["grade"] = sensory["grade"]
            fresh["verdict"] = sensory["verdict"]
            fresh["verdict_detail"] = sensory["verdict_detail"]
            fresh["verdict_level"] = sensory["verdict_level"]
            base_days = float((ingredient or {}).get("shelf_life_days", 7))
            fresh["remaining_shelf_life_days"] = estimate_shelf_life(sensory["score_after"], base_days)
            fresh["score_source"] = fresh["score_source"] + ", adjusted by your sensory answers"
            fresh["signals"] = [
                {
                    "name": f"Sensory check - {item['label']}",
                    "value": item["delta"],
                    "unit": "points",
                    "severity": item["level"] if item["level"] != "ok" else "none",
                    "message": f"You answered \"{item['answer']}\". {item['verdict']}",
                }
                for item in sensory["answered"]
            ] + [s for s in fresh["signals"] if s["severity"] == "none"]
        fresh["sensory"] = sensory

        # -- nutrition of the detected item ---------------------------------
        per_100g = (ingredient or {}).get("nutrition_per_100g", {})
        portion = nut.scale(per_100g, opts.reference_grams) if per_100g else {}
        nutrition_block = {
            "reference_portion_g": opts.reference_grams,
            "per_100g": per_100g,
            "per_reference_portion": portion,
            "readout": nut.assess(portion) if portion else {},
            "line": nut.format_line(portion) if portion else "",
        }

        # -- pantry and recipes ---------------------------------------------
        pantry: list[str] = [detected["key"]]
        resolved_extra: list[dict[str, str]] = []
        unresolved: list[str] = []
        for raw in opts.extra_ingredients:
            key = self.store.resolve(raw)
            if key:
                if key not in pantry:
                    pantry.append(key)
                resolved_extra.append({"input": raw, "key": key, "name": self.store.ingredient(key)["name"]})
            elif raw.strip():
                unresolved.append(raw.strip())

        recipes = self.book.recommend(
            pantry,
            diet=opts.diet,
            goal=opts.goal,
            max_time=opts.max_time,
            difficulty=opts.difficulty,
            exclude_allergens=opts.exclude_allergens,
            limit=opts.limit,
        )

        h, w = bgr.shape[:2]
        # -- learn from the user's correction --------------------------------
        learning: dict[str, Any] = {"stored": False, "reason": "nothing to learn"}
        if identification_source in ("confirmed", "sensory"):
            if not self.memory.enabled:
                learning = {"stored": False, "reason": "learning is switched off"}
            else:
                vector = self.clip.embed_image(bgr)
                if vector is None:
                    learning = {
                        "stored": False,
                        "reason": "the CLIP backend is not available, so there is no embedding to store",
                    }
                else:
                    learning = self.memory.add(
                        detected["key"],
                        vector,
                        image_hash=CorrectionMemory.hash_image(data),
                        source=identification_source,
                    )
                    if learning.get("stored"):
                        detected["memory_examples"] = learning["examples_for_label"]
                        detected["memory_supported"] = True

        return {
            "ok": True,
            "image": {
                "width": int(w),
                "height": int(h),
                "segmentation": seg["method"],
                "coverage": round(seg["coverage"], 3),
            },
            "detected": detected,
            "identification": {
                "source": identification_source,
                # Ask when the answer is uncertain. The handcrafted scorer always asks,
                # because measured top-1 accuracy is around 43% and a silent wrong answer
                # poisons the freshness profile, nutrition and recipe match downstream.
                # CLIP only asks when its own confidence is low or two labels tie.
                # You asked not to confirm the same food twice: once an ingredient
                # has been confirmed, the app stops asking for it. The correction
                # control stays on screen, it just is not required any more.
                "needs_confirmation": identification_source == "automatic" and not detected.get(
                    "known_food", False
                ) and (
                    detected.get("low_confidence", False)
                    or detected.get("ambiguous", False)
                    or not str(detected.get("method", "")).startswith(("clip", "cnn"))
                ),
                "requested_override": opts.ingredient if not confirmed else None,
            },
            "freshness": fresh,
            "nutrition": nutrition_block,
            "pantry": {
                "detected": detected["name"],
                "added": resolved_extra,
                "unresolved": unresolved,
                "count": len(pantry),
            },
            "recipes": recipes,
            "learning": learning,
            "summary": self._summary(detected, fresh, recipes),
            "capabilities": self.capabilities(),
            "disclaimer": DISCLAIMER,
        }

    # -- one-line headline for the UI ---------------------------------------
    @staticmethod
    def _summary(detected: dict[str, Any], fresh: dict[str, Any], recipes: dict[str, Any]) -> str:
        return (
            f"{detected['name']} ({detected['confidence'] * 100:.0f}% confidence), "
            f"freshness {fresh['score']:.0f}/100 - grade {fresh['grade']['letter']}. "
            f"{fresh['verdict']}. {recipes['count']} recipes matched."
        )
