"""Recipe matching: given what is on the counter, rank what you can actually cook.

Ranking is ingredient coverage first (how much of the dish you already have),
then a small bonus for matching the stated goal, then speed. Filters are hard
where the user's intent is hard (diet, allergens) and soft where a strict filter
would empty the page (goal tags fall back with a flag).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from . import nutrition as nut
from .store import DataStore

DIET_RANK = {"vegan": 0, "vegetarian": 1, "eggetarian": 2, "non-vegetarian": 3}

GOALS: dict[str, dict[str, Any]] = {
    "any": {"label": "No specific goal", "tags": []},
    "high-protein": {"label": "High protein", "tags": ["high-protein"]},
    "gym-bulk": {"label": "Gym / muscle gain", "tags": ["high-protein", "gym-bulk"]},
    "weight-loss": {"label": "Weight loss", "tags": ["low-calorie", "weight-loss"]},
    "diabetic-friendly": {"label": "Diabetic-friendly", "tags": ["diabetic-friendly"]},
    "heart-friendly": {"label": "Heart / low-sodium", "tags": ["heart-friendly", "low-sodium"]},
    "patient-recovery": {
        "label": "Patient recovery (soft, easy to digest)",
        "tags": ["soft-texture", "patient-friendly", "easy-to-digest"],
    },
    "high-fibre": {"label": "High fibre", "tags": ["high-fibre"]},
    "no-cook": {"label": "No cooking needed", "tags": ["no-cook"]},
    "budget": {"label": "Budget", "tags": ["budget"]},
}

QUALITY = {
    "ready": "Ready to cook - you have everything",
    "almost": "Almost - one or two items missing",
    "partial": "Needs a shop - several items missing",
}


class RecipeBook:
    def __init__(self, store: DataStore) -> None:
        self.store = store
        self.recipes = store.recipes
        self._idf: dict[str, float] | None = None

    def _weights(self) -> dict[str, float]:
        """Inverse document frequency of each ingredient across the corpus.

        Matching paneer (used in a handful of dishes) is stronger evidence that a
        recipe fits than matching onion (used in half of them). Without this,
        every onion-heavy dish ties at the same coverage.
        """
        if self._idf is None:
            total = len(self.recipes) or 1
            doc_freq = Counter()
            for recipe in self.recipes:
                doc_freq.update(set(recipe["key_ingredients"]))
            self._idf = {k: math.log(1.0 + total / v) for k, v in doc_freq.items()}
        return self._idf

    # -- filtering helpers ---------------------------------------------------
    @staticmethod
    def _diet_ok(recipe_diet: str, user_diet: str | None) -> bool:
        if not user_diet or user_diet == "any":
            return True
        if user_diet not in DIET_RANK or recipe_diet not in DIET_RANK:
            return True
        return DIET_RANK[recipe_diet] <= DIET_RANK[user_diet]

    def recommend(
        self,
        available: list[str] | set[str],
        *,
        diet: str | None = None,
        goal: str = "any",
        max_time: int | None = None,
        difficulty: str | None = None,
        exclude_allergens: list[str] | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        have_set = set(available)
        allergens = {a.lower() for a in (exclude_allergens or [])}
        goal_cfg = GOALS.get(goal, GOALS["any"])
        goal_tags = set(goal_cfg["tags"])

        pool = []
        for r in self.recipes:
            if not self._diet_ok(r["diet"], diet):
                continue
            if allergens and allergens & {a.lower() for a in r.get("allergens", [])}:
                continue
            if max_time and r["time_minutes"] > max_time:
                continue
            if difficulty and difficulty != "any" and r["difficulty"] != difficulty:
                continue
            keys = set(r["key_ingredients"])
            matched = sorted(keys & have_set)
            if not matched:
                continue
            pool.append((r, keys, matched))

        relaxed = False
        if goal_tags:
            filtered = [p for p in pool if goal_tags & set(p[0].get("tags", []))]
            if filtered:
                pool = filtered
            elif pool:
                relaxed = True  # nothing matched the goal tags; keep results, say so

        idf = self._weights()
        results = []
        for r, keys, matched in pool:
            total_weight = sum(idf.get(k, 1.0) for k in keys) or 1.0
            matched_weight = sum(idf.get(k, 1.0) for k in matched)
            coverage = matched_weight / total_weight
            missing = sorted(keys - have_set)
            goal_bonus = 1.0 if goal_tags & set(r.get("tags", [])) else 0.0
            time_bonus = max(0.0, 1.0 - r["time_minutes"] / 90.0)
            score = 0.65 * coverage + 0.20 * goal_bonus + 0.15 * time_bonus

            if not missing:
                quality = "ready"
            elif len(missing) <= 2:
                quality = "almost"
            else:
                quality = "partial"

            n = r["nutrition_per_serving"]
            results.append({
                "id": r["id"],
                "name": r["name"],
                "cuisine": r["cuisine"],
                "diet": r["diet"],
                "difficulty": r["difficulty"],
                "time_minutes": r["time_minutes"],
                "servings": r["servings"],
                "tags": r.get("tags", []),
                "allergens": r.get("allergens", []),
                "match": {
                    "score": round(score, 3),
                    "coverage": round(coverage, 2),
                    "matched_ingredients": [self._label(k) for k in matched],
                    "missing_ingredients": [self._label(k) for k in missing],
                    "quality": quality,
                    "quality_label": QUALITY[quality],
                },
                "nutrition_per_serving": n,
                "nutrition_readout": nut.assess(n),
                "ingredients": r["ingredients"],
                "steps": r["steps"],
                "notes": r.get("notes", ""),
                "why": self._why(matched, missing, r),
            })

        results.sort(key=lambda x: (-x["match"]["score"], x["time_minutes"]))

        return {
            "count": len(results),
            "returned": min(len(results), limit),
            "goal": goal,
            "goal_label": goal_cfg["label"],
            "goal_filter_relaxed": relaxed,
            "filters": {
                "diet": diet or "any",
                "max_time": max_time,
                "difficulty": difficulty or "any",
                "exclude_allergens": sorted(allergens),
            },
            "available_ingredients": sorted(self._label(k) for k in have_set),
            "recipes": results[:limit],
        }

    # -- presentation helpers ------------------------------------------------
    def _label(self, key: str) -> str:
        row = self.store.ingredient(key)
        return row["name"] if row else key.replace("_", " ").title()

    @staticmethod
    def _why(matched: list[str], missing: list[str], recipe: dict[str, Any]) -> str:
        if not missing:
            return (
                f"Every key ingredient for {recipe['name']} is accounted for "
                f"({len(matched)} matched). Ready to cook in about {recipe['time_minutes']} minutes."
            )
        return (
            f"Matches {len(matched)} of {len(matched) + len(missing)} key ingredients; "
            f"you still need {', '.join(m.replace('_', ' ') for m in missing)}."
        )
