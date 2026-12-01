"""Read-only access to the JSON data layer, with simple in-process caching."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=16)
def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _name_variants(name: str) -> set[str]:
    """Every sensible way a person might write an ingredient name."""
    out: set[str] = set()

    def add(value: str) -> None:
        value = re.sub(r"\s+", " ", value).strip().lower()
        if value and len(value) > 2:
            out.add(value)
            if value.endswith("s") and len(value) > 4:
                out.add(value[:-1])

    add(name)
    base = re.sub(r"\([^)]*\)", " ", name)          # drop "(atta)", "(methi)"
    add(base)
    for part in re.split(r"[/&,]", base):            # "Toor / arhar dal"
        add(part)
    for part in re.split(r"[/&,]", name):
        add(re.sub(r"\([^)]*\)", " ", part))
    return out


class DataStore:
    """Loads and indexes ingredients, recipes, perish profiles and visual priors."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.ingredients_doc = _load_json(str(self.data_dir / "ingredients.json"))
        self.recipes_doc = _load_json(str(self.data_dir / "recipes.json"))
        self.profiles_doc = _load_json(str(self.data_dir / "visual_profiles.json"))

        self.ingredients: dict[str, dict[str, Any]] = self.ingredients_doc["ingredients"]
        self.perish_classes: dict[str, dict[str, Any]] = self.ingredients_doc["perish_classes"]
        self.recipes: list[dict[str, Any]] = self.recipes_doc["recipes"]
        self.visual_profiles: dict[str, dict[str, Any]] = self.profiles_doc["profiles"]

        # Build a forgiving lookup index. Ingredient names carry parentheticals
        # ("Urad dal (split black gram)"), slashes ("Toor / arhar dal") and plurals,
        # and users type none of that consistently - so index every variant.
        self._alias_index: dict[str, str] = {}
        for key, row in self.ingredients.items():
            candidates = [key, row["name"], *row.get("aliases", [])]
            for candidate in candidates:
                for variant in _name_variants(candidate):
                    self._alias_index.setdefault(variant, key)

        # Extra aliases contributed by the imported prototype (plurals, Hindi
        # names, common misspellings).
        synonyms_file = self.data_dir / "synonyms.json"
        self.synonyms: dict[str, str] = {}
        if synonyms_file.exists():
            doc = _load_json(str(synonyms_file))
            for alias, key in doc.get("aliases", {}).items():
                if key in self.ingredients:
                    self.synonyms[alias] = key
                    for variant in _name_variants(alias):
                        self._alias_index.setdefault(variant, key)

    # -- ingredients ---------------------------------------------------------
    def ingredient(self, key: str | None) -> dict[str, Any] | None:
        if not key:
            return None
        return self.ingredients.get(key)

    def resolve(self, name: str) -> str | None:
        """Map a free-text ingredient name or alias to a canonical key."""
        if not name:
            return None
        cleaned = re.sub(r"\s+", " ", str(name).strip().lower())
        if cleaned in self._alias_index:
            return self._alias_index[cleaned]
        if cleaned.endswith("es") and cleaned[:-2] in self._alias_index:
            return self._alias_index[cleaned[:-2]]
        if cleaned.endswith("s") and cleaned[:-1] in self._alias_index:
            return self._alias_index[cleaned[:-1]]
        # tolerate "2 tomatoes", "fresh spinach leaves"
        for token in cleaned.replace(",", " ").split():
            if token in self._alias_index:
                return self._alias_index[token]
        for alias, key in self._alias_index.items():
            if alias and alias in cleaned:
                return key
        return None

    def perish_class(self, name: str) -> dict[str, Any]:
        return self.perish_classes.get(name, self.perish_classes["hard_produce"])

    def ref_hue(self, key: str | None) -> float | list[float] | None:
        """Expected hue(s) for a food. A list when the food legitimately varies."""
        if not key:
            return None
        profile = self.visual_profiles.get(key)
        if not profile:
            return None
        target = profile["hue_deg"]
        return [float(t) for t in target] if isinstance(target, list) else float(target)

    # -- recipes -------------------------------------------------------------
    def recipe(self, recipe_id: str) -> dict[str, Any] | None:
        for r in self.recipes:
            if r["id"] == recipe_id:
                return r
        return None

    def all_tags(self) -> list[str]:
        tags: set[str] = set()
        for r in self.recipes:
            tags.update(r.get("tags", []))
        return sorted(tags)

    def all_allergens(self) -> list[str]:
        allergens: set[str] = set()
        for r in self.recipes:
            allergens.update(r.get("allergens", []))
        return sorted(allergens)

    def stats(self) -> dict[str, Any]:
        return {
            "ingredients": len(self.ingredients),
            "recipes": len(self.recipes),
            "perish_classes": len(self.perish_classes),
            "visual_profiles": len(self.visual_profiles),
        }
