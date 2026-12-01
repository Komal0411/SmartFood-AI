"""Nutrition arithmetic and plain-language diet readouts."""

from __future__ import annotations

from typing import Any

MACROS = ("calories", "protein_g", "carbs_g", "fat_g", "fibre_g")

LABELS = {
    "calories": "kcal",
    "protein_g": "protein",
    "carbs_g": "carbs",
    "fat_g": "fat",
    "fibre_g": "fibre",
}


def _blank() -> dict[str, float]:
    return {m: 0.0 for m in MACROS}


def scale(per_100g: dict[str, float], grams: float) -> dict[str, float]:
    """Scale a per-100 g composition table to an actual weight."""
    out = _blank()
    for macro in MACROS:
        out[macro] = round(float(per_100g.get(macro, 0.0)) * grams / 100.0, 1)
    return out


def add(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {m: round(float(a.get(m, 0.0)) + float(b.get(m, 0.0)), 1) for m in MACROS}


def aggregate(items: list[tuple[str, float]], store) -> dict[str, Any]:
    """Sum nutrition for ``[(ingredient_key, grams), ...]``."""
    total = _blank()
    detail = []
    for key, grams in items:
        row = store.ingredient(key)
        if not row:
            continue
        part = scale(row["nutrition_per_100g"], grams)
        total = add(total, part)
        detail.append({"key": key, "name": row["name"], "grams": grams, "nutrition": part})
    return {"total": total, "items": detail}


def macro_energy_split(nutrition: dict[str, float]) -> dict[str, float]:
    """Percentage of energy from each macronutrient (4/4/9 kcal per gram)."""
    p = float(nutrition.get("protein_g", 0.0)) * 4.0
    c = float(nutrition.get("carbs_g", 0.0)) * 4.0
    f = float(nutrition.get("fat_g", 0.0)) * 9.0
    total = p + c + f
    if total <= 0:
        return {"protein_pct": 0.0, "carbs_pct": 0.0, "fat_pct": 0.0}
    return {
        "protein_pct": round(p / total * 100.0, 1),
        "carbs_pct": round(c / total * 100.0, 1),
        "fat_pct": round(f / total * 100.0, 1),
    }


def assess(nutrition: dict[str, float]) -> dict[str, Any]:
    """Turn raw numbers into a few defensible labels.

    Thresholds are conventional sports-nutrition and public-health cut-offs, not
    clinical criteria.
    """
    kcal = float(nutrition.get("calories", 0.0))
    protein = float(nutrition.get("protein_g", 0.0))
    fibre = float(nutrition.get("fibre_g", 0.0))
    fat = float(nutrition.get("fat_g", 0.0))

    protein_density = round(protein / kcal * 100.0, 1) if kcal > 0 else 0.0
    labels: list[dict[str, str]] = []

    if protein >= 30:
        labels.append({"label": "Very high protein", "tone": "good"})
    elif protein >= 20:
        labels.append({"label": "High protein", "tone": "good"})
    elif protein >= 12:
        labels.append({"label": "Good protein", "tone": "ok"})

    if protein_density >= 10:
        labels.append({"label": "Protein-dense (10 g+ per 100 kcal)", "tone": "good"})

    if fibre >= 6:
        labels.append({"label": "High fibre", "tone": "good"})
    if kcal <= 200:
        labels.append({"label": "Low calorie", "tone": "good"})
    elif kcal >= 600:
        labels.append({"label": "Energy-dense", "tone": "warn"})
    if fat >= 30:
        labels.append({"label": "High fat", "tone": "warn"})

    return {
        "protein_density": protein_density,
        "labels": labels,
        "split": macro_energy_split(nutrition),
    }


def format_line(nutrition: dict[str, float]) -> str:
    return (
        f"{nutrition.get('calories', 0):.0f} kcal | "
        f"{nutrition.get('protein_g', 0):.1f} g protein | "
        f"{nutrition.get('carbs_g', 0):.1f} g carbs | "
        f"{nutrition.get('fat_g', 0):.1f} g fat | "
        f"{nutrition.get('fibre_g', 0):.1f} g fibre"
    )
