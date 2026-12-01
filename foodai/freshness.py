"""Freshness scoring: turn visual features into a 0-100 score plus evidence.

The design goal is defensibility. Every point deducted comes from a named,
measurable signal with a stated threshold, so a user can look at the photo and
agree or disagree. A single photo cannot detect odour, internal rot, bacterial
load or cold-chain history, and the module says so in ``limitations``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .features import extract_features, hue_distance

# Piecewise-linear ramps: (value where the defect starts, value where it is maximal).
RAMPS: dict[str, tuple[float, float]] = {
    "browning": (0.05, 0.28),   # fraction of the food surface that has gone brown/olive
    "mould": (0.002, 0.05),     # fraction of fuzzy desaturated bloom
    "gloss": (0.03, 0.22),      # fraction of blown-out highlights (slime / glaze)
    "wilting": (0.10, 0.30),    # mean gradient magnitude, i.e. surface wrinkling
    "patchiness": (10.0, 45.0), # hue dispersion in degrees
    "drift": (8.0, 45.0),       # hue offset from the expected colour of that food, in degrees
}

GRADES = [
    (85.0, "A", "Excellent", "#1f9d55"),
    (70.0, "B", "Good", "#4c9f70"),
    (55.0, "C", "Fair - use soon", "#d99a00"),
    (40.0, "D", "Poor - cook today", "#e07a1f"),
    (0.0, "E", "Do not eat", "#c9302c"),
]

LIMITATIONS = [
    "One photograph cannot smell the food. Off odour is often the first real spoilage cue.",
    "Internal rot, bacterial load and cold-chain history are invisible from the surface.",
    "Bright or strongly coloured lighting shifts every colour feature; shoot in daylight.",
    "Washed, oiled or waxed produce can look fresher than it is.",
    "This is a screening aid, not a food-safety test. When in doubt, throw it out.",
]


def _ramp(x: float, lo: float, hi: float) -> float:
    """Normalise a feature to 0..1 between its benign and severe thresholds."""
    if hi <= lo:
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def grade_for(score: float) -> dict[str, Any]:
    for threshold, letter, label, colour in GRADES:
        if score >= threshold:
            return {"letter": letter, "label": label, "colour": colour}
    return {"letter": "E", "label": "Do not eat", "colour": "#c9302c"}


def estimate_shelf_life(score: float, base_days: float) -> int:
    """Remaining days, decaying faster than linearly as the score falls.

    A nominal shelf life is meaningless once the surface already shows decline, so
    hard ceilings are applied by score band. Without them a badly bruised tomato
    that was misidentified as a dried pulse would be handed a 250-day estimate.
    """
    if score < 40:
        return 0
    remaining = base_days * (score / 100.0) ** 1.6
    if score < 55:
        remaining = min(remaining, 2)
    elif score < 70:
        remaining = min(remaining, 7)
    elif score < 85:
        remaining = min(remaining, max(3.0, base_days * 0.5))
    return int(max(0, round(remaining)))


def cookability_verdict(score: float) -> dict[str, str]:
    if score >= 70:
        return {
            "verdict": "Yes - cook normally",
            "detail": "Surface looks sound. Raw use (salad, chutney, garnish) is reasonable "
                      "if the food is also clean and cold.",
            "level": "ok",
        }
    if score >= 55:
        return {
            "verdict": "Yes - cook it today",
            "detail": "Visible decline. Trim any soft or discoloured areas and cook thoroughly. "
                      "Avoid eating it raw.",
            "level": "caution",
        }
    if score >= 40:
        return {
            "verdict": "Only with heavy cooking",
            "detail": "Clear spoilage signals. If you use it at all, discard damaged parts, "
                      "cook it fully through, and do not serve it to children, elderly or "
                      "immunocompromised people.",
            "level": "warning",
        }
    return {
        "verdict": "No - discard",
        "detail": "Spoilage is advanced. Reheating does not remove mould toxins or bacterial "
                  "waste products. Bin it.",
        "level": "danger",
    }


def _signal(name: str, value: float, unit: str, severity: str, message: str) -> dict[str, Any]:
    return {"name": name, "value": value, "unit": unit, "severity": severity, "message": message}


def _severity(defect: float) -> str:
    if defect >= 0.66:
        return "high"
    if defect >= 0.33:
        return "moderate"
    if defect >= 0.12:
        return "mild"
    return "none"


def analyze(
    bgr: np.ndarray,
    mask: np.ndarray,
    segment_info: dict[str, Any],
    ingredient: dict[str, Any] | None = None,
    ref_hue_deg: float | list[float] | None = None,
    model_probability: float | None = None,
    class_confidence: float = 1.0,
) -> dict[str, Any]:
    """Score freshness for one image.

    ``ingredient`` is the row from ingredients.json (for the perish class and its
    weight profile); ``ref_hue_deg`` is the expected hue of that food, used for
    the colour-drift check. ``model_probability`` is a trained model's estimate
    of "fresh", blended with the handcrafted score when supplied.
    """
    feats = extract_features(bgr, mask)

    if ingredient is not None:
        perish_class = ingredient.get("perish_class", "hard_produce")
        base_days = float(ingredient.get("shelf_life_days", 7))
        food_name = ingredient.get("name", "the food")
    else:
        perish_class = "hard_produce"
        base_days = 7.0
        food_name = "the food"

    weights = dict(PERISH_PROFILES.get(perish_class, PERISH_PROFILES["hard_produce"]))

    # If we are not sure what the food is, its perishability class is a guess too.
    # Blend towards generic produce weights and cap the shelf life, so a wrong
    # identification cannot quietly upgrade a rotting item to "months left".
    blended = False
    if ingredient is not None and class_confidence < 0.45:
        generic = PERISH_PROFILES["hard_produce"]
        weights = {
            k: 0.5 * weights.get(k, 0.0) + 0.5 * generic.get(k, 0.0)
            for k in set(weights) | set(generic)
        }
        base_days = min(base_days, 14.0)
        blended = True
    weight_total = sum(weights.values())

    # --- defect scores, each 0..1 -------------------------------------------
    naturally_brown = ref_hue_deg is not None and any(
        8.0 <= float(t) <= 52.0
        for t in (ref_hue_deg if isinstance(ref_hue_deg, (list, tuple)) else [ref_hue_deg])
    )
    browning_band = (0.15, 0.55) if naturally_brown else RAMPS["browning"]
    # Dark patches count towards the score, but at reduced strength and never
    # towards the severity cap: shadows and naturally dark flesh are not rot.
    d_browning_raw = _ramp(feats["browning_ratio"], *browning_band)
    d_browning = max(d_browning_raw, 0.6 * _ramp(feats["dark_ratio"], 0.01, 0.14))
    d_mould = _ramp(feats["mould_ratio"], *RAMPS["mould"])
    d_gloss = _ramp(feats["gloss_ratio"], *RAMPS["gloss"])
    d_wilting = _ramp(feats["roughness"], *RAMPS["wilting"])

    drift_deg = None
    if ref_hue_deg is not None:
        targets = ref_hue_deg if isinstance(ref_hue_deg, (list, tuple)) else [ref_hue_deg]
        drift_deg = min(hue_distance(feats["mean_hue_deg"], float(t)) for t in targets)
        d_drift = _ramp(drift_deg, *RAMPS["drift"])
        drift_basis = "colour drift from the expected hue of this food"
    else:
        d_drift = _ramp(feats["hue_dispersion_deg"], *RAMPS["patchiness"])
        drift_basis = "patchiness (food not identified, so no reference hue)"

    defects = {
        "browning": d_browning,
        "mould": d_mould,
        "gloss": d_gloss,
        "wilting": d_wilting,
        "colour_drift": d_drift,
    }

    penalty = sum(weights.get(k, 0.0) * v for k, v in defects.items()) / max(weight_total, 1e-6)
    cv_score = float(np.clip(100.0 * (1.0 - penalty), 3.0, 98.0))

    # A single severe defect condemns the item no matter how good the rest looks:
    # a weighted average would otherwise let four clean signals outvote half a
    # surface of rot. This mirrors how people actually judge food.
    # Only unambiguous spoilage evidence may trigger the cap - gloss and colour
    # drift both respond to lighting, so a bright lamp must not condemn dinner.
    worst = max(d_browning_raw, defects["mould"])
    severity_cap = 45.0 if worst >= 0.80 else (62.0 if worst >= 0.60 else None)
    if severity_cap is not None:
        cv_score = min(cv_score, severity_cap)

    score = cv_score
    score_source = "computer-vision heuristics"
    if model_probability is not None:
        model_score = float(np.clip(model_probability, 0.0, 1.0)) * 100.0
        score = float(np.clip(0.65 * model_score + 0.35 * cv_score, 3.0, 99.0))
        score_source = "trained model blended with computer-vision heuristics"

    score = round(score, 1)
    grade = grade_for(score)
    cook = cookability_verdict(score)

    # --- evidence list ------------------------------------------------------
    signals: list[dict[str, Any]] = []
    if d_browning >= 0.12:
        signals.append(_signal(
            "Browning / oxidation", round(feats["browning_ratio"] * 100, 1), "% of surface",
            _severity(d_browning),
            f"{feats['browning_ratio'] * 100:.1f}% of {food_name} has gone brown or dark, "
            "which is enzymatic oxidation and tissue breakdown.",
        ))
    if d_mould >= 0.12:
        signals.append(_signal(
            "Mould-like bloom", round(feats["mould_ratio"] * 100, 2), "% of surface",
            _severity(d_mould),
            "Desaturated fuzzy patches detected. Mould filaments usually extend well beyond "
            "what is visible, so cut generously or discard.",
        ))
    if d_gloss >= 0.25:
        signals.append(_signal(
            "Surface slime / glaze", round(feats["gloss_ratio"] * 100, 1), "% of surface",
            _severity(d_gloss),
            "Unusually many specular highlights, consistent with a slimy or exudate-covered surface.",
        ))
    if d_wilting >= 0.12:
        signals.append(_signal(
            "Wrinkling / wilting", round(feats["roughness"], 3), "gradient index",
            _severity(d_wilting),
            "Surface texture has coarsened, the usual signature of water loss and limp tissue.",
        ))
    if drift_deg is not None and d_drift > 0.05:
        signals.append(_signal(
            "Colour drift", round(drift_deg, 1), "degrees of hue",
            _severity(d_drift),
            f"Measured hue is {drift_deg:.0f} degrees away from the expected colour of {food_name}. "
            "Yellowing, greying and fading all show up here.",
        ))
    if not signals:
        signals.append(_signal(
            "Surface appearance", 0.0, "no anomalies", "none",
            "No browning, mould, slime or wrinkling pattern above threshold. The surface looks sound.",
        ))

    # --- confidence ---------------------------------------------------------
    confidence = 1.0
    reasons: list[str] = []
    if segment_info.get("method") == "centre-crop-fallback":
        confidence *= 0.65
        reasons.append("background was hard to separate, so a centred crop was used")
    coverage = feats["mask_coverage"]
    if not (0.08 <= coverage <= 0.95):
        confidence *= 0.8
        reasons.append("the food fills either very little or almost all of the frame")
    if feats["sharpness"] < 50:
        confidence *= 0.75
        reasons.append("the photo looks blurry or low-detail")
    if ingredient is None:
        confidence *= 0.9
        reasons.append("the food was not confidently identified")
    if model_probability is None:
        confidence *= 0.95
        reasons.append("no trained freshness model is loaded, so this is a heuristic estimate")
    confidence = round(float(np.clip(confidence, 0.15, 0.93)), 2)

    return {
        "score": score,
        "grade": grade,
        "verdict": cook["verdict"],
        "verdict_detail": cook["detail"],
        "verdict_level": cook["level"],
        "remaining_shelf_life_days": estimate_shelf_life(score, base_days),
        "perish_class": perish_class,
        "perish_class_label": PERISH_LABELS.get(perish_class, perish_class.replace("_", " ").title()),
        "signals": signals,
        "confidence": confidence,
        "confidence_notes": reasons,
        "score_source": score_source,
        "weights_blended_for_low_confidence": blended,
        "browning_thresholds_adjusted_for_natural_colour": naturally_brown,
        "drift_basis": drift_basis,
        "defects": {k: round(v, 3) for k, v in defects.items()},
        "weights_used": {k: round(v, 3) for k, v in weights.items()},
        "features": feats,
        "limitations": LIMITATIONS,
    }


PERISH_LABELS = {
    "leafy": "Leafy greens",
    "berry": "Berries",
    "soft_fruit": "Soft fruit",
    "hard_produce": "Fruiting vegetable / hard fruit",
    "root": "Root or tuber",
    "mushroom": "Mushroom",
    "dairy": "Dairy",
    "egg": "Egg",
    "poultry": "Poultry",
    "fish": "Fish / seafood",
    "red_meat": "Red meat",
    "grain": "Grain / flour",
    "legume": "Pulse / legume",
    "nut": "Nut / oilseed",
    "bakery": "Bakery",
    "condiment": "Aromatic / condiment",
}

# Mirrors the weight profiles in data/ingredients.json so the module works even
# when a caller passes no ingredient row.
PERISH_PROFILES = {
    "leafy": {"colour_drift": 0.30, "wilting": 0.28, "browning": 0.20, "mould": 0.14, "gloss": 0.08},
    "berry": {"mould": 0.32, "browning": 0.24, "colour_drift": 0.20, "wilting": 0.16, "gloss": 0.08},
    "soft_fruit": {"browning": 0.30, "mould": 0.26, "colour_drift": 0.20, "wilting": 0.16, "gloss": 0.08},
    "hard_produce": {"browning": 0.28, "wilting": 0.26, "mould": 0.22, "colour_drift": 0.16, "gloss": 0.08},
    "root": {"wilting": 0.30, "browning": 0.26, "colour_drift": 0.22, "mould": 0.16, "gloss": 0.06},
    "mushroom": {"browning": 0.32, "gloss": 0.24, "mould": 0.20, "wilting": 0.16, "colour_drift": 0.08},
    "dairy": {"mould": 0.34, "colour_drift": 0.26, "browning": 0.18, "gloss": 0.14, "wilting": 0.08},
    "egg": {"colour_drift": 0.30, "browning": 0.26, "mould": 0.24, "gloss": 0.12, "wilting": 0.08},
    "poultry": {"colour_drift": 0.34, "browning": 0.24, "gloss": 0.18, "mould": 0.14, "wilting": 0.10},
    "fish": {"colour_drift": 0.32, "gloss": 0.26, "browning": 0.20, "mould": 0.12, "wilting": 0.10},
    "red_meat": {"colour_drift": 0.34, "browning": 0.28, "gloss": 0.16, "mould": 0.12, "wilting": 0.10},
    "grain": {"mould": 0.34, "colour_drift": 0.26, "browning": 0.20, "wilting": 0.10, "gloss": 0.10},
    "legume": {"mould": 0.34, "colour_drift": 0.26, "browning": 0.20, "wilting": 0.10, "gloss": 0.10},
    "nut": {"browning": 0.32, "mould": 0.28, "colour_drift": 0.22, "gloss": 0.10, "wilting": 0.08},
    "bakery": {"mould": 0.40, "colour_drift": 0.24, "browning": 0.18, "wilting": 0.10, "gloss": 0.08},
    "condiment": {"mould": 0.30, "browning": 0.24, "wilting": 0.22, "colour_drift": 0.16, "gloss": 0.08},
}
