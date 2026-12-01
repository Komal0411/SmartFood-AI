"""Sensory checks, imported data integrity, and the prototype import."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from foodai.pipeline import AnalyzeOptions, FoodAnalyzer
from foodai.sensory import POSITIVE_CAP, SensoryChecks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def upload(image, name: str = "photo.png") -> tuple:
    """Accept a BGR array or already-encoded PNG bytes."""
    from conftest import to_png_bytes

    blob = image if isinstance(image, (bytes, bytearray)) else to_png_bytes(image)
    return (io.BytesIO(blob), name)


# ------------------------------------------------------------------ synonyms
@pytest.mark.parametrize("text,expected", [
    ("toor dal", "toor_dal"),
    ("Toor Dal", "toor_dal"),
    ("chickpeas", "chickpea"),
    ("corn", "sweet_corn"),
    ("ridge gourd", "ridge_gourd"),
    ("wheat flour", "wheat_flour"),
    ("tomatos", "tomato"),
    ("aloo", "potato"),
    ("urad dal", "urad_dal"),
    ("curry leaves", "curry_leaves"),
])
def test_synonyms_and_variants_resolve(store, text, expected):
    assert store.resolve(text) == expected


def test_unknown_word_does_not_resolve(store):
    assert store.resolve("rocket-fuel") is None


# -------------------------------------------------------------- data health
def test_every_recipe_is_well_formed(store):
    allowed_diet = {"vegan", "vegetarian", "eggetarian", "non-vegetarian"}
    allowed_difficulty = {"easy", "medium", "hard"}
    for recipe in store.recipes:
        for field in ("id", "name", "cuisine", "diet", "difficulty", "time_minutes",
                      "servings", "key_ingredients", "ingredients", "steps",
                      "nutrition_per_serving", "tags", "allergens"):
            assert field in recipe, f"{recipe.get('name')} missing {field}"
        assert recipe["diet"] in allowed_diet, recipe["name"]
        assert recipe["difficulty"] in allowed_difficulty, recipe["name"]
        assert recipe["key_ingredients"], recipe["name"]
        assert recipe["steps"], recipe["name"]
        for key in recipe["key_ingredients"]:
            assert key in store.ingredients, f"{recipe['name']} uses unknown key {key}"


def test_recipe_ids_are_unique(store):
    ids = [r["id"] for r in store.recipes]
    assert len(ids) == len(set(ids))


def test_imported_recipes_are_marked(store):
    imported = [r for r in store.recipes if "Rasoi Lens prototype" in r.get("notes", "")]
    assert len(imported) >= 30, len(imported)
    assert any(r["name"] == "Sambar" for r in imported)


def test_allergens_are_consistent_with_ingredients(store):
    """A recipe using paneer must declare milk."""
    for recipe in store.recipes:
        used = {i["item"] for i in recipe["ingredients"]} | set(recipe["key_ingredients"])
        declared = " ".join(a.lower() for a in recipe["allergens"])
        if used & {"paneer", "curd", "milk", "cheese", "ghee"}:
            assert "milk" in declared, f"{recipe['name']} uses dairy but declares {declared}"
        if used & {"wheat_flour", "rava", "bread", "maida"}:
            assert "gluten" in declared, f"{recipe['name']} uses gluten grains but declares {declared}"


def test_sensory_checks_point_at_real_ingredients(store):
    checks = SensoryChecks(DATA)
    assert len(checks.checks) >= 10
    for check in checks.checks:
        assert check["applies_to"], check["label"]
        for key in check["applies_to"]:
            assert key in store.ingredients, f"{check['label']} references unknown {key}"
        assert check["options"]
        if check["kind"] == "identity":
            assert any(opt.get("value") for opt in check["options"])
        else:
            assert all("delta" in opt for opt in check["options"])


# ------------------------------------------------------------ sensory engine
def test_dairy_check_is_offered_for_paneer():
    checks = SensoryChecks(DATA)
    labels = [c["label"] for c in checks.for_ingredient("paneer")]
    assert labels, "paneer should offer a smell check"
    assert not checks.for_ingredient("apple")


def test_negative_answer_lowers_the_score(analyzer):
    base = analyzer.analyze_bytes(_png(), AnalyzeOptions(ingredient="paneer"))
    check_id = base["freshness"]["sensory"]["available"][0]["id"]
    worse = analyzer.analyze_bytes(_png(), AnalyzeOptions(ingredient="paneer", answers={check_id: 1}))
    assert worse["freshness"]["score"] < base["freshness"]["score"]


def test_danger_answer_overrides_the_photo(analyzer):
    base = analyzer.analyze_bytes(_png(), AnalyzeOptions(ingredient="paneer"))
    assert base["freshness"]["score"] > 60
    check_id = base["freshness"]["sensory"]["available"][0]["id"]
    worst = len(base["freshness"]["sensory"]["available"][0]["options"]) - 1
    result = analyzer.analyze_bytes(_png(), AnalyzeOptions(ingredient="paneer", answers={check_id: worst}))
    freshness = result["freshness"]
    assert freshness["sensory"]["overridden_by_senses"] is True
    assert freshness["score"] <= 25
    assert freshness["verdict"] == "No - discard"
    assert freshness["grade"]["letter"] == "E"


def test_positive_delta_is_capped(tmp_path):
    """A reassuring answer must not be able to cancel visible spoilage."""
    payload = {
        "checks": [{
            "id": "always-optimistic", "kind": "freshness", "sense": "smell",
            "label": "Wishful thinking", "question": "Does it seem fine?",
            "applies_to": ["apple"],
            "options": [{"label": "Yes", "verdict": "Fine", "delta": 60, "level": "ok"}],
        }]
    }
    (tmp_path / "sensory_checks.json").write_text(json.dumps(payload))
    checks = SensoryChecks(tmp_path)
    result = checks.apply({"always-optimistic": 0}, "apple", {"score": 40.0})
    assert result["score_after"] == 40.0 + POSITIVE_CAP


def test_identity_answer_names_the_ingredient():
    checks = SensoryChecks(DATA)
    dal_check = next(c for c in checks.checks if c["kind"] == "identity")
    assert checks.resolve_identity({dal_check["id"]: 0}) == dal_check["options"][0]["value"]


def test_identity_answer_changes_the_detected_item(analyzer):
    """Answering 'which dal?' must override the classifier, not just annotate it."""
    image = _red_disc()
    first = analyzer.analyze_bytes(_png(image), AnalyzeOptions())
    dal_checks = [c for c in first["freshness"]["sensory"]["available"] if c["kind"] == "identity"]
    if not dal_checks:
        pytest.skip("classifier did not land on a dal for this image")
    check = dal_checks[0]
    target = check["options"][0]
    second = analyzer.analyze_bytes(_png(image), AnalyzeOptions(answers={check["id"]: 0}))
    assert second["detected"]["key"] == target["value"]
    assert second["identification"]["source"] == "sensory"
    assert second["identification"]["needs_confirmation"] is False


def test_irrelevant_answers_are_ignored(analyzer):
    result = analyzer.analyze_bytes(_png(), AnalyzeOptions(ingredient="apple", answers={"nonsense": 3}))
    assert result["freshness"]["sensory"]["answered"] == []


# -------------------------------------------------------------------- HTTP
def test_api_accepts_sensory_answers(client):
    # A fresh upload per request: the test client closes the file handle it is given.
    base = client.post("/api/analyze", data={"image": upload(_png()), "ingredient": "paneer"},
                       content_type="multipart/form-data").get_json()
    check = base["freshness"]["sensory"]["available"][0]
    answers = json.dumps({check["id"]: len(check["options"]) - 1})
    result = client.post("/api/analyze",
                         data={"image": upload(_png()), "ingredient": "paneer", "answers": answers},
                         content_type="multipart/form-data").get_json()
    assert result["freshness"]["sensory"]["overridden_by_senses"] is True


def test_api_tolerates_bad_answers_json(client):
    body = {"image": upload(_png()), "answers": "{not json"}
    response = client.post("/api/analyze", data=body, content_type="multipart/form-data")
    assert response.status_code == 200


def test_imported_recipes_are_reachable_through_the_api(client):
    payload = client.get("/api/recipes?ingredients=besan,onion&limit=50").get_json()
    names = [r["name"] for r in payload["recipes"]]
    assert any("Chilla" in n for n in names), names


# ------------------------------------------------------------------ helpers
def _png(image: np.ndarray | None = None) -> bytes:
    import cv2

    if image is None:
        image = np.full((360, 360, 3), 236, np.uint8)
        cv2.circle(image, (180, 180), 110, (44, 44, 214), -1)
    from conftest import to_png_bytes

    return to_png_bytes(image)


def _red_disc() -> np.ndarray:
    import cv2

    image = np.full((360, 360, 3), 236, np.uint8)
    cv2.circle(image, (180, 180), 110, (44, 44, 214), -1)
    return image
