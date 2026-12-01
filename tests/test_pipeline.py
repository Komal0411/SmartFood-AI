"""End-to-end checks: image handling, freshness ordering, matching, HTTP API."""

from __future__ import annotations

import io

import numpy as np
import pytest

from conftest import to_png_bytes


def upload(image: np.ndarray, name: str = "photo.png") -> tuple:
    """Werkzeug wants a real file object here, not raw bytes."""
    return (io.BytesIO(to_png_bytes(image)), name)

from foodai import nutrition as nut
from foodai.freshness import analyze as analyze_freshness
from foodai.imageio import ImageDecodeError, decode_image, segment_produce


# ---------------------------------------------------------------- image layer
def test_decode_rejects_non_image():
    with pytest.raises(ImageDecodeError):
        decode_image(b"this is definitely not an image")


def test_decode_rejects_empty():
    with pytest.raises(ImageDecodeError):
        decode_image(b"")


def test_decode_and_segment_finds_subject(fresh_image):
    bgr = decode_image(to_png_bytes(fresh_image))
    seg = segment_produce(bgr)
    assert 0.10 < seg["coverage"] < 0.90
    assert seg["mask"].dtype == bool
    assert seg["mask"].shape == bgr.shape[:2]


# ------------------------------------------------------------------- freshness
def _freshness(bgr, store, key="tomato"):
    seg = segment_produce(bgr)
    return analyze_freshness(
        bgr,
        seg["mask"],
        seg,
        ingredient=store.ingredient(key),
        ref_hue_deg=store.ref_hue(key),
    )


def test_fresh_scores_high(store, fresh_image):
    result = _freshness(fresh_image, store)
    assert result["score"] >= 70, result["features"]
    assert result["grade"]["letter"] in {"A", "B"}
    assert result["verdict_level"] == "ok"
    assert result["remaining_shelf_life_days"] > 0


def test_spoiled_scores_low(store, spoiled_image):
    result = _freshness(spoiled_image, store)
    assert result["score"] < 55, result["features"]
    assert result["verdict_level"] in {"warning", "danger", "caution"}


def test_score_decreases_with_damage(store, fresh_image, mild_image, spoiled_image):
    """Monotonicity: more visible damage must never score higher."""
    fresh = _freshness(fresh_image, store)["score"]
    mild = _freshness(mild_image, store)["score"]
    spoiled = _freshness(spoiled_image, store)["score"]
    assert fresh > mild > spoiled, (fresh, mild, spoiled)
    assert 55 < mild < 95, mild


def test_spoiled_scores_below_fresh(store, fresh_image, spoiled_image):
    fresh = _freshness(fresh_image, store)
    spoiled = _freshness(spoiled_image, store)
    assert fresh["score"] - spoiled["score"] > 15, (fresh["score"], spoiled["score"])


def test_score_is_bounded_and_explained(store, spoiled_image):
    result = _freshness(spoiled_image, store)
    assert 0 <= result["score"] <= 100
    assert result["signals"], "every score must come with evidence"
    assert 0 < result["confidence"] <= 1
    assert result["limitations"]
    assert abs(sum(result["weights_used"].values()) - 1.0) < 1e-6


def test_unknown_food_still_scores(store, fresh_image):
    seg = segment_produce(fresh_image)
    result = analyze_freshness(fresh_image, seg["mask"], seg, ingredient=None, ref_hue_deg=None)
    assert result["score"] > 0
    assert result["confidence"] < 0.93  # penalised for not knowing the food


# ------------------------------------------------------------------ classifier
def test_identifies_red_produce(analyzer, fresh_image):
    seg = segment_produce(fresh_image)
    detected = analyzer.identifier.identify(fresh_image, seg["mask"])
    assert detected["key"] in {"tomato", "strawberry", "apple", "green_chilli"}
    assert detected["method"] == "colour-texture-shape heuristic"
    assert len(detected["alternatives"]) == 3


def test_segment_finds_separate_items(analyzer):
    """Two apples on a table must not be averaged into one blob."""
    import cv2
    image = np.full((360, 360, 3), 238, np.uint8)
    cv2.circle(image, (110, 180), 70, (44, 44, 214), -1)
    cv2.circle(image, (260, 180), 70, (44, 44, 214), -1)
    seg = segment_produce(image)
    assert len(seg["components"]) == 2
    assert seg["coverage"] > 0.15
    detected = analyzer.identifier.identify(image, seg["mask"], seg["components"])
    assert detected["items_detected"] == 2


def test_segment_prefers_central_subject():
    """A food region glued to the frame edge should lose to a central one."""
    import cv2
    image = np.full((360, 360, 3), 236, np.uint8)
    cv2.rectangle(image, (0, 0), (95, 359), (40, 40, 40), -1)   # big edge band
    cv2.circle(image, (235, 180), 95, (44, 44, 214), -1)        # the food
    seg = segment_produce(image)
    ys, xs = np.nonzero(seg["mask"])
    assert abs(xs.mean() - 235) < 60, "mask drifted onto the edge band"
    assert abs(ys.mean() - 180) < 60


# ------------------------------------------------------------------- nutrition
def test_nutrition_scaling(store):
    row = store.ingredient("paneer")["nutrition_per_100g"]
    scaled = nut.scale(row, 200)
    assert scaled["protein_g"] == pytest.approx(row["protein_g"] * 2, abs=0.2)
    assert scaled["calories"] == pytest.approx(row["calories"] * 2, abs=0.5)


def test_macro_split_sums_to_100(store):
    row = store.ingredient("chicken")["nutrition_per_100g"]
    split = nut.macro_energy_split(row)
    assert abs(sum(split.values()) - 100) < 0.5


def test_aggregate_two_ingredients(store):
    result = nut.aggregate([("paneer", 100), ("tomato", 100)], store)
    assert result["total"]["protein_g"] == pytest.approx(18.3 + 0.9, abs=0.2)
    assert len(result["items"]) == 2


# ------------------------------------------------------------------ recommender
def test_recommender_returns_matches(analyzer):
    result = analyzer.book.recommend(["tomato", "onion", "potato", "cauliflower"])
    assert result["count"] > 0
    top = result["recipes"][0]
    assert top["match"]["coverage"] >= 0.5
    assert top["nutrition_per_serving"]["calories"] > 0


def test_vegetarian_filter_excludes_meat(analyzer):
    result = analyzer.book.recommend(["chicken", "onion", "tomato"], diet="vegetarian", limit=50)
    diets = {r["diet"] for r in result["recipes"]}
    assert "non-vegetarian" not in diets


def test_allergen_filter_excludes_dairy(analyzer):
    result = analyzer.book.recommend(["paneer", "tomato", "onion"], exclude_allergens=["milk"], limit=50)
    for recipe in result["recipes"]:
        assert "milk" not in [a.lower() for a in recipe["allergens"]]


def test_goal_filter_prefers_high_protein(analyzer):
    result = analyzer.book.recommend(
        ["soya_chunk", "paneer", "egg", "chicken", "onion", "tomato"],
        goal="high-protein",
        limit=50,
    )
    assert result["count"] > 0
    for recipe in result["recipes"]:
        assert "high-protein" in recipe["tags"]


def test_unmatched_ingredient_gives_empty_set(analyzer):
    # 'bread' is in the ingredient table but in no recipe's key_ingredients.
    result = analyzer.book.recommend(["bread"])
    assert result["count"] == 0


# ------------------------------------------------------------------------ API
def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"SmartFood AI" in response.data


def test_health_endpoint(client):
    payload = client.get("/api/health").get_json()
    assert payload["status"] == "ok"
    assert "food_identifier" in payload["capabilities"]


def test_analyze_endpoint_full_flow(client, fresh_image):
    # Pin the ingredient: with 113 ingredients and 74 recipes, a synthetic red disc
    # can legitimately land on a food that has no recipe yet.
    data = {"image": upload(fresh_image), "goal": "any", "diet": "any", "ingredient": "tomato"}
    response = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["ok"] is True
    assert payload["freshness"]["score"] > 0
    assert payload["detected"]["key"]
    assert payload["recipes"]["count"] > 0
    assert payload["summary"]
    assert payload["disclaimer"]


def test_analyze_with_extra_ingredients(client, fresh_image):
    data = {
        "image": upload(fresh_image),
        "extra": "onion, paneer, rocket-fuel",
    }
    payload = client.post("/api/analyze", data=data, content_type="multipart/form-data").get_json()
    assert payload["pantry"]["count"] >= 2
    assert "rocket-fuel" in payload["pantry"]["unresolved"]


def test_analyze_rejects_bad_file(client):
    data = {"image": (io.BytesIO(b"not an image at all"), "photo.png")}
    response = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert response.status_code == 422
    assert response.get_json()["ok"] is False


def test_analyze_requires_file(client):
    response = client.post("/api/analyze", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_confirmation_policy_matches_the_backend(client, fresh_image):
    """Ask when unsure; do not nag when the model is confident or the food is known."""
    payload = client.post("/api/analyze", data={"image": upload(fresh_image)},
                          content_type="multipart/form-data").get_json()
    identification = payload["identification"]
    method = payload["detected"]["method"]
    assert identification["source"] == "automatic"
    detected = payload["detected"]
    # The full policy: ask when the model is unsure, unless this food has already
    # been confirmed before (in which case it must never ask again).
    expected = identification["source"] == "automatic" and not detected.get("known_food", False) and (
        detected["low_confidence"]
        or detected["ambiguous"]
        or not method.startswith(("clip", "cnn"))
    )
    assert identification["needs_confirmation"] is expected


def test_confirmed_item_overrides_the_classifier(client, fresh_image):
    """The user's correction must be used as fact, not as a hint."""
    payload = client.post(
        "/api/analyze",
        data={"image": upload(fresh_image), "ingredient": "paneer"},
        content_type="multipart/form-data",
    ).get_json()
    assert payload["detected"]["key"] == "paneer"
    assert payload["detected"]["method"] == "user-supplied"
    assert payload["detected"]["confidence"] == 1.0
    assert payload["identification"]["source"] == "confirmed"
    assert payload["identification"]["needs_confirmation"] is False
    # freshness must now use the dairy profile, not generic produce
    assert payload["freshness"]["perish_class"] == "dairy"
    assert payload["nutrition"]["per_100g"]["protein_g"] == 18.3


def test_unknown_override_falls_back_to_classifier(client, fresh_image):
    payload = client.post(
        "/api/analyze",
        data={"image": upload(fresh_image), "ingredient": "unobtainium"},
        content_type="multipart/form-data",
    ).get_json()
    assert payload["identification"]["source"] == "automatic"
    assert payload["identification"]["requested_override"] == "unobtainium"


def test_recipes_endpoint(client):
    payload = client.get("/api/recipes?ingredients=tomato,onion&diet=vegan").get_json()
    assert payload["ok"] is True
    assert payload["count"] > 0
    assert all(r["diet"] in {"vegan"} for r in payload["recipes"])


def test_recipes_endpoint_needs_known_ingredient(client):
    response = client.get("/api/recipes?ingredients=unobtainium")
    assert response.status_code == 400


def test_recipe_detail_404(client):
    assert client.get("/api/recipes/not-a-recipe").status_code == 404


def test_ingredients_endpoint(client):
    payload = client.get("/api/ingredients").get_json()
    assert payload["count"] > 30
    assert all("nutrition_per_100g" in row for row in payload["ingredients"])
