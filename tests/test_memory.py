"""Learning from corrections: memory storage, the similarity floor, and the loop
"confirm once, never be asked again".
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from foodai.memory import MAX_PER_LABEL, SIM_FLOOR, CorrectionMemory

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "models" / "clip"
CLIP_READY = (CLIP_DIR / "vision_model_quantized.onnx").exists() and (CLIP_DIR / "text_embeds.npz").exists()
needs_clip = pytest.mark.skipif(not CLIP_READY, reason="CLIP model files not installed")

# Any real photo of a known food will do; several locations are tried so the suite
# runs wherever the reference images happen to live.
PHOTO_CANDIDATES = [
    ROOT.parent / "eval_data" / "apple" / "apple.jpg",
    Path("/scratch/work/ds_jpg/validation/000000.jpg"),
    Path("/scratch/work/ds_jpg/train/000000.jpg"),
]
PHOTO = next((p for p in PHOTO_CANDIDATES if p.exists()), PHOTO_CANDIDATES[0])


def unit(seed: int, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=size).astype(np.float32)
    return vec / np.linalg.norm(vec)


def at_cosine(base: np.ndarray, cosine: float, seed: int) -> np.ndarray:
    """A unit vector at exactly ``cosine`` to ``base``."""
    other = unit(seed)
    other = other - (other @ base) * base
    other /= np.linalg.norm(other)
    return (cosine * base + np.sqrt(max(0.0, 1 - cosine ** 2)) * other).astype(np.float32)


# ------------------------------------------------------------------- storage
def test_add_and_count(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    assert mem.size == 0
    result = mem.add("apple", unit(1), image_hash="a")
    assert result["stored"] is True
    assert result["examples_for_label"] == 1
    mem.add("apple", unit(2), image_hash="b")
    mem.add("tomato", unit(3), image_hash="c")
    assert mem.size == 3
    assert mem.counts() == {"apple": 2, "tomato": 1}


def test_persists_across_restarts(tmp_path):
    path = tmp_path / "m.npz"
    first = CorrectionMemory(path)
    first.add("paneer", unit(4), image_hash="x")
    second = CorrectionMemory(path)  # simulates an app restart
    assert second.size == 1
    assert second.counts() == {"paneer": 1}


def test_duplicate_photo_is_not_counted_twice(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    mem.add("apple", unit(5), image_hash="same-bytes")
    again = mem.add("apple", unit(5), image_hash="same-bytes")
    assert again["stored"] is False
    assert "already learned" in again["reason"]
    assert mem.size == 1


def test_rejects_wrong_embedding_size(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    assert mem.add("apple", np.zeros(10, np.float32))["stored"] is False


def test_caps_examples_per_label(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    for i in range(MAX_PER_LABEL + 5):
        mem.add("apple", unit(100 + i), image_hash=f"h{i}")
    assert mem.counts()["apple"] == MAX_PER_LABEL


def test_clear_specific_label_and_everything(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    mem.add("apple", unit(6), image_hash="1")
    mem.add("tomato", unit(7), image_hash="2")
    assert mem.clear("apple")["removed"] == 1
    assert mem.counts() == {"tomato": 1}
    assert mem.clear()["removed"] == 1
    assert mem.size == 0


def test_disabled_memory_stores_nothing(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz", enabled=False)
    assert mem.add("apple", unit(8), image_hash="z")["stored"] is False
    assert mem.size == 0


# --------------------------------------------------------------- the floor
def test_unrelated_example_gets_no_vote(tmp_path):
    """This is what stops a stored tomato turning a potato into a tomato."""
    mem = CorrectionMemory(tmp_path / "m.npz")
    base = unit(9)
    mem.add("tomato", base, image_hash="t")

    assert mem.similarity(at_cosine(base, 0.75, 11)) == {}
    assert mem.similarity(at_cosine(base, 0.88, 12)) == {}
    boosted = mem.similarity(at_cosine(base, 0.95, 13))
    assert "tomato" in boosted
    assert 0.0 < boosted["tomato"] <= 1.0


def test_identical_photo_gets_full_weight(tmp_path):
    mem = CorrectionMemory(tmp_path / "m.npz")
    base = unit(14)
    mem.add("apple", base, image_hash="a")
    assert mem.similarity(base)["apple"] == pytest.approx(1.0, abs=1e-5)


def test_floor_is_the_measured_value():
    # Regression guard: the floor was measured from real photos, not tuned by taste.
    assert SIM_FLOOR == 0.90


# ------------------------------------------------- the confirm-once behaviour
@pytest.fixture
def clip_analyzer(tmp_path):
    from foodai.pipeline import FoodAnalyzer

    if not CLIP_READY:
        pytest.skip("CLIP model files not installed")
    return FoodAnalyzer(
        str(ROOT / "data"),
        classifier_backend="auto",
        clip_dir=str(CLIP_DIR),
        memory_path=str(tmp_path / "memory.npz"),
    )


@needs_clip
def test_confirming_teaches_the_app_and_it_stops_asking(clip_analyzer):
    if not PHOTO.exists():
        pytest.skip("reference photo not available")

    data = PHOTO.read_bytes()
    first = clip_analyzer.analyze_bytes(data)
    assert first["detected"]["memory_examples"] == 0

    confirmed = clip_analyzer.analyze_bytes(data, _options(ingredient="apple"))
    assert confirmed["learning"]["stored"] is True
    assert confirmed["learning"]["examples_for_label"] == 1

    again = clip_analyzer.analyze_bytes(data)
    detected = again["detected"]
    assert detected["key"] == "apple"
    assert detected["known_food"] is True
    assert detected["memory_examples"] == 1
    assert again["identification"]["needs_confirmation"] is False


@needs_clip
def test_memory_survives_a_restart(clip_analyzer, tmp_path):
    from foodai.pipeline import FoodAnalyzer

    if not PHOTO.exists():
        pytest.skip("reference photo not available")
    data = PHOTO.read_bytes()
    clip_analyzer.analyze_bytes(data, _options(ingredient="apple"))

    # Same memory file, brand new analyser: the correction is still there.
    restarted = FoodAnalyzer(
        str(ROOT / "data"), classifier_backend="auto",
        clip_dir=str(CLIP_DIR), memory_path=str(tmp_path / "memory.npz"),
    )
    assert restarted.memory.counts().get("apple") == 1


@needs_clip
def test_unconfirmed_food_is_unaffected(clip_analyzer):
    other = Path("/scratch/work/ds_jpg/validation/000005.jpg") if Path("/scratch/work/ds_jpg/validation/000005.jpg").exists() \
        else ROOT.parent / "eval_data" / "potato" / "potato.jpg"
    if not other.exists():
        pytest.skip("reference photo not available")
    result = clip_analyzer.analyze_bytes(other.read_bytes())
    assert result["detected"]["memory_examples"] == 0
    assert result["detected"]["memory_supported"] is False


# -------------------------------------------------------------------- HTTP
def test_memory_endpoints(client):
    client.post("/api/memory/clear", json={})
    status = client.get("/api/memory").get_json()
    assert status["ok"] is True
    assert "examples" in status["memory"]

    cleared = client.post("/api/memory/clear", json={}).get_json()
    assert cleared["ok"] is True
    assert cleared["remaining"] == 0


def _options(**kwargs):
    from foodai.pipeline import AnalyzeOptions

    return AnalyzeOptions(**kwargs)
