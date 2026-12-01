"""CLIP backend tests.

Skipped unless the model files are installed, so the default suite stays fast and
deterministic. Install with:

    pip install -r requirements-clip.txt
    python scripts/setup_clip.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from foodai.clip_classifier import ClipZeroShot
from foodai.pipeline import FoodAnalyzer

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "models" / "clip"

pytestmark = pytest.mark.skipif(
    not (CLIP_DIR / "vision_model_quantized.onnx").exists()
    or not (CLIP_DIR / "text_embeds.npz").exists(),
    reason="CLIP model files not installed (run scripts/setup_clip.py)",
)


@pytest.fixture(scope="module")
def clip() -> ClipZeroShot:
    return ClipZeroShot(CLIP_DIR)


def _disc(bgr_colour: tuple[int, int, int], size: int = 360) -> np.ndarray:
    image = np.full((size, size, 3), 238, np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 3, bgr_colour, -1)
    return image


def test_clip_loads(clip):
    assert clip.available
    assert len(clip.keys) > 50
    assert clip.embeddings.shape[1] == 512


def test_clip_returns_ranked_candidates(clip):
    results = clip.classify(_disc((44, 44, 214)), top_k=4)
    assert results is not None
    assert len(results) == 4
    confidences = [r["confidence"] for r in results]
    assert confidences == sorted(confidences, reverse=True)
    assert all(0.0 <= c <= 1.0 for c in confidences)
    assert all(r["key"] in clip.keys for r in results)


def test_clip_red_disc_is_a_red_thing(clip):
    """A saturated red disc must land on red produce, not on a pale grain."""
    keys = [r["key"] for r in clip.classify(_disc((44, 44, 214)), top_k=3)]
    assert keys[0] in {"tomato", "strawberry", "apple", "green_chilli", "mutton", "kidney_bean"}


def test_clip_yellow_disc_is_a_yellow_thing(clip):
    keys = [r["key"] for r in clip.classify(_disc((60, 200, 235)), top_k=3)]
    assert keys[0] in {"banana", "lemon", "sweet_corn", "mango", "bell_pepper", "oil", "turmeric"}


def test_auto_backend_prefers_clip():
    analyzer = FoodAnalyzer(str(ROOT / "data"), classifier_backend="auto")
    assert analyzer.identifier.active_backend.startswith("clip")


def test_heuristic_backend_still_available():
    analyzer = FoodAnalyzer(str(ROOT / "data"), classifier_backend="heuristic")
    assert analyzer.identifier.active_backend == "colour-texture-shape heuristic"


def test_analyze_uses_clip_and_confirms_only_when_unsure():
    analyzer = FoodAnalyzer(str(ROOT / "data"), classifier_backend="auto")
    from foodai.imageio import decode_image
    from tests.conftest import to_png_bytes  # noqa: F401  (kept for parity with other tests)

    payload = analyzer.analyze_bytes(to_png_bytes(_disc((44, 44, 214))))
    assert payload["detected"]["method"].startswith("clip")
    assert payload["identification"]["source"] == "automatic"
    detected = payload["detected"]
    # The ask is driven by the model's own uncertainty, not by a fixed rule.
    assert payload["identification"]["needs_confirmation"] is (
        detected["low_confidence"] or detected["ambiguous"]
    )
