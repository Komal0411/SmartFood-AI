"""Shared fixtures: a data store, an analyser, a Flask client, and synthetic photos.

The test images are generated, not photographed, so the suite runs offline and in
under a second. They are deliberately crude - a red disc is not a tomato - but they
exercise the exact code path a real photo takes, and they let us assert the one
property that matters most: a spoiled-looking image must score below a fresh one.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

# Point the correction memory at a throwaway file before config.py is imported, so
# the test suite can never read or pollute models/learned/memory.npz.
os.environ.setdefault("MEMORY_PATH", str(Path(tempfile.mkdtemp(prefix="smartfood-test-")) / "memory.npz"))

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodai.pipeline import FoodAnalyzer  # noqa: E402
from foodai.store import DataStore  # noqa: E402

DATA_DIR = ROOT / "data"


@pytest.fixture(scope="session")
def store() -> DataStore:
    return DataStore(DATA_DIR)


@pytest.fixture(scope="session")
def analyzer() -> FoodAnalyzer:
    """Deliberately the heuristic backend: deterministic, and it needs no 89 MB model.

    The CLIP backend is exercised separately in test_clip_backend, which skips when
    its files are not present.
    """
    return FoodAnalyzer(
        str(DATA_DIR), food_model=None, freshness_model=None, classifier_backend="heuristic"
    )


@pytest.fixture(scope="session")
def client(analyzer):
    from app import create_app

    application = create_app()
    application.config.update(TESTING=True)
    with application.test_client() as test_client:
        yield test_client


def to_png_bytes(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _base(size: int = 360) -> np.ndarray:
    """Plain light background with a red disc on it."""
    image = np.full((size, size, 3), 236, np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 3, (44, 44, 214), -1)
    cv2.circle(image, (size // 2 - 28, size // 2 - 30), 16, (92, 92, 232), -1)  # specular
    return image


@pytest.fixture
def fresh_image() -> np.ndarray:
    return _base()


def _lesions(image: np.ndarray, count: int, r_min: int, r_max: int, seed: int) -> np.ndarray:
    """Stamp brown, sunken rot lesions onto the produce disc."""
    rng = np.random.default_rng(seed)
    size = image.shape[0]
    centre, radius = size // 2, size // 3
    for _ in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0, radius * 0.88)
        x = int(centre + dist * np.cos(angle))
        y = int(centre + dist * np.sin(angle))
        cv2.circle(image, (x, y), int(rng.integers(r_min, r_max)), (20, 46, 82), -1)
    return image


@pytest.fixture
def mild_image() -> np.ndarray:
    """A few small blemishes: visibly past its best but not rotten."""
    rng = np.random.default_rng(3)
    image = _lesions(_base(), 10, 12, 20, seed=3)
    noise = rng.normal(0, 6, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def spoiled_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    image = _base()
    size = image.shape[0]
    centre, radius = size // 2, size // 3

    # Extensive brown rot across most of the surface.
    image = _lesions(image, 55, 14, 32, seed=7)
    cv2.circle(image, (centre + 40, centre - 30), 46, (18, 40, 74), -1)

    # Desaturated bloom, i.e. the fuzzy grey-white patches mould detection looks for.
    for _ in range(8):
        angle = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0, radius * 0.7)
        x = int(centre + dist * np.cos(angle))
        y = int(centre + dist * np.sin(angle))
        image[max(0, y - 8):y + 8, max(0, x - 8):x + 8] = rng.integers(
            200, 240, size=(16, 16, 3), dtype=np.uint8
        )

    noise = rng.normal(0, 15, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
