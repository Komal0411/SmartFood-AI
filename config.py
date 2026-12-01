"""Application configuration. Override with environment variables in production."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


class Config:
    MAX_CONTENT_LENGTH = 12 * 1024 * 1024  # 12 MB uploads
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
    JSON_SORT_KEYS = False
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")

    DATA_DIR = str(DATA_DIR)
    # Point these at trained weights when you have them. Missing files are fine:
    # the app degrades to the heuristic pipeline and says so in /api/health.
    FOOD_MODEL = os.environ.get("FOOD_MODEL", str(MODEL_DIR / "food_classifier.onnx"))
    # auto: CLIP if its files are present, otherwise the handcrafted scorer.
    # clip / heuristic force one path (useful for comparing them).
    CLASSIFIER_BACKEND = os.environ.get("CLASSIFIER_BACKEND", "auto")
    CLIP_DIR = os.environ.get("CLIP_DIR", str(MODEL_DIR / "clip"))
    HEAD_PATH = os.environ.get("HEAD_PATH", str(MODEL_DIR / "head" / "food_head.npz"))
    # Confirmed corrections are remembered here, so the same food is not asked
    # about twice. Set LEARN_FROM_CORRECTIONS=0 to disable the write side.
    MEMORY_PATH = os.environ.get("MEMORY_PATH", str(MODEL_DIR / "learned" / "memory.npz"))
    LEARN_FROM_CORRECTIONS = os.environ.get("LEARN_FROM_CORRECTIONS", "1") not in {"0", "false", "False"}
    FRESHNESS_MODEL = os.environ.get("FRESHNESS_MODEL", str(MODEL_DIR / "freshness.onnx"))

    DEFAULT_RECIPE_LIMIT = int(os.environ.get("RECIPE_LIMIT", "12"))
    REFERENCE_GRAMS = float(os.environ.get("REFERENCE_GRAMS", "100"))
