"""Image decoding, sanity checks and produce segmentation.

Everything downstream assumes a BGR uint8 numpy array plus a boolean mask that
marks the food itself. Keeping segmentation in one place means the freshness
features and the classifier always look at the same pixels.

Segmentation is the weakest link in a handcrafted food pipeline, so it is done in
two passes: generate several candidate masks at different distance thresholds,
score every connected region by how much it looks like "the subject of this
photo" (central, high-contrast against the background, large, not glued to the
frame edge), and keep the regions that win. That is what stops the dark interior
of a frying pan from being mistaken for the food sitting in it.
"""

from __future__ import annotations

import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE = 1280
MIN_SIDE = 160
SEG_WORK_SIDE = 512  # segmentation runs here, then the mask is scaled back up


class ImageDecodeError(ValueError):
    """Raised when the upload is not a readable image."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode arbitrary image bytes into a BGR uint8 array, honouring EXIF rotation."""
    if not data:
        raise ImageDecodeError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                backdrop = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(backdrop, im)
            im = im.convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError(
            "That file could not be read as an image. Upload a JPG, PNG or WEBP photo."
        ) from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageDecodeError("The image has an unexpected number of colour channels.")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ImageDecodeError(
            f"The image is only {w}x{h}. Send at least {MIN_SIDE}px on the shorter side "
            "so surface texture is visible."
        )
    return bgr


def downscale(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    """Cap the longest side so feature extraction stays fast and predictable."""
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr
    scale = max_side / float(longest)
    return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _centred_ellipse(h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.42), int(h * 0.42)), 0, 0, 360, 1, -1)
    return mask.astype(bool)


def _clean(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask.astype(bool)


def _components(mask: np.ndarray, min_area_frac: float = 0.01) -> list[dict[str, Any]]:
    total = mask.shape[0] * mask.shape[1]
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out: list[dict[str, Any]] = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        area_frac = area / total
        if area_frac < min_area_frac:
            continue
        out.append({
            "mask": labels == index,
            "area_frac": float(area_frac),
            "centroid": (float(centroids[index][0]), float(centroids[index][1])),
        })
    return out


def _score_component(comp: dict[str, Any], dist_norm: np.ndarray) -> float:
    """How much does this region look like the subject of the photo?

    Centrality, contrast against the estimated background, size, and a penalty for
    regions glued to the frame edge (which is usually table, pan or wall).
    """
    h, w = dist_norm.shape
    cx, cy = comp["centroid"]
    dx = abs(cx - w / 2.0) / (w / 2.0)
    dy = abs(cy - h / 2.0) / (h / 2.0)
    centrality = 1.0 - min(1.0, math.hypot(dx, dy) / math.sqrt(2.0))

    contrast = float(dist_norm[comp["mask"]].mean()) / 255.0
    area_score = min(1.0, comp["area_frac"] / 0.35)

    m = comp["mask"]
    edge_pixels = float(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
    border_touch = min(1.0, edge_pixels / max(1.0, (h + w)))

    return 0.40 * centrality + 0.30 * contrast + 0.20 * area_score - 0.35 * border_touch


def segment_produce(bgr: np.ndarray) -> dict[str, Any]:
    """Return the food mask, plus the individual item masks when there are several.

    ``mask`` is the union used by the freshness features; ``components`` lets the
    classifier look at each item separately instead of averaging a red apple and a
    green apple into one meaningless average colour.
    """
    original_h, original_w = bgr.shape[:2]
    small = downscale(bgr, SEG_WORK_SIDE)
    h, w = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = max(2, min(h, w) // 40)
    border = np.concatenate([
        lab[:band].reshape(-1, 3), lab[-band:].reshape(-1, 3),
        lab[:, :band].reshape(-1, 3), lab[:, -band:].reshape(-1, 3),
    ])
    background = np.median(border, axis=0)
    dist = np.linalg.norm(lab - background, axis=2)
    dist_norm = np.clip(dist / (dist.max() + 1e-6) * 255.0, 0, 255).astype(np.uint8)

    otsu_value, _ = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    percentiles = [float(np.percentile(dist_norm, p)) for p in (55, 70, 85)]
    thresholds = sorted({float(otsu_value), *percentiles})

    best_score = -1e9
    best_components: list[dict[str, Any]] = []
    best_threshold = thresholds[0]
    for threshold in thresholds:
        candidate = _clean(dist_norm > threshold)
        comps = _components(candidate)
        if not comps:
            continue
        scored = [(_score_component(c, dist_norm), c) for c in comps]
        top_score = max(s for s, _ in scored)
        if top_score > best_score:
            best_score = top_score
            best_components = [c for s, c in scored if s >= 0.75 * top_score]
            best_threshold = threshold

    method = "adaptive-threshold"
    if not best_components or best_score < 0.05:
        union_small = _centred_ellipse(h, w)
        best_components = [{"mask": union_small, "area_frac": float(union_small.mean()),
                            "centroid": (w / 2.0, h / 2.0)}]
        method = "centre-crop-fallback"
    else:
        # Cap the item count and drop specks that are much smaller than the main item.
        best_components.sort(key=lambda c: c["area_frac"], reverse=True)
        best_components = best_components[:4]
        largest = best_components[0]["area_frac"]
        best_components = [c for c in best_components if c["area_frac"] >= 0.25 * largest]
        union_small = np.zeros((h, w), bool)
        for comp in best_components:
            union_small |= comp["mask"]

    coverage = float(union_small.mean())
    if method != "centre-crop-fallback" and not (0.02 <= coverage <= 0.98):
        union_small = _centred_ellipse(h, w)
        best_components = [{"mask": union_small, "area_frac": float(union_small.mean()),
                            "centroid": (w / 2.0, h / 2.0)}]
        method = "centre-crop-fallback"
        coverage = float(union_small.mean())

    def upscale(mask_small: np.ndarray) -> np.ndarray:
        if (h, w) == (original_h, original_w):
            return mask_small.astype(bool)
        resized = cv2.resize(mask_small.astype(np.uint8) * 255, (original_w, original_h),
                             interpolation=cv2.INTER_NEAREST)
        return resized > 127

    return {
        "mask": upscale(union_small),
        "components": [upscale(c["mask"]) for c in best_components],
        "component_areas": [round(c["area_frac"], 4) for c in best_components],
        "coverage": coverage,
        "method": method,
        "threshold": best_threshold,
        "component_score": round(float(best_score), 3),
    }
