"""Low-level visual features computed inside the produce mask.

These are the numbers the freshness scorer and the fallback classifier reason
over. They are deliberately simple, cheap and explainable: a spoilage claim the
user cannot inspect is not worth making, and a food identification the user cannot
argue with is worse than useless. Each feature maps to something visible.
"""

from __future__ import annotations

import cv2
import numpy as np

_EPS = 1e-6


def circular_mean_deg(hue_deg: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted circular mean and dispersion of hue, in degrees.

    Dispersion rises when the surface is patchy, which is what bruising, blotches
    and uneven ripening look like - and also when two differently coloured items
    (a red apple and a green one) are averaged together.
    """
    ang = np.deg2rad(hue_deg)
    wsum = float(weights.sum()) + _EPS
    x = float((weights * np.cos(ang)).sum()) / wsum
    y = float((weights * np.sin(ang)).sum()) / wsum
    mean = float(np.rad2deg(np.arctan2(y, x)) % 360.0)
    r = float(np.clip(np.hypot(x, y), 1e-6, 1.0))
    dispersion = float(np.rad2deg(np.sqrt(-2.0 * np.log(r))))
    return mean, dispersion


def hue_distance(a: float, b: float) -> float:
    """Shortest angular distance between two hue values, in degrees."""
    d = abs((a - b) % 360.0)
    return float(min(d, 360.0 - d))


def local_std(gray: np.ndarray, window: int = 7) -> np.ndarray:
    """Per-pixel local standard deviation - a cheap texture-energy map."""
    g = gray.astype(np.float32) / 255.0
    mean = cv2.blur(g, (window, window))
    mean_sq = cv2.blur(g * g, (window, window))
    return np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None))


def shape_features(mask: np.ndarray) -> dict[str, float]:
    """Geometry of the food region: is it a circle, a slab, or a long stick?

    Circularity separates an apple from a strawberry; solidity separates a tapered
    berry from a round fruit; extent separates a cut slab of paneer from an oval
    egg; aspect ratio separates a carrot from a potato.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"circularity": 0.0, "solidity": 0.0, "extent": 0.0, "aspect": 1.0}

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    _, _, w, h = cv2.boundingRect(contour)

    circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    solidity = (area / hull_area) if hull_area > 0 else 0.0
    extent = (area / (w * h)) if w * h > 0 else 0.0
    aspect = (w / h) if h > 0 else 1.0

    return {
        "circularity": round(float(np.clip(circularity, 0.0, 1.0)), 4),
        "solidity": round(float(np.clip(solidity, 0.0, 1.0)), 4),
        "extent": round(float(np.clip(extent, 0.0, 1.0)), 4),
        "aspect": round(float(aspect), 4),
    }


def extract_features(bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute colour, texture, shape and spoilage-cue features inside ``mask``."""
    if mask.sum() < 50:
        mask = np.ones(bgr.shape[:2], bool)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[..., 0] * 2.0  # OpenCV hue is 0-179; convert to degrees
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    texture = local_std(gray)

    h_m, s_m, v_m, mag_m = hue[mask], sat[mask], val[mask], mag[mask]
    tex_m = texture[mask]
    n = float(h_m.size)

    mean_hue, hue_dispersion = circular_mean_deg(h_m, s_m * v_m)

    # Brown / olive / dark patches: the classic oxidation and rot signature.
    # Hue band narrowed to 10-50 deg and brightness to <=0.55: dark red fruit and
    # shadowed flesh sit just outside it, and used to read as "browning".
    brown = ((h_m >= 10) & (h_m <= 50) & (s_m >= 0.15) & (v_m <= 0.55)).sum() / n
    dark = (v_m <= 0.22).sum() / n

    # Mould: a desaturated, fuzzy patch that is *brighter than the food around it*.
    # The relative test matters - a uniformly pale food (paneer, egg white, rice)
    # is desaturated and bright everywhere, and an absolute brightness test would
    # call the whole item mouldy.
    mag_cut = float(np.percentile(mag_m, 60)) if mag_m.size else 0.0
    mould_floor = max(0.55, float(np.median(v_m)) + 0.12)
    mould_mask = (s_m <= 0.18) & (v_m >= mould_floor) & (v_m <= 0.97) & (mag_m >= mag_cut)
    mould = float(mould_mask.sum()) / n

    # Specular highlights. Rises with surface slime, ice glaze and leathery skin.
    # Measured relative to the food's own brightness: a uniformly white slab of
    # paneer is not "covered in highlights", it is simply white.
    gloss_cut = max(0.93, float(np.median(v_m)) + 0.10)
    gloss = float(((v_m >= gloss_cut) & (s_m <= 0.40)).sum()) / n

    roughness = float(mag_m.mean()) / 255.0
    edge_density = float((mag_m > 60).mean())

    histogram = np.bincount(np.clip((gray[mask] // 32).astype(np.int32), 0, 7), minlength=8)
    probabilities = histogram / max(histogram.sum(), 1)
    entropy = float(-(probabilities[probabilities > 0] * np.log2(probabilities[probabilities > 0])).sum())

    features = {
        "mean_hue_deg": round(mean_hue, 2),
        "hue_dispersion_deg": round(hue_dispersion, 2),
        "mean_sat": round(float(s_m.mean()), 4),
        "mean_val": round(float(v_m.mean()), 4),
        "sat_std": round(float(s_m.std()), 4),
        "sat_high_ratio": round(float((s_m >= 0.50).mean()), 4),
        "browning_ratio": round(float(brown), 4),
        "dark_ratio": round(float(dark), 4),
        "mould_ratio": round(mould, 5),
        "gloss_ratio": round(gloss, 4),
        "roughness": round(roughness, 4),
        "local_std": round(float(tex_m.mean()), 4),
        "edge_density": round(edge_density, 4),
        "entropy": round(entropy, 3),
        "sharpness": round(sharpness, 1),
        "mask_coverage": round(float(mask.mean()), 4),
        "pixels": int(mask.sum()),
    }
    features.update(shape_features(mask))
    return features
