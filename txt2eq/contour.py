"""Extract closed contours from binary character images."""

from __future__ import annotations

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def threshold_image(img: np.ndarray, threshold=None, invert: str | bool = "auto") -> np.ndarray:
    """Return a binary image where the character (foreground) is 255."""
    if threshold is None:
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(img, int(threshold), 255, cv2.THRESH_BINARY)

    if invert == "auto":
        if np.mean(binary) > 127:
            binary = 255 - binary
    elif invert is True:
        pass
    else:
        binary = 255 - binary
    return binary


def resample_contour(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polygon to n points uniformly along arc length."""
    closed = np.vstack([points, points[:1]])
    diffs = np.diff(closed, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cumlen = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cumlen[-1]
    if total == 0:
        return np.tile(points[0], (n, 1)).astype(float)

    target = np.linspace(0.0, total, n, endpoint=False)
    out = np.zeros((n, 2), dtype=float)
    for i, t in enumerate(target):
        idx = np.searchsorted(cumlen, t, side="right") - 1
        idx = max(0, min(idx, len(seg_len) - 1))
        if seg_len[idx] == 0:
            out[i] = closed[idx]
        else:
            frac = (t - cumlen[idx]) / seg_len[idx]
            out[i] = closed[idx] + frac * (closed[idx + 1] - closed[idx])
    return out


def extract_contours(
    image,
    target_points: int = 1024,
    mode: str = "largest",
    threshold=None,
    invert: str | bool = "auto",
    min_area: float = 10.0,
):
    """Extract contour(s) from an image.

    Args:
        image: file path or numpy array (grayscale or BGR).
        target_points: number of resampled points per contour.
        mode: 'largest' returns single (N,2) array; 'all' returns list.
        threshold: 0-255 threshold value, or None for Otsu.
        invert: 'auto', True, or False.
        min_area: skip contours with smaller area.

    Returns:
        ndarray of shape (N, 2) if mode == 'largest', else list of such arrays.
        Y is flipped (image-down → math-up) and the centroid bounding box is
        translated to the origin.
    """
    img = load_image(image) if isinstance(image, str) else image
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = threshold_image(img, threshold=threshold, invert=invert)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contour found in image")

    polys = []
    for c in contours:
        c = c.reshape(-1, 2).astype(float)
        if len(c) < 3:
            continue
        area = cv2.contourArea(c.astype(np.float32))
        if area < min_area:
            continue
        polys.append((area, c))
    if not polys:
        raise ValueError("No contour above minimum size")

    polys.sort(key=lambda x: -x[0])
    if mode == "largest":
        polys = polys[:1]

    resampled = [resample_contour(c, target_points) for _, c in polys]

    all_pts = np.vstack(resampled)
    cx = (all_pts[:, 0].min() + all_pts[:, 0].max()) / 2
    cy = (all_pts[:, 1].min() + all_pts[:, 1].max()) / 2

    centered = []
    for c in resampled:
        c = c.copy()
        c[:, 0] -= cx
        c[:, 1] = -(c[:, 1] - cy)  # flip image-y to math-y
        centered.append(c)

    if mode == "largest":
        return centered[0]
    return centered
