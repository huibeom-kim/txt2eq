"""Smoke tests for the txt2eq pipeline."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from txt2eq import fit_fourier, evaluate, format_xy, image_to_equation
from txt2eq.contour import resample_contour


def test_resample_contour_uniform():
    # Square: 4 corner points, resample to 16
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    out = resample_contour(sq, 16)
    assert out.shape == (16, 2)
    # Distances between consecutive resampled points should be roughly equal.
    closed = np.vstack([out, out[:1]])
    d = np.hypot(*np.diff(closed, axis=0).T)
    assert d.std() < 1e-6


def test_fit_fourier_circle():
    # Circle of radius 5
    n = 256
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 5 * np.cos(t)
    y = 5 * np.sin(t)
    sx = fit_fourier(x, n_harmonics=8)
    sy = fit_fourier(y, n_harmonics=8)
    # The k=1 harmonic should dominate; others should be ~0.
    assert abs(sx.terms[0].amplitude - 5.0) < 1e-6
    assert abs(sy.terms[0].amplitude - 5.0) < 1e-6
    for term in sx.terms[1:]:
        assert term.amplitude < 1e-6
    # Reconstruction matches.
    assert np.allclose(evaluate(sx, t), x, atol=1e-6)
    assert np.allclose(evaluate(sy, t), y, atol=1e-6)


def test_format_xy_runs():
    n = 128
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 3 * np.cos(t)
    y = 4 * np.sin(t) + 2 * np.cos(2 * t)
    sx = fit_fourier(x, 8)
    sy = fit_fourier(y, 8)
    text = format_xy(sx, sy, max_denom=200)
    assert r"\sin" in text
    assert "X\\left(t\\right)=" in text
    assert "Y\\left(t\\right)=" in text


def test_image_to_equation_pi():
    img = os.path.join(ROOT, "examples", "pi.png")
    if not os.path.exists(img):
        return  # sample not generated
    contour, sx, sy = image_to_equation(img, n_harmonics=24, n_samples=512)
    assert contour.shape == (512, 2)
    assert len(sx.terms) == 24
    # Reconstruction should be close to the contour at the sample points.
    t = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    rx = evaluate(sx, t)
    ry = evaluate(sy, t)
    err = np.hypot(rx - contour[:, 0], ry - contour[:, 1])
    diag = np.hypot(*(contour.max(0) - contour.min(0)))
    assert err.mean() / diag < 0.05  # mean error < 5% of diagonal


if __name__ == "__main__":
    test_resample_contour_uniform()
    test_fit_fourier_circle()
    test_format_xy_runs()
    test_image_to_equation_pi()
    print("all tests passed")
