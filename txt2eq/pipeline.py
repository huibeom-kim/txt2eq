"""End-to-end pipeline: image -> contour -> Fourier series."""

from __future__ import annotations

from .contour import extract_contours
from .fourier import fit_fourier, FourierSeries


def image_to_equation(
    image,
    n_harmonics: int = 32,
    n_samples: int = 1024,
    threshold=None,
    invert: str | bool = "auto",
) -> tuple:
    """Convert an image to (contour, X-series, Y-series).

    Args:
        image: path or ndarray (grayscale/BGR).
        n_harmonics: number of harmonics to keep per coordinate.
        n_samples: number of samples taken along the contour.
    """
    contour = extract_contours(
        image,
        target_points=n_samples,
        mode="largest",
        threshold=threshold,
        invert=invert,
    )
    x_series = fit_fourier(contour[:, 0], n_harmonics)
    y_series = fit_fourier(contour[:, 1], n_harmonics)
    return contour, x_series, y_series
