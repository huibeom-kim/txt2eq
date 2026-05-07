"""Plotting utilities for verifying Fourier reconstructions."""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .fourier import FourierSeries, evaluate


def plot_comparison(
    contour: np.ndarray,
    x_series: FourierSeries,
    y_series: FourierSeries,
    output_path: str,
    n_eval: int = 2048,
    title: str | None = None,
):
    """Plot the original contour next to its Fourier reconstruction."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    closed = np.vstack([contour, contour[:1]])
    axes[0].plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    axes[0].set_aspect("equal")
    axes[0].set_title("Original contour")
    axes[0].grid(True, alpha=0.3)

    t = np.linspace(0.0, 2 * np.pi, n_eval)
    xr = evaluate(x_series, t)
    yr = evaluate(y_series, t)
    axes[1].plot(xr, yr, "b-", lw=1)
    axes[1].set_aspect("equal")
    n_h = len(x_series.terms)
    axes[1].set_title(f"Fourier reconstruction (N={n_h})")
    axes[1].grid(True, alpha=0.3)

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_overlay(
    contour: np.ndarray,
    x_series: FourierSeries,
    y_series: FourierSeries,
    output_path: str,
    n_eval: int = 2048,
):
    """Plot original (gray) with reconstruction (blue) overlaid."""
    fig, ax = plt.subplots(figsize=(6, 6))
    closed = np.vstack([contour, contour[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color="lightgray", lw=2.5, label="original")

    t = np.linspace(0.0, 2 * np.pi, n_eval)
    ax.plot(evaluate(x_series, t), evaluate(y_series, t),
            color="C0", lw=1, label=f"Fourier (N={len(x_series.terms)})")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
