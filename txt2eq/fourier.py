"""Fit a 1-D Fourier series to a real-valued periodic signal."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class HarmonicTerm:
    k: int            # harmonic frequency, >= 1
    amplitude: float  # >= 0
    phase: float      # radians, normalized to (-π, π]


@dataclass
class FourierSeries:
    """1-D Fourier series of the form: dc + Σ R_k sin(k·t + φ_k), t ∈ [0, 2π]."""
    dc: float
    terms: list = field(default_factory=list)


def fit_fourier(signal: np.ndarray, n_harmonics: int) -> FourierSeries:
    """Fit a Fourier series to a periodic signal of length N.

    The signal is assumed sampled at t_n = 2π·n/N.
    """
    sig = np.asarray(signal, dtype=float)
    N = len(sig)
    if N < 2:
        raise ValueError("signal length must be >= 2")

    F = np.fft.fft(sig)
    dc = F[0].real / N

    max_k = min(n_harmonics, N // 2)
    terms = []
    for k in range(1, max_k + 1):
        a_k = 2.0 * F[k].real / N      # cos(k·t) coefficient
        b_k = -2.0 * F[k].imag / N     # sin(k·t) coefficient
        if N % 2 == 0 and k == N // 2:
            a_k *= 0.5
            b_k *= 0.5
        R = float(np.hypot(a_k, b_k))
        phi = float(np.arctan2(a_k, b_k))
        # phi already in (-π, π]
        terms.append(HarmonicTerm(k=k, amplitude=R, phase=phi))
    return FourierSeries(dc=float(dc), terms=terms)


def evaluate(series: FourierSeries, t):
    """Evaluate the series at scalar or array t."""
    t_arr = np.asarray(t, dtype=float)
    out = np.full_like(t_arr, series.dc) if t_arr.ndim else float(series.dc)
    for term in series.terms:
        out = out + term.amplitude * np.sin(term.k * t_arr + term.phase)
    return out
