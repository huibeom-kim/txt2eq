"""Format Fourier series as Desmos-compatible LaTeX equations.

Output style follows the convention used in many Desmos artwork posts, e.g.:
    X(t) = 17/31\\sin(235/57-32t) + ... - 6805/54\\sin(2t+1/145) + ...
"""

from __future__ import annotations

import math
from fractions import Fraction

from .fourier import FourierSeries, HarmonicTerm


def to_fraction(value: float, max_denom: int = 1000) -> Fraction:
    return Fraction(value).limit_denominator(max_denom)


def fmt_frac(frac: Fraction) -> str:
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _term_to_latex(term: HarmonicTerm, t_var: str, max_denom: int):
    """Render one harmonic as (sign, body) so the surrounding code can join."""
    amp = term.amplitude
    phase = term.phase
    k = term.k

    # Collapse possible negative amplitude into a phase shift (we always emit
    # a non-negative amplitude in the body, then choose the sign separately).
    if amp < 0:
        amp = -amp
        phase = phase + math.pi

    # Normalize phase to (-π, π]
    phase = ((phase + math.pi) % (2 * math.pi)) - math.pi

    sign = "+"

    # Choose between two equivalent forms so the constant inside sin(...)
    # stays small and positive when possible:
    #
    #   form A : sin(k t + p)        with p in [-π/2, π/2]
    #   form B : sin(c - k t)        equivalent to sin(k t + (π - c))
    #            i.e. c = π - p ∈ [π/2, 3π/2]   when p ∈ [-π/2, π/2]
    #            or   c = π - p ∈ [0, π/2]      when p ∈ [π/2, π]
    #
    # Strategy:
    #   * |phase| ≤ π/2  →  form A (small "+p" or "-p")
    #   * π/2 < phase ≤ π →  form B with c = π - phase ∈ [0, π/2)
    #   * -π < phase < -π/2 → flip sign and use form A with phase+π
    if abs(phase) <= math.pi / 2:
        body = _format_pos_freq(amp, phase, k, t_var, max_denom)
    elif phase > math.pi / 2:
        c = math.pi - phase  # in [0, π/2)
        body = _format_neg_freq(amp, c, k, t_var, max_denom)
    else:  # phase < -π/2
        sign = "-"
        body = _format_pos_freq(amp, phase + math.pi, k, t_var, max_denom)

    return sign, body


def _format_pos_freq(amplitude: float, phase: float, k: int, t_var: str, max_denom: int) -> str:
    R = to_fraction(amplitude, max_denom)
    p = to_fraction(phase, max_denom)
    if p == 0:
        return f"{fmt_frac(R)}\\sin({k}{t_var})"
    if p > 0:
        return f"{fmt_frac(R)}\\sin({k}{t_var}+{fmt_frac(p)})"
    return f"{fmt_frac(R)}\\sin({k}{t_var}-{fmt_frac(-p)})"


def _format_neg_freq(amplitude: float, c: float, k: int, t_var: str, max_denom: int) -> str:
    R = to_fraction(amplitude, max_denom)
    cf = to_fraction(c, max_denom)
    if cf == 0:
        # sin(-kt) = -sin(kt). Keep convention by emitting -sin(kt).
        return f"-{fmt_frac(R)}\\sin({k}{t_var})"
    return f"{fmt_frac(R)}\\sin({fmt_frac(cf)}-{k}{t_var})"


def format_series(
    series: FourierSeries,
    var_name: str = "X",
    t_var: str = "t",
    max_denom: int = 1000,
    threshold: float = 1e-6,
    include_dc: bool = True,
) -> str:
    """Return one line of LaTeX: NAME(t)=...  (Desmos-friendly)."""
    parts: list[tuple[str, str]] = []

    if include_dc and abs(series.dc) > threshold:
        d = to_fraction(series.dc, max_denom)
        if d > 0:
            parts.append(("+", fmt_frac(d)))
        else:
            parts.append(("-", fmt_frac(-d)))

    for term in series.terms:
        if term.amplitude < threshold:
            continue
        sign, body = _term_to_latex(term, t_var, max_denom)
        parts.append((sign, body))

    head = f"{var_name}\\left({t_var}\\right)="
    if not parts:
        return head + "0"

    out = [head]
    for i, (sign, body) in enumerate(parts):
        if i == 0:
            out.append(body if sign == "+" else f"-{body}")
        else:
            out.append(f"{sign}{body}")
    return "".join(out)


def format_xy(
    x_series: FourierSeries,
    y_series: FourierSeries,
    max_denom: int = 1000,
    threshold: float = 1e-6,
    t_var: str = "t",
) -> str:
    """Return the full Desmos parametric block (parametric line + X(t) + Y(t))."""
    return "\n\n".join(
        [
            r"\left(X\left(t\right),Y\left(t\right)\right)",
            format_series(x_series, "X", t_var, max_denom, threshold),
            format_series(y_series, "Y", t_var, max_denom, threshold),
        ]
    )
