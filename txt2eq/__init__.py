"""txt2eq - Convert characters in images to parametric (Fourier-series) equations."""

from .contour import extract_contours
from .fourier import fit_fourier, evaluate, FourierSeries, HarmonicTerm
from .formatter import format_series, format_xy
from .pipeline import image_to_equation

__all__ = [
    "extract_contours",
    "fit_fourier",
    "evaluate",
    "FourierSeries",
    "HarmonicTerm",
    "format_series",
    "format_xy",
    "image_to_equation",
]

__version__ = "0.1.0"
