"""Command-line interface for txt2eq."""

from __future__ import annotations

import argparse
import os
import sys

from .formatter import format_xy
from .pipeline import image_to_equation
from .visualize import plot_comparison, plot_overlay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="txt2eq",
        description="Convert characters in an image to parametric (Fourier) equations.",
    )
    parser.add_argument("image", help="Path to input image (any format OpenCV reads).")
    parser.add_argument("-n", "--harmonics", type=int, default=32,
                        help="Number of Fourier harmonics per coordinate (default: 32).")
    parser.add_argument("-s", "--samples", type=int, default=1024,
                        help="Number of contour samples (default: 1024).")
    parser.add_argument("-d", "--max-denom", type=int, default=500,
                        help="Max denominator for fraction formatting (default: 500).")
    parser.add_argument("-t", "--threshold", type=int, default=None,
                        help="Binary threshold (0-255). Default: Otsu.")
    parser.add_argument("--invert", choices=["auto", "yes", "no"], default="auto",
                        help="Invert image. 'auto' detects polarity from mean intensity.")
    parser.add_argument("-o", "--output", default=None,
                        help="Write the equation text to this file.")
    parser.add_argument("-p", "--plot", default=None,
                        help="Save side-by-side comparison PNG to this path.")
    parser.add_argument("--overlay", default=None,
                        help="Save overlay (original + reconstruction) PNG.")
    args = parser.parse_args(argv)

    if not os.path.exists(args.image):
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 1

    invert = {"auto": "auto", "yes": True, "no": False}[args.invert]

    contour, x_series, y_series = image_to_equation(
        args.image,
        n_harmonics=args.harmonics,
        n_samples=args.samples,
        threshold=args.threshold,
        invert=invert,
    )

    eq_text = format_xy(x_series, y_series, max_denom=args.max_denom)
    print(eq_text)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(eq_text + "\n")
        print(f"\n[saved equation to {args.output}]", file=sys.stderr)

    if args.plot:
        plot_comparison(contour, x_series, y_series, args.plot)
        print(f"[saved comparison plot to {args.plot}]", file=sys.stderr)

    if args.overlay:
        plot_overlay(contour, x_series, y_series, args.overlay)
        print(f"[saved overlay plot to {args.overlay}]", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
