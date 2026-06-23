#!/usr/bin/env python3
"""
run_generator.py — Command-line entry point for the YOLOv11 Synthetic Two-Class
(Square & Rectangle) Dataset Generator.

Run with defaults:
    python run_generator.py

Customise via arguments:
    python run_generator.py --num-images 10000 --output-dir my_dataset
    python run_generator.py --num-images 20000 --seed 123 --format png
    python run_generator.py --num-images 5 --output-dir smoke_test

Two-class output
----------------
Every generated image contains exactly ONE object (either a square or a rectangle)
selected at random with equal probability (50/50 by default).

    Class 0 : square     — strict 1:1 aspect ratio, ~80 cm × 80 cm real-world target
    Class 1 : rectangle  — variable non-square AR (≈ 1.33 – 2.33)

The --square-prob flag allows adjusting the class balance if desired.

All arguments override the corresponding field in Config() without modifying
any source file.  For deeper customisation, edit generator/config.py directly.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the package is importable when running from the project root
sys.path.insert(0, str(Path(__file__).parent))

from generator.config import Config
from generator.generator import DatasetGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_generator",
        description=(
            "YOLOv11 Synthetic Two-Class Dataset Generator. "
            "Generates images of squares (class 0) and rectangles (class 1) "
            "with randomized textures, lighting, and camera simulation."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--num-images", "-n",
        type=int,
        default=15_000,
        metavar="N",
        help="Total number of images to generate (10,000–20,000 recommended).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("dataset"),
        metavar="DIR",
        help="Root directory for the generated dataset.",
    )
    parser.add_argument(
        "--backgrounds-dir", "-b",
        type=Path,
        default=Path("dataset/backgrounds"),
        metavar="DIR",
        help="Directory containing optional custom background images.",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        metavar="SEED",
        help="Random seed for reproducibility.  Pass -1 for fully random.",
    )
    parser.add_argument(
        "--format", "-f",
        choices=["jpg", "png"],
        default="jpg",
        dest="image_format",
        help="Output image format.",
    )
    parser.add_argument(
        "--jpeg-quality", "-q",
        type=int,
        default=95,
        metavar="Q",
        help="JPEG quality (1–100).  Only used when --format=jpg.",
    )
    parser.add_argument(
        "--square-prob",
        type=float,
        default=0.50,
        metavar="P",
        help=(
            "Probability [0–1] of generating a square on each image. "
            "The complementary probability (1 - P) governs rectangles. "
            "Default 0.50 yields a balanced 50/50 split."
        ),
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="generation.log",
        metavar="FILE",
        help="Path for the log file.  Pass '' to disable file logging.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate square-prob range
    if not (0.0 < args.square_prob < 1.0):
        print(
            f"[ERROR] --square-prob must be strictly between 0 and 1, "
            f"got {args.square_prob}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Build config from defaults, then apply CLI overrides
    cfg = Config()
    cfg.dataset.num_images      = args.num_images
    cfg.dataset.output_dir      = args.output_dir
    cfg.dataset.backgrounds_dir = args.backgrounds_dir
    cfg.dataset.random_seed     = None if args.seed == -1 else args.seed
    cfg.dataset.image_format    = args.image_format
    cfg.dataset.jpeg_quality    = args.jpeg_quality
    cfg.dataset.square_prob     = args.square_prob
    cfg.log_level               = logging.DEBUG if args.verbose else logging.INFO
    cfg.log_file                = args.log_file or None

    # Initialise logging
    cfg.get_logger()

    # Run
    gen = DatasetGenerator(cfg)
    gen.generate()


if __name__ == "__main__":
    main()
