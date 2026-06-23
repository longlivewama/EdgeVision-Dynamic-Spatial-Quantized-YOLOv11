"""
config.py — Central configuration for the YOLOv11 Synthetic Two-Class Dataset Generator.
==========================================================================================
Defines ALL tunable parameters as Python dataclasses.

Classes
-------
    Class 0 : square     — Aspect ratio strictly 1:1  (W == H).
                           Represents an ~80 cm × 80 cm real-world target.
    Class 1 : rectangle  — Aspect ratio strictly non-square (W != H).
                           Width/height sampled independently within bounds
                           producing aspect ratios in the range [1.33, 2.33].

Usage
-----
    from generator.config import Config
    cfg = Config()                          # default settings
    cfg.dataset.num_images = 10_000        # override any field
    cfg.square.styles = ["red", "blue"]    # restrict square styles
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Logging setup  (shared across all modules)
# ---------------------------------------------------------------------------

def setup_logging(
    log_level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Configure the root logger with console and optional file handlers.

    Args:
        log_level: Python logging level (e.g. logging.DEBUG, logging.INFO).
        log_file:  If provided, also write log output to this file path.

    Returns:
        The configured logger instance.
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=log_level,
            format=fmt,
            datefmt=datefmt,
            handlers=handlers,
        )
    else:
        root_logger.setLevel(log_level)

    return logging.getLogger("dataset_generator")


# ---------------------------------------------------------------------------
# Multi-class constants  (single source of truth)
# ---------------------------------------------------------------------------

NC: int = 2
NAMES: List[str] = ["square", "rectangle"]

CLASS_SQUARE: int = 0     # strict 1:1 aspect ratio
CLASS_RECT:   int = 1     # non-square, width != height


# ---------------------------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    """Top-level dataset parameters."""

    # Total number of images to generate  (10,000 – 20,000 recommended)
    num_images: int = 15_000

    # Random seed for reproducibility  (None = fully random)
    random_seed: Optional[int] = 42

    # Root output directory
    output_dir: Path = Path("dataset")

    # Directory for custom background images (drop .jpg / .png files here)
    backgrounds_dir: Path = Path("dataset/backgrounds")

    # Train / Validation / Test split ratios  (must sum to 1.0)
    train_ratio: float = 0.70
    valid_ratio: float = 0.20
    test_ratio:  float = 0.10

    # Multi-class definitions — do NOT change without retraining the model
    nc: int = NC
    names: List[str] = field(default_factory=lambda: list(NAMES))

    # Image output format  ("jpg" recommended, "png" for lossless)
    image_format: str = "jpg"

    # JPEG quality  (1–100, only used when image_format == "jpg")
    jpeg_quality: int = 95

    # Available image resolutions  (randomly chosen per image)
    resolutions: List[Tuple[int, int]] = field(default_factory=lambda: [
        (640, 640),
        (800, 800),
        (1024, 1024),
    ])

    # Class balance — probability of generating a square (vs. a rectangle)
    # 0.50 = perfectly balanced 50/50 split as required by spec
    square_prob: float = 0.50

    def __post_init__(self) -> None:
        assert abs(self.train_ratio + self.valid_ratio + self.test_ratio - 1.0) < 1e-6, (
            "Split ratios must sum to 1.0"
        )
        assert 0.0 < self.square_prob < 1.0, "square_prob must be in (0, 1)"
        # Ensure Path objects
        self.output_dir      = Path(self.output_dir)
        self.backgrounds_dir = Path(self.backgrounds_dir)


# ---------------------------------------------------------------------------
# Square Configuration  (Class 0)
# ---------------------------------------------------------------------------

@dataclass
class SquareConfig:
    """
    Parameters governing Class-0 (square) appearance and randomisation.

    Geometry constraint: Width == Height (strict 1:1 aspect ratio).
    The single 'side' dimension is sampled as a fraction of the shorter
    canvas edge using size tiers below.
    """

    # --- Size tiers ---
    # Probabilities for Small / Medium / Large  (must sum to 1.0)
    size_tier_probs: List[float] = field(
        default_factory=lambda: [0.33, 0.34, 0.33]
    )
    # Size range per tier, as fraction of the shorter image dimension
    # Chosen so a 640px canvas yields 64–384 px sides — safely renderable
    size_tier_ranges: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.10, 0.22),   # Small   (64–140 px @ 640)
        (0.22, 0.42),   # Medium (140–269 px @ 640)
        (0.42, 0.60),   # Large  (269–384 px @ 640)
    ])

    # --- Rotation ---
    min_rotation: float = 0.0    # degrees
    max_rotation: float = 360.0  # degrees

    # --- Opacity ---
    min_opacity: float = 0.65
    max_opacity: float = 1.00

    # --- Border ---
    border_prob: float = 0.45
    min_border_thickness_ratio: float = 0.01   # fraction of square side
    max_border_thickness_ratio: float = 0.06

    # --- Minimum placement margin ---
    min_margin: float = 0.02   # fraction of image dimension

    # --- Styles (shared with RectangleConfig) ---
    # All 15 required styles  (must match keys in TextureGenerator._style_map)
    styles: List[str] = field(default_factory=lambda: [
        "matte_black",
        "matte_white",
        "gray",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "metallic",
        "wooden",
        "carbon_fiber",
        "concrete",
        "plastic",
        "glossy",
        "rubber",
    ])

    # Per-style sampling weights  (None = uniform)
    style_probs: Optional[List[float]] = None


# ---------------------------------------------------------------------------
# Rectangle Configuration  (Class 1)
# ---------------------------------------------------------------------------

@dataclass
class RectangleConfig:
    """
    Parameters governing Class-1 (rectangle) appearance and randomisation.

    Geometry constraint: Width != Height (non-square, variable aspect ratio).
    Width and height are sampled INDEPENDENTLY from their respective bounds so
    that any resulting aspect ratio outside 1:1 is naturally achieved.

    The bounds are set so that:
      • The minimum achievable AR is ~1.33  (e.g. 4:3)
      • The maximum achievable AR is ~2.33  (e.g. ~21:9 crop)
      • Both dimensions fit comfortably within a 640×640 canvas
        even after rotation (see max_long_side_frac).

    Implementation note: the generator always assigns the larger sampled
    dimension as 'width' and the smaller as 'height' so that objects are
    always landscape-oriented before rotation is applied.
    """

    # --- Independent dimension bounds (fraction of shorter canvas edge) ---
    # Long side (will become width in landscape orientation)
    min_long_frac:  float = 0.28   # 179 px @ 640
    max_long_frac:  float = 0.58   # 371 px @ 640

    # Short side (will become height in landscape orientation)
    min_short_frac: float = 0.12   # 77 px @ 640
    max_short_frac: float = 0.30   # 192 px @ 640

    # Maximum allowable aspect ratio (long / short).
    # Rejected samples are re-drawn until AR <= this value (typically < 3 tries).
    max_aspect_ratio: float = 2.40

    # Minimum allowable aspect ratio (must be > 1.0 to enforce non-square)
    min_aspect_ratio: float = 1.25

    # --- Rotation ---
    min_rotation: float = 0.0    # degrees
    max_rotation: float = 360.0  # degrees

    # --- Opacity ---
    min_opacity: float = 0.65
    max_opacity: float = 1.00

    # --- Border ---
    border_prob: float = 0.45
    min_border_thickness_ratio: float = 0.01
    max_border_thickness_ratio: float = 0.06

    # --- Minimum placement margin ---
    min_margin: float = 0.02

    # --- Styles (same palette as square — texture logic handles non-uniform dims) ---
    styles: List[str] = field(default_factory=lambda: [
        "matte_black",
        "matte_white",
        "gray",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "metallic",
        "wooden",
        "carbon_fiber",
        "concrete",
        "plastic",
        "glossy",
        "rubber",
    ])

    style_probs: Optional[List[float]] = None


# ---------------------------------------------------------------------------
# Camera Simulation Configuration
# ---------------------------------------------------------------------------

@dataclass
class CameraConfig:
    """Parameters for camera / perspective simulation."""

    # Perspective warp
    perspective_prob: float = 0.70
    min_perspective_strength: float = 0.02   # fraction of image dimension
    max_perspective_strength: float = 0.12

    # Barrel / pincushion lens distortion
    distortion_prob: float = 0.40
    min_distortion_k1: float = -0.15
    max_distortion_k1: float = 0.15


# ---------------------------------------------------------------------------
# Lighting Configuration
# ---------------------------------------------------------------------------

@dataclass
class LightingConfig:
    """Parameters for lighting simulation."""

    lighting_types: List[str] = field(default_factory=lambda: [
        "indoor",
        "outdoor_morning",
        "outdoor_afternoon",
        "night",
        "low_light",
        "strong_sunlight",
        "flash",
    ])
    # Sampling weights for each lighting type  (same length as lighting_types)
    lighting_probs: List[float] = field(default_factory=lambda: [
        0.20, 0.15, 0.15, 0.10, 0.10, 0.15, 0.15,
    ])

    # Shadow
    shadow_prob: float = 0.50
    shadow_types: List[str] = field(default_factory=lambda: ["soft", "hard"])

    # Vignette (applied in AugmentationPipeline)
    vignette_prob: float = 0.35
    min_vignette_strength: float = 0.20
    max_vignette_strength: float = 0.80


# ---------------------------------------------------------------------------
# Background Configuration
# ---------------------------------------------------------------------------

@dataclass
class BackgroundConfig:
    """Parameters for background generation."""

    procedural_types: List[str] = field(default_factory=lambda: [
        "solid",
        "gradient",
        "noise",
        "wood",
        "concrete",
        "tiles",
        "desk",
        "floor",
        "wall",
        "metal",
        "fabric",
        "paper",
        "plastic",
        "stone",
        "carpet",
        "pavement",
        "grass",
        "asphalt",
    ])

    # Probability of using a custom background image (when any exist in backgrounds_dir)
    custom_bg_prob: float = 0.30


# ---------------------------------------------------------------------------
# Augmentation Configuration
# ---------------------------------------------------------------------------

@dataclass
class AugmentationConfig:
    """Albumentations pipeline — per-augmentation trigger probabilities."""

    # --- Blur ---
    gaussian_blur_prob: float = 0.25
    motion_blur_prob:   float = 0.20
    median_blur_prob:   float = 0.15

    # --- Noise ---
    gaussian_noise_prob: float = 0.30
    iso_noise_prob:      float = 0.20

    # --- Compression ---
    jpeg_compression_prob: float = 0.25

    # --- Photometric ---
    brightness_contrast_prob: float = 0.50
    gamma_prob:               float = 0.25
    hue_saturation_prob:      float = 0.35

    # --- Spatial (bbox-aware) ---
    affine_prob: float = 0.20

    # --- Environmental ---
    random_shadow_prob: float = 0.20
    fog_prob:           float = 0.10
    rain_prob:          float = 0.08

    # --- Special effects (custom, post-augmentation) ---
    dust_prob:                  float = 0.12
    vignette_prob:              float = 0.20
    chromatic_aberration_prob:  float = 0.15

    # --- Occlusion ---
    random_occlusion_prob: float = 0.25
    occlusion_min_ratio:   float = 0.05   # fraction of image area per patch
    occlusion_max_ratio:   float = 0.30

    cutout_prob:           float = 0.15
    cutout_num_holes:      int   = 3
    cutout_max_size_ratio: float = 0.10


# ---------------------------------------------------------------------------
# Master Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """
    Master configuration — compose all sub-configs here.

    Example customisation:
        cfg = Config()
        cfg.dataset.num_images = 10_000
        cfg.dataset.random_seed = None          # fully random
        cfg.augmentation.fog_prob = 0.0         # disable fog
        cfg.dataset.square_prob = 0.60          # 60% squares, 40% rectangles
    """

    dataset:     DatasetConfig     = field(default_factory=DatasetConfig)
    square:      SquareConfig      = field(default_factory=SquareConfig)
    rectangle:   RectangleConfig   = field(default_factory=RectangleConfig)
    camera:      CameraConfig      = field(default_factory=CameraConfig)
    lighting:    LightingConfig    = field(default_factory=LightingConfig)
    background:  BackgroundConfig  = field(default_factory=BackgroundConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    # Logging
    log_level: int = logging.INFO
    log_file: Optional[str] = "generation.log"

    def get_logger(self) -> logging.Logger:
        """Set up and return the configured logger."""
        return setup_logging(self.log_level, self.log_file)
