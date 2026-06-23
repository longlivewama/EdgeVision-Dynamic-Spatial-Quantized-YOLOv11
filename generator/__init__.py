"""
YOLOv11 Synthetic Square Dataset Generator
==========================================
A production-quality, modular pipeline for generating synthetic datasets
for YOLOv11 object detection training.

Package structure:
    config.py              - Central configuration (all tunable parameters)
    background_generator.py - 18+ procedural background types + custom images
    texture_generator.py   - 15+ square texture/style renderers
    augmentation.py        - Albumentations-based augmentation pipeline
    label_generator.py     - Rotation-aware YOLO bounding box computation
    generator.py           - Main orchestrator and entry point
"""

from .config import (
    AugmentationConfig,
    BackgroundConfig,
    CameraConfig,
    Config,
    DatasetConfig,
    LightingConfig,
    SquareConfig,
    setup_logging,
)
from .generator import DatasetGenerator

__all__ = [
    "Config",
    "DatasetConfig",
    "SquareConfig",
    "CameraConfig",
    "LightingConfig",
    "BackgroundConfig",
    "AugmentationConfig",
    "DatasetGenerator",
    "setup_logging",
]

__version__ = "1.0.0"
__author__ = "Synthetic Dataset Generator"
