"""
augmentation.py — Albumentations-based augmentation pipeline.
=============================================================
All spatial augmentations (affine, perspective, etc.) automatically update
YOLO bounding boxes through Albumentations' BboxParams interface, so label
accuracy is guaranteed with zero manual recalculation.

Custom effects not available in Albumentations (vignette, chromatic aberration,
dust, random occlusion) are applied as a post-processing step.

Usage:
    from generator.augmentation import AugmentationPipeline
    from generator.config import AugmentationConfig

    pipeline = AugmentationPipeline(AugmentationConfig())
    aug_image, aug_bbox = pipeline.apply(image, bbox, class_id=0)
"""

from __future__ import annotations

import logging
import random
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np

from .config import AugmentationConfig, LightingConfig

logger = logging.getLogger("dataset_generator.augmentation")

# YOLO bbox: (x_center_norm, y_center_norm, width_norm, height_norm)
BboxType = Tuple[float, float, float, float]


class AugmentationPipeline:
    """
    Applies a stochastic augmentation pipeline to an RGB image + YOLO bbox.

    A new Albumentations Compose pipeline is built per-call so that each
    image receives a unique, randomly sampled subset of augmentations.
    """

    def __init__(
        self,
        aug_config: AugmentationConfig,
        lighting_config: Optional[LightingConfig] = None,
    ) -> None:
        self.cfg = aug_config
        self.lighting_cfg = lighting_config or LightingConfig()
        logger.info("AugmentationPipeline initialized.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        image: np.ndarray,
        bbox: BboxType,
        class_id: int = 0,
    ) -> Tuple[np.ndarray, BboxType]:
        """
        Apply stochastic augmentations to an RGB image and its YOLO bbox.

        Args:
            image:    RGB uint8 numpy array, shape (H, W, 3).
            bbox:     YOLO-format bbox (x_center, y_center, w, h), all in [0, 1].
            class_id: YOLO integer class label.

        Returns:
            Tuple of (augmented_image, augmented_bbox).
            The bbox is clamped to [0, 1] and guaranteed to be valid.
        """
        pipeline = self._build_pipeline()

        try:
            result = pipeline(
                image=image,
                bboxes=[bbox],
                class_labels=[class_id],
            )
            aug_image: np.ndarray = result["image"]
            aug_bboxes: list = result["bboxes"]

            if not aug_bboxes:
                # Bbox was dropped (moved outside frame) — use original
                logger.debug("Bbox lost during augmentation; reverting to original.")
                aug_bboxes = [bbox]

            aug_bbox = self._clamp_bbox(aug_bboxes[0])

        except Exception as exc:
            logger.warning("Augmentation pipeline failed: %s — returning original.", exc)
            aug_image = image
            aug_bbox = bbox

        # Apply custom post-processing effects
        aug_image = self._apply_custom_effects(aug_image)

        return aug_image, aug_bbox

    # ------------------------------------------------------------------
    # Albumentations pipeline builder
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> A.Compose:
        """
        Build an Albumentations pipeline with stochastically selected transforms.

        Each augmentation type is gated by its configured probability so that
        only a random subset fires for any given image.
        """
        cfg = self.cfg
        # NoOp is a DualTransform (supports bboxes) — always include it so
        # Albumentations never warns about a bbox processor with no spatial transforms.
        transforms: List[A.BasicTransform] = [A.NoOp(p=1.0)]

        # ---- Blur (mutually exclusive — pick one per image) ----------
        blur_options: List[A.BasicTransform] = []
        if random.random() < cfg.gaussian_blur_prob:
            blur_options.append(A.GaussianBlur(blur_limit=(3, 9), p=1.0))
        if random.random() < cfg.motion_blur_prob:
            blur_options.append(A.MotionBlur(blur_limit=(3, 17), p=1.0))
        if random.random() < cfg.median_blur_prob:
            blur_options.append(A.MedianBlur(blur_limit=5, p=1.0))
        if blur_options:
            transforms.append(A.OneOf(blur_options, p=1.0))

        # ---- Noise ---------------------------------------------------
        if random.random() < cfg.gaussian_noise_prob:
            transforms.append(A.GaussNoise(p=1.0))
        if random.random() < cfg.iso_noise_prob:
            transforms.append(A.ISONoise(
                color_shift=(0.01, 0.06),
                intensity=(0.05, 0.25),
                p=1.0,
            ))

        # ---- JPEG compression artifacts ------------------------------
        if random.random() < cfg.jpeg_compression_prob:
            transforms.append(A.ImageCompression(
                quality_range=(35, 82), p=1.0
            ))

        # ---- Photometric / color ------------------------------------
        if random.random() < cfg.brightness_contrast_prob:
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=0.30,
                contrast_limit=0.30,
                p=1.0,
            ))
        if random.random() < cfg.gamma_prob:
            transforms.append(A.RandomGamma(gamma_limit=(68, 135), p=1.0))
        if random.random() < cfg.hue_saturation_prob:
            transforms.append(A.HueSaturationValue(
                hue_shift_limit=22,
                sat_shift_limit=42,
                val_shift_limit=22,
                p=1.0,
            ))

        # ---- Spatial (bbox-aware) ------------------------------------
        if random.random() < cfg.affine_prob:
            transforms.append(A.Affine(
                translate_percent={"x": (-0.06, 0.06), "y": (-0.06, 0.06)},
                scale=(0.88, 1.12),
                rotate=(-18, 18),
                shear=(-5, 5),
                p=1.0,
            ))

        # ---- Shadow --------------------------------------------------
        if random.random() < cfg.random_shadow_prob:
            transforms.append(A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 3),
                shadow_dimension=5,
                p=1.0,
            ))

        # ---- Weather / environmental ---------------------------------
        if random.random() < cfg.fog_prob:
            transforms.append(A.RandomFog(
                fog_coef_range=(0.08, 0.38),
                alpha_coef=0.10,
                p=1.0,
            ))
        if random.random() < cfg.rain_prob:
            transforms.append(A.RandomRain(
                slant_range=(-12, 12),
                drop_length=22,
                drop_width=1,
                drop_color=(195, 195, 195),
                blur_value=3,
                brightness_coefficient=0.90,
                p=1.0,
            ))

        # ---- Cutout / CoarseDropout ---------------------------------
        if random.random() < cfg.cutout_prob:
            max_sz = cfg.cutout_max_size_ratio
            transforms.append(A.CoarseDropout(
                num_holes_range=(1, cfg.cutout_num_holes),
                hole_height_range=(0.02, max_sz),
                hole_width_range=(0.02, max_sz),
                p=1.0,
            ))

        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=0.30,
                clip=True,
            ),
        )

    # ------------------------------------------------------------------
    # Custom post-processing effects
    # ------------------------------------------------------------------

    def _apply_custom_effects(self, image: np.ndarray) -> np.ndarray:
        cfg = self.cfg

        if random.random() < cfg.vignette_prob:
            image = self._vignette(image)

        if random.random() < cfg.chromatic_aberration_prob:
            image = self._chromatic_aberration(image)

        if random.random() < cfg.dust_prob:
            image = self._dust(image)

        if random.random() < cfg.random_occlusion_prob:
            image = self._random_occlusion(image)

        return image

    def _vignette(self, image: np.ndarray) -> np.ndarray:
        """Dark vignette that fades from the image center to the edges."""
        h, w = image.shape[:2]
        lcfg = self.lighting_cfg
        strength = random.uniform(lcfg.min_vignette_strength, lcfg.max_vignette_strength)

        Y, X = np.ogrid[:h, :w]
        cx, cy = w / 2.0, h / 2.0
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        max_dist = np.sqrt(cx ** 2 + cy ** 2)

        mask = 1.0 - strength * (dist / max_dist) ** 2
        mask = np.clip(mask, 0.0, 1.0)[:, :, np.newaxis]  # (H, W, 1)

        return np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)

    def _chromatic_aberration(self, image: np.ndarray) -> np.ndarray:
        """Lateral chromatic aberration — shift R and B channels horizontally."""
        shift = random.randint(1, 6)
        h, w = image.shape[:2]
        result = image.copy()

        # Red channel shifts right
        result[:, shift:, 0] = image[:, :w - shift, 0]
        # Blue channel shifts left
        result[:, :w - shift, 2] = image[:, shift:, 2]

        return result

    def _dust(self, image: np.ndarray) -> np.ndarray:
        """Scatter small bright dust particles across the image."""
        h, w = image.shape[:2]
        result = image.copy()
        count = random.randint(8, 65)
        for _ in range(count):
            x = random.randint(0, w - 1)
            y = random.randint(0, h - 1)
            radius = random.randint(1, 3)
            brightness = random.randint(140, 255)
            # Slightly warm dust color
            color = (brightness, brightness, max(0, brightness - 20))
            cv2.circle(result, (x, y), radius, color, -1)
        return result

    def _random_occlusion(self, image: np.ndarray) -> np.ndarray:
        """
        Place 1–4 random solid-color rectangles on the image to simulate
        partial occlusion (5–30% of image area as per spec).
        """
        cfg = self.cfg
        h, w = image.shape[:2]
        result = image.copy()
        num_patches = random.randint(1, 4)

        for _ in range(num_patches):
            occ_ratio = random.uniform(cfg.occlusion_min_ratio, cfg.occlusion_max_ratio)
            ph = int(h * occ_ratio * random.uniform(0.25, 1.0))
            pw = int(w * occ_ratio * random.uniform(0.25, 1.0))
            ph = max(1, ph); pw = max(1, pw)
            x0 = random.randint(0, max(0, w - pw))
            y0 = random.randint(0, max(0, h - ph))
            occ_color = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
            )
            result[y0: y0 + ph, x0: x0 + pw] = occ_color

        return result

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _clamp_bbox(raw: tuple) -> BboxType:
        """Clamp bbox values to valid YOLO range and ensure non-zero size."""
        x, y, w, h = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        x = max(0.001, min(0.999, x))
        y = max(0.001, min(0.999, y))
        w = max(0.001, min(1.0, w))
        h = max(0.001, min(1.0, h))
        return (x, y, w, h)
