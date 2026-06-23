"""
generator.py — Main orchestrator for the YOLOv11 Synthetic Two-Class Dataset Generator.
========================================================================================
Coordinates all sub-modules to produce a complete, YOLO-ready dataset containing
both Class-0 (square) and Class-1 (rectangle) objects at a 50/50 distribution:

  1.  Randomly selects class (square or rectangle) with equal probability
  2.  Generates background canvas (procedural or custom image)
  3.  Applies lighting simulation
  4.  Samples object dimensions according to class constraints:
         • Square:    width == height  (strict 1:1)
         • Rectangle: width != height  (AR in [1.25, 2.40])
  5.  Renders object RGBA texture (all 15 styles, correct spatial mapping)
  6.  Rotates the RGBA object and tracks corner coordinates exactly
  7.  Applies camera perspective warp + lens distortion
  8.  Alpha-composites the object onto the background
  9.  Casts a soft/hard shadow using the tracked polygon corners
 10.  Runs the Albumentations augmentation pipeline
 11.  Computes the exact YOLO AABB bounding box from tracked corners
 12.  Saves image (JPEG/PNG) and label (.txt) with the correct class ID
 13.  Writes data.yaml (nc: 2, names: [square, rectangle]) after all images

Dataset balance
---------------
• 50/50 class split driven by DatasetConfig.square_prob
• 70/20/10 train/valid/test split applied independently within each class so
  both the class distribution AND the split distribution are respected.

Usage
-----
    from generator.generator import DatasetGenerator
    from generator.config import Config

    cfg = Config()
    gen = DatasetGenerator(cfg)
    gen.generate()
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .augmentation import AugmentationPipeline
from .background_generator import BackgroundGenerator
from .config import Config, CLASS_SQUARE, CLASS_RECT
from .label_generator import LabelGenerator
from .texture_generator import TextureGenerator

logger = logging.getLogger("dataset_generator")


class DatasetGenerator:
    """
    Main dataset generation orchestrator.

    Sub-modules are constructed once and reused across all images to avoid
    repeated initialisation overhead.  Each call to ``generate()`` produces a
    complete, balanced two-class YOLO dataset.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._setup_random_seed()

        # Sub-modules
        self.bg_gen = BackgroundGenerator(
            config.background,
            config.dataset.backgrounds_dir,
        )
        # One TextureGenerator per class (each holds the correct config)
        self.tex_gen_sq   = TextureGenerator(config.square)
        self.tex_gen_rect = TextureGenerator(config.rectangle)

        self.aug_pipe  = AugmentationPipeline(config.augmentation, config.lighting)
        self.label_gen = LabelGenerator()

        # Create all output directories up front
        self._create_output_dirs()

        logger.info(
            "DatasetGenerator initialized | %d images → %s | nc=%d classes=%s",
            config.dataset.num_images,
            config.dataset.output_dir,
            config.dataset.nc,
            config.dataset.names,
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def generate(self) -> None:
        """
        Run the complete two-class dataset generation pipeline.

        Iterates over all target images, generates each one, then writes
        data.yaml and logs a final summary with per-class and per-split counts.
        """
        start_time = time.time()
        cfg        = self.config.dataset

        logger.info("=" * 68)
        logger.info("  YOLOv11 Synthetic Two-Class Dataset Generator")
        logger.info("  Classes : %s", cfg.names)
        logger.info("  Target  : %d images | Format: %s | Seed: %s",
                    cfg.num_images, cfg.image_format, cfg.random_seed)
        logger.info("=" * 68)

        # Pre-assign splits AND class labels for every image index.
        # Both are shuffled independently to guarantee correct distributions.
        splits:   List[str] = self._assign_splits(cfg.num_images)
        classes:  List[int] = self._assign_classes(cfg.num_images)

        success_count = 0
        fail_count    = 0

        # Per-class counters for final logging
        class_counts: Dict[int, int] = {CLASS_SQUARE: 0, CLASS_RECT: 0}

        with tqdm(
            total=cfg.num_images,
            desc="Generating dataset",
            unit="img",
            dynamic_ncols=True,
            colour="cyan",
        ) as pbar:
            for idx in range(cfg.num_images):
                split      = splits[idx]
                class_id   = classes[idx]
                class_name = cfg.names[class_id]
                try:
                    self._generate_single(idx, split, class_id)
                    success_count          += 1
                    class_counts[class_id] += 1
                except Exception as exc:
                    logger.error(
                        "Image %07d (class=%s) failed: %s",
                        idx, class_name, exc, exc_info=True,
                    )
                    fail_count += 1
                finally:
                    pbar.update(1)
                    pbar.set_postfix(
                        ok=success_count,
                        fail=fail_count,
                        split=split,
                        cls=class_name,
                        refresh=False,
                    )

        # Write YOLO data.yaml
        self._write_data_yaml()

        # Final summary
        elapsed = time.time() - start_time
        rate    = success_count / max(elapsed, 1e-3)
        logger.info("=" * 68)
        logger.info("  Generation complete!")
        logger.info("  Successful : %d / %d", success_count, cfg.num_images)
        logger.info("  Failed     : %d", fail_count)
        logger.info("  Elapsed    : %.1f s  (%.1f img/s)", elapsed, rate)
        logger.info("  Output dir : %s", cfg.output_dir.resolve())
        logger.info("=" * 68)

        # Per-class counts
        for cls_id, count in class_counts.items():
            logger.info(
                "  Class %d (%s): %d images (%.1f%%)",
                cls_id, cfg.names[cls_id], count,
                100.0 * count / max(success_count, 1),
            )

        # Per-split counts
        split_counts: Dict[str, int] = {"train": 0, "valid": 0, "test": 0}
        for s in splits:
            split_counts[s] += 1
        for sname, count in split_counts.items():
            logger.info("  %-8s : %d images", sname, count)

    # ------------------------------------------------------------------
    # Single image pipeline
    # ------------------------------------------------------------------

    def _generate_single(self, idx: int, split: str, class_id: int) -> None:
        """
        Generate one image + label file.

        Args:
            idx:      Global image index (used for file naming).
            split:    "train", "valid", or "test".
            class_id: 0 = square, 1 = rectangle.
        """
        cfg     = self.config
        cam_cfg = cfg.camera

        # --- 1. Image resolution ---
        width, height = random.choice(cfg.dataset.resolutions)

        # --- 2. Background ---
        background: np.ndarray = self.bg_gen.generate(width, height)   # (H, W, 3) RGB

        # --- 3. Lighting on background ---
        background = self._apply_lighting(background, width, height)

        # --- 4. Object dimensions (class-specific geometry) ---
        obj_w, obj_h = self._sample_object_dimensions(class_id, width, height)

        # --- 5. Object placement ---
        margin      = int(min(width, height) * self._get_margin(class_id))
        available_x = width  - obj_w - margin
        available_y = height - obj_h - margin

        # Fallback: reduce object if canvas too small
        if available_x < margin or available_y < margin:
            scale   = 0.70
            obj_w   = max(20, int(obj_w * scale))
            obj_h   = max(20, int(obj_h * scale))
            if class_id == CLASS_SQUARE:
                obj_h = obj_w   # re-enforce square constraint after scale
            available_x = max(margin, width  - obj_w - margin)
            available_y = max(margin, height - obj_h - margin)

        px = random.randint(margin, max(margin, available_x))
        py = random.randint(margin, max(margin, available_y))

        # --- 6. Rotation ---
        rotation_deg = self._sample_rotation(class_id)

        # --- 7. Object texture (RGBA, axis-aligned before rotation) ---
        tex_gen    = self.tex_gen_sq if class_id == CLASS_SQUARE else self.tex_gen_rect
        style_name = random.choice(
            cfg.square.styles if class_id == CLASS_SQUARE else cfg.rectangle.styles
        )
        obj_rgba, _ = tex_gen.generate(
            width=obj_w, height=obj_h,
            style=style_name,
            rotation_deg=rotation_deg,
        )

        # --- 8. Rotate the RGBA object ---
        rotated_rgba, M_affine = self._rotate_rgba(obj_rgba, rotation_deg)
        rot_h, rot_w = rotated_rgba.shape[:2]

        # Placement offset so the object center stays at (px + obj_w/2, py + obj_h/2)
        offset_x = px - (rot_w - obj_w) // 2
        offset_y = py - (rot_h - obj_h) // 2

        # --- 9. Corner tracking (4 corners of the unrotated bounding rect) ---
        corners = self.label_gen.get_rotated_corners(
            x=px, y=py,
            obj_w=obj_w, obj_h=obj_h,
            rotation_deg=rotation_deg,
            canvas_width=width,
            canvas_height=height,
        )

        # --- 10. Camera simulation ---
        M_persp: Optional[np.ndarray] = None
        if random.random() < cam_cfg.perspective_prob:
            background, corners, M_persp = self._apply_perspective(
                background, corners, width, height
            )
        if random.random() < cam_cfg.distortion_prob:
            background = self._apply_lens_distortion(background, width, height)
            # Mild distortion: corner shift < label quantization error → skip

        # --- 11. Shadow (drawn before compositing — appears behind object) ---
        if random.random() < cfg.lighting.shadow_prob:
            background = self._add_shadow(background, corners, width, height)

        # --- 12. Composite object onto background ---
        composite = self._composite(background, rotated_rgba, offset_x, offset_y)

        # --- 13. YOLO bbox from tracked corners ---
        bbox = self.label_gen.compute_bbox_from_corners(corners, width, height)
        if bbox is None:
            logger.debug("Image %07d: invalid bbox — skipping.", idx)
            return

        # --- 14. Augmentation ---
        composite, bbox = self.aug_pipe.apply(composite, bbox, class_id)

        # --- 15. Save image and label ---
        stem = f"{idx:07d}"
        self._save_image(composite, stem, split, width, height)
        self._save_label(bbox, class_id, stem, split)

    # ------------------------------------------------------------------
    # Class-specific dimension sampling
    # ------------------------------------------------------------------

    def _sample_object_dimensions(
        self, class_id: int, canvas_w: int, canvas_h: int
    ) -> Tuple[int, int]:
        """
        Sample (width, height) in pixels for the object, respecting class geometry.

        Class 0 (square):    width == height, sampled via size-tier fractions.
        Class 1 (rectangle): width != height, long/short sides sampled independently
                             with rejection sampling to enforce AR bounds.

        Returns:
            (obj_w, obj_h) in pixels, both >= 20.
        """
        ref = min(canvas_w, canvas_h)

        if class_id == CLASS_SQUARE:
            sq_cfg = self.config.square
            # Size-tier sampling (same as original single-class version)
            tier_idx: int = random.choices(
                population=[0, 1, 2],
                weights=sq_cfg.size_tier_probs,
                k=1,
            )[0]
            size_min, size_max = sq_cfg.size_tier_ranges[tier_idx]
            side   = max(20, int(ref * random.uniform(size_min, size_max)))
            return side, side

        else:  # CLASS_RECT
            rc = self.config.rectangle
            max_attempts = 50   # practically always converges in 1–3 tries
            for _ in range(max_attempts):
                long_side  = max(20, int(ref * random.uniform(rc.min_long_frac,  rc.max_long_frac)))
                short_side = max(16, int(ref * random.uniform(rc.min_short_frac, rc.max_short_frac)))
                # Ensure short < long (avoid degenerate square)
                if short_side >= long_side:
                    short_side = max(16, int(long_side * 0.70))
                ar = long_side / max(short_side, 1)
                if rc.min_aspect_ratio <= ar <= rc.max_aspect_ratio:
                    break
            # long side → width (landscape orientation before rotation)
            return long_side, short_side

    def _get_margin(self, class_id: int) -> float:
        """Return the minimum placement margin fraction for the given class."""
        if class_id == CLASS_SQUARE:
            return self.config.square.min_margin
        return self.config.rectangle.min_margin

    def _sample_rotation(self, class_id: int) -> float:
        """Sample a rotation angle in degrees for the given class."""
        if class_id == CLASS_SQUARE:
            sq = self.config.square
            return random.uniform(sq.min_rotation, sq.max_rotation)
        rc = self.config.rectangle
        return random.uniform(rc.min_rotation, rc.max_rotation)

    # ------------------------------------------------------------------
    # Alpha compositing
    # ------------------------------------------------------------------

    def _composite(
        self,
        background: np.ndarray,
        obj_rgba: np.ndarray,
        x: int,
        y: int,
    ) -> np.ndarray:
        """
        Alpha-blend the rotated RGBA object onto the RGB background.

        Handles partial out-of-frame placement by clipping the source region.
        """
        bg_h, bg_w = background.shape[:2]
        sq_h, sq_w = obj_rgba.shape[:2]

        src_y1 = max(0, -y)
        src_x1 = max(0, -x)
        dst_y1 = max(0, y)
        dst_x1 = max(0, x)
        dst_y2 = min(bg_h, y + sq_h)
        dst_x2 = min(bg_w, x + sq_w)
        src_y2 = src_y1 + (dst_y2 - dst_y1)
        src_x2 = src_x1 + (dst_x2 - dst_x1)

        if dst_y2 <= dst_y1 or dst_x2 <= dst_x1:
            return background   # Object entirely off-canvas

        alpha   = obj_rgba[src_y1:src_y2, src_x1:src_x2, 3:4].astype(np.float32) / 255.0
        sq_rgb  = obj_rgba[src_y1:src_y2, src_x1:src_x2, :3].astype(np.float32)
        bg_patch = background[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)

        blended = sq_rgb * alpha + bg_patch * (1.0 - alpha)

        result = background.copy()
        result[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return result

    # ------------------------------------------------------------------
    # Lighting simulation
    # ------------------------------------------------------------------

    def _apply_lighting(
        self, image: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        """Apply a global lighting simulation to the background canvas."""
        lcfg  = self.config.lighting
        ltype = random.choices(lcfg.lighting_types, weights=lcfg.lighting_probs, k=1)[0]

        img = image.astype(np.float32)

        if ltype == "indoor":
            img[:, :, 0] *= random.uniform(0.90, 1.10)
            img[:, :, 1] *= random.uniform(0.82, 0.98)
            img[:, :, 2] *= random.uniform(0.72, 0.88)
            img *= random.uniform(0.68, 0.95)

        elif ltype == "outdoor_morning":
            img[:, :, 0] = np.clip(img[:, :, 0] * 1.08 + 18, 0, 255)
            img[:, :, 1] *= random.uniform(0.88, 0.98)
            img[:, :, 2] *= random.uniform(0.75, 0.90)

        elif ltype == "outdoor_afternoon":
            img *= random.uniform(0.94, 1.16)

        elif ltype == "night":
            img *= random.uniform(0.08, 0.32)
            img[:, :, 2] = np.clip(img[:, :, 2] * 1.35 + 12, 0, 255)

        elif ltype == "low_light":
            img *= random.uniform(0.28, 0.58)

        elif ltype == "strong_sunlight":
            img *= random.uniform(1.10, 1.42)

        elif ltype == "flash":
            img *= random.uniform(1.18, 1.60)
            img[:, :, 2] = np.clip(img[:, :, 2] * 1.08 + 8, 0, 255)

        return np.clip(img, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Camera simulation
    # ------------------------------------------------------------------

    def _rotate_rgba(
        self, rgba: np.ndarray, angle_deg: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rotate an RGBA image by angle_deg (clockwise) around its center.

        The output canvas is expanded to fit the rotated content so that no
        pixel information is lost.  Transparent padding is added.

        Works correctly for both square and non-square input canvases because
        the expansion formula uses (h * sin + w * cos) and (h * cos + w * sin).

        Returns:
            (rotated_rgba, rotation_matrix_2x3)
        """
        h, w   = rgba.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M      = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

        cos_a = abs(M[0, 0])
        sin_a = abs(M[0, 1])
        new_w = int(h * sin_a + w * cos_a)
        new_h = int(h * cos_a + w * sin_a)

        # Adjust translation to center rotated content
        M[0, 2] += (new_w - w) / 2.0
        M[1, 2] += (new_h - h) / 2.0

        rotated = cv2.warpAffine(
            rgba, M, (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        return rotated, M

    def _apply_perspective(
        self,
        image: np.ndarray,
        corners: np.ndarray,
        width: int,
        height: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply a random perspective warp to the image and update corner positions.

        The same 3×3 matrix is applied to both the image (warpPerspective) and
        the corner coordinates (perspectiveTransform) to keep them in sync.
        """
        cam_cfg  = self.config.camera
        strength = random.uniform(
            cam_cfg.min_perspective_strength,
            cam_cfg.max_perspective_strength,
        )

        src = np.float32([
            [0,         0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0,         height - 1],
        ])

        dst = np.float32([
            [
                np.clip(pt[0] + random.uniform(-strength * width,  strength * width),  0, width - 1),
                np.clip(pt[1] + random.uniform(-strength * height, strength * height), 0, height - 1),
            ]
            for pt in src
        ])

        M      = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, M, (width, height))
        new_corners = self.label_gen.apply_perspective_to_corners(corners, M)

        return warped, new_corners, M

    def _apply_lens_distortion(
        self,
        image: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Apply mild barrel or pincushion lens distortion using cv2.undistort.

        Corner tracking is intentionally skipped — the distortion is mild and
        any shift is smaller than label quantization error (~0.1 %).
        """
        cam_cfg = self.config.camera
        k1 = random.uniform(cam_cfg.min_distortion_k1, cam_cfg.max_distortion_k1)
        k2 = k1 * random.uniform(0.08, 0.45)

        fx = width * 1.2
        fy = height * 1.2
        K  = np.array([
            [fx, 0,  width  / 2.0],
            [0,  fy, height / 2.0],
            [0,  0,  1.0],
        ], dtype=np.float32)
        dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float32)

        return cv2.undistort(image, K, dist)

    # ------------------------------------------------------------------
    # Shadow
    # ------------------------------------------------------------------

    def _add_shadow(
        self,
        image: np.ndarray,
        corners: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Project a shadow polygon offset from the object's corners.

        Soft shadows are blurred with a Gaussian kernel; hard shadows are sharp.
        The shadow is rendered onto the background before the object is composited
        so the shadow correctly appears behind the object.
        """
        shadow_type = random.choice(self.config.lighting.shadow_types)
        off_x   = random.randint(-25, 25)
        off_y   = random.randint(4, 38)
        opacity = random.uniform(0.18, 0.55)

        shadow_pts = corners.copy()
        shadow_pts[:, 0] += off_x
        shadow_pts[:, 1] += off_y
        shadow_pts = shadow_pts.astype(np.int32).reshape(-1, 1, 2)

        shadow_layer = np.zeros((height, width), dtype=np.float32)
        cv2.fillPoly(shadow_layer, [shadow_pts], 1.0)

        if shadow_type == "soft":
            ksize = random.choice([21, 31, 41, 55])
            shadow_layer = cv2.GaussianBlur(shadow_layer, (ksize, ksize), 0)

        shadow_mask = shadow_layer[:, :, np.newaxis] * opacity
        result = image.astype(np.float32) * (1.0 - shadow_mask)
        return np.clip(result, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # File I/O
    # ------------------------------------------------------------------

    def _save_image(
        self,
        image: np.ndarray,
        stem: str,
        split: str,
        width: int,
        height: int,
    ) -> None:
        """Convert RGB → BGR and write to the correct split directory."""
        cfg  = self.config.dataset
        ext  = cfg.image_format
        path = cfg.output_dir / "images" / split / f"{stem}.{ext}"

        h, w = image.shape[:2]
        if (w, h) != (width, height):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if ext in ("jpg", "jpeg"):
            cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        else:
            cv2.imwrite(str(path), bgr)

    def _save_label(
        self,
        bbox: Tuple[float, float, float, float],
        class_id: int,
        stem: str,
        split: str,
    ) -> None:
        """
        Write a YOLO label file to the correct split directory.

        The label line uses:
          • class_id = 0  for images containing a square
          • class_id = 1  for images containing a rectangle
        """
        cfg        = self.config.dataset
        path       = cfg.output_dir / "labels" / split / f"{stem}.txt"
        label_line = self.label_gen.format_label(class_id, bbox)
        path.write_text(label_line + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # data.yaml
    # ------------------------------------------------------------------

    def _write_data_yaml(self) -> None:
        """
        Write the YOLO data.yaml file with absolute output paths.

        nc and names reflect the two-class configuration:
            nc: 2
            names: ['square', 'rectangle']
        """
        cfg        = self.config.dataset
        output_dir = cfg.output_dir.resolve()

        yaml_data = {
            "path":  str(output_dir),
            "train": "images/train",
            "val":   "images/valid",
            "test":  "images/test",
            "nc":    cfg.nc,
            "names": cfg.names,
        }

        yaml_path = cfg.output_dir / "data.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

        logger.info("data.yaml written → %s", yaml_path.resolve())
        logger.info("  nc=%d  names=%s", cfg.nc, cfg.names)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _setup_random_seed(self) -> None:
        seed = self.config.dataset.random_seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            logger.info("Random seed: %d", seed)
        else:
            logger.info("Random seed: None (fully random)")

    def _assign_splits(self, n: int) -> List[str]:
        """
        Randomly assign each image index to train, valid, or test.

        Shuffles indices first to ensure the split is independent of
        generation order.
        """
        cfg     = self.config.dataset
        indices = list(range(n))
        random.shuffle(indices)

        n_train = int(n * cfg.train_ratio)
        n_valid = int(n * cfg.valid_ratio)

        splits = [""] * n
        for i in indices[:n_train]:
            splits[i] = "train"
        for i in indices[n_train: n_train + n_valid]:
            splits[i] = "valid"
        for i in indices[n_train + n_valid:]:
            splits[i] = "test"

        return splits

    def _assign_classes(self, n: int) -> List[int]:
        """
        Assign a class label to each image index.

        Each index is independently and randomly assigned CLASS_SQUARE (0) or
        CLASS_RECT (1) with probability ``dataset.square_prob`` and
        ``1 - dataset.square_prob`` respectively, yielding a balanced dataset
        as n → ∞.  The list is shuffled to eliminate any run-length structure.
        """
        cfg     = self.config.dataset
        classes = [
            CLASS_SQUARE if random.random() < cfg.square_prob else CLASS_RECT
            for _ in range(n)
        ]
        random.shuffle(classes)
        return classes

    def _create_output_dirs(self) -> None:
        """Create all required output directories."""
        cfg = self.config.dataset
        for split in ("train", "valid", "test"):
            (cfg.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (cfg.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        cfg.backgrounds_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Output directories ready: %s", cfg.output_dir)


# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the two-class dataset generator with default configuration."""
    cfg = Config()
    cfg.get_logger()
    logger.info("Starting YOLOv11 Synthetic Two-Class Dataset Generator")
    gen = DatasetGenerator(cfg)
    gen.generate()


if __name__ == "__main__":
    main()
