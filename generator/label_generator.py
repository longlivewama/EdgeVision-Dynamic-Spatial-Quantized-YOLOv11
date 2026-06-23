"""
label_generator.py — Computes accurate YOLO bounding boxes after all transforms.
==================================================================================
The key challenge is computing the axis-aligned bounding box (AABB) of an
arbitrarily rotated rectangle or square. This is solved by:

  1. Tracking the 4 corner points of the object in pixel coordinates.
  2. Applying the same rotation matrix used to warp the image canvas.
  3. Optionally applying the same perspective matrix used to warp the background.
  4. Taking min/max of the projected corners to derive the AABB.

This guarantees label accuracy regardless of rotation angle or canvas aspect ratio.

Multi-class label writing
--------------------------
``format_label(class_id, bbox)`` correctly writes:
  • Class ID ``0``  for images containing a **square**
  • Class ID ``1``  for images containing a **rectangle**

The class_id is passed in from the generator pipeline — this module does not
select or infer the class; it only writes what it is given.

Usage
-----
    from generator.label_generator import LabelGenerator

    gen = LabelGenerator()

    # Get corners of a rotated rectangle placed at (px, py) on the canvas
    corners = gen.get_rotated_corners(px, py, obj_w, obj_h, rotation_deg, W, H)

    # Optionally transform through perspective matrix
    corners = gen.apply_perspective_to_corners(corners, M)

    # Compute YOLO bbox
    bbox = gen.compute_bbox_from_corners(corners, image_width, image_height)

    # Format as label string (class_id=0 for square, 1 for rectangle)
    label_str = gen.format_label(class_id=1, bbox=bbox)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("dataset_generator.labels")

# YOLO bbox: (x_center_norm, y_center_norm, width_norm, height_norm)
YoloBbox = Tuple[float, float, float, float]


class LabelGenerator:
    """
    Computes rotation- and perspective-aware YOLO bounding boxes for both
    square (class 0) and rectangle (class 1) objects.

    All pixel-space computations are done internally and the result is
    normalized to [0, 1] per the YOLO format specification.
    """

    def __init__(self) -> None:
        logger.debug("LabelGenerator initialized.")

    # ------------------------------------------------------------------
    # Corner computation
    # ------------------------------------------------------------------

    def get_rotated_corners(
        self,
        x: float,
        y: float,
        obj_w: int,
        obj_h: int,
        rotation_deg: float,
        canvas_width: int,
        canvas_height: int,
    ) -> np.ndarray:
        """
        Return the 4 corner points of a (possibly non-square) rectangle after
        rotation around its own center.

        For Class 0 (square):    pass obj_w == obj_h.
        For Class 1 (rectangle): pass obj_w != obj_h.

        Args:
            x:             Top-left X of the object on the full canvas (before rotation).
            y:             Top-left Y of the object on the full canvas (before rotation).
            obj_w:         Object width in pixels (pre-rotation).
            obj_h:         Object height in pixels (pre-rotation).
            rotation_deg:  Clockwise rotation angle in degrees.
            canvas_width:  Canvas width  (for reference / bounds checking — not clamped here).
            canvas_height: Canvas height.

        Returns:
            Float32 numpy array of shape (4, 2), each row is (x, y) in pixel space.
            Corner order: top-left, top-right, bottom-right, bottom-left (unrotated).
        """
        # Center of the object on the canvas
        cx = x + obj_w / 2.0
        cy = y + obj_h / 2.0

        half_w = obj_w / 2.0
        half_h = obj_h / 2.0

        # Unrotated corner offsets from center
        #   top-left, top-right, bottom-right, bottom-left
        local = np.array([
            [-half_w, -half_h],
            [ half_w, -half_h],
            [ half_w,  half_h],
            [-half_w,  half_h],
        ], dtype=np.float32)

        # 2D rotation matrix (clockwise positive in image coordinates)
        rad   = np.deg2rad(rotation_deg)
        cos_a = float(np.cos(rad))
        sin_a = float(np.sin(rad))
        R = np.array([
            [cos_a, -sin_a],
            [sin_a,  cos_a],
        ], dtype=np.float32)

        rotated = (R @ local.T).T                          # (4, 2)
        corners = rotated + np.array([cx, cy], dtype=np.float32)
        return corners

    def apply_perspective_to_corners(
        self,
        corners: np.ndarray,
        M: np.ndarray,
    ) -> np.ndarray:
        """
        Apply a 3×3 perspective transform matrix to corner points.

        Args:
            corners: Float32 array of shape (4, 2).
            M:       3×3 perspective transform matrix from cv2.getPerspectiveTransform.

        Returns:
            Transformed corner array, shape (4, 2).
        """
        pts         = corners.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(pts, M)
        return transformed.reshape(-1, 2)

    def apply_affine_to_corners(
        self,
        corners: np.ndarray,
        M: np.ndarray,
    ) -> np.ndarray:
        """
        Apply a 2×3 affine transform matrix to corner points.

        Args:
            corners: Float32 array of shape (4, 2).
            M:       2×3 affine transform matrix from cv2.getRotationMatrix2D.

        Returns:
            Transformed corner array, shape (4, 2).
        """
        ones        = np.ones((corners.shape[0], 1), dtype=np.float32)
        homogeneous = np.hstack([corners, ones])          # (4, 3)
        transformed = (M @ homogeneous.T).T               # (4, 2)
        return transformed

    # ------------------------------------------------------------------
    # YOLO bbox computation
    # ------------------------------------------------------------------

    def compute_bbox_from_corners(
        self,
        corners: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> Optional[YoloBbox]:
        """
        Compute a normalized YOLO bounding box from 4 corner points.

        The axis-aligned bounding box (AABB) is derived from the min/max of the
        projected corner coordinates — this handles arbitrary rotation angles and
        non-square objects without any angle-specific trigonometric formula.

        Args:
            corners:      Float32 array of shape (4, 2) in pixel coordinates.
            image_width:  Image width in pixels.
            image_height: Image height in pixels.

        Returns:
            YOLO bbox tuple (x_center, y_center, w, h) normalized to [0, 1],
            or None if the bbox is degenerate or fully out of frame.
        """
        x_min = float(np.min(corners[:, 0]))
        y_min = float(np.min(corners[:, 1]))
        x_max = float(np.max(corners[:, 0]))
        y_max = float(np.max(corners[:, 1]))

        # Clip to image bounds
        x_min = max(0.0, x_min)
        y_min = max(0.0, y_min)
        x_max = min(float(image_width),  x_max)
        y_max = min(float(image_height), y_max)

        if x_max <= x_min or y_max <= y_min:
            logger.debug("Degenerate bbox after boundary clip: skipping.")
            return None

        # Normalize to [0, 1]
        w_norm  = (x_max - x_min) / image_width
        h_norm  = (y_max - y_min) / image_height
        xc_norm = (x_min + x_max) / 2.0 / image_width
        yc_norm = (y_min + y_max) / 2.0 / image_height

        return self._validate(xc_norm, yc_norm, w_norm, h_norm)

    # ------------------------------------------------------------------
    # Label formatting
    # ------------------------------------------------------------------

    def format_label(self, class_id: int, bbox: YoloBbox) -> str:
        """
        Format a single YOLO label line.

        Args:
            class_id: Integer class ID.
                      • 0 → "square"     (aspect ratio 1:1)
                      • 1 → "rectangle"  (aspect ratio > 1:1)
            bbox:     (x_center, y_center, w, h) all normalized to [0, 1].

        Returns:
            String in YOLO format: "class_id x_center y_center width height"
            with 6 decimal places of precision.
        """
        x, y, w, h = bbox
        return f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"

    # ------------------------------------------------------------------
    # Validation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(
        x: float, y: float, w: float, h: float
    ) -> Optional[YoloBbox]:
        """
        Validate that a YOLO bbox has sensible values.

        Rejects boxes where:
          - The center is outside the image bounds
          - Either dimension is degenerate (< 0.001, i.e., < ~0.6 px at 640)
        """
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            logger.debug("Bbox center out of bounds: x=%.4f y=%.4f", x, y)
            return None
        if w < 0.001 or h < 0.001:
            logger.debug("Bbox too small: w=%.4f h=%.4f", w, h)
            return None
        # Clamp edges to valid range
        x = float(np.clip(x, 0.001, 0.999))
        y = float(np.clip(y, 0.001, 0.999))
        w = float(np.clip(w, 0.001, 1.0))
        h = float(np.clip(h, 0.001, 1.0))
        return (x, y, w, h)
