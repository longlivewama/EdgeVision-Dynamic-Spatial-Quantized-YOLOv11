"""
texture_generator.py — Renders square AND rectangle objects with 15+ visual styles.
=====================================================================================
Each style generates an RGBA numpy array (H, W, 4) that is later composited
onto the background with alpha blending in generator.py.

Key change from single-class version
-------------------------------------
The public ``generate()`` method now accepts independent ``width`` and ``height``
arguments instead of a single ``side`` parameter. This allows all 15 procedural
textures to render correctly across both:
  • Square  canvas  (width == height, Class 0)
  • Rectangle canvas (width != height, Class 1)

All texture patterns (gradients, wood grain, metallic streaks, etc.) are
re-mapped relative to the canvas W and H so they look natural on any aspect ratio.

Supported styles
----------------
    matte_black, matte_white, gray, red, blue, green, yellow, orange,
    metallic, wooden, carbon_fiber, concrete, plastic, glossy, rubber

Usage
-----
    from generator.texture_generator import TextureGenerator
    from generator.config import SquareConfig

    gen = TextureGenerator(SquareConfig())

    # Square  (Class 0):  width == height
    rgba, style = gen.generate(width=256, height=256, style="metallic")

    # Rectangle (Class 1): width != height
    rgba, style = gen.generate(width=384, height=192, style="wooden")
"""

from __future__ import annotations

import logging
import random
from typing import Dict, Callable, List, Optional, Tuple

import cv2
import numpy as np

from .config import SquareConfig, RectangleConfig

logger = logging.getLogger("dataset_generator.texture")

# Type alias — RGBA image: shape (H, W, 4), dtype uint8
RGBAImage = np.ndarray


class TextureGenerator:
    """
    Renders filled rectangles/squares with a variety of realistic surface textures.

    Both square (W==H) and rectangle (W!=H) canvas dimensions are supported.
    The alpha channel encodes per-pixel opacity (255 = fully opaque, 0 = transparent).

    The ``config`` argument accepts either a SquareConfig or a RectangleConfig —
    both expose the same style/opacity/border attributes, so the class is agnostic
    to which geometry it is rendering.
    """

    def __init__(self, config: SquareConfig | RectangleConfig) -> None:
        self.config = config
        # Style map: each callable receives (height: int, width: int) → RGBAImage
        self._style_map: Dict[str, Callable[[int, int], RGBAImage]] = {
            "matte_black":  self._matte_black,
            "matte_white":  self._matte_white,
            "gray":         self._gray,
            "red":          self._red,
            "blue":         self._blue,
            "green":        self._green,
            "yellow":       self._yellow,
            "orange":       self._orange,
            "metallic":     self._metallic,
            "wooden":       self._wooden,
            "carbon_fiber": self._carbon_fiber,
            "concrete":     self._concrete,
            "plastic":      self._plastic,
            "glossy":       self._glossy,
            "rubber":       self._rubber,
        }
        logger.info(
            "TextureGenerator initialized with %d styles.", len(self._style_map)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        width: int,
        height: int,
        style: Optional[str] = None,
        rotation_deg: float = 0.0,
    ) -> Tuple[RGBAImage, str]:
        """
        Generate an RGBA image of the specified dimensions with a procedural texture.

        For Class-0 (square):   pass width == height.
        For Class-1 (rectangle): pass width != height (width > height by convention).

        The rotation parameter is accepted for interface consistency but the actual
        geometric rotation is applied externally in generator.py via cv2.warpAffine
        so that corner coordinates can be tracked precisely.

        Args:
            width:        Canvas width in pixels (before rotation).
            height:       Canvas height in pixels (before rotation).
            style:        Style name; randomly selected if None.
            rotation_deg: Informational only — not applied here.

        Returns:
            Tuple of:
                - RGBA numpy array, shape (height, width, 4), dtype uint8
                - The style name used (useful when style=None)
        """
        width  = max(16, width)
        height = max(16, height)

        chosen_style = style if style is not None else self._pick_style()
        fn = self._style_map.get(chosen_style)
        if fn is None:
            logger.warning("Unknown style '%s', falling back to 'gray'.", chosen_style)
            fn = self._gray
            chosen_style = "gray"

        rgba = fn(height, width)

        # --- Post-processing layers (applied to all styles) ---
        rgba = self._randomize_brightness_contrast(rgba)
        if random.random() < self.config.border_prob:
            rgba = self._draw_border(rgba, height, width)
        rgba = self._apply_opacity(rgba)

        return rgba, chosen_style

    # ------------------------------------------------------------------
    # Style picker
    # ------------------------------------------------------------------

    def _pick_style(self) -> str:
        styles  = self.config.styles
        weights = self.config.style_probs
        if weights:
            return random.choices(styles, weights=weights, k=1)[0]
        return random.choice(styles)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_base(h: int, w: int, r: int, g: int, b: int) -> RGBAImage:
        """Create a solid-color opaque RGBA canvas of shape (h, w, 4)."""
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip(r, 0, 255)
        rgba[:, :, 1] = np.clip(g, 0, 255)
        rgba[:, :, 2] = np.clip(b, 0, 255)
        rgba[:, :, 3] = 255
        return rgba

    @staticmethod
    def _add_surface_noise(rgba: RGBAImage, sigma: float = 8.0) -> RGBAImage:
        """Add zero-mean Gaussian noise to the RGB channels only."""
        noise = np.random.normal(0, sigma, rgba[:, :, :3].shape).astype(np.float32)
        rgba[:, :, :3] = np.clip(
            rgba[:, :, :3].astype(np.float32) + noise, 0, 255
        ).astype(np.uint8)
        return rgba

    @staticmethod
    def _perlin_1ch(h: int, w: int, sigma: float) -> np.ndarray:
        """
        Single-channel Perlin-like noise array, shape (h, w), float32 in [0, 255].
        Works correctly for non-square canvases.
        """
        raw = np.random.randint(0, 256, (h, w), dtype=np.uint8)
        blurred = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigma)
        return cv2.normalize(blurred, None, 0.0, 255.0, cv2.NORM_MINMAX)

    def _randomize_brightness_contrast(self, rgba: RGBAImage) -> RGBAImage:
        """Apply random global brightness and contrast shift."""
        brightness = random.uniform(0.75, 1.25)
        contrast   = random.uniform(0.80, 1.22)
        rgb = rgba[:, :, :3].astype(np.float32)
        rgb = (rgb - 128.0) * contrast + 128.0
        rgb *= brightness
        rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        return rgba

    def _draw_border(self, rgba: RGBAImage, h: int, w: int) -> RGBAImage:
        """Draw a colored rectangle border on the canvas."""
        # Thickness based on the shorter dimension so it looks proportional
        short_side = min(h, w)
        thickness = max(1, int(short_side * random.uniform(
            self.config.min_border_thickness_ratio,
            self.config.max_border_thickness_ratio,
        )))
        br = random.randint(0, 255)
        bg = random.randint(0, 255)
        bb = random.randint(0, 255)
        cv2.rectangle(rgba, (0, 0), (w - 1, h - 1), (br, bg, bb, 255), thickness)
        return rgba

    def _apply_opacity(self, rgba: RGBAImage) -> RGBAImage:
        """Scale the alpha channel by a random opacity value."""
        opacity = random.uniform(self.config.min_opacity, self.config.max_opacity)
        alpha   = rgba[:, :, 3].astype(np.float32) * opacity
        rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        return rgba

    # ------------------------------------------------------------------
    # Style implementations
    # Each function signature: (h: int, w: int) -> RGBAImage
    # ------------------------------------------------------------------

    def _matte_black(self, h: int, w: int) -> RGBAImage:
        """Very dark, low-gloss surface with micro-texture."""
        v    = random.randint(8, 38)
        rgba = self._make_base(h, w, v, v, v)
        return self._add_surface_noise(rgba, sigma=4.5)

    def _matte_white(self, h: int, w: int) -> RGBAImage:
        """Off-white matte surface."""
        v    = random.randint(210, 252)
        rgba = self._make_base(h, w, v, v, v)
        return self._add_surface_noise(rgba, sigma=5.5)

    def _gray(self, h: int, w: int) -> RGBAImage:
        """Mid-gray matte."""
        v    = random.randint(75, 185)
        rgba = self._make_base(h, w, v, v, v)
        return self._add_surface_noise(rgba, sigma=7.0)

    def _red(self, h: int, w: int) -> RGBAImage:
        r = random.randint(160, 225)
        g = random.randint(8, 48)
        b = random.randint(8, 48)
        return self._add_surface_noise(self._make_base(h, w, r, g, b), 5.5)

    def _blue(self, h: int, w: int) -> RGBAImage:
        r = random.randint(8, 48)
        g = random.randint(28, 95)
        b = random.randint(155, 235)
        return self._add_surface_noise(self._make_base(h, w, r, g, b), 5.5)

    def _green(self, h: int, w: int) -> RGBAImage:
        r = random.randint(8, 50)
        g = random.randint(125, 215)
        b = random.randint(8, 65)
        return self._add_surface_noise(self._make_base(h, w, r, g, b), 5.5)

    def _yellow(self, h: int, w: int) -> RGBAImage:
        r = random.randint(200, 255)
        g = random.randint(175, 235)
        b = random.randint(8, 48)
        return self._add_surface_noise(self._make_base(h, w, r, g, b), 5.5)

    def _orange(self, h: int, w: int) -> RGBAImage:
        r = random.randint(200, 255)
        g = random.randint(95, 160)
        b = random.randint(8, 38)
        return self._add_surface_noise(self._make_base(h, w, r, g, b), 5.5)

    def _metallic(self, h: int, w: int) -> RGBAImage:
        """
        Brushed metal effect with horizontal stripes and a vertical specular
        highlight. Stripes run along the longer axis for visual authenticity on
        non-square canvases.
        """
        base_val = random.randint(135, 205)
        rgba     = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255

        # Horizontal brush strokes — one random value per row
        row_vals = np.array(
            [base_val + random.randint(-22, 22) for _ in range(h)],
            dtype=np.float32,
        )
        row_vals = np.clip(row_vals, 0, 255)

        tint_r, tint_g, tint_b = random.choice([
            (0.88, 0.93, 1.06),   # steel blue
            (1.10, 0.98, 0.76),   # gold
            (1.00, 1.00, 1.00),   # chrome
        ])
        for y in range(h):
            v = row_vals[y]
            rgba[y, :, 0] = int(np.clip(v * tint_r, 0, 255))
            rgba[y, :, 1] = int(np.clip(v * tint_g, 0, 255))
            rgba[y, :, 2] = int(np.clip(v * tint_b, 0, 255))

        # Vertical specular streak — positioned along the width axis
        cx = random.randint(w // 5, 4 * w // 5)
        for x in range(w):
            dist      = abs(x - cx)
            highlight = max(0, 28 - dist // 2)
            rgba[:, x, :3] = np.clip(
                rgba[:, x, :3].astype(np.int16) + highlight, 0, 255
            ).astype(np.uint8)

        return self._add_surface_noise(rgba, sigma=2.5)

    def _wooden(self, h: int, w: int) -> RGBAImage:
        """
        Wood grain pattern using sinusoidal ring simulation.
        The grain frequency is normalised to the longer dimension so it
        looks equally dense on both square and landscape rectangle canvases.
        """
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255

        # Normalised coordinate grids in [0, 1]
        X, Y = np.meshgrid(
            np.linspace(0, 1, w, dtype=np.float32),
            np.linspace(0, 1, h, dtype=np.float32),
        )
        angle = random.uniform(-0.25, 0.25)
        grain = X * np.cos(angle) + Y * np.sin(angle)

        # Scale frequency by longer dimension to maintain grain density
        longer  = max(h, w)
        freq    = random.uniform(0.04, 0.12) * longer
        pattern = np.sin(grain * freq + random.uniform(0, 10)) * 0.5 + 0.5  # [0, 1]

        rgba[:, :, 0] = np.clip(92 + pattern * 105, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(52 + pattern * 60,  0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(12 + pattern * 28,  0, 255).astype(np.uint8)

        return self._add_surface_noise(rgba, sigma=3.0)

    def _carbon_fiber(self, h: int, w: int) -> RGBAImage:
        """
        Carbon fiber weave pattern — alternating dark/light cells in a grid,
        simulating the characteristic diagonal weave.  The weave cell size is
        kept constant (pixel-based) regardless of canvas aspect ratio so the
        texture remains realistically fine.
        """
        weave = random.randint(6, 16)
        rgba  = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255

        for y in range(h):
            for x in range(w):
                cell = (x // weave + y // weave) % 2
                if cell == 0:
                    t = (x % weave) / max(weave - 1, 1)
                else:
                    t = (y % weave) / max(weave - 1, 1)
                # Ramp: dark → light → dark within each half
                v = int(18 + 55 * (1.0 - abs(t * 2 - 1)))
                rgba[y, x, :3] = (v, v, v)

        return self._add_surface_noise(rgba, sigma=1.8)

    def _concrete(self, h: int, w: int) -> RGBAImage:
        """Poured concrete block with multi-scale surface roughness."""
        base_val = random.randint(95, 168)
        rgba     = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255

        # Combine three noise scales — use (h, w) for correct aspect ratio
        n1 = self._perlin_1ch(h, w, 4.0)
        n2 = self._perlin_1ch(h, w, 18.0)
        n3 = self._perlin_1ch(h, w, 55.0)
        combined = n1 * 0.25 + n2 * 0.55 + n3 * 0.20
        combined = cv2.normalize(
            combined, None, base_val - 28, base_val + 28, cv2.NORM_MINMAX
        ).astype(np.uint8)

        rgba[:, :, 0] = combined
        rgba[:, :, 1] = np.clip(
            combined.astype(np.int16) - random.randint(0, 8), 0, 255
        ).astype(np.uint8)
        rgba[:, :, 2] = np.clip(
            combined.astype(np.int16) - random.randint(0, 14), 0, 255
        ).astype(np.uint8)

        return rgba

    def _plastic(self, h: int, w: int) -> RGBAImage:
        """Solid-color plastic with a soft sheen band across the top portion."""
        r    = random.randint(28, 225)
        g    = random.randint(28, 225)
        b    = random.randint(28, 225)
        rgba = self._make_base(h, w, r, g, b)

        # Sheen is positioned in the top quarter of the canvas
        cy = random.randint(h // 8, h // 3)
        for row in range(h):
            dist = abs(row - cy)
            if dist < h // 4:
                highlight = int(38 * (1.0 - dist / (h // 4)))
                rgba[row, :, :3] = np.clip(
                    rgba[row, :, :3].astype(np.int16) + highlight, 0, 255
                ).astype(np.uint8)

        return rgba

    def _glossy(self, h: int, w: int) -> RGBAImage:
        """
        Glossy lacquer finish — saturated HSV color with a strong circular
        specular highlight in one corner.  The highlight radius scales with the
        shorter canvas dimension to remain proportional on rectangles.
        """
        hue = random.randint(0, 179)
        sat = random.randint(160, 220)
        val = random.randint(140, 200)
        hsv = np.full((h, w, 3), (hue, sat, val), dtype=np.uint8)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        rgba = np.dstack([rgb, np.full((h, w), 255, dtype=np.uint8)])

        # Circular specular spot — positioned in upper-left quadrant
        cx = random.randint(w // 8, w // 3)
        cy = random.randint(h // 8, h // 3)
        Y_g, X_g = np.ogrid[:h, :w]
        dist = np.sqrt((X_g - cx) ** 2 + (Y_g - cy) ** 2)
        # Radius scales with the shorter dimension
        radius   = min(h, w) * 0.42
        specular = np.clip(
            (1.0 - dist / radius) * 85, 0, 85
        ).astype(np.int16)
        rgba[:, :, :3] = np.clip(
            rgba[:, :, :3].astype(np.int16) + specular[:, :, np.newaxis],
            0, 255,
        ).astype(np.uint8)

        return rgba

    def _rubber(self, h: int, w: int) -> RGBAImage:
        """
        Rubber surface — dark, highly matte with pronounced micro-texture.
        Available tints: black, dark blue, dark green.
        """
        base = random.randint(12, 58)
        tint = random.choice(["black", "dark_blue", "dark_green"])
        if tint == "black":
            rgba = self._make_base(h, w, base, base, base)
        elif tint == "dark_blue":
            rgba = self._make_base(h, w, base, base, min(255, base + 32))
        else:
            rgba = self._make_base(h, w, base, min(255, base + 28), base)

        return self._add_surface_noise(rgba, sigma=11.0)
