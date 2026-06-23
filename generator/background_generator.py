"""
background_generator.py — Generates synthetic backgrounds for the dataset.
===========================================================================
Supports 18 procedural background types and unlimited custom image backgrounds.

Procedural types:
    solid, gradient, noise, wood, concrete, tiles, desk, floor, wall,
    metal, fabric, paper, plastic, stone, carpet, pavement, grass, asphalt

Custom backgrounds:
    Drop any .jpg / .jpeg / .png / .bmp / .webp file into the
    `dataset/backgrounds/` directory and they will be randomly selected.

Usage:
    from generator.background_generator import BackgroundGenerator
    from generator.config import BackgroundConfig
    from pathlib import Path

    gen = BackgroundGenerator(BackgroundConfig(), Path("dataset/backgrounds"))
    bg = gen.generate(width=640, height=640)   # returns RGB uint8 (H, W, 3)
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from .config import BackgroundConfig

logger = logging.getLogger("dataset_generator.background")


class BackgroundGenerator:
    """
    Generates background images either procedurally or from custom image files.

    All methods return RGB uint8 numpy arrays of shape (height, width, 3).
    """

    SUPPORTED_EXTS: frozenset[str] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    def __init__(self, config: BackgroundConfig, backgrounds_dir: Path) -> None:
        self.config = config
        self.backgrounds_dir = Path(backgrounds_dir)
        self._custom_paths: List[Path] = self._discover_custom_images()
        self._dispatch: Dict[str, Callable[[int, int], np.ndarray]] = {
            "solid":    self._solid,
            "gradient": self._gradient,
            "noise":    self._noise,
            "wood":     self._wood,
            "concrete": self._concrete,
            "tiles":    self._tiles,
            "desk":     self._desk,
            "floor":    self._floor,
            "wall":     self._wall,
            "metal":    self._metal,
            "fabric":   self._fabric,
            "paper":    self._paper,
            "plastic":  self._plastic,
            "stone":    self._stone,
            "carpet":   self._carpet,
            "pavement": self._pavement,
            "grass":    self._grass,
            "asphalt":  self._asphalt,
        }
        logger.info(
            "BackgroundGenerator ready | procedural types: %d | custom images: %d",
            len(config.procedural_types),
            len(self._custom_paths),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, width: int, height: int) -> np.ndarray:
        """
        Generate a background image.

        Args:
            width:  Target image width in pixels.
            height: Target image height in pixels.

        Returns:
            RGB uint8 numpy array of shape (height, width, 3).
        """
        use_custom = (
            bool(self._custom_paths)
            and random.random() < self.config.custom_bg_prob
        )

        if use_custom:
            bg = self._load_custom_image(width, height)
        else:
            bg_type = random.choice(self.config.procedural_types)
            bg = self._generate_procedural(bg_type, width, height)

        assert bg.shape == (height, width, 3), (
            f"Background shape mismatch: expected ({height},{width},3), got {bg.shape}"
        )
        return bg

    # ------------------------------------------------------------------
    # Custom image handling
    # ------------------------------------------------------------------

    def _discover_custom_images(self) -> List[Path]:
        """Scan backgrounds_dir for supported image files."""
        if not self.backgrounds_dir.exists():
            return []
        return [
            p for p in self.backgrounds_dir.iterdir()
            if p.suffix.lower() in self.SUPPORTED_EXTS
        ]

    def _load_custom_image(self, width: int, height: int) -> np.ndarray:
        """Load a random custom background, resize, and return as RGB."""
        path = random.choice(self._custom_paths)
        try:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"cv2.imread returned None for '{path}'")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
            return img.astype(np.uint8)
        except Exception as exc:
            logger.warning(
                "Failed to load custom background '%s': %s — falling back to procedural.",
                path, exc,
            )
            fallback = random.choice(self.config.procedural_types)
            return self._generate_procedural(fallback, width, height)

    # ------------------------------------------------------------------
    # Procedural dispatcher
    # ------------------------------------------------------------------

    def _generate_procedural(self, bg_type: str, width: int, height: int) -> np.ndarray:
        fn = self._dispatch.get(bg_type)
        if fn is None:
            logger.warning(
                "Unknown background type '%s', falling back to 'solid'.", bg_type
            )
            fn = self._solid
        return fn(width, height)

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _rand_color(low: int = 30, high: int = 230) -> Tuple[int, int, int]:
        """Return a random RGB color tuple."""
        return (
            random.randint(low, high),
            random.randint(low, high),
            random.randint(low, high),
        )

    @staticmethod
    def _perlin_like(width: int, height: int, sigma: float = 40.0) -> np.ndarray:
        """
        Fast approximation of Perlin noise via multi-octave Gaussian blurring.

        Returns a float32 array in [0, 255] of shape (height, width).
        """
        raw = np.random.randint(0, 256, (height, width), dtype=np.uint8)
        blurred = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigma)
        return cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)

    @staticmethod
    def _add_grain(img: np.ndarray, strength: float = 0.03) -> np.ndarray:
        """Overlay additive Gaussian grain on an RGB image."""
        grain = np.random.normal(0, strength * 255, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Procedural background generators
    # ------------------------------------------------------------------

    def _solid(self, width: int, height: int) -> np.ndarray:
        """Uniformly colored canvas with subtle grain."""
        color = self._rand_color(20, 240)
        bg = np.full((height, width, 3), color, dtype=np.uint8)
        return self._add_grain(bg, strength=0.02)

    def _gradient(self, width: int, height: int) -> np.ndarray:
        """Two-color linear gradient (horizontal, vertical, or diagonal)."""
        c1 = np.array(self._rand_color(20, 210), dtype=np.float32)
        c2 = np.array(self._rand_color(20, 210), dtype=np.float32)
        direction = random.choice(["horizontal", "vertical", "diagonal"])

        if direction == "horizontal":
            t = np.linspace(0, 1, width, dtype=np.float32)[np.newaxis, :, np.newaxis]
        elif direction == "vertical":
            t = np.linspace(0, 1, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
        else:  # diagonal
            tx = np.linspace(0, 1, width, dtype=np.float32)[np.newaxis, :, np.newaxis]
            ty = np.linspace(0, 1, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
            t = (tx + ty) / 2.0

        bg = np.broadcast_to(c1, (height, width, 3)).copy() * (1 - t) + \
             np.broadcast_to(c2, (height, width, 3)).copy() * t
        return np.clip(bg, 0, 255).astype(np.uint8)

    def _noise(self, width: int, height: int) -> np.ndarray:
        """Random colored noise blended with a base color."""
        base = np.array(self._rand_color(), dtype=np.float32)
        noise = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8).astype(np.float32)
        blend = random.uniform(0.3, 0.75)
        result = base * (1 - blend) + noise * blend
        return np.clip(result, 0, 255).astype(np.uint8)

    def _wood(self, width: int, height: int) -> np.ndarray:
        """
        Procedural wood grain using sinusoidal ring patterns.
        Optionally includes knot features.
        """
        X, Y = np.meshgrid(np.arange(width, dtype=np.float32),
                           np.arange(height, dtype=np.float32))

        # Grain direction
        angle = random.uniform(-0.4, 0.4)
        grain_dir = X * np.cos(angle) + Y * np.sin(angle)
        freq = random.uniform(0.025, 0.07)
        pattern = np.sin(grain_dir * freq + np.random.uniform(0, 10)) * 0.5 + 0.5

        # Knot features
        for _ in range(random.randint(0, 3)):
            kx = random.randint(0, width)
            ky = random.randint(0, height)
            dist = np.sqrt((X - kx) ** 2 + (Y - ky) ** 2)
            knot = (
                np.sin(dist * random.uniform(0.06, 0.18))
                * np.exp(-dist / random.uniform(25, 80))
            )
            pattern = np.clip(pattern + knot * 0.3, 0, 1)

        # Map to warm brown palette
        bg = np.zeros((height, width, 3), dtype=np.float32)
        bg[:, :, 0] = 95 + pattern * 105    # R
        bg[:, :, 1] = 55 + pattern * 65     # G
        bg[:, :, 2] = 15 + pattern * 28     # B

        variation = np.random.normal(0, 4.0, (height, width, 3))
        return np.clip(
            self._add_grain(np.clip(bg + variation, 0, 255).astype(np.uint8), 0.015),
            0, 255,
        ).astype(np.uint8)

    def _concrete(self, width: int, height: int) -> np.ndarray:
        """
        Concrete surface with multi-scale roughness and optional cracks.
        """
        base_val = random.randint(100, 175)
        bg = np.full((height, width, 3), float(base_val), dtype=np.float32)

        # Multi-scale noise layers
        for sigma, weight in [(4.0, 0.25), (15.0, 0.50), (50.0, 0.25)]:
            n = self._perlin_like(width, height, sigma)
            bg += (n[:, :, np.newaxis] - 128) * weight

        # Occasional surface cracks
        if random.random() < 0.40:
            for _ in range(random.randint(1, 4)):
                x1 = random.randint(0, width - 1)
                y1 = random.randint(0, height - 1)
                x2 = np.clip(x1 + random.randint(-120, 120), 0, width - 1)
                y2 = np.clip(y1 + random.randint(-120, 120), 0, height - 1)
                dark = float(base_val - 35)
                cv2.line(
                    bg, (x1, y1), (int(x2), int(y2)),
                    (dark, dark, dark),
                    thickness=random.randint(1, 2),
                )

        return np.clip(self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.02), 0, 255).astype(np.uint8)

    def _tiles(self, width: int, height: int) -> np.ndarray:
        """Rectangular tile grid with grouted joints and per-tile variation."""
        tile_size = random.randint(40, 120)
        grout = random.randint(2, 6)
        tile_col = self._rand_color(140, 240)
        grout_col = self._rand_color(40, 110)

        bg = np.full((height, width, 3), tile_col, dtype=np.uint8)

        # Horizontal grout lines
        for y in range(0, height, tile_size):
            y0 = max(0, y - grout // 2)
            bg[y0: y0 + grout, :] = grout_col

        # Vertical grout lines
        for x in range(0, width, tile_size):
            x0 = max(0, x - grout // 2)
            bg[:, x0: x0 + grout] = grout_col

        # Per-tile brightness variation
        for gy in range(0, height, tile_size):
            for gx in range(0, width, tile_size):
                y1, y2 = gy + grout, min(gy + tile_size - grout, height)
                x1, x2 = gx + grout, min(gx + tile_size - grout, width)
                if y2 > y1 and x2 > x1:
                    shift = random.randint(-18, 18)
                    patch = bg[y1:y2, x1:x2].astype(np.int16) + shift
                    bg[y1:y2, x1:x2] = np.clip(patch, 0, 255).astype(np.uint8)

        return self._add_grain(bg, 0.015)

    def _desk(self, width: int, height: int) -> np.ndarray:
        """Desk surface — lighter wood or laminate variant."""
        bg = self._wood(width, height)
        bg = np.clip(bg.astype(np.float32) * 1.25 + 15, 0, 255).astype(np.uint8)
        return bg

    def _floor(self, width: int, height: int) -> np.ndarray:
        """Floor — randomly selects wood planks or tiles."""
        return (self._wood_planks(width, height)
                if random.random() < 0.5
                else self._tiles(width, height))

    def _wood_planks(self, width: int, height: int) -> np.ndarray:
        """Horizontal wood planks with thin gaps between them."""
        plank_h = random.randint(40, 110)
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        y = 0
        while y < height:
            ph = min(plank_h + random.randint(-8, 8), height - y)
            plank = self._wood(width, ph)
            shift = random.randint(-18, 18)
            plank = np.clip(plank.astype(np.int16) + shift, 0, 255).astype(np.uint8)
            bg[y: y + ph] = plank
            gap = random.randint(1, 3)
            end = min(y + ph + gap, height)
            bg[y + ph: end] = (35, 22, 8)
            y += ph + gap
        return bg

    def _wall(self, width: int, height: int) -> np.ndarray:
        """Painted wall with subtle top-to-bottom lighting gradient."""
        color = self._rand_color(115, 235)
        bg = np.full((height, width, 3), color, dtype=np.float32)
        t = np.linspace(0, 0.18, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
        bg = bg * (1.0 - t)
        return self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.03)

    def _metal(self, width: int, height: int) -> np.ndarray:
        """Brushed metal surface with directional highlights."""
        base_val = float(random.randint(115, 200))
        bg = np.full((height, width, 3), base_val, dtype=np.float32)

        # Horizontal brush strokes
        for _ in range(random.randint(25, 65)):
            y = random.randint(0, height - 1)
            th = random.randint(1, 4)
            delta = float(random.randint(-35, 35))
            bg[y: y + th, :] = np.clip(bg[y: y + th, :] + delta, 0, 255)

        # Color tint
        tint = random.choice(["steel", "gold", "chrome"])
        if tint == "steel":
            bg[:, :, 0] *= 0.90; bg[:, :, 1] *= 0.95; bg[:, :, 2] *= 1.06
        elif tint == "gold":
            bg[:, :, 0] *= 1.12; bg[:, :, 1] *= 1.00; bg[:, :, 2] *= 0.78

        return np.clip(bg, 0, 255).astype(np.uint8)

    def _fabric(self, width: int, height: int) -> np.ndarray:
        """Woven fabric with alternating weave cells."""
        base = np.array(self._rand_color(25, 200), dtype=np.float32)
        bg = np.full((height, width, 3), base, dtype=np.float32)
        weave = random.randint(4, 14)
        for y in range(0, height, weave):
            for x in range(0, width, weave):
                if (x // weave + y // weave) % 2 == 0:
                    delta = random.uniform(-22, 22)
                    bg[y: y + weave, x: x + weave] = np.clip(
                        bg[y: y + weave, x: x + weave] + delta, 0, 255
                    )
        return self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.025)

    def _paper(self, width: int, height: int) -> np.ndarray:
        """Off-white paper with fine grain and slight warm tone."""
        base_val = random.randint(210, 252)
        bg = np.full((height, width, 3), float(base_val), dtype=np.float32)
        bg[:, :, 0] = np.clip(bg[:, :, 0] + random.randint(0, 10), 0, 255)
        bg[:, :, 2] = np.clip(bg[:, :, 2] - random.randint(0, 12), 0, 255)
        return self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.04)

    def _plastic(self, width: int, height: int) -> np.ndarray:
        """Smooth plastic with a soft specular highlight band."""
        color = self._rand_color(35, 225)
        bg = np.full((height, width, 3), float(color[0]), dtype=np.float32)
        bg[:, :, 0] = color[0]; bg[:, :, 1] = color[1]; bg[:, :, 2] = color[2]

        cy = random.randint(0, height // 3)
        for row in range(height):
            dist = abs(row - cy)
            if dist < height // 4:
                factor = 1.0 + (1.0 - dist / (height // 4)) * 0.28
                bg[row] = np.clip(bg[row] * factor, 0, 255)

        return np.clip(bg, 0, 255).astype(np.uint8)

    def _stone(self, width: int, height: int) -> np.ndarray:
        """Natural stone — concrete base with a geological color tint."""
        bg = self._concrete(width, height).astype(np.int16)
        bg -= random.randint(10, 25)
        tint = random.choice(["sandstone", "slate", "granite"])
        if tint == "sandstone":
            bg[:, :, 0] += 30; bg[:, :, 1] += 8
        elif tint == "slate":
            bg[:, :, 2] += 18
        elif tint == "granite":
            bg[:, :, 0] += random.randint(-10, 10)
            bg[:, :, 1] += random.randint(-10, 10)
        return np.clip(bg, 0, 255).astype(np.uint8)

    def _carpet(self, width: int, height: int) -> np.ndarray:
        """Carpet with directional fiber texture via horizontal Gaussian blur."""
        base = np.array(self._rand_color(25, 180), dtype=np.float32)
        noise = np.random.normal(0, 18, (height, width, 3)).astype(np.float32)
        bg = base + noise
        # Fiber directionality
        for c in range(3):
            bg[:, :, c] = cv2.GaussianBlur(bg[:, :, c].astype(np.float32), (9, 1), 0)
        return np.clip(bg, 0, 255).astype(np.uint8)

    def _pavement(self, width: int, height: int) -> np.ndarray:
        """Outdoor concrete pavement with slab joints."""
        bg = self._concrete(width, height)
        slab_w = random.randint(80, 200)
        slab_h = random.randint(80, 200)
        # Derive joint color from the generated concrete
        sample = int(bg[0, 0, 0]) - 40
        joint = (max(0, sample),) * 3
        for y in range(0, height, slab_h):
            cv2.line(bg, (0, y), (width, y), joint, random.randint(2, 5))
        for x in range(0, width, slab_w):
            cv2.line(bg, (x, 0), (x, height), joint, random.randint(2, 5))
        return self._add_grain(bg, 0.018)

    def _grass(self, width: int, height: int) -> np.ndarray:
        """Grass with blade-like vertical noise pattern."""
        r_base = random.randint(18, 55)
        g_base = random.randint(80, 165)
        b_base = random.randint(8, 40)
        bg = np.full((height, width, 3), (r_base, g_base, b_base), dtype=np.float32)

        blades = np.random.randint(-32, 32, (height, width)).astype(np.float32)
        blades = cv2.GaussianBlur(blades, (1, 9), 0)
        bg[:, :, 0] += blades * 0.28
        bg[:, :, 1] += blades * 0.82
        bg[:, :, 2] += blades * 0.18

        return np.clip(self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.02), 0, 255).astype(np.uint8)

    def _asphalt(self, width: int, height: int) -> np.ndarray:
        """Dark asphalt road surface with fine aggregate texture."""
        base_val = float(random.randint(28, 78))
        bg = np.full((height, width, 3), base_val, dtype=np.float32)

        n = self._perlin_like(width, height, 3.0)
        bg += (n[:, :, np.newaxis] - 128) * 0.28

        # Occasional faded road markings
        if random.random() < 0.18:
            y_mid = height // 2
            marking_color = (float(random.randint(140, 200)),) * 3
            cv2.line(
                bg, (0, y_mid), (width, y_mid),
                marking_color,
                random.randint(4, 10),
            )

        return np.clip(self._add_grain(np.clip(bg, 0, 255).astype(np.uint8), 0.025), 0, 255).astype(np.uint8)
