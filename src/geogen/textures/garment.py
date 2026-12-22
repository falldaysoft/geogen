"""Clothes fabric: a knit or weave you can see close up, the soft creases of worn cloth, and prints.

One tile covers ``tile`` metres (the material's ``tile_size``), large enough for creases and a
print's repeat, fine enough (about 2 px a mm at 1024 px over 0.5 m) for the yarns. The ground is
light: a garment's vertex colour tints it, print and all, unless the print brings its own
colours (``own_ground``). Everything wraps, so it tiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .base import TextureGenerator
from .noise import fractal_noise

KNITS = ("jersey", "rib", "chunky", "twill", "satin", "plain")
PRINTS = ("none", "stripes", "pinstripe", "dots", "floral", "plaid", "gingham", "leopard", "marl")


def _wrap(a: NDArray) -> NDArray:
    """The shorter way round a unit tile."""
    return a - np.round(a)


@dataclass
class GarmentTextureGenerator(TextureGenerator):
    base_color: tuple[int, int, int] = (240, 238, 234)
    tile: float = 0.5                      # metres one repeat covers
    knit: str = "jersey"
    yarn: float = 0.0025                   # metres between ribs, wales or threads
    relief: float = 1.0                    # how deep the yarns read
    creases: float = 1.0                   # soft folds: 0 none
    wear: float = 0.0                      # uneven fading (denim)
    print: str = "none"                    # noqa: A003
    colors: list = field(default_factory=list)      # the print's colours, 0-255 RGB
    own_ground: bool = False               # base_color is the cloth's colour: a garment's tint is left off
    repeat: float = 0.08                   # metres between a print's stripes, checks or motifs

    def __post_init__(self) -> None:
        if self.knit not in KNITS:
            raise ValueError(f"garment texture: unknown knit '{self.knit}'. Known: {KNITS}")
        if self.print not in PRINTS:
            raise ValueError(f"garment texture: unknown print '{self.print}'. Known: {PRINTS}")
        self._made = None

    def _count(self, metres: float, multiple: int = 1) -> int:
        return max(1, round(self.tile / metres / multiple)) * multiple

    def _yarns(self, x: NDArray, y: NDArray) -> NDArray:
        """0..1 height of the yarns."""
        n = self._count(self.yarn)
        if self.knit == "satin":
            return np.full_like(x, 0.5)
        if self.knit == "twill":
            return 0.5 + 0.5 * np.sin(2 * np.pi * (n * x + n * y))
        if self.knit == "plain":
            a, b = np.abs(np.sin(np.pi * n * x)), np.abs(np.sin(np.pi * n * y))
            over = (np.floor(n * x) + np.floor(n * y)) % 2 == 0
            return np.where(over, a, b)
        across = np.abs(np.sin(np.pi * n * x))
        if self.knit == "rib":
            return across ** 0.6
        # Jersey and chunky knits: columns of Vs.
        side = np.abs(2 * ((n * x) % 1.0) - 1)
        rows = self._count(self.yarn * 0.75)
        stitch = 0.5 + 0.5 * np.sin(2 * np.pi * (rows * y + 0.45 * side))
        return across ** 0.7 * (0.45 + 0.55 * stitch)

    def _folds(self) -> NDArray:
        """-1..1: long soft creases, mostly slanting down."""
        a = fractal_noise(self.width, self.height, octaves=3, scale=3.0, seed=self._seed_for(3, 5))
        b = fractal_noise(self.width, self.height, octaves=2, scale=5.0, seed=self._seed_for(9, 5))
        ridge = 1 - np.abs(a) / max(np.abs(a).max(), 1e-9) * 2.2
        return np.clip(ridge, -1, 1) * 0.6 + b / max(np.abs(b).max(), 1e-9) * 0.4

    def _motifs(self, n: int, rng, spread: float = 0.35) -> list[tuple[float, float, float]]:
        """(x, y, turn) of motifs on a loose brick grid."""
        rows = max(2, 2 * round(n / 2))
        return [((i + 0.5 * (j % 2) + spread * rng.uniform(-0.5, 0.5)) / n, (j + spread * rng.uniform(-0.5, 0.5)) / rows,
                 rng.uniform(0, 2 * np.pi)) for j in range(rows) for i in range(n)]

    def _printed(self, rgb: NDArray, x: NDArray, y: NDArray) -> NDArray:
        ink = [np.asarray(c, dtype=np.float64) / 255 for c in self.colors] or [np.array([0.5, 0.5, 0.52])]
        n = self._count(self.repeat)
        soft = n * 1.5 / self.width

        def lay(cover: NDArray, colour: NDArray, amount: float = 1.0) -> None:
            nonlocal rgb
            a = (np.clip(cover, 0, 1) * amount)[..., None]
            rgb = rgb * (1 - a) + colour * a

        def band(t: NDArray, share: float) -> NDArray:
            return np.clip((share / 2 - np.abs((t % 1.0) - 0.5)) / soft + 0.5, 0, 1)

        rng = np.random.default_rng(self._seed_for(21, 5))
        if self.print == "stripes":
            lay(band(n * y, 0.42), ink[0])
            if len(ink) > 1:
                lay(band(n * y + 0.5, 0.1), ink[1])
        elif self.print == "pinstripe":
            lay(band(n * x, 0.09), ink[0])
        elif self.print == "gingham":
            lay(band(n * x, 0.5), ink[0], 0.5)
            lay(band(n * y, 0.5), ink[0], 0.5)
        elif self.print == "plaid":
            for t in (n * x, n * y):
                lay(band(t, 0.45), ink[0], 0.5)
                lay(band(t + 0.5, 0.08), ink[-1], 0.8)
                lay(band(t + 0.1, 0.05), ink[-1], 0.45)
        elif self.print == "marl":
            fleck = fractal_noise(self.width, self.height, octaves=2, scale=170.0, seed=self._seed_for(31, 5))
            lay((fleck / np.abs(fleck).max() + 0.15) * 1.4, ink[0], 0.3)
        elif self.print == "dots":
            for u, v, _ in self._motifs(n, rng, 0.0):
                d = np.hypot(_wrap(x - u), _wrap(y - v)) * n
                lay((0.2 - d) / soft + 0.5, ink[0])
        elif self.print == "leopard":
            for u, v, turn in self._motifs(n, rng, 0.7):
                dx, dy = _wrap(x - u) * n, _wrap(y - v) * n
                a = np.arctan2(dy, dx)
                r = np.hypot(dx, dy) / (0.3 + 0.05 * np.sin(3 * a + turn))
                lay((0.75 - r) * 6, ink[-1], 0.75)
                lay((0.28 - np.abs(r - 0.95)) * 6 * (np.sin(2 * a + turn) > -0.55), ink[0])
        elif self.print == "floral":
            leaf = ink[-1]
            for k, (u, v, turn) in enumerate(self._motifs(n, rng, 0.6)):
                size = rng.uniform(0.75, 1.2)
                dx, dy = _wrap(x - u) * n / size, _wrap(y - v) * n / size
                near = (np.abs(dx) < 0.7) & (np.abs(dy) < 0.7)
                r, a = np.hypot(dx, dy), np.arctan2(dy, dx) + turn
                for side in (0.6, 2.3, 4.4):                                 # leaves behind the petals
                    lx, ly = dx * np.cos(side + turn) + dy * np.sin(side + turn), -dx * np.sin(side + turn) + dy * np.cos(side + turn)
                    lay(near * (1 - ((lx - 0.36) / 0.16) ** 2 - (ly / 0.065) ** 2) * 4, leaf)
                petal = 0.2 + 0.085 * np.abs(np.cos(2.5 * a))
                colour = ink[k % max(len(ink) - 1, 1)]
                lay(near * (petal - r) * 26, colour)
                lay(near * (petal - r) * 26 * np.clip(0.5 - np.abs(np.sin(2.5 * a)) * 3, 0, 1), colour * 0.72, 0.7)
                lay(near * (0.065 - r) * 40, np.array([0.96, 0.8, 0.32]))
        return rgb

    def _build(self) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        if self._made is None:
            x, y = self._unit_grid()
            yarns, folds = self._yarns(x, y), self._folds() * self.creases
            rgb = np.tile(np.asarray(self.base_color, dtype=np.float64) / 255, (self.height, self.width, 1))
            if self.wear > 0:
                fade = fractal_noise(self.width, self.height, octaves=4, scale=4.0, seed=self._seed_for(41, 5))
                rgb = rgb * (1 - self.wear * (0.5 - 0.5 * fade / np.abs(fade).max()))[..., None]
            if self.print != "none":
                rgb = self._printed(rgb, x, y)
            shade = (1 - 0.22 * self.relief * (1 - yarns)) * (1 + 0.07 * folds)
            self._made = np.clip(rgb * shade[..., None], 0, 1), yarns, folds, shade
        return self._made

    def generate(self) -> Image.Image:
        return Image.fromarray((self._build()[0] * 255).astype(np.uint8))

    def generate_normal_map(self) -> Image.Image:
        _, yarns, folds, _ = self._build()
        px = self.tile / self.width                                          # metres a pixel
        height = (yarns * 0.0004 * self.relief + folds * 0.004) / px        # heights in pixels: true slopes
        return self._height_to_normal(height, strength=1.0)

    def generate_roughness_map(self) -> Image.Image:
        _, yarns, folds, _ = self._build()
        low = 0.42 if self.knit == "satin" else 0.8
        return Image.fromarray((np.clip(low + 0.12 * (1 - yarns) + 0.04 * folds, 0, 1) * 255).astype(np.uint8))
