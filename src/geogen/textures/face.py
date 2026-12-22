"""The painted face of a slider body (``generators/basebody.py``).

One map wraps the front of the head, by angle round it and height up it **on the base mesh**. Every
slider and expression moves the mesh's vertices and not their place on the map, so the lips, lids and
brows painted here stay on the sculpted ones whatever the face's shape and whatever it is doing.

The painter works in the base mesh's own metres: ``chart`` rasterises the head into the map once
(position, normal and how hollow the surface is at every texel), and each feature is a function of
those. Colours are given as vertex colours are (linear), painted as the eye sees them, and divided by
the skin tone, which stays in the vertex colours (``skin``): so the face meets the neck without a seam.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .base import TextureGenerator
from .noise import fractal_noise

AXIS = 0.04                     # z of the upright axis the map wraps round
TURN = np.radians(100.0)        # how far round it goes, each side of the front
LOW, HIGH = 0.585, 0.845        # and from what height to what
MOUTH = 0.661                   # height of the line between the lips
EYE = (0.0308, 0.7284)          # the middle of the (left) eye's opening
LIP_X = (0.0, 0.007, 0.015, 0.021, 0.0245, 0.0265)
LIP_TOP = (0.0100, 0.0116, 0.0086, 0.0044, 0.0008, -0.0025)
LIP_LOW = (0.0112, 0.0108, 0.0085, 0.0045, 0.0008, -0.0025)


def place(points: NDArray) -> NDArray:
    """The map's (u, v) of points on the base mesh."""
    a = np.arctan2(points[:, 0], points[:, 2] - AXIS)
    return np.column_stack([0.5 + a / (2 * TURN), (points[:, 1] - LOW) / (HIGH - LOW)])


def on_map(points: NDArray, margin: float = 0.03) -> NDArray:
    uv = place(points)
    return ((uv > margin) & (uv < 1 - margin)).all(axis=1) & (np.hypot(points[:, 0], points[:, 2] - AXIS) > 0.03)


def _ramp(x: NDArray, lo: float, hi: float) -> NDArray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _seen(colour) -> NDArray:
    """A linear colour as the eye spaces it."""
    return np.clip(np.asarray(colour, dtype=np.float64), 0, 1) ** (1 / 2.2)


@dataclass
class Chart:
    """The base head on the map: per texel."""

    p: NDArray                  # (n, n, 3) position on the base mesh, metres
    normal: NDArray             # (n, n, 3)
    hollow: NDArray             # (n, n) 0 flat or rounded .. 1 in a deep fold
    known: NDArray              # (n, n) bool: the head covers this texel
    upper: NDArray              # (k, 2) x, y along the left eye's upper lid, inner corner first
    lower: NDArray              # and its lower lid


def _front_of(v: NDArray, faces: NDArray, at: NDArray) -> NDArray:
    """The largest z of a mesh over each (x, y); -inf where there is none."""
    box = v[faces][:, :, :2]
    faces = faces[(box.max(axis=1) > at.min(axis=0)).all(axis=1) & (box.min(axis=1) < at.max(axis=0)).all(axis=1)]
    out = np.full(len(at), -np.inf)
    for a, b, c in v[faces]:
        e1, e2, d = b[:2] - a[:2], c[:2] - a[:2], at - a[:2]
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-14:
            continue
        s, t = (d[:, 0] * e2[1] - d[:, 1] * e2[0]) / det, (d[:, 1] * e1[0] - d[:, 0] * e1[1]) / det
        hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
        out[hit] = np.maximum(out[hit], a[2] + s[hit] * (b[2] - a[2]) + t[hit] * (c[2] - a[2]))
    return out


@lru_cache(maxsize=4)
def chart(path: str, size: int) -> Chart:
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from scipy.spatial import cKDTree

    from ..generators.basebody import load_base, triangles, vertex_normals

    base = load_base(path)
    v = base.vertices
    faces = triangles(base.quads("body")[0], v)
    faces = faces[(v[faces][:, :, 1] > LOW - 0.02).all(axis=1) & (v[faces][:, :, 2] > AXIS - 0.09).all(axis=1)]
    normals = vertex_normals(v, faces)
    # How hollow: how far each vertex lies under the average of what is near it.
    rows = np.unique(faces)
    tree = cKDTree(v[rows])
    hollow = np.zeros(len(v))
    for reach in (0.006, 0.014):
        near = tree.query_ball_point(v[rows], reach)
        mean = np.array([v[rows[n]].mean(axis=0) for n in near])
        hollow[rows] += np.einsum("ij,ij->i", mean - v[rows], normals[rows]) / reach
    uv = place(v)
    data = np.column_stack([v, normals, hollow])
    out = np.zeros((size, size, 7))
    depth = np.full((size, size), -np.inf)
    radius = np.hypot(v[:, 0], v[:, 2] - AXIS)
    px = np.column_stack([uv[:, 0] * size - 0.5, (1 - uv[:, 1]) * size - 0.5])
    for f in faces:
        t = px[f]
        lo = np.maximum(np.floor(t.min(axis=0)).astype(int), 0)
        hi = np.minimum(np.ceil(t.max(axis=0)).astype(int) + 1, size)
        if (hi <= lo).any() or np.ptp(t[:, 0]) > size / 4:
            continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        e1, e2 = t[1] - t[0], t[2] - t[0]
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-9:
            continue
        dx, dy = x - t[0, 0], y - t[0, 1]
        b1, b2 = (dx * e2[1] - dy * e2[0]) / det, (dy * e1[0] - dx * e1[1]) / det
        b0 = 1 - b1 - b2
        r = b0 * radius[f[0]] + b1 * radius[f[1]] + b2 * radius[f[2]]
        window = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
        hit = (b0 > -1e-3) & (b1 > -1e-3) & (b2 > -1e-3) & (r > depth[window])
        depth[window][hit] = r[hit]
        out[window][hit] = (b0[..., None] * data[f[0]] + b1[..., None] * data[f[1]] + b2[..., None] * data[f[2]])[hit]
    known = np.isfinite(depth)
    at = distance_transform_edt(~known, return_distances=False, return_indices=True)
    out = out[at[0], at[1]]
    # The edges of the lids: going out from the middle of the opening, where skin first comes in front of the eyeball.
    reach = np.linspace(0.002, 0.020, 91)
    lids = []
    for way in (1, -1):                                     # upper, lower: from the inner corner to the outer
        a = np.linspace(np.pi, 0, 25) * way
        at = EYE + reach[None, :, None] * np.column_stack([np.cos(a), np.sin(a)])[:, None, :]
        skin = _front_of(v, faces, at.reshape(-1, 2)).reshape(len(a), -1)
        ball = _front_of(v, triangles(base.quads("eyes")[0], v), at.reshape(-1, 2)).reshape(len(a), -1)
        r = reach[np.argmax(skin > ball - 1e-5, axis=1)]
        r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        lids.append(np.column_stack([EYE[0] + r * np.cos(a), EYE[1] + r * np.sin(a)]))
    return Chart(out[..., :3], out[..., 3:6], np.clip(gaussian_filter(out[..., 6], size / 400) * 2.2, 0, 1), known, *lids)


@dataclass
class BodyFaceTextureGenerator(TextureGenerator):
    """A face for one person (see the module docstring). Colours are linear 0..1 RGB, as vertex colours are."""

    mesh: str = ""                                          # the base mesh's file
    base_color: tuple[int, int, int] = (236, 204, 184)      # the skin material's
    skin: tuple[float, float, float] = (0.9, 0.8, 0.75)     # the skin tone the vertex colours carry
    hair: tuple[float, float, float] = (0.3, 0.2, 0.12)     # colour of the brows, beard and hairline
    masculine: float = 0.0
    age: float = 0.15
    lashes: float = 0.3                                     # 0 .. 1: how heavy the lash line is
    shadow: tuple[float, float, float] | None = None        # eye shadow
    shadow_strength: float = 0.0
    liner: float = 0.0                                      # 0 .. 1: a drawn line with a wing
    lip_color: tuple[float, float, float] | None = None     # lipstick; None: the lips' own colour
    lip_strength: float = 0.3
    blush: float = 0.1
    freckles: float = 0.0
    moles: int = 0
    stubble: float = 0.0                                    # 0 .. 1
    roots: tuple[float, float, float] | None = None         # the hair's colour where it grows (default: ``hair``)
    brow_thickness: float = 1.0
    brow_arch: float = 0.8
    brow_angle: float = 0.0                                 # -1 .. 1: the outer end lower .. higher
    hairline: float = 1.0                                   # hair colour showing at the roots along it

    # --- helpers ---------------------------------------------------------------------------------

    def _lay(self, cover: NDArray, colour, amount: float = 1.0) -> None:
        a = np.clip(cover * amount, 0, 1)[..., None]
        self._img = self._img * (1 - a) + np.asarray(colour, dtype=np.float64) * a

    def _tint(self, cover: NDArray, by) -> None:
        """Multiply towards ``by``."""
        a = np.clip(cover, 0, 1)[..., None]
        self._img = self._img * (1 - a + a * np.asarray(by, dtype=np.float64))

    def _line(self, points: NDArray, width: NDArray | float, soft: float = 0.0004) -> NDArray:
        """Cover of a polyline over both halves of the face (x is mirrored): ``width`` metres at each point."""
        points = np.asarray(points, dtype=np.float64)
        width = np.broadcast_to(np.asarray(width, dtype=np.float64), (len(points),))
        cover = np.zeros_like(self._x)
        room = float(width.max()) / 2 + soft
        low, high = points.min(axis=0) - room, points.max(axis=0) + room
        x = np.abs(self._x)
        at = np.nonzero((x > low[0]) & (x < high[0]) & (self._y > low[1]) & (self._y < high[1]) & (self._front > 0))
        x, y, near = x[at], self._y[at], np.zeros(len(at[0]))
        for a, b, wa, wb in zip(points[:-1], points[1:], width[:-1], width[1:]):
            d = b - a
            t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(float(d @ d), 1e-12), 0, 1)
            gap = np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1])
            near = np.maximum(near, np.clip(((wa * (1 - t) + wb * t) / 2 - gap) / soft + 0.5, 0, 1))
        cover[at] = near * self._front[at]
        return cover

    def _hair(self, root, tip, width: float, colour, amount: float) -> None:
        """One tapering hair (only the texels round it are touched)."""
        (x0, y0), (x1, y1) = root, tip
        n = self.width
        c, r = self._texel(np.array([x0, x1]), np.array([y0, y1]))
        lo_c, hi_c, lo_r, hi_r = int(c.min()) - 2, int(c.max()) + 4, int(r.min()) - 2, int(r.max()) + 4
        if lo_c < 0 or lo_r < 0 or hi_c > n or hi_r > n:
            return
        win = (slice(lo_r, hi_r), slice(lo_c, hi_c))
        x, y = self._x[win], self._y[win]
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / max(dx * dx + dy * dy, 1e-12), 0, 1)
        gap = np.hypot(x - x0 - t * dx, y - y0 - t * dy)
        a = np.clip((width * (1 - 0.75 * t) / 2 - gap) / 0.00035 + 0.5, 0, 1)[..., None] * amount
        self._img[win] = self._img[win] * (1 - a) + colour * a

    def _texel(self, x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
        """Column and row of points on the front of the face, by the depth of the face there."""
        z = 0.15 - 9.0 * np.square(x)
        for _ in range(2):
            uv = place(np.column_stack([x, y, z]))
            c, r = np.clip(uv[:, 0] * self.width, 0, self.width - 1), np.clip((1 - uv[:, 1]) * self.width, 0, self.width - 1)
            z = self._z[r.astype(int), c.astype(int)]
        return c, r

    # --- the face --------------------------------------------------------------------------------

    def generate(self) -> Image.Image:
        return Image.fromarray(self._paint()[0])

    def generate_normal_map(self):
        return None

    def generate_roughness_map(self):
        return Image.fromarray(self._paint()[1])

    def _paint(self) -> tuple[NDArray, NDArray]:
        if getattr(self, "_done", None) is not None:
            return self._done
        c = chart(self.mesh, self.width)
        rng = np.random.default_rng(self._seed_for(default=5))
        self._x, self._y, self._z = c.p[..., 0], c.p[..., 1], c.p[..., 2]
        self._front = _ramp(self._z, 0.075, 0.095)
        self._skin = _seen(self.skin)
        self._under = np.asarray(self.base_color) / 255.0       # what lies over the paint: opaque colours are mixed against it
        self._roots = _seen(self.hair) / self._under
        self._dark = 1.0 - float(np.mean(self._skin))
        self._img = np.tile(self._skin, (self.width, self.width, 1))
        rough = np.full((self.width, self.width), 0.68)
        self._flesh(c, rng)
        if self.age > 0.3:
            self._lines(c)
        if self.stubble > 0:
            self._stubble(rng)
        lips = self._lips(rng)
        self._eyes(c)
        self._freckles(rng)
        self._brows(rng)
        self._hairline(rng)
        shine = np.exp(-np.square(self._x / 0.012)) * _ramp(self._y, 0.685, 0.70) * self._front
        rough = rough - 0.10 * shine - 0.3 * lips
        # Toward the map's edges only the skin is left, so nothing shows where the plain skin takes over.
        n = self.width
        u = (np.arange(n) + 0.5) / n
        edge = _ramp(np.minimum(u, 1 - u), 0.03, 0.12)
        fade = (edge[None, :] * edge[:, None])[..., None]
        plain = np.asarray(self.base_color) / 255.0
        as_bytes = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)        # noqa: E731
        self._done = (as_bytes(plain * (1 + (self._img / np.maximum(self._skin, 0.05) - 1) * fade)),
                      as_bytes(0.68 + (rough - 0.68) * fade[..., 0]))
        del self._img, self._x, self._y, self._z, self._front                       # (a crowd's worth of these is gigabytes)
        return self._done

    def _flesh(self, c: Chart, rng) -> None:
        x, y, front = np.abs(self._x), self._y, self._front
        n = self.width
        blood = np.array([1.0, 0.72, 0.76]) if self._dark < 0.45 else np.array([0.97, 0.76, 0.72])
        spot = lambda cx, cy, rx, ry: np.exp(-np.square((x - cx) / rx) - np.square((y - cy) / ry)) * front   # noqa: E731
        # The light is painted in, as on a stage: whatever turns to the side or down goes warm and dark ...
        side = 1 - _ramp(c.normal[..., 2], 0.10, 0.88)
        under = _ramp(-c.normal[..., 1], 0.10, 0.75)
        brown = np.array([0.80, 0.62, 0.56]) if self._dark < 0.45 else np.array([0.68, 0.56, 0.52])
        contour = np.clip((0.34 - 0.10 * self.masculine) * side + (0.60 - 0.15 * self.masculine) * under, 0, 1) * front
        self._tint(contour, brown)
        self._tint(c.hollow * front * 0.45 * (1 - np.exp(-np.square(x / 0.030) ** 2 - np.square((y - 0.692) / 0.020) ** 2)), brown)
        # ... the sockets by the nose, up to the brow, the sides of the bridge, the temples and the hollow under the cheekbone too ...
        self._tint(spot(0.0165, 0.7385, 0.0075, 0.0085) * 0.62 + spot(0.031, 0.7405, 0.016, 0.0055) * 0.40, brown)
        self._tint(spot(0.0115, 0.712, 0.0050, 0.016) * 0.30, brown)
        self._tint(spot(0.066, 0.755, 0.014, 0.030) * 0.16 + spot(0.060, 0.668, 0.014, 0.020) * (0.35 + 0.15 * self.masculine), brown)
        # ... and what faces it is bright: forehead, bridge and tip of the nose, cheeks, chin.
        lit = (0.75 * spot(0.0, 0.779, 0.040, 0.020) + 0.75 * spot(0.0, 0.722, 0.0056, 0.026) + 0.8 * spot(0.0, 0.6955, 0.0075, 0.0065)
               + 0.75 * spot(0.035, 0.707, 0.015, 0.0085) + 0.35 * spot(0.0, 0.628, 0.012, 0.007) + 0.4 * spot(0.036, 0.7475, 0.014, 0.003))
        self._img = self._img * (1 + np.clip(lit, 0, 1)[..., None] * np.array([0.13, 0.095, 0.080]))
        # Blood shows in the cheeks, the nose, the lids and the ears: a glow, not a patch.
        self._tint(spot(0.043, 0.692, 0.026, 0.020), 1 - (1 - blood) * (0.22 + 0.45 * self.blush))
        self._tint(spot(0.0, 0.690, 0.012, 0.009), 1 - (1 - blood) * 0.25)
        self._tint(_ramp(x, 0.066, 0.076) * _ramp(y, 0.67, 0.69), 1 - (1 - blood) * 0.35)
        jaw = _ramp(0.69 - y + 0.35 * np.clip(x - 0.03, 0, 1), 0.0, 0.03) * front
        self._tint(jaw * self.masculine * 0.6, [0.95, 0.955, 0.96])
        # The nose: its wings, the nostrils and the shade it throws.
        wing = [[0.0148, 0.6990], [0.0166, 0.6955], [0.0174, 0.6915], [0.0172, 0.6880], [0.0155, 0.6845]]
        self._tint(self._line(wing, [0.0004, 0.0012, 0.0015, 0.0014, 0.0006], 0.0034) * 0.26, brown * 0.85)
        self._tint(self._line([[0.0052, 0.6838], [0.0090, 0.6858], [0.0132, 0.6852]], [0.0010, 0.0022, 0.0010], 0.0022) * 0.60, [0.46, 0.28, 0.24])
        self._tint(spot(0.0, 0.6785, 0.013, 0.0032) * 0.30, brown)
        self._tint(spot(0.0, 0.6745, 0.0022, 0.0050) * 0.28, brown)                                      # the groove to the lip
        # Under the eyes, a little thin.
        self._tint(spot(0.031, 0.7185, 0.013, 0.0022), 1 - np.array([0.12, 0.20, 0.20]) * (0.25 + 0.9 * self.age))
        mottle = fractal_noise(n, n, octaves=3, scale=7.0, seed=self._seed_for(1, default=9))
        self._img = self._img * (1 + 0.035 * (mottle / max(np.abs(mottle).max(), 1e-9))[..., None] * np.array([0.5, 1.0, 1.0]))

    def _lines(self, c: Chart) -> None:
        """What age draws: soft folds, not wrinkles in ink."""
        a = float(np.clip((self.age - 0.3) / 0.7, 0, 1))
        shade = np.array([0.72, 0.56, 0.52])
        t = np.linspace(0, 1, 9)
        fold = np.column_stack([0.0185 + 0.013 * t + 0.004 * np.sin(np.pi * t), 0.689 - 0.031 * t])
        self._tint(self._line(fold, 0.0022 * np.sin(np.pi * np.clip(t * 0.85 + 0.1, 0, 1)), 0.0022), 1 - (1 - shade) * 0.75 * a)
        bag = np.column_stack([0.021 + 0.021 * t, 0.7075 - 0.0035 * np.sin(np.pi * t)])
        self._tint(self._line(bag, 0.0014 * np.sin(np.pi * t), 0.0014), 1 - (1 - shade) * 0.7 * a)
        for k, dy in enumerate((0.0045, 0.0, -0.0045)):
            foot = np.array([[0.0475, 0.7265 + 0.3 * dy], [0.0565, 0.7265 + 1.6 * dy]])
            self._tint(self._line(foot, [0.0008, 0.0003], 0.0008), 1 - (1 - shade) * (0.75 - 0.1 * k) * a)
        for k in range(3):
            row = np.column_stack([0.036 * t, 0.7725 + 0.0085 * k - 0.0012 * np.cos(np.pi * t)])
            self._tint(self._line(row, 0.0011 * (1 - 0.8 * t), 0.0013), 1 - (1 - shade) * 0.5 * a)

    def _lips(self, rng) -> NDArray:
        x, dy = np.abs(self._x), self._y - MOUTH
        above, below = np.interp(x, LIP_X, LIP_TOP), np.interp(x, LIP_X, LIP_LOW)
        room = np.minimum(above - dy, dy + below)
        cover = _ramp(room, -0.0013, 0.0020) * self._front
        man = self.masculine
        natural = self._skin * (np.array([0.87, 0.60, 0.565]) * (1 - man) + np.array([0.86, 0.67, 0.64]) * man)
        colour = natural
        if self.lip_color is not None:
            colour = natural * (1 - self.lip_strength * 0.65) + _seen(self.lip_color) / self._under * (1 - 0.3 * self._dark) * self.lip_strength * 0.65
        else:
            colour = natural * (1 - 0.35 * self.lip_strength) + self._skin * np.array([0.84, 0.46, 0.44]) * 0.35 * self.lip_strength
        self._lay(cover, colour, 0.9)
        # Round: the upper lip in shade, the lower one catching light in its middle; fine creases down both.
        # ... and turning away at its lower edge and the corners.
        self._tint(cover * np.clip(1 - _ramp(dy + below, 0.0, 0.0040) + _ramp(x, 0.012, 0.022), 0, 1) * 0.70, [0.76, 0.62, 0.62])
        self._tint(cover * _ramp(dy, -0.0005, 0.0015) * 0.9, [0.80, 0.74, 0.74])
        self._lay(np.exp(-np.square(x / 0.011) - np.square((dy + 0.45 * LIP_LOW[0]) / (0.26 * LIP_LOW[0]))) * self._front, np.minimum(colour * 1.25 + 0.16, 1), 0.70 - 0.45 * man)
        crease = 0.5 + 0.5 * np.sin(self._x * 5200 + 2.0 * np.sin(self._x * 1500 + 1.0))
        self._tint(cover * crease * 0.05, [0.6, 0.5, 0.5])
        self._tint(self._line([[0.0, MOUTH], [0.012, MOUTH - 0.0002], [0.0195, MOUTH + 0.0002], [0.0225, MOUTH + 0.0005]],
                              [0.0011, 0.001, 0.0008, 0.0], 0.0009) * 0.75, [0.42, 0.26, 0.26])
        # The dent under the lower lip.
        self._tint(np.exp(-np.square(x / 0.012) - np.square((dy + 0.0150) / 0.0026)) * self._front * (0.55 - 0.2 * self.masculine), [0.74, 0.60, 0.55])
        return cover

    def _eyes(self, c: Chart) -> None:
        x, y = np.abs(self._x), self._y
        top, bottom = c.upper, c.lower
        lid = np.interp(x, top[:, 0], top[:, 1], left=0, right=0)
        t = np.clip((x - top[0, 0] + 0.001) / (np.ptp(top[:, 0]) + 0.007), 0, 1)
        rise = np.where((x > top[0, 0] - 0.001) & (x < top[-1, 0] + 0.006), y - np.where(lid > 0, lid, top[-1, 1]), -1.0)
        upper = _ramp(rise, -0.001, 0.0005) * (1 - _ramp(rise, 0.004, 0.0095)) * np.sin(np.pi * t) ** 0.8
        lash = np.array([0.075, 0.05, 0.045])
        self._tint(upper * 0.55, [0.76, 0.62, 0.56])
        if self.shadow is not None and self.shadow_strength > 0:
            wash = upper * (0.45 + 0.55 * t)
            self._lay(wash, _seen(self.shadow) / self._under * (1 - 0.35 * self._dark), 0.75 * self.shadow_strength)
        # The lash line: heavier toward the outer corner, with a flick past it.
        k = np.linspace(0, 1, len(top))
        heavy = 0.0007 + 0.0007 * self.lashes + 0.0005 * self.liner
        line = np.vstack([top + [0, 0.0003], top[-1] + [0.0014 + 0.0020 * self.lashes + 0.002 * self.liner, 0.0006 + 0.0012 * self.lashes + 0.0014 * self.liner]])
        self._lay(self._line(line, np.append(heavy * (0.6 + 1.6 * k ** 2), 0.0002), 0.0009), lash, 0.72 + 0.28 * max(self.lashes, self.liner))
        self._lay(self._line(bottom - [0, 0.0003], 0.0003 + 0.0005 * k, 0.0011), self._skin * 0.42, 0.35 + 0.25 * self.lashes)
        # The crease of the lid.
        self._tint(self._line(top[1:-1] + np.column_stack([0 * k[1:-1], 0.0034 + 0.0016 * np.sin(np.pi * k[1:-1])]),
                              0.0011 * np.sin(np.pi * k[1:-1]) + 0.0002, 0.0012) * 0.6, [0.62, 0.45, 0.42])

    def _brows(self, rng) -> None:
        thick, n = self.brow_thickness, 24
        f = np.linspace(0, 1, n)
        x = 0.0125 + 0.0425 * f
        y = (0.7470 + 0.0048 * self.brow_arch * np.sin(np.pi * np.clip(f / 1.3, 0, 1)) ** 1.4 - 0.0045 * _ramp(f, 0.62, 1.0)
             + 0.008 * (self.brow_angle - 0.45 * (1 - self.masculine)) * (f - 0.35))
        half = (0.0040 - 0.0004 * self.masculine) * thick * np.sqrt(np.clip(f / 0.25 + 0.05, 0, 1)) * (1 - 0.82 * np.clip((f - 0.4) / 0.6, 0, 1) ** 1.3)
        colour = self._roots * 0.92
        # A groomed shape, dense in the middle of it, with a few hairs breaking its edge.
        self._lay(self._line(np.column_stack([x, y]), 1.75 * half, 0.0017), colour, 0.86)
        along = np.gradient(y) / np.gradient(x)
        for side in (1, -1):
            for _ in range(int(120 * min(thick, 1.5))):
                g, across = rng.uniform(0, 1) ** 1.1, rng.uniform(-1, 1)
                px, py = np.interp(g, f, x), np.interp(g, f, y) + 0.6 * across * np.interp(g, f, half)
                lean = np.radians(60) * np.exp(-g / 0.10) + np.arctan(np.interp(g, f, along)) + np.radians(18) * (0.2 - across) * (1 - g)
                length = rng.uniform(0.0022, 0.0036)
                self._hair((side * px, py), (side * (px + np.cos(lean) * length), py + np.sin(lean) * length), 0.0005, colour * rng.uniform(0.72, 1.12), 0.5)

    def _stubble(self, rng) -> None:
        x, y = np.abs(self._x), self._y
        beard = _ramp(0.683 - y + 0.42 * np.clip(x - 0.03, 0, 1), 0.0, 0.014) * _ramp(y, 0.592, 0.61)
        beard = beard * _ramp(self._z, 0.03, 0.06)
        bare = np.exp(-np.square(x / 0.009) - np.square((y - 0.641) / 0.004))          # under the lower lip, at the sides
        beard = beard * (1 - 0.35 * bare)
        grain = rng.random(x.shape)
        grain = np.clip((grain - 0.35) * 1.6, 0, 1)
        colour = self._roots * 0.8 + self._skin * 0.12
        self._lay(beard, colour, 0.30 * self.stubble)
        self._lay(beard * grain, colour * 0.7, 0.62 * self.stubble)

    def _freckles(self, rng) -> None:
        brown = self._skin * np.array([0.70, 0.50, 0.38])
        for _ in range(int(230 * self.freckles)):
            side = rng.choice([-1, 1])
            px, py = side * abs(rng.normal(0.026, 0.017)), rng.normal(0.703, 0.011)
            if py < 0.678 or abs(px) > 0.066:
                continue
            r = rng.uniform(0.0005, 0.0012)
            self._hair((px, py), (px + 1e-4, py), 2 * r, brown, rng.uniform(0.25, 0.7))
        if self.age > 0.6:
            for _ in range(int(26 * self.age)):
                px, py = rng.uniform(-0.06, 0.06), rng.choice([rng.uniform(0.76, 0.795), rng.uniform(0.675, 0.71)])
                self._hair((px, py), (px + 5e-4, py), rng.uniform(0.0012, 0.0028), brown, rng.uniform(0.12, 0.3))
        for _ in range(int(self.moles)):
            px, py = rng.choice([-1, 1]) * rng.uniform(0.018, 0.05), rng.choice([rng.uniform(0.636, 0.65), rng.uniform(0.676, 0.704)])
            self._hair((px, py), (px + 1e-4, py), rng.uniform(0.0015, 0.0022), self._skin * np.array([0.42, 0.28, 0.24]), 0.9)

    def _hairline(self, rng) -> None:
        """The roots: hair colour coming in under the edge of the hair, so it doesn't end at a cut."""
        if self.hairline <= 0:
            return
        y = self._y
        across = np.abs(np.arctan2(self._x, self._z - AXIS))
        line = np.interp(across, [0.0, 0.5, 0.9, 1.15, 1.35], [0.798, 0.795, 0.780, 0.750, 0.715])
        noise = fractal_noise(self.width, self.width, octaves=2, scale=60.0, seed=self._seed_for(3, default=4))
        cover = _ramp(y - line + 0.003 * noise / max(np.abs(noise).max(), 1e-9), -0.007, 0.010)
        roots = self._roots if self.roots is None else _seen(self.roots) / self._under * 0.9
        self._lay(cover, roots * 0.85, 0.8 * self.hairline)
        for _ in range(int(900 * self.hairline)):               # and fine hairs growing out of it, back and up
            px = rng.uniform(-0.062, 0.062)
            turn = abs(np.arctan2(px, 0.085))
            py = float(np.interp(turn, [0.0, 0.5, 0.9, 1.15, 1.35], [0.798, 0.795, 0.780, 0.750, 0.715])) + rng.uniform(-0.007, 0.008)
            lean = np.radians(90) - 9.0 * px + rng.normal(0, 0.25)
            long = rng.uniform(0.004, 0.009)
            self._hair((px, py), (px + np.cos(lean) * long, py + np.sin(lean) * long), 0.0006, roots * rng.uniform(0.7, 1.1), 0.6)
