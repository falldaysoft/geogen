"""Sculpted hair: a style declared as a signed-distance solid round the sculpted head.

A ``sculpt:`` hair style (``body.hair_styles.<name>.sculpt``) is, in the head's frame
(``generators/head.py``: x across, y up from the eye line, z forward, head-size units):

- ``cover``: hair grown out from the scalp above a hairline. The hairline's height is given at
  the ``front``, ``temple``, ``ear`` and ``back`` (``nape``) of the head and interpolated round it;
  ``thickness`` is [crown, sides, back]. Over ``taper`` the hair thins to nothing and dives
  ``dive`` under the skin, so the hairline is where hair and skin cross: no helmet rim.
- ``shapes``: ellipsoids (``{ellipsoid: [cx, cy, cz, rx, ry, rz]}``) and tapered capsules
  (``{capsule: [ax, ay, az, bx, by, bz, r0, r1]}``) smooth-unioned on over ``blend``: a fringe,
  the volume of a bob, a fall of long hair, a ponytail, a bun.
- ``cuts``: the same shapes carved out (``cut_blend``): keep the face clear.
- ``ridges``: ``[count, depth]``: clumps running down from the crown.
- ``clumps``: ``[size, depth]``: rounded tufts all over (an afro's surface).

A style's ``locks:`` (beside ``sculpt``, which is then the thin cap under them) are groups of modelled
locks: flattened, tapered strands that follow the head from a parting to where they end. A group:

- ``count`` locks spread over the azimuths ``around: [from, to]`` (degrees; 0 front, 90 the left ear);
- ``part: [x, front, back]``: the line on top of the head they grow from; or ``root: [x, y, z, radius]``:
  a point they fall from (a ponytail's tie);
- ``to``: the height they end at, one number or ``{front, temple, ear, back}``; or ``gather: [x, y, z]``;
- ``span: [0, 1]``: the part of that way a lock covers (short layers start further down);
- ``width``, ``thick``: at the root, middle and tip; ``lift``: how far off the head, likewise;
- ``sweep``: degrees the ends are combed round; ``wave: [length, depth]``; ``flick``: tips out (+) or in (-);
- ``jitter`` (0..1) and ``seed``: how unlike each other they are.

It is polygonised like the head (surface nets, simplify, relax, the SDF's normals), skinned to
Head (``weights: back`` hands what hangs below the neck to UpperChest), coloured darker toward
the scalp, and UV'd with strands running down (``u`` round the head, ``v`` down, metric).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..core.transform import smoothstep
from ..core.mesh import Mesh
from .head import HeadShape, _capsule, _ellipsoid, _smax, _smin, build_head, sdf_normals
from ..fields import known_keys

SCULPT_KEYS = {"cover", "shapes", "cuts", "blend", "cut_blend", "ridges", "clumps", "weights", "reach"}
LOCK_KEYS = {"count", "around", "part", "root", "to", "gather", "span", "width", "thick", "lift", "sweep", "wave",
             "flick", "jitter", "seed", "steps"}
COVER_KEYS = {"front", "temple", "ear", "back", "thickness", "taper", "dive"}
ROOT_SHADE = 0.72              # hair colour at the scalp (x the colour), full at the surface
TOLERANCE = 0.0035             # simplified to within this of the sculpt (the face gets 2 mm)


def _shape(spec: dict, p: NDArray) -> NDArray:
    if "ellipsoid" in spec:
        cx, cy, cz, rx, ry, rz = (float(v) for v in spec["ellipsoid"])
        return _ellipsoid(p, [cx, cy, cz], [rx, ry, rz])
    if "capsule" in spec:
        ax, ay, az, bx, by, bz, r0, r1 = (float(v) for v in spec["capsule"])
        return _capsule(p, [ax, ay, az], [bx, by, bz], r0, r1)
    raise ValueError(f"hair sculpt: a shape is {{ellipsoid: [...]}} or {{capsule: [...]}}, not {sorted(spec)}")


def round_head(heights: dict | float, phi: NDArray) -> NDArray:
    """A height given at the front (phi 0), temple (0.9 rad), above the ear (pi/2), then down behind it to
    the nape (2.3 rad) and level across the back (pi), at each azimuth ``phi``."""
    if not isinstance(heights, dict):
        return np.full(np.shape(phi), float(heights))
    keys = np.array([0.0, 0.9, np.pi / 2, 2.3, np.pi])
    back = float(heights.get("back", -0.09))
    at = np.array([float(heights.get("front", 0.075)), float(heights.get("temple", 0.045)),
                   float(heights.get("ear", 0.02)), back, back])
    a = np.abs(phi)
    i = np.clip(np.searchsorted(keys, a) - 1, 0, len(keys) - 2)
    f = (a - keys[i]) / (keys[i + 1] - keys[i])
    f = f * f * (3 - 2 * f)
    return at[i] + (at[i + 1] - at[i]) * f


class HairShape:
    """The signed-distance hair for one style on one sculpted head (head frame, metres)."""

    def __init__(self, head: HeadShape, spec: dict) -> None:
        known_keys(spec, SCULPT_KEYS, "hair sculpt")
        self.head, self.spec, self.s = head, spec, head.s
        cover = spec.get("cover")
        if cover is not None and set(cover) - COVER_KEYS:
            raise ValueError(f"hair sculpt cover: unknown keys {sorted(set(cover) - COVER_KEYS)}")
        self.cover = cover

    def _hairline(self, phi: NDArray) -> NDArray:
        return round_head(self.cover, phi)

    def __call__(self, points: NDArray) -> NDArray:
        points = np.asarray(points, dtype=np.float64)
        p = points.reshape(-1, 3) / self.s
        head = self.head(points).reshape(-1) / self.s
        d = np.full(len(p), 1.0)
        phi = np.arctan2(p[:, 0], p[:, 2])
        if self.cover is not None:
            c = self.cover
            crown, sides, back = (float(v) for v in c.get("thickness", [0.015, 0.008, 0.01]))
            # Thickness: crown on top, sides and back below it, interpolated by height and azimuth.
            up = np.clip((p[:, 1] - 0.02) / 0.08, 0, 1)
            behind = np.clip(-np.cos(phi), 0, 1)
            low = sides + (back - sides) * behind
            thick = low + (crown - low) * up
            line = self._hairline(phi)
            taper, dive = float(c.get("taper", 0.025)), float(c.get("dive", 0.005))
            # Over the taper the hair thins to nothing and then dives under the skin, so the hairline
            # is where the two surfaces cross at an angle: no film edge, nothing coplanar.
            reach = smoothstep(((p[:, 1] - line) / taper + 0.5) / 1.5)
            grown = head - (-dive + (thick + dive) * reach)
            below = line - 0.5 * taper - 0.01 - p[:, 1]                # clipped deep under the skin
            d = np.maximum(grown, below)
        blend = float(self.spec.get("blend", 0.02))
        for shape in self.spec.get("shapes") or []:
            d = _smin(d, _shape(shape, p), blend)
        cut_blend = float(self.spec.get("cut_blend", 0.01))
        for shape in self.spec.get("cuts") or []:
            d = _smax(d, -_shape(shape, p), cut_blend)
        ridges = self.spec.get("ridges")
        if ridges:
            count, depth = int(ridges[0]), float(ridges[1])
            wobble = np.sin(count * phi + 2.0 * np.sin(3 * phi) + 6.0 * p[:, 1])
            d = d + depth * wobble * np.clip((head - 0.004) / 0.006, 0, 1)    # not where the hair is a film
        clumps = self.spec.get("clumps")
        if clumps:
            d = d - float(clumps[1]) * _tufts(p / float(clumps[0])) * np.clip((head - 0.006) / 0.01, 0, 1)
        return (d * self.s).reshape(points.shape[:-1])

    def bounds(self) -> tuple[NDArray, NDArray]:
        """A box (head frame, metres) that holds the hair."""
        lo, hi = np.array([-0.16, -0.16, -0.17]), np.array([0.16, 0.2, 0.17])
        for shape in self.spec.get("shapes") or []:
            if "ellipsoid" in shape:
                c, r = np.array(shape["ellipsoid"][:3], float), np.array(shape["ellipsoid"][3:], float)
                lo, hi = np.minimum(lo, c - r - 0.02), np.maximum(hi, c + r + 0.02)
            else:
                v = np.array(shape["capsule"], float)
                r = max(v[6], v[7]) + 0.02
                lo = np.minimum(lo, np.minimum(v[:3], v[3:6]) - r)
                hi = np.maximum(hi, np.maximum(v[:3], v[3:6]) + r)
        return lo * self.s, hi * self.s


def _tufts(p: NDArray) -> NDArray:
    """Rounded lumps with creases between them: 1 in the middle of a lump, 0 a cell away. ``p`` in cells;
    each cell of the lattice holds one lump, off centre by a hash of the cell."""
    cell = np.floor(p)
    nearest = np.full(len(p), np.inf)
    for step in np.ndindex(3, 3, 3):
        c = cell + np.array(step) - 1
        h = np.sin(c @ np.array([[127.1, 269.5, 113.5], [311.7, 183.3, 271.9], [74.7, 246.1, 124.6]])) * 43758.5453
        nearest = np.minimum(nearest, np.linalg.norm(c + 0.2 + 0.6 * (h - np.floor(h)) - p, axis=1))
    return 1.0 - np.minimum(nearest, 1.0) ** 2


def _three(value, t: NDArray) -> NDArray:
    """A value given at the root, middle and tip (or one for all), at ``t``."""
    v = np.atleast_1d(np.asarray(value, dtype=np.float64))
    return np.full(np.shape(t), v[0]) if len(v) == 1 else np.interp(t, [0.0, 0.5, 1.0], v)


# A lock across: (side, out) on its width and thickness, and how light it is (the ridge catches the light).
LOCK_SECTION = np.array([[-1.0, 0.0, 0.7], [-0.6, 0.72, 0.92], [0.0, 1.0, 1.08], [0.6, 0.72, 0.92], [1.0, 0.0, 0.7],
                         [0.0, -0.35, 0.6]])


def build_locks(head, groups: list[dict], color) -> Mesh:
    """The ``locks`` of a hair style on ``head``, in the head's frame (metres)."""
    s = head.s
    centre = np.array([0.0, 0.02, -0.005])
    points, faces, colours, uvs = [], [], [], []
    total = 0

    def off(p: NDArray) -> tuple[NDArray, NDArray]:
        """Distance from the head and the way out of it (units)."""
        return head(p * s) / s, head.outward(p * s)

    for g, group in enumerate(groups):
        known_keys(group, LOCK_KEYS, "hair locks")
        rng = np.random.default_rng(int(group.get("seed", 7 + g)))
        count, steps, jitter = int(group["count"]), int(group.get("steps", 10)), float(group.get("jitter", 0.5))
        lo, hi = (np.radians(float(a)) for a in group.get("around", [-180, 180]))
        whole = hi - lo > 2 * np.pi - 0.02
        az = lo + (hi - lo) * (np.arange(count) + 0.5) / count if not whole else lo + (hi - lo) * np.arange(count) / count
        az = az + rng.uniform(-0.5, 0.5, count) * jitter * (hi - lo) / count
        a0, a1 = (float(v) for v in group.get("span", [0.0, 1.0]))
        t = np.linspace(0.0, 1.0, steps)
        for k in range(count):
            way = a0 + (a1 - a0) * t
            j = rng.uniform(-1, 1, 5) * jitter
            wrapped = (az[k] + np.pi) % (2 * np.pi) - np.pi
            low = float(round_head(group.get("to", 0.0), np.array(wrapped))) + 0.012 * j[0]
            lift = _three(group.get("lift", 0.01), t) * (1 + 0.3 * j[1])
            round_ = wrapped + np.radians(float(group.get("sweep", 0.0)) * (1 + 0.3 * j[2])) * way
            around = np.column_stack([np.sin(round_), np.zeros(steps), np.cos(round_)])
            if "root" in group:
                x, y, z, spread = (float(v) for v in group["root"])
                out = spread * np.sqrt(np.clip(way * 6, 0, 1)) * (1 - 0.75 * way ** 2)
                p = np.array([x, y, z]) + around * out[:, None] + np.outer(way, [0, low - y, 0])
                free = np.ones(steps, bool)
            else:
                x, front, back = (float(v) for v in group.get("part", [0.0, 0.05, -0.05]))
                c = np.cos(wrapped)
                start = np.array([x, 0.15, (front + back) / 2 + c * (front - back) / 2]) - centre
                if "gather" in group:
                    end = np.asarray(group["gather"], dtype=np.float64) - centre
                    # Combed from the hairline (here ``to``) back to the tie.
                    start = np.array([0.1 * np.sin(wrapped), low, 0.1 * np.cos(wrapped)]) - centre
                    fall = np.zeros(steps)
                else:
                    level = max(low, -0.02)
                    end = np.array([0.1 * np.sin(round_[-1]), level, 0.1 * np.cos(round_[-1])]) - centre
                    arc = 0.17
                    fall = np.clip(way * (arc + level - low) - arc, 0, None) if low < level else np.zeros(steps)
                over = way if low >= -0.02 or "gather" in group else np.clip(way * (0.17 + (-0.02 - low)) / 0.17, 0, 1)
                d0, d1 = start / np.linalg.norm(start), end / np.linalg.norm(end)
                angle = np.arccos(np.clip(d0 @ d1, -1, 1))
                d = (np.sin((1 - over) * angle)[:, None] * d0 + np.sin(over * angle)[:, None] * d1) / max(np.sin(angle), 1e-6)
                reach = np.full(steps, 0.16)
                for _ in range(10):                                    # in along the ray to the lift off the head
                    reach = reach - 0.9 * (off(centre + d * reach[:, None])[0] - lift)
                p = centre + d * reach[:, None]
                p[:, 1] -= fall
                free = fall > 0
            wave = group.get("wave")
            if wave:
                span = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
                turn = 2 * np.pi * span / float(wave[0]) + 3.0 * j[3]
                side = np.column_stack([np.cos(round_), np.zeros(steps), -np.sin(round_)])
                depth = float(wave[1]) * np.clip(way * 2 - 0.2, 0, 1)
                p = p + side * (np.sin(turn) * depth)[:, None] + around * (0.6 * np.cos(turn) * depth)[:, None]
            p = p + around * (float(group.get("flick", 0.0)) * np.clip(t - 0.6, 0, 1) ** 2 / 0.16)[:, None]
            for _ in range(3):                                         # clear of the head, neck and shoulders
                dist, away = off(p)
                p = p + away * np.maximum(lift * np.where(free, 0.8, 1.0) - dist, 0)[:, None]
                p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
            along = np.gradient(p, axis=0)
            along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
            _, away = off(p)
            up = np.where(free[:, None], around + 0.3 * away, away)
            up = up - along * np.einsum("ij,ij->i", up, along)[:, None]
            for i in range(1, steps - 1):
                up[i] = up[i] + 0.5 * (up[i - 1] + up[i + 1])
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
            across = np.cross(along, up)
            half = _three(group.get("width", [0.008, 0.016, 0.003]), t) * (1 + 0.35 * j[4])
            thick = _three(group.get("thick", [0.004, 0.008, 0.002]), t)
            m = len(LOCK_SECTION)
            ring = (p[:, None] + across[:, None] * (LOCK_SECTION[None, :, :1] * half[:, None, None])
                    + up[:, None] * (LOCK_SECTION[None, :, 1:2] * thick[:, None, None])).reshape(-1, 3)
            ring = np.vstack([ring, p[:1] - along[:1] * 0.001, p[-1:] + along[-1:] * half[-1]])
            f = []
            for i in range(steps - 1):
                for c in range(m):
                    a, b = i * m + c, i * m + (c + 1) % m
                    f += [[a, b, b + m], [a, b + m, a + m]]
            root, tip = steps * m, steps * m + 1
            f += [[root, (c + 1) % m, c] for c in range(m)] + [[tip, root - m + c, root - m + (c + 1) % m] for c in range(m)]
            f = np.array(f)
            tri = ring[f]
            if np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) < np.einsum("j,ij->", p.mean(axis=0), np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])):
                f = f[:, ::-1]
            tone = (0.8 + 0.25 * way) * (1 + 0.1 * j[0])
            shade = np.concatenate([np.outer(tone, LOCK_SECTION[:, 2]).ravel(), [0.6, 1.0]])
            length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            uv = np.stack([np.broadcast_to(LOCK_SECTION[:, 0] * half.max() + 0.05 * k, (steps, m)),
                           np.broadcast_to(length[:, None], (steps, m))], axis=-1).reshape(-1, 2)
            uv = np.vstack([uv, [0.05 * k, 0.0], [0.05 * k, length[-1]]])
            points.append(ring * s)
            faces.append(f + total)
            colours.append(shade)
            uvs.append(uv * s)
            total += len(ring)
    v, f = np.vstack(points), np.vstack(faces)
    n = np.zeros_like(v)
    tri = v[f]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for c in range(3):
        np.add.at(n, f[:, c], face_n)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rgb = np.clip(np.outer(np.concatenate(colours), np.asarray(color[:3], dtype=np.float64)), 0, 1)
    return Mesh(v, f, normals=n, uvs=np.vstack(uvs), colors=np.column_stack([rgb, np.ones(len(v))]))


def build_sculpted_hair(head: HeadShape, origin, spec: dict, skeleton, color, locks: list[dict] | None = None) -> Mesh:
    """A closed, skinned, coloured, UV'd hair mesh for the ``sculpt`` spec on ``head``."""
    from ..core.skin import normalize_weights

    hair = HairShape(head, spec)
    lo, hi = hair.bounds()
    mesh = build_head(hair, origin, bounds=(lo, hi), tolerance=TOLERANCE)
    local = mesh.vertices - np.asarray(origin, dtype=np.float64)
    mesh.normals = sdf_normals(hair, local)
    # Darker toward the scalp: how far out from the skin, against the style's thickness (a buzz cut
    # is only a few mm, so it is measured against its own).
    out = head(local)
    depth = np.clip(out / max(min(0.012 * head.s, 0.8 * float(out.max())), 1e-4), 0, 1)
    shade = ROOT_SHADE + (1 - ROOT_SHADE) * depth
    mesh.colors = np.column_stack([np.outer(shade, np.asarray(color[:3], dtype=np.float64)), np.ones(len(local))])
    # Strands run down: u round the head, v down it (metric).
    phi = np.arctan2(local[:, 0], local[:, 2])
    mesh.uvs = np.column_stack([phi * 0.1 * head.s, -local[:, 1]])
    if locks:
        mesh.colors[:, :3] *= 0.75                          # the cap under them is in their shade
        strands = build_locks(head, locks, color)
        strands.vertices = strands.vertices + np.asarray(origin, dtype=np.float64)
        mesh = Mesh.merge([mesh, strands])
        local = mesh.vertices - np.asarray(origin, dtype=np.float64)
    # Skinned to Head; a fall of long hair below the neck goes with UpperChest.
    names = skeleton.names
    dense = np.zeros((len(local), len(names)))
    share = np.ones(len(local))
    if spec.get("weights", "head") == "back":
        neck_y = float(skeleton["Neck"].head[1]) - float(origin[1])
        share = smoothstep((local[:, 1] - (neck_y - 0.06)) / 0.08)
        dense[:, names.index("UpperChest")] = 1 - share
    dense[:, names.index("Head")] = share
    mesh.joints, mesh.weights = normalize_weights(None, dense)
    return mesh
