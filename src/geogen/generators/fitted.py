"""People on a slider body: skin, face and fitted garments from one morphed mesh.

``generators/basebody.py`` morphs the base mesh and fits it to the skeleton; this module makes the
drawn meshes from it:

- the **face** (the head's skin, eyes, lashes, brows, teeth), its own node because it carries the
  expression morph targets. Its paint (lips, blush, stubble, eye shadow) is vertex colour, placed
  by which vertices the lip, cheek and brow sliders move, so it follows every shape of face;
- the **garments**: cut out of the base mesh's stocking layer along smooth lines (hems, cuffs,
  necklines), then shaped as cloth: held off the skin, spanning hollows, hanging from what it
  rests on (``fit:`` in ``assets/clothing``). Each hem is turned in, so it has a thickness;
- the **skin** left showing, with what lies well under the clothes left out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..core import meshops
from ..core.mesh import Mesh
from ..core.skeleton import Skeleton
from ..core.skin import normalize_weights
from ..core.transform import smoothstep
from ..fields import known_keys
from .basebody import BaseMesh, Fitted, expression_deltas, triangles, vertex_normals

FIT_KEYS = {"stiff", "hang", "straight", "sleeve", "loose", "flare", "neckline", "armhole", "hem", "trim", "topline", "fade"}
NECKLINE_KEYS = {"width", "drop", "back", "point", "strapless"}
TOPLINE_KEYS = {"heel", "side", "toe"}
TRIM_KEYS = {"waist", "hem", "cuff", "neck", "shade", "raise"}
SKIN_MARGIN = 0.03            # m under a hem that the skin (and an under layer) still runs
LAYER_GAP = 0.006             # m between one garment and the one over it
EYE_LINE = 0.7286
MOUTH = (0.0, 0.661)            # where the lips meet, on the base mesh


@dataclass
class Patch:
    """Triangles over points that are each on an edge of the base mesh: ``a + t (b - a)``."""

    a: NDArray
    b: NDArray
    t: NDArray
    faces: NDArray

    def take(self, values: NDArray) -> NDArray:
        t = self.t.reshape(-1, *[1] * (values.ndim - 1))
        return values[self.a] * (1 - t) + values[self.b] * t


def cut(faces: NDArray, inside: NDArray) -> Patch:
    """The part of ``faces`` where the per-vertex field ``inside`` is positive, cut along its zero line."""
    inside = np.where(np.abs(inside) < 1e-6, 1e-6, inside)
    pos = inside[faces] > 0
    n = pos.sum(axis=1)
    whole = faces[n == 3]
    edges: dict[tuple[int, int], int] = {}
    ends: list[tuple[int, int, float]] = []

    def cross(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in edges:
            t = float(np.clip(inside[key[0]] / (inside[key[0]] - inside[key[1]]), 0.04, 0.96))
            edges[key] = -1 - len(ends)
            ends.append((*key, t))
        return edges[key]

    made = []
    for f in np.flatnonzero((n == 1) | (n == 2)):
        tri = [int(x) for x in faces[f]]
        lone = int(np.flatnonzero(pos[f] == (n[f] == 1))[0])
        i, j, k = tri[lone], tri[(lone + 1) % 3], tri[(lone + 2) % 3]
        ij, ik = cross(i, j), cross(i, k)
        made += [[i, ij, ik]] if n[f] == 1 else [[ij, j, k], [ij, k, ik]]
    every = np.vstack([whole, np.array(made, dtype=np.int64).reshape(-1, 3)])
    kept = np.unique(every[every >= 0])
    a = np.concatenate([kept, np.array([e[0] for e in ends], dtype=np.int64)])
    b = np.concatenate([kept, np.array([e[1] for e in ends], dtype=np.int64)])
    t = np.concatenate([np.zeros(len(kept)), np.array([e[2] for e in ends])])
    remap = np.zeros(len(inside), dtype=np.int64)
    remap[kept] = np.arange(len(kept))
    out = np.where(every >= 0, remap[np.maximum(every, 0)], len(kept) - 1 - every)
    return Patch(a, b, t, out)


def boundary(faces: NDArray) -> NDArray:
    """Directed edges used by one face only."""
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e[count[inverse.ravel()] == 1]


def smooth(values: NDArray, faces: NDArray, passes: int, rate: float = 0.5, fixed: NDArray | None = None) -> NDArray:
    edges = meshops.edges(faces)
    count = np.zeros(len(values))
    np.add.at(count, edges[:, 0], 1)
    np.add.at(count, edges[:, 1], 1)
    shape = (-1, *[1] * (values.ndim - 1))
    for _ in range(passes):
        acc = np.zeros_like(values)
        np.add.at(acc, edges[:, 0], values[edges[:, 1]])
        np.add.at(acc, edges[:, 1], values[edges[:, 0]])
        moved = values + rate * (acc / np.maximum(count, 1).reshape(shape) - values)
        values = moved if fixed is None else np.where(fixed.reshape(shape), values, moved)
    return values


def _hang(points: NDArray, floor: NDArray, axis: tuple[NDArray, NDArray], amount: float, fall: float,
          turns: int = 40, step: float = 0.015) -> NDArray:
    """Cloth on ``points`` round an ``axis`` (from its top to its bottom) hangs from what is widest above
    it: each point goes out to ``amount`` of the way to the widest radius above it at its angle, less
    ``fall`` metres in for every metre down. Returns new points."""
    a, b = axis
    along = (b - a) / np.linalg.norm(b - a)
    s = (points - a) @ along
    radial = points - a - np.outer(s, along)
    r = np.linalg.norm(radial, axis=1)
    side = np.cross(along, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    front = np.cross(side, along)
    angle = np.arctan2(radial @ side, radial @ front)
    lo = float(s.min())
    rows = np.clip(((s - lo) / step).astype(int), 0, None)
    n = int(rows.max()) + 1
    grid = np.zeros((n, turns))
    cols = ((angle / (2 * np.pi) + 0.5) * turns).astype(int) % turns
    np.maximum.at(grid, (rows, cols), r)
    for _ in range(turns):                                   # cells no vertex fell in: from beside them
        empty = grid == 0
        if not empty.any():
            break
        near = np.maximum(np.maximum(np.roll(grid, 1, 1), np.roll(grid, -1, 1)),
                          np.maximum(np.vstack([grid[:1], grid[:-1]]), np.vstack([grid[1:], grid[-1:]])))
        grid = np.where(empty, near, grid)
    reach = grid.copy()
    for i in range(1, n):
        reach[i] = np.maximum(grid[i], reach[i - 1] - fall * step)
    for _ in range(2):
        reach = (np.roll(reach, 1, 1) + 2 * reach + np.roll(reach, -1, 1)) / 4
        reach = np.vstack([reach[:1], (reach[:-2] + 2 * reach[1:-1] + reach[2:]) / 4, reach[-1:]]) if n > 2 else reach
    fr, fc = np.clip((s - lo) / step - 0.5, 0, n - 1.001), ((angle / (2 * np.pi) + 0.5) * turns - 0.5) % turns
    i, j = fr.astype(int), fc.astype(int)
    u, v = fr - i, fc - j
    i2, j2 = np.minimum(i + 1, n - 1), (j + 1) % turns
    want = ((1 - u) * (1 - v) * reach[i, j % turns] + (1 - u) * v * reach[i, j2] + u * (1 - v) * reach[i2, j % turns]
            + u * v * reach[i2, j2])
    out = np.maximum(want - r, 0.0) * amount * floor
    return points + radial / np.maximum(r, 1e-6)[:, None] * out[:, None]


@dataclass
class Person:
    """What ``build_person`` made."""

    body: Mesh
    face: Mesh | None
    slots: NDArray                    # each body vertex's garment number (-1: skin)
    covered: NDArray                  # body faces under the clothes: not drawn
    head: "HeadSurface"
    girths: dict = field(default_factory=dict)


class HeadSurface:
    """The head as a signed distance (hair is sculpted round it), in the hair's frame: x across, y up from
    the eye line, z forward from the head joint, in metres; ``s`` is its scale against the hair's units."""

    def __init__(self, vertices: NDArray, faces: NDArray, origin: NDArray, scale: float) -> None:
        from scipy.spatial import cKDTree

        self.v, self.f, self.s = vertices - origin, faces, scale
        self.n = vertex_normals(self.v, faces)
        tri = self.v[faces]
        self.points = np.vstack([self.v, tri.mean(axis=1)])
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.normals = np.vstack([self.n, fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)])
        self.tree = cKDTree(self.points)
        self.origin = origin

    def __call__(self, points: NDArray) -> NDArray:
        p = np.asarray(points, dtype=np.float64)
        flat = p.reshape(-1, 3)
        dist, i = self.tree.query(flat, k=4)
        off = np.einsum("vki,vki->vk", flat[:, None] - self.points[i], self.normals[i])
        w = 1.0 / np.maximum(dist, 1e-5) ** 2
        plane = (off * w).sum(axis=1) / w.sum(axis=1)
        near = dist[:, 0]
        return np.where(near < 0.02, plane, np.sign(plane) * near).reshape(p.shape[:-1])

    def outward(self, points: NDArray) -> NDArray:
        """The way out from the surface nearest each point."""
        dist, i = self.tree.query(np.asarray(points, dtype=np.float64), k=6)
        n = np.einsum("vk,vki->vi", 1.0 / np.maximum(dist, 1e-3), self.normals[i])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _positions(skeleton: Skeleton) -> dict[str, NDArray]:
    return {n: skeleton[n].head for n in skeleton.names}


def _level(skeleton: Skeleton, bone: str, t: float) -> float:
    """The height of (bone, t) on the trunk or a leg."""
    follow = {"Hips": "Spine", "Spine": "Chest", "Chest": "UpperChest", "UpperChest": "Neck", "Neck": "Head",
              "LeftUpperLeg": "LeftLowerLeg", "LeftLowerLeg": "LeftFoot"}
    a = float(skeleton[bone].head[1])
    return a + t * (float(skeleton[follow[bone]].head[1]) - a)


def _reach(skeleton: Skeleton, bone: str, t: float) -> float:
    """How far out along the (rest) arm (bone, t) is."""
    follow = {"LeftShoulder": "LeftUpperArm", "LeftUpperArm": "LeftLowerArm", "LeftLowerArm": "LeftHand",
              "LeftHand": "LeftMiddleProximal"}
    a = float(skeleton[bone].head[0])
    return a + t * (float(skeleton[follow[bone]].head[0]) - a)


def coverage(garment: dict, skeleton: Skeleton, points: NDArray, k: float) -> NDArray:
    """How far (about, in metres) rest-pose ``points`` are inside a garment's edges (negative: outside)."""
    fit = garment.get("fit") or {}
    known_keys(fit, FIT_KEYS, f"garment '{garment.get('name')}': fit")
    cover = garment.get("cover") or {}
    x, y, z = np.abs(points[:, 0]), points[:, 1], points[:, 2]
    f = np.full(len(points), 1.0)
    shoulder = skeleton["LeftUpperArm"].head
    arm = (x > shoulder[0] + 0.03) & (y > shoulder[1] - 0.13 * k)     # (the rest pose is a T: arms are out to the side)
    leg = cover.get("leg")
    if leg is not None and isinstance(leg[1], dict):        # a top's hem: level with its trunk's
        leg = None
    torso = cover.get("torso")
    if torso is None and leg is None and "foot" not in cover:
        return -f
    if torso is not None:
        (b0, t0), (b1, t1) = torso
        if leg is None:
            low = _level(skeleton, b0, float(t0)) if "hem" not in fit else float(skeleton["Hips"].head[1]) + float(fit["hem"]) * k
            f = np.where(arm, f, np.minimum(f, y - low))
        neckline = fit.get("neckline")
        top = _level(skeleton, b1, float(t1))
        if neckline:
            known_keys(neckline, NECKLINE_KEYS, "fit.neckline")
            base = skeleton["Neck"].head
            w = float(neckline.get("width", 0.07)) * k
            front, back = float(neckline.get("drop", 0.05)) * k, float(neckline.get("back", 0.01)) * k
            point = float(neckline.get("point", 0.0))
            share = np.clip((z + 0.02) / 0.06, 0, 1)
            low = float(base[1]) - (back + (front - back) * share)
            across = np.clip(x / w, 0, 1.5)
            edge = low + (front + 0.02 * k) * ((1 - point) * across ** 3 + point * across)
            if neckline.get("strapless"):                   # level round the body, a little higher over each side of the front
                edge = low + 0.012 * k * share * np.sin(np.pi * np.clip(x / (0.12 * k), 0, 1))
            f = np.where(arm & (y < base[1] - 0.01), f, np.minimum(f, edge - y))
        else:
            f = np.minimum(f, top + 0.25 * (-z) - y)
        if "arm" not in cover:
            hole = float(fit.get("armhole", 0.075)) * k
            centre = shoulder + np.array([0.025 * k, 0.0, 0.0])
            q = np.column_stack([x, y, z]) - centre
            f = np.minimum(f, np.where(arm, -np.abs(q[:, 0]) - 0.01, np.hypot(np.hypot(q[:, 0] * 1.15, q[:, 1]), 0.4 * q[:, 2]) - hole))
    elif leg is not None or "foot" in cover:
        (b0, t0), _ = leg or cover["foot"]
        f = np.where(arm, -1.0, f)
        if float(t0) > -0.5:
            f = np.minimum(f, _level(skeleton, b0, float(t0)) - y)
    if "topline" in fit:                                    # a low shoe: its edge's height at the heel, side and toes
        line = fit["topline"]
        known_keys(line, TOPLINE_KEYS, "fit.topline")
        heel, tip = float(skeleton.landmarks["heel"][2]), float(skeleton.landmarks["toe_tip"][2])
        edge = np.interp((z - heel) / (tip - heel), [0.0, 0.22, 0.45, 0.62, 0.8],
                         [float(line["heel"]), (float(line["heel"]) + float(line["side"])) / 2, float(line["side"]),
                          float(line["side"]), float(line["toe"])]) * k
        f = np.minimum(f, edge - y)
    if torso is not None and leg is not None:
        f = np.minimum(f, np.where(arm, -1.0, _level(skeleton, torso[1][0], float(torso[1][1])) - y))
    if "arm" in cover:
        f = np.minimum(f, _reach(skeleton, *cover["arm"][1]) - x)
    if leg is not None and "foot" not in cover:
        f = np.minimum(f, np.where(arm, f, y - _level(skeleton, leg[1][0], float(leg[1][1]))))
    return f


def waist_overlap(garments: list[dict], skeleton: Skeleton, k: float, loose_waist: float | None = None) -> float | None:
    """How far (m) the top's hem comes down over the bottom's waistband at rest, at the front, where a
    tight waistband dips (None: not both worn). ``loose_waist``: the height of a skirt's waist."""
    def height(garment: dict, end: int) -> float:
        fit = garment.get("fit") or {}
        if end == 0 and "hem" in fit:
            return float(skeleton["Hips"].head[1]) + float(fit["hem"]) * k
        bone, t = garment["cover"]["torso"][end]
        return _level(skeleton, bone, float(t))

    worn = {g.get("part"): g for g in garments if "torso" in (g.get("cover") or {})}
    if "top" not in worn or ("bottom" not in worn and loose_waist is None):
        return None
    waist = loose_waist if loose_waist is not None else height(worn["bottom"], 1) - 0.25 * 0.15 * k
    return waist - height(worn["top"], 0)


class Tailor:
    """Cuts and shapes garments on one fitted body."""

    def __init__(self, base: BaseMesh, fitted: Fitted, skeleton: Skeleton, k: float) -> None:
        self.base, self.fitted, self.skeleton, self.k = base, fitted, skeleton, k
        quads = base.quads("cloth")[0]
        used = np.unique(quads)
        self.rows = used
        remap = np.zeros(len(fitted.rest), dtype=np.int64)
        remap[used] = np.arange(len(used))
        self.rest, self.modelled = fitted.rest[used], fitted.modelled[used]
        self.faces = triangles(remap[quads], self.modelled)
        self._lay()
        self.normals = vertex_normals(self.modelled, self.faces)
        names = skeleton.names
        self.dense = np.zeros((len(used), len(names)))
        np.put_along_axis(self.dense, fitted.joints[used], fitted.weights[used], axis=1)
        self._ride()
        self.outer = np.zeros(len(used))                    # how far out the layers so far come
        self.at = fitted.posed_at

    def _lay(self) -> None:
        """The cloth layer lies on this body's skin: nowhere under it, and close round the neck and shoulders
        (the base's stocking stands off there)."""
        rows, f = np.unique(self.base.quads("body")[0], return_inverse=True)
        skin = self.fitted.modelled[rows]
        surface = self.surface = HeadSurface(skin, triangles(f.reshape(-1, 4), skin), np.zeros(3), 1.0)
        shoulder = self.skeleton["LeftUpperArm"].head
        close = (self.rest[:, 1] > shoulder[1] - 0.02) & (np.abs(self.rest[:, 0]) < shoulder[0])
        before = self.modelled.copy()
        for _ in range(4):
            off = surface(self.modelled)
            move = np.where(close, 0.001 - off, np.maximum(0.001 - off, 0.0))
            self.modelled = self.modelled + surface.outward(self.modelled) * np.clip(move, -0.02, 0.02)[:, None]
        self.rest = self.rest + np.einsum("vij,vj->vi", self.fitted.unpose[self.rows], self.modelled - before)

    def _ride(self) -> None:
        """Round the neck and shoulders the cloth moves with the skin it lies on: weighted otherwise, a
        collar on the skin as modelled stands off it, or sinks in, once the arms come down."""
        from scipy.spatial import cKDTree

        fitted, shoulder = self.fitted, self.skeleton["LeftUpperArm"].head
        share = smoothstep((self.rest[:, 1] - shoulder[1] + 0.16) / 0.1) * smoothstep((shoulder[0] + 0.02 - np.abs(self.rest[:, 0])) / 0.05)
        mine = np.flatnonzero(share > 0)
        rows = np.unique(self.base.quads("body")[0])
        gap, near = cKDTree(fitted.modelled[rows]).query(self.modelled[mine], k=4)
        w = 1.0 / np.maximum(gap, 1e-4)
        w /= w.sum(axis=1, keepdims=True)
        skin = np.zeros((len(rows), self.dense.shape[1]))
        np.put_along_axis(skin, fitted.joints[rows], fitted.weights[rows], axis=1)
        taken = np.einsum("vk,vkj->vj", w, skin[near])
        self.dense[mine] += share[mine, None] * (taken - self.dense[mine])

    def _collar(self, x: NDArray, faces: NDArray, high: NDArray, clear: NDArray) -> NDArray:
        """The neckline's edge run smooth (it was cut across whatever triangles lay there), back on the skin."""
        edge = boundary(faces)
        edge = edge[high[edge].all(axis=1)]
        ends = np.vstack([edge, edge[:, ::-1]])
        rows = np.unique(edge)
        count = np.bincount(ends[:, 0], minlength=len(x))[rows, None]
        x = x.copy()
        for i in range(24):
            total = np.zeros_like(x)
            np.add.at(total, ends[:, 0], x[ends[:, 1]])
            step = total[rows] / count - x[rows]
            x[rows] += np.where(count == 2, step, 0.0) * (0.5 if i % 2 == 0 else -0.47)      # (Taubin: the loop keeps its size)
            if i % 2:
                x[rows] += self.surface.outward(x[rows]) * np.clip(clear[rows] - self.surface(x[rows]), -0.01, 0.01)[:, None]
        near = np.isin(faces, rows).any(axis=1)              # and the cloth beside it follows
        beside = np.setdiff1d(np.unique(faces[near]), rows)
        fixed = np.ones(len(x), bool)
        fixed[beside] = False
        return smooth(x, faces, 4, fixed=fixed)

    def make(self, garment: dict, over: list[dict] = ()) -> tuple[Mesh, NDArray, NDArray]:
        """(the garment's mesh, its points in the pose as modelled, how near each vertex is to an edge)."""
        fit = garment.get("fit") or {}
        inside = coverage(garment, self.skeleton, self.rest, self.k)
        patch = cut(self.faces, inside)
        thickness = float(garment.get("thickness", 0.005))
        start, normal = patch.take(self.modelled), patch.take(self.normals)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        under = patch.take(self.outer)
        clear = np.maximum(thickness, under + LAYER_GAP * (under > 0)) + float(fit.get("loose", 0.0))
        if "neckline" in fit:                                # the neckline lies on the skin
            lowest = max(float(fit["neckline"].get("drop", 0.05)), float(fit["neckline"].get("back", 0.01)))
            collar = min(float(self.skeleton["LeftUpperArm"].head[1]) - 0.08 * self.k,
                         float(self.skeleton["Neck"].head[1]) - (lowest + 0.03) * self.k)
            high = patch.take(self.rest)[:, 1] > collar
            clear = np.where(high, 0.0022 + (clear - 0.0022) * smoothstep(patch.take(inside) / 0.05), clear)
        least = start + normal * clear[:, None]
        x = least.copy()
        rest = patch.take(self.rest)
        near = patch.take(inside)
        # What another garment goes over lies close under it (trousers tucked into boots).
        tucked = np.full(len(rest), -1.0)
        for g in over:
            tucked = np.maximum(tucked, coverage(g, self.skeleton, rest, self.k))
        free = 1 - smoothstep((tucked + 0.05) / 0.05)
        shoulder = self.skeleton["LeftUpperArm"].head
        arm = (np.abs(rest[:, 0]) > shoulder[0] + 0.02) & (rest[:, 1] > shoulder[1] - 0.13 * self.k)
        hip = float(self.skeleton["LeftUpperLeg"].head[1])
        is_top = "torso" in garment["cover"] and (garment.get("part") in ("top", "dress"))
        rim = np.zeros(len(x), bool)
        rim[boundary(patch.faces).ravel()] = True

        def settle(points: NDArray, passes: int) -> NDArray:
            for _ in range(3):
                points = smooth(points, patch.faces, max(passes // 3, 1), fixed=rim)
                depth = np.einsum("vi,vi->v", points - least, normal)
                points = points - normal * np.minimum(depth, 0.0)[:, None]
            return points

        x = settle(x, int(round(30 * float(fit.get("stiff", 0.3)))))
        hang = float(fit.get("hang", 0.0))
        if is_top and hang > 0:
            chest = self.skeleton["UpperChest"].head
            floor = smoothstep((chest[1] + 0.03 - rest[:, 1]) / 0.08) * ~arm
            low = np.array([0.0, hip - 0.1, 0.0])
            x = np.where(arm[:, None], x, _hang(np.where(arm[:, None], [0.0, chest[1], 0.12], x), floor, (np.array([0.0, chest[1] + 0.05, 0.0]), low),
                                                hang, float(fit.get("flare", 0.12))))
        straight = float(fit.get("straight", 0.0))
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            mine = rest[:, 0] * sign > 0
            if straight > 0 and "leg" in garment["cover"]:
                pick = mine & (rest[:, 1] < hip - 0.12) & ~arm
                if pick.any():
                    a, b = self.at[f"{side}UpperLeg"], self.at[f"{side}Foot"]
                    ease = smoothstep((hip - 0.12 - rest[pick, 1]) / 0.12) * free[pick]
                    x[pick] = _hang(x[pick], ease, (a, b), straight, 0.05)
            sleeve = float(fit.get("sleeve", 0.0))
            if sleeve > 0 and "arm" in garment["cover"]:
                for a, b, lo, hi in ((f"{side}UpperArm", f"{side}LowerArm", "LeftUpperArm", "LeftLowerArm"),
                                     (f"{side}LowerArm", f"{side}Hand", "LeftLowerArm", "LeftHand")):
                    x0, x1 = self.skeleton[lo].head[0], self.skeleton[hi].head[0]
                    pick = mine & (np.abs(rest[:, 0]) > x0 + 0.03) & (np.abs(rest[:, 0]) <= x1)
                    if pick.sum() > 20:
                        ease = smoothstep((np.abs(rest[pick, 0]) - x0 - 0.03) / 0.06)
                        x[pick] = _hang(x[pick], ease, (self.at[a], self.at[b]), sleeve, 0.2)
        if "neckline" in fit:
            x = self._collar(x, patch.faces, high & ~arm, clear)
        x = settle(x, 6)
        # The hem: the edge turned in and up under the cloth.
        faces = patch.faces
        edge = boundary(faces)
        loop = np.unique(edge)
        turn = len(x) + np.searchsorted(loop, np.arange(len(x)))
        inward = vertex_normals(x, faces)[loop]
        away = np.zeros((len(x), 3))                         # from the edge into the cloth
        for c in range(3):
            tri = faces
            on = np.isin(tri[:, c], loop)
            mid = x[tri[on]].mean(axis=1) - x[tri[on, c]]
            np.add.at(away, tri[on, c], mid)
        back = away[loop]
        back -= inward * np.einsum("vi,vi->v", back, inward)[:, None]
        back /= np.maximum(np.linalg.norm(back, axis=1, keepdims=True), 1e-9)
        lip = np.minimum(0.004, np.maximum(clear[loop] - 0.001, 0.002))
        turned = np.where(high[loop] & ~arm[loop], 0.003, 0.012) if "neckline" in fit else np.full(len(loop), 0.012)
        points = np.vstack([x, x[loop] - inward * lip[:, None] + back * 0.001, x[loop] - inward * lip[:, None] * 1.3 + back * turned[:, None]])
        n = len(loop)
        a, b = edge[:, 0], edge[:, 1]
        a1, b1 = turn[a], turn[b]
        faces = np.vstack([faces, np.column_stack([b, a, a1]), np.column_stack([b, a1, b1]),
                           np.column_stack([b1, a1, a1 + n]), np.column_stack([b1, a1 + n, b1 + n])])
        dense = patch.take(self.dense)
        dense = np.vstack([dense, dense[loop], dense[loop]])
        if is_top:                                           # a hem bends as one edge: weights evened along it
            ends = np.vstack([edge, edge[:, ::-1]])
            count = np.maximum(np.bincount(ends[:, 0], minlength=len(x)), 1)[loop, None]
            low = (rest[loop, 1] < hip + 0.12) & ~arm[loop]
            for _ in range(4):
                total = np.zeros((len(x), dense.shape[1]))
                np.add.at(total, ends[:, 0], dense[ends[:, 1]])
                even = np.where(low[:, None], (dense[loop] + total[loop] / count) / 2, dense[loop])
                for start_at in (loop, len(x) + np.arange(n), len(x) + n + np.arange(n)):
                    dense[start_at] = np.where(low[:, None], even, dense[start_at])
        joints, weights = normalize_weights(None, dense)
        rest_points, linear = self.fitted.to_rest(points, joints, weights)
        if "foot" in garment["cover"]:                       # a shoe is flat under the foot, on the floor
            rest_points[:, 1] = np.maximum(rest_points[:, 1], 0.001)
        if is_top and "torso" in garment["cover"]:           # a top's hem is level
            ys = rest_points[loop, 1]
            low = float(np.median(rest[loop, 1][rest[loop, 1] < hip + 0.12])) if (rest[loop, 1] < hip + 0.12).any() else -1.0
            at_hem = (np.abs(rest[loop, 1] - low) < 0.03) & ~arm[loop]
            shift = np.where(at_hem, low - ys, 0.0)
            for start_at in (loop, len(x) + np.arange(n), len(x) + n + np.arange(n)):
                rest_points[start_at, 1] += shift
        normals = vertex_normals(points, faces)
        # The lip's own normals would round the hem's shading into the cloth: keep the cloth's.
        normals[: len(x)] = vertex_normals(x, patch.faces)
        rest_normals = np.einsum("vij,vj->vi", linear, normals)
        rest_normals /= np.maximum(np.linalg.norm(rest_normals, axis=1, keepdims=True), 1e-9)
        mesh = Mesh(rest_points, faces, normals=rest_normals, joints=joints, weights=weights,
                    uvs=self._uvs(patch, loop, rest))
        near = np.concatenate([near, near[loop], near[loop]])
        out = np.einsum("vi,vi->v", x - start, normal)
        grown = np.zeros(len(self.outer))
        whole = patch.t == 0
        grown[patch.a[whole]] = out[whole]
        self.outer = np.maximum(self.outer, grown)
        return mesh, points, near

    @staticmethod
    def _uvs(patch: Patch, loop: NDArray, rest: NDArray) -> NDArray:
        """Metric cloth UVs: straight through from the front and back (the weave hides the join)."""
        uv = np.column_stack([rest[:, 0] + rest[:, 2] * 0.7, rest[:, 1] + rest[:, 2] * 0.3])
        return np.vstack([uv, uv[loop], uv[loop]])


def lay_cloth(mesh: Mesh, cloth: NDArray, skeleton: Skeleton) -> tuple[Mesh | None, NDArray]:
    """Metric UVs for the ``cloth`` vertices as a tailor lays it: the trunk, each sleeve and each leg are wrapped
    round their own middle line, the grain running down them, with seams at the back of the trunk, under
    the arms and inside the legs. Vertices on a seam are copied (at the end, so the others keep their
    numbers). Returns (the mesh, the vertex each of its vertices is a copy of), or (None, ...)."""
    source = np.arange(len(mesh.vertices))
    rows = np.flatnonzero(cloth[mesh.faces].all(axis=1))
    if not len(rows):
        return None, source
    v, faces = mesh.vertices, mesh.faces.copy()
    shoulder, hip = skeleton["LeftUpperArm"].head, skeleton["LeftUpperLeg"].head
    crotch, k = float(hip[1]) - 0.075 * float(skeleton.landmarks["head_top"][1]) / 1.7, float(skeleton.landmarks["head_top"][1]) / 1.7
    centre = v[faces[rows]].mean(axis=1)
    side = np.where(centre[:, 0] >= 0, 1.0, -1.0)
    arms = np.array([any(part in n for part in ("UpperArm", "LowerArm", "Hand")) for n in skeleton.names])
    follows = np.where(arms[mesh.joints], mesh.weights, 0.0).sum(axis=1)         # (by bone: a full chest is as wide as the shoulders)
    arm = (follows[faces[rows]].mean(axis=1) > 0.5) & (np.abs(centre[:, 0]) > shoulder[0] - 0.02)
    leg = ~arm & (centre[:, 1] < crotch)
    knee, ankle = skeleton["LeftLowerLeg"].head, skeleton["LeftFoot"].head
    u, w = np.zeros((len(rows), 3)), np.zeros((len(rows), 3))
    p = v[faces[rows]]
    for mask, radius in ((arm, 0.048 * k), (leg, 0.075 * k), (~arm & ~leg, 0.145 * k)):
        if not mask.any():
            continue
        q, s = p[mask], side[mask, None]
        if radius < 0.06 * k:                                # round the arm: the seam under it
            angle = np.arctan2(q[..., 2] - shoulder[2], q[..., 1] - shoulder[1]) * s
            down = -np.abs(q[..., 0])
        elif radius < 0.1 * k:                               # round the leg, whose middle leans in to the ankle: seam inside
            line_x = np.interp(q[..., 1], [ankle[1], knee[1], hip[1]], [ankle[0], knee[0], hip[0]])
            line_z = np.interp(q[..., 1], [ankle[1], knee[1], hip[1]], [ankle[2], knee[2], hip[2]])
            angle = np.arctan2(-(q[..., 2] - line_z), (q[..., 0] * s - line_x)) * s
            down = q[..., 1]
        else:
            angle = np.arctan2(q[..., 0], q[..., 2] - hip[2] - 0.0)
            down = q[..., 1]
        angle = angle + 2 * np.pi * np.round((angle[:, :1] - angle) / (2 * np.pi))     # a face across the seam: whole
        middle = angle.mean(axis=1)                                                    # and on the side its middle is
        angle -= 2 * np.pi * np.round(middle / (2 * np.pi))[:, None]
        u[mask], w[mask] = angle * radius, down
    # One vertex per (vertex, uv); the first keeps the vertex's own number.
    corner = faces[rows].reshape(-1)
    key = np.column_stack([corner, np.round(u.reshape(-1) * 2e4), np.round(w.reshape(-1) * 2e4)]).astype(np.int64)
    uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    owner = uniq[:, 0]
    new = np.concatenate([[True], owner[1:] != owner[:-1]])
    number = np.where(new, owner, 0)
    number[~new] = len(v) + np.arange(int((~new).sum()))
    source = np.concatenate([source, owner[~new]])
    faces[rows] = number[inverse].reshape(-1, 3)
    out = mesh.take(source, faces=faces)
    out.materials, out.face_materials = mesh.materials, mesh.face_materials      # (the faces are the same ones)
    out.uvs = out.uvs.copy()
    out.uvs[number] = np.column_stack([u.reshape(-1)[first], w.reshape(-1)[first]])
    return out, source


def _mask(base: BaseMesh, *targets: str, lo: float = 0.1, hi: float = 0.4) -> NDArray:
    """0..1 per base vertex: where these targets move the surface."""
    out = np.zeros(len(base.vertices))
    for t in targets:
        rows, d = base.delta(t)
        m = np.linalg.norm(d, axis=1)
        out[rows] = np.maximum(out[rows], m / m.max())
    return smoothstep((out - lo) / (hi - lo))


def face_paint(base: BaseMesh, spec: dict, tone: NDArray) -> NDArray:
    """RGB per base vertex: skin with lips, cheeks, lids and beard."""
    v = base.vertices
    rgb = np.tile(np.asarray(tone, dtype=np.float64), (len(v), 1))

    def paint(cover: NDArray, colour, amount: float) -> None:
        nonlocal rgb
        a = np.clip(cover * amount, 0, 1)[:, None]
        rgb = rgb * (1 - a) + np.asarray(colour) * a

    dark = 1 - float(np.mean(tone))
    warm = tone * np.array([1.0, 0.62, 0.55])
    head = v[:, 1] > 0.6
    # A little warmth where blood shows: cheeks, nose tip, ears.
    front = np.clip((v[:, 2] - 0.09) / 0.03, 0, 1)
    cheeks = np.exp(-(((np.abs(v[:, 0]) - 0.045) / 0.02) ** 2 + ((v[:, 1] - 0.697) / 0.018) ** 2)) * front
    nose = np.exp(-((v[:, 0] / 0.014) ** 2 + ((v[:, 1] - 0.692) / 0.012) ** 2)) * front
    ears = head * np.clip((np.abs(v[:, 0]) - 0.07) / 0.01, 0, 1)
    paint(cheeks, warm, 0.22 + 0.5 * float(spec.get("blush", 0.1)))
    paint(nose, warm, 0.2)
    paint(ears, warm, 0.3)
    freckles = float(spec.get("freckles", 0.0))
    if freckles > 0:
        spots = np.random.default_rng(3).random(len(v)) ** 5
        band = np.exp(-((v[:, 1] - 0.703) / 0.014) ** 2) * front * (np.abs(v[:, 0]) < 0.06)
        paint(band * spots, tone * np.array([0.72, 0.5, 0.38]), 0.9 * freckles)
    beard = float(spec.get("stubble", 0.0))
    if beard > 0:
        jaw = head * smoothstep((0.683 - v[:, 1] + 0.45 * np.clip(np.abs(v[:, 0]) - 0.03, 0, 1)) / 0.012) * smoothstep((v[:, 1] - 0.605) / 0.02)
        jaw *= smoothstep((v[:, 2] - 0.035) / 0.02)
        paint(jaw, tone * 0.38, 0.55 * beard)
    lids = _mask(base, "face/left_blink/female", "face/right_blink/female", lo=0.35, hi=0.9)
    paint(lids, tone * np.array([0.8, 0.6, 0.55]), 0.12 + 0.4 * float(spec.get("lashes", 0.0)))
    # Lips: inside their outline on the base face (its cupid's bow, corners and lower edge).
    x, dy = np.abs(v[:, 0]), v[:, 1] - MOUTH[1]
    lip_x = [0.0, 0.007, 0.015, 0.021, 0.0245, 0.026]
    above = np.interp(x, lip_x, [0.0106, 0.0118, 0.0088, 0.0045, 0.001, -0.004])
    below = np.interp(x, lip_x, [0.0112, 0.0108, 0.0085, 0.0045, 0.001, -0.004])
    room = np.minimum(above - dy, dy + below)
    mouth = smoothstep((room + 0.0006) / 0.0014) * (v[:, 2] > 0.13)
    colour = spec.get("lip_color")
    natural = tone * np.array([0.9, 0.62, 0.6])
    strong = np.asarray(colour) if colour is not None else np.array([0.66, 0.24, 0.26]) * (1 - 0.35 * dark)
    s = float(spec.get("lip_strength", 0.4))
    paint(mouth, natural * (1 - s) + strong * s, 0.85)
    # Where the lips meet, and inside: dark.
    inside = (x < 0.0255) & (np.abs(dy) < 0.005) & (v[:, 2] < np.interp(x, [0, 0.008, 0.015, 0.021, 0.026], [0.1522, 0.151, 0.1465, 0.1435, 0.139]))
    paint(inside & (v[:, 2] > 0.06), tone * np.array([0.36, 0.14, 0.13]), 1.0)
    return rgb


def face_mesh(base: BaseMesh, fitted: Fitted, spec: dict, colours: dict, materials: dict) -> Mesh:
    """The head with its eyes, lashes, brows and teeth, and the expressions as morph targets."""
    deltas = expression_deltas(base, spec["base"])
    offsets = {n: np.einsum("vij,vj->vi", fitted.unpose @ fitted.reshape, d) for n, d in deltas.items()}
    rest = fitted.rest
    parts: list[Mesh] = []

    def add(rows: NDArray, faces: NDArray, rgb, material, uvs=None, points=None, normals=None, follow=None) -> Mesh:
        p = rest[rows] if points is None else points
        f = rows if follow is None else follow
        n = vertex_normals(p, faces) if normals is None else normals
        rgb = np.broadcast_to(np.asarray(rgb, dtype=np.float64), (len(p), 3))
        m = Mesh(p, faces, normals=n, uvs=np.zeros((len(p), 2)) if uvs is None else uvs, material=material,
                 colors=np.column_stack([rgb, np.ones(len(p))]), joints=fitted.joints[f], weights=fitted.weights[f],
                 morphs={k: d[f] for k, d in offsets.items()})
        parts.append(m)
        return m

    # Eyes: the texture is painted by angle from the way the eye looks.
    quads = base.quads("eyes")[0]
    for sign in (1, -1):
        q = quads[np.sign(base.vertices[quads[:, 0], 0]) == sign]
        rows, f = np.unique(q, return_inverse=True)
        f = f.reshape(-1, 4)
        p = rest[rows]
        centre = (p.min(axis=0) + p.max(axis=0)) / 2
        d = (p - centre) / np.linalg.norm(p - centre, axis=1, keepdims=True)
        angle = np.arccos(np.clip(d[:, 2], -1, 1)) / np.pi
        flat = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-9)
        add(rows, triangles(f, p), (1, 1, 1), materials["eye"], uvs=0.5 + flat * angle[:, None])
        parts[-1].normals = d
        parts[-1].morphs = {k: np.zeros_like(p) for k in offsets}
    # Lashes: the modelled strips, shortened to a dark line along the lid.
    quads = base.quads("lashes")[0]
    quads = quads[base.vertices[quads][:, :, 1].mean(axis=1) > EYE_LINE]      # (the lower ones read as eyeliner)
    rows, f = np.unique(quads, return_inverse=True)
    f = f.reshape(-1, 4)
    p = rest[rows].copy()
    skin_rows = np.unique(base.quads("body")[0])
    from scipy.spatial import cKDTree

    dist, near = cKDTree(rest[skin_rows]).query(p)
    length = 0.14 + 0.32 * float(spec.get("lashes", 0.0))
    p = rest[skin_rows[near]] + (p - rest[skin_rows[near]]) * length + [0, 0, 0.0006]
    tri = triangles(f, p)
    tri = np.vstack([tri, tri[:, ::-1]])
    add(rows, tri, (0.1, 0.07, 0.06), materials["plain"], points=p, normals=np.tile(np.array([0.0, 0.3, 1.0]) / np.hypot(0.3, 1.0), (len(p), 1)))
    # The upper teeth only: the base's tongue doesn't drop with the jaw, and lower teeth read as clutter.
    quads = base.quads("teeth")[0]
    quads = quads[base.vertices[quads][:, :, 1].mean(axis=1) > MOUTH[1] + 0.002]
    rows, f = np.unique(quads, return_inverse=True)
    p = rest[rows] * [0.8, 1, 1] - [0, 0, 0.003]             # drawn in a little, clear of the corners of the lips
    add(rows, triangles(f.reshape(-1, 4), p), (0.86, 0.82, 0.76), materials["plain"], points=p)
    # A dark wall across the back of the mouth: open, there is nothing behind the teeth to see but this.
    around = np.linspace(0, 2 * np.pi, 13)[:-1]
    wall = np.vstack([[0, MOUTH[1] - 0.012, 0.128], np.column_stack([0.027 * np.cos(around), MOUTH[1] - 0.012 + 0.03 * np.sin(around),
                                                                     np.full(12, 0.122)])])
    near = cKDTree(base.vertices[skin_rows]).query(wall)[1]
    at = skin_rows[near]
    points = rest[at] + np.einsum("vij,vj->vi", (fitted.unpose @ fitted.reshape)[at], wall - base.vertices[at])
    fan = np.array([[0, i + 1, (i + 1) % 12 + 1] for i in range(12)])
    parts.append(Mesh(points, fan, normals=np.tile([0.0, 0.0, 1.0], (13, 1)), uvs=np.zeros((13, 2)), material=materials["plain"],
                      colors=np.tile([0.13, 0.04, 0.04, 1.0], (13, 1)), joints=fitted.joints[at], weights=fitted.weights[at],
                      morphs={k: np.zeros((13, 3)) for k in offsets}))
    brows(base, fitted, spec, colours["brow"], materials["plain"], add)
    return Mesh.merge(parts)


def brows(base: BaseMesh, fitted: Fitted, spec: dict, colour, material, add) -> None:
    """Eyebrows: a low ridge laid on the skin along the brow, thick inside and tapering out, following
    the skin's vertices under it (so every expression moves it)."""
    from scipy.spatial import cKDTree

    v = base.vertices
    rows = np.unique(base.quads("body")[0])
    rows = rows[(v[rows, 1] > 0.72) & (v[rows, 1] < 0.8) & (v[rows, 2] > 0.09)]
    skin_n = vertex_normals(fitted.rest, triangles(base.quads("body")[0], fitted.rest))
    tree = cKDTree(v[rows][:, :2])
    arch, thick = float(spec.get("brow_arch", 0.8)), float(spec.get("brow_thickness", 1.0))
    steps = 18
    for sign in (1, -1):
        f = np.linspace(0, 1, steps)
        x = 0.0135 + 0.040 * f
        y = 0.7525 + 0.0052 * arch * np.sin(np.pi * np.clip(f / 1.25, 0, 1)) ** 1.3 - 0.004 * smoothstep((f - 0.65) / 0.35)
        half = 0.003 * thick * np.sqrt(np.clip(f / 0.16 + 0.06, 0, 1)) * (1 - 0.85 * np.clip((f - 0.35) / 0.65, 0, 1) ** 1.4)
        pts, nrm, follow = [], [], []
        for across, lift in ((-1.0, -0.0006), (-0.4, 0.0012), (0.4, 0.0013), (1.0, -0.0006)):
            q = np.column_stack([sign * x, y + across * half])
            dist, i = tree.query(q, k=6)
            w = 1 / np.maximum(dist, 1e-4) ** 2
            w /= w.sum(axis=1, keepdims=True)
            r = rows[i]
            # On the tangent plane at each near vertex, blended.
            flat = np.einsum("nk,nki->ni", w, fitted.rest[r])
            size = fitted.head[0]
            shift = np.column_stack([(q - np.einsum("nk,nki->ni", w, v[r][..., :2])) * size, np.zeros(len(q))])
            n = np.einsum("nk,nki->ni", w, skin_n[r])
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            shift[:, 2] = -(shift[:, 0] * n[:, 0] + shift[:, 1] * n[:, 1]) / np.maximum(n[:, 2], 0.3)
            pts.append(flat + shift + n * lift * size)
            nrm.append(n)
            follow.append(rows[i[:, 0]])
        n = steps
        faces = []
        for k in range(3):
            for i in range(n - 1):
                a, b, c, d = k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i
                faces += [[a, b, c], [a, c, d]]
        faces = np.array(faces)
        if sign < 0:
            faces = faces[:, ::-1]
        add(None, faces, colour, material, points=np.vstack(pts), normals=np.vstack(nrm), follow=np.concatenate(follow))


def build_person(base: BaseMesh, spec: dict, skeleton: Skeleton, garments: list[tuple[dict, tuple, object]],
                 tone, materials: dict, brow_rgb, tucked: bool = False) -> Person:
    """The drawn meshes of a slider body in its clothes. ``garments``: [(definition, rgb, material)], any
    order (the highest ``layer`` is outermost); ``materials``: skin, eye, plain."""
    from . import basebody

    b = spec["base"]
    morphed = basebody.morph(base, b)
    looks, look = spec.get("looks") or {}, str(spec.get("look", "neutral"))
    if looks and look not in looks:
        raise ValueError(f"body.look: unknown look '{look}'. Known: {sorted(looks)}")
    rest_face = sum(expression_deltas(base, {**b, "expressions": {"resting": spec.get("resting") or {},
                                                                  "look": looks.get(look) or {}}}).values())
    morphed = morphed + rest_face
    fitted = basebody.fit(base, morphed, skeleton, b)
    height = float(skeleton.landmarks["head_top"][1])
    tailor = Tailor(base, fitted, skeleton, height / 1.7)
    tone = np.asarray(tone, dtype=np.float64)
    skin_rgb = face_paint(base, spec.get("paint") or {}, tone)

    quads = base.quads("body")[0]
    faces = triangles(quads, fitted.modelled)
    normals = vertex_normals(fitted.modelled, faces)
    faces = base.data["body_drawn"].astype(np.int64)            # fewer triangles, shaded as the whole mesh
    normals = np.einsum("vij,vj->vi", fitted.unpose, normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    head_bone = skeleton.names.index("Head")
    on_head = np.where(fitted.joints == head_bone, fitted.weights, 0).sum(axis=1)
    is_face = (on_head[faces] > 0.35).all(axis=1)

    parts, slots, covered = [], [], []
    hidden = np.zeros(len(fitted.rest))
    lapped, laps = np.zeros(len(fitted.rest)), np.zeros(len(fitted.rest), dtype=int)
    built = []
    for i, (garment, rgb, material) in sorted(enumerate(garments), key=lambda g: int(g[1][0].get("layer", 1))):
        inside_skin = coverage(garment, skeleton, fitted.rest, height / 1.7)
        over = [g[0] for g in garments if int(g[0].get("layer", 1)) > int(garment.get("layer", 1)) and "foot" in g[0]["cover"]]
        if tucked and garment.get("part") in ("top", "dress"):       # under a skirt's waist: no fall to the cloth
            garment = {**garment, "fit": {**(garment.get("fit") or {}), "hang": 0.0, "loose": 0.0}}
        mesh, _, near = tailor.make(garment, over)
        rgb = np.asarray(rgb, dtype=np.float64)
        shade = np.ones(len(mesh.vertices))
        trim = (garment.get("fit") or {}).get("trim") or {}
        known_keys(trim, TRIM_KEYS, "fit.trim")
        shade *= 1 - 0.16 * np.exp(-((near - 0.013) / 0.0035) ** 2)         # the stitched line of a hem
        cloth = np.outer(shade, rgb)
        fade = float((garment.get("fit") or {}).get("fade", 0.0))
        if fade:                                             # worn pale down the front of the thighs and over the knees
            hip, knee = skeleton["LeftUpperLeg"].head, skeleton["LeftLowerLeg"].head
            x, y, z = np.abs(mesh.vertices[:, 0]), mesh.vertices[:, 1], mesh.vertices[:, 2]
            pale = np.exp(-((x - knee[0]) / 0.045) ** 2 - ((y - (0.62 * hip[1] + 0.38 * knee[1])) / 0.17) ** 2)
            pale = pale * smoothstep((z - hip[2]) / 0.05 + 0.4)
            cloth = cloth + (1 - cloth) * (fade * pale)[:, None]
        mesh.colors = np.column_stack([cloth, np.ones(len(shade))])
        mesh.material = material
        built.append((i, garment, mesh, near))
        hidden = np.maximum(hidden, inside_skin)
        if "torso" in garment["cover"]:
            lapped += np.maximum(inside_skin, 0)
            laps += inside_skin > 0
    for i, garment, mesh, near in built:
        over = [g for g in garments if int(g[0].get("layer", 1)) > int(garment.get("layer", 1))]
        under = np.full(len(mesh.vertices), -1.0)
        for g, _, _ in over:
            under = np.maximum(under, coverage(g, skeleton, mesh.vertices, height / 1.7))
        parts.append(mesh)
        slots.append(np.full(len(mesh.vertices), i))
        covered.append((under[mesh.faces] > SKIN_MARGIN / 2).all(axis=1))
    hidden = np.where(laps > 1, np.maximum(hidden, lapped), hidden)     # where a top laps a waistband: how far they lap
    rows, f = np.unique(faces[~is_face], return_inverse=True)
    f = f.reshape(-1, 3)
    tucked = smoothstep((hidden[rows] - 0.004) / 0.02) * 0.004                  # under cloth the skin draws in a little
    skin = Mesh(fitted.rest[rows] - normals[rows] * tucked[:, None], f, normals=normals[rows],
                joints=fitted.joints[rows], weights=fitted.weights[rows], material=materials["skin"],
                colors=np.column_stack([skin_rgb[rows], np.ones(len(rows))]))
    skin.uvs = np.column_stack([skin.vertices[:, 0] + skin.vertices[:, 2], skin.vertices[:, 1] + skin.vertices[:, 2] * 0.3])
    parts.insert(0, skin)
    slots.insert(0, np.full(len(rows), -1))
    covered.insert(0, (hidden[rows][f] > SKIN_MARGIN).all(axis=1))
    body = Mesh.merge(parts)

    face = face_mesh(base, fitted, spec, {"brow": brow_rgb}, materials)
    rows, f = np.unique(faces[is_face], return_inverse=True)
    offsets = {n: np.einsum("vij,vj->vi", (fitted.unpose @ fitted.reshape)[rows], d[rows])
               for n, d in expression_deltas(base, b).items()}
    head_skin = Mesh(fitted.rest[rows], f.reshape(-1, 3), normals=normals[rows], joints=fitted.joints[rows],
                     weights=fitted.weights[rows], material=materials["skin"], morphs=offsets,
                     colors=np.column_stack([skin_rgb[rows], np.ones(len(rows))]))
    round_ = head_skin.vertices - [0.0, 0.0, float(np.median(head_skin.vertices[:, 2])) - 0.02]
    head_skin.uvs = np.column_stack([np.arctan2(round_[:, 0], round_[:, 2]) * 0.085, round_[:, 1]])
    face = Mesh.merge([head_skin, face])

    # The head for hair to grow on: centred on the skull.
    size, eye = fitted.head
    skull = fitted.rest[rows]
    skull = skull[skull[:, 1] > eye[1] + 0.02]
    origin = np.array([0.0, eye[1], (skull[:, 2].min() + skull[:, 2].max()) / 2])
    near = (on_head[faces] > 0.02).all(axis=1) | (fitted.rest[faces][:, :, 1] > float(skeleton["UpperChest"].head[1]) - 0.12).all(axis=1)   # (and what long hair falls on)
    hrows, hf = np.unique(faces[near], return_inverse=True)
    head = HeadSurface(fitted.rest[hrows], hf.reshape(-1, 3), origin, (skull[:, 1].max() - eye[1]) / 0.13)
    return Person(body, face, np.concatenate(slots), np.concatenate(covered), head)
