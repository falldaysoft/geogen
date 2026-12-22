"""A slider body: one modelled human mesh, morphed by named sliders and fitted to a skeleton.

``body.base`` in an asset (``assets/characters/humanoid.yaml``) names the mesh and sets its sliders::

    base:
      mesh: characters/base/person.npz          # tools/make_base_body.py (MakeHuman's CC0 base mesh)
      gender: "{gender}"                        # 0 female .. 1 male
      age: 0.2                                  # 0 young .. 1 old
      muscle: 0.5                               # 0 .. 1
      weight: 0.5                               # 0 .. 1
      ancestry: {african: 1, asian: 1, caucasian: 1}      # facial features, mixed by share
      proportions: 0.5                          # toward idealised proportions
      sliders: {nose_width: 0.3, hips: -0.2}    # -1 .. 1, any slider the file holds
      head: 1.05                                # head size against the body's
      girth: {arm: 1.0, leg: 1.0}               # thickness of the limbs
      style: {eyes: 1, nose: 1, cheeks: 1, jaw: 1, short: 1}    # past what a real face does (see stylise)
      soften: 0.6                               # 0 .. 1: the face's planes and folds rounded off (not lids, lips or nostrils)
      ease: 0.7                                 # 0 .. 1: the same for what expressions add, so a smile lifts the cheek and doesn't crease it

The mesh is modelled standing with its arms out and down and its elbows a little bent. ``fit``
moves it onto the skeleton: each limb is stretched along its bones to the skeleton's lengths, the
trunk by its height and width, the head and feet by their size. The skeleton is then put in the
pose the mesh was modelled in, and the skin's rest (T-pose) vertices are the ones linear blend
skinning takes exactly to the modelled ones there. So arms by the sides, how people mostly stand,
are a small bend from what was modelled rather than a right angle from a T.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..core import meshops
from ..core.skeleton import Skeleton
from ..fields import known_keys

CUP_GROWTH = 0.28            # how much larger each step of the cup slider past 1 is
BASE_KEYS = {"mesh", "gender", "age", "muscle", "weight", "ancestry", "proportions", "sliders", "head", "girth",
             "expressions", "skin", "soften", "ease", "style"}
STYLE_KEYS = {"eyes", "nose", "cheeks", "jaw", "short"}
TORSO = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "LeftShoulder", "RightShoulder")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")


class BaseMesh:
    """The packed base mesh (read only, shared)."""

    def __init__(self, path: Path) -> None:
        self.path = str(path)
        with np.load(path) as f:
            self.data = {k: f[k] for k in f.files}
        d = self.data
        self.vertices = d["vertices"].astype(np.float64)
        self.uv = d["uv"].astype(np.float64)
        self.bones = [str(b) for b in d["bones"]]
        self.targets = {str(n): i for i, n in enumerate(d["target_names"])}
        self.sliders = sorted({n.split("/")[1] for n in self.targets if n.startswith("slider/")})
        self.expressions = sorted({n.split("/")[1] for n in self.targets if n.startswith("face/")})

    def quads(self, part: str) -> tuple[NDArray, NDArray]:
        return self.data[f"{part}_quads"].astype(np.int64), self.data[f"{part}_quad_uvs"].astype(np.int64)

    def delta(self, name: str) -> tuple[NDArray, NDArray]:
        """(rows, offsets in metres) of one target."""
        i = self.targets[name]
        a, b = (int(x) for x in self.data["target_starts"][i:i + 2])
        return self.data["target_rows"][a:b].astype(np.int64), self.data["target_deltas"][a:b] * float(self.data["quantum"])

    def add(self, vertices: NDArray, name: str, share: float) -> None:
        if abs(share) > 1e-5:
            rows, offsets = self.delta(name)
            vertices[rows] += share * offsets


@lru_cache(maxsize=4)
def load_base(path: str) -> BaseMesh:
    return BaseMesh(Path(path))


def _between(x: float) -> dict[str, float]:
    """Shares of the low, middle and high targets for ``x`` in 0..1 (0.5 is the middle)."""
    x = float(np.clip(x, 0, 1))
    return {"min": max(1 - 2 * x, 0.0), "average": 1 - abs(2 * x - 1), "max": max(2 * x - 1, 0.0)}


def morph(base: BaseMesh, spec: dict) -> NDArray:
    """The base mesh's vertices (as modelled) with the spec's sliders applied, then its style."""
    return stylise(base, _slide(base, spec), spec.get("style") or {})


def stylise(base: BaseMesh, v: NDArray, style: dict) -> NDArray:
    """The face taken past what a real one does, by smooth warps of the space it is in (skin, eyeballs and lashes
    together, so lids still fit the eyes). Shares, 0 .. 1 or so: ``eyes`` larger, ``nose`` smaller, ``cheeks`` fuller,
    ``jaw`` softer and wider, ``short`` a shorter lower face."""
    known_keys(style, STYLE_KEYS, "body.base.style")
    s = {k: float(style.get(k, 0.0)) for k in STYLE_KEYS}
    if not any(s.values()):
        return v
    v = v.copy()

    def swell(centre, reach, by) -> None:
        d = np.clip(np.linalg.norm((v - centre) / reach, axis=1), 0, 1)
        v[:] += (v - centre) * (np.asarray(by) - 1.0) * np.square(1 - d * d)[:, None]

    eyes, lashes = np.unique(base.quads("eyes")[0]), np.unique(base.quads("lashes")[0])
    wide = np.array([1 + 0.30 * s["eyes"], 1 + 0.24 * s["eyes"], 1 + 0.12 * s["eyes"]])
    for side in (1, -1):
        ball = eyes[base.vertices[eyes, 0] * side > 0]
        centre, as_was = (v[ball].min(axis=0) + v[ball].max(axis=0)) / 2, v[ball].copy()
        swell(centre, np.array([0.034, 0.034, 0.050]), wide)
        v[ball] = centre + (as_was - centre) * wide[[0, 0, 2]]
        out = np.clip(np.linalg.norm((v - centre) / [0.030, 0.026, 0.050], axis=1), 0, 1)       # and less deep in the head
        out[ball] = 0
        v[:, 2] += 0.0032 * s["eyes"] * np.square(1 - out * out)
        # The hollow between lid and brow filled: a smooth young lid, not a sunken one.
        over = np.exp(-np.square((v[:, 0] - centre[0] - side * 0.002) / 0.017) - np.square((v[:, 1] - centre[1] - 0.0165) / 0.0055)) * (v[:, 2] > 0.08)
        over[eyes] = 0
        v[:, 2] += 0.0042 * s["eyes"] * over
        # Lids lie on the ball, not in it.
        low, high = v[ball].min(axis=0), v[ball].max(axis=0)
        middle, half = (low + high) / 2, (high - low) / 2
        q = (v - middle) / half
        far = np.linalg.norm(q, axis=1)
        inside = (far < 1.07) & (q[:, 2] > 0.25)
        inside[eyes] = inside[lashes] = False
        v[inside] = middle + q[inside] / far[inside, None] * 1.07 * half
        swell(np.array([side * 0.040, 0.690, 0.095]), np.array([0.036, 0.034, 0.050]), [1 + 0.06 * s["cheeks"], 1, 1 + 0.22 * s["cheeks"]])
    swell(np.array([0.0, 0.700, 0.118]), np.array([0.030, 0.034, 0.055]), [1 - 0.06 * s["nose"], 1 - 0.05 * s["nose"], 1 - 0.30 * s["nose"]])
    ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))        # noqa: E731
    low = ramp((0.700 - v[:, 1]) / 0.09) * np.clip((v[:, 1] - 0.585) / 0.03, 0, 1)
    v[:, 1] += 0.0075 * s["short"] * low
    v[:, 0] *= 1 + 0.10 * s["jaw"] * low * np.clip((v[:, 2] - 0.02) / 0.05, 0, 1)
    return v


def _slide(base: BaseMesh, spec: dict) -> NDArray:
    known_keys(spec, BASE_KEYS, "body.base")
    v = base.vertices.copy()
    gender, age = float(np.clip(spec.get("gender", 0.5), 0, 1)), float(np.clip(spec.get("age", 0.2), 0, 1))
    old = float(np.clip((age - 0.25) / 0.75, 0, 1))
    sexes, ages = {"female": 1 - gender, "male": gender}, {"young": 1 - old, "old": old}
    muscle, weight = _between(spec.get("muscle", 0.5)), _between(spec.get("weight", 0.5))
    ancestry = {k: max(float(x), 0.0) for k, x in (spec.get("ancestry") or {"african": 1, "asian": 1, "caucasian": 1}).items()}
    total = sum(ancestry.values()) or 1.0
    for sex, s in sexes.items():
        for years, a in ages.items():
            for m, ms in muscle.items():
                for f, fs in weight.items():
                    base.add(v, f"body/{sex}/{years}/{m}/{f}", s * a * ms * fs)
            for name, share in ancestry.items():
                base.add(v, f"ancestry/{name}/{sex}/{years}", s * a * share / total)
        base.add(v, f"proportions/{sex}", s * float(spec.get("proportions", 0.5)))
    for name, value in (spec.get("sliders") or {}).items():
        value = float(value)
        if name not in base.sliders:
            raise ValueError(f"body.base: unknown slider '{name}'. Sliders: {base.sliders}")
        target = f"slider/{name}/{'+' if value >= 0 else '-'}"
        if target in base.targets:
            base.add(v, target, min(abs(value), 1.0) if name == "cup" else abs(value))
        if name == "cup" and value > 1.0:
            _enlarge(base, v, target, 1.0 + CUP_GROWTH * (value - 1.0))
    return _soften(base, v, float(spec.get("soften", 0.0)), 14)


@lru_cache(maxsize=4)
def _flesh(path: str):
    """The head's fleshy parts: (rows, the average over each one's neighbours as a sparse matrix, how free it is to
    move 0..1). Lids, lips, nostrils and ears hold their shape."""
    from scipy.sparse import csr_matrix, diags

    base = load_base(path)
    v, quads = base.vertices, base.quads("body")[0]
    quads = quads[(v[quads][:, :, 1] > 0.585).all(axis=1)]
    rows, f = np.unique(quads, return_inverse=True)
    f = f.reshape(-1, 4)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    link = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(rows), len(rows)))
    link.data[:] = 1.0
    link = diags(1 / np.asarray(link.sum(axis=1)).ravel()) @ link
    x, y, z = np.abs(v[rows, 0]), v[rows, 1], v[rows, 2]
    away = lambda cx, cy, rx, ry: np.clip((np.hypot((x - cx) / rx, (y - cy) / ry) - 1.0) / 0.55, 0, 1)    # noqa: E731
    free = away(0.031, 0.7285, 0.019, 0.0125) * away(0.0, 0.661, 0.030, 0.0135) * away(0.0, 0.688, 0.0185, 0.0125)
    free = free * np.clip((0.070 - x) / 0.006, 0, 1) * np.clip((z - 0.02) / 0.02, 0, 1) * np.clip((y - 0.60) / 0.015, 0, 1)
    return rows, link, free


def _soften(base: BaseMesh, values: NDArray, amount: float, passes: int) -> NDArray:
    if amount <= 0:
        return values
    rows, link, free = _flesh(base.path)
    x = values[rows].copy()
    rate = (0.6 * min(amount, 1.0) * free)[:, None]
    for _ in range(passes):
        x += rate * (link @ x - x)
    values = values.copy()
    values[rows] = x
    return values


def _enlarge(base: BaseMesh, v: NDArray, target: str, scale: float) -> None:
    """Grow what ``target`` shapes past its modelled end, in place: each side scaled about its root on the chest.
    (More of the target's own offsets would drag the shape out to a point.)"""
    moved = np.zeros_like(v)
    base.add(moved, target, 1.0)
    share = np.linalg.norm(moved, axis=1)
    share /= max(float(share.max()), 1e-12)
    share = np.clip(share / 0.55, 0.0, 1.0)
    share = share * share * (3 - 2 * share)
    for side in (v[:, 0] > 0, v[:, 0] < 0):
        w = share * side
        root = np.average(v, axis=0, weights=w)
        root[2] = np.average(v[:, 2], weights=w * (v[:, 2] < root[2]))         # at the chest wall ...
        root[1] += 0.25 * float(np.ptp(v[w > 0.5][:, 1]))                      # ... and high: it hangs from there
        v += (v - root) * ((scale - 1.0) * w)[:, None]


def expression_deltas(base: BaseMesh, spec: dict) -> dict[str, NDArray]:
    """{expression: offsets as modelled} for ``spec['expressions']``: {name: {source: share}}."""
    gender, style = float(np.clip(spec.get("gender", 0.5), 0, 1)), spec.get("style") or {}
    plain = _slide(base, spec)
    still, out = stylise(base, plain, style), {}
    for name, mix in (spec.get("expressions") or {}).items():
        d = np.zeros_like(base.vertices)
        for source, share in mix.items():
            if source not in base.expressions:
                raise ValueError(f"body.base: expression '{name}': unknown '{source}'. Known: {base.expressions}")
            base.add(d, f"face/{source}/female", float(share) * (1 - gender))
            base.add(d, f"face/{source}/male", float(share) * gender)
        out[name] = stylise(base, plain + _soften(base, d, float(spec.get("ease", 0.0)), 18), style) - still
    return out


def _unit(v) -> NDArray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _frame(along, across) -> NDArray:
    """Columns: along, across made square to it, and their cross product."""
    a = _unit(along)
    b = _unit(np.asarray(across) - a * float(np.dot(across, a)))
    return np.column_stack([a, b, np.cross(a, b)])


def _turn(a, b) -> NDArray:
    """The least rotation taking direction ``a`` to ``b``."""
    a, b = _unit(a), _unit(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / max(1 + c, 1e-9)


@dataclass
class Fitted:
    """The morphed mesh on a skeleton."""

    modelled: NDArray            # vertices in the pose they were modelled in, on this skeleton
    rest: NDArray                # and in the skeleton's rest pose
    joints: NDArray              # (V, 4) indices into skeleton.names
    weights: NDArray             # (V, 4)
    unpose: NDArray              # (V, 3, 3): modelled directions and offsets -> rest
    reshape: NDArray             # (V, 3, 3): the mesh's own offsets (expressions) -> fitted ones
    head: tuple[float, NDArray]  # head scale and the rest position of the point between the eyes
    joint_at: dict[str, NDArray]
    posed_at: dict[str, NDArray]  # each joint as the mesh was modelled
    matrices: NDArray            # skeleton.names' rest -> modelled matrices

    def to_rest(self, points: NDArray, joints: NDArray, weights: NDArray) -> tuple[NDArray, NDArray]:
        """(rest positions, linear parts) of points given in the pose as modelled."""
        blend = np.einsum("vk,vkij->vij", weights, self.matrices[joints])
        unpose = np.linalg.inv(blend[:, :3, :3])
        return np.einsum("vij,vj->vi", unpose, points - blend[:, :3, 3]), unpose


def fit(base: BaseMesh, vertices: NDArray, skeleton: Skeleton, spec: dict) -> Fitted:
    """Move the morphed ``vertices`` onto ``skeleton`` (see the module docstring)."""
    d = base.data
    names = skeleton.names
    src = {}
    for name, rows in zip(d["joint_names"], d["joint_rows"]):
        p = vertices[rows.astype(int)].mean(axis=0)
        name = str(name)
        src[name] = p
        if name.startswith("Left"):
            src["Right" + name[4:]] = p * [-1, 1, 1]
    dst = {n: skeleton[n].head for n in names}
    for side in ("Left", "Right"):                       # finger tips: carry the last joint on
        for digit in DIGITS:
            last, prev = dst[f"{side}{digit}Distal"], dst[f"{side}{digit}{'Proximal' if digit == 'Thumb' else 'Intermediate'}"]
            dst[f"{side}{digit}Tip"] = last + (last - prev) * 0.85
    body = np.unique(base.quads("body")[0])
    floor, top = float(vertices[body, 1].min()), float(vertices[body, 1].max())
    height = float(skeleton.landmarks["head_top"][1])
    k = height / (top - floor)
    girth = spec.get("girth") or {}
    known_keys(girth, {"arm", "leg"}, "body.base.girth")

    turn: dict[str, NDArray] = {n: np.eye(3) for n in names}           # rest direction -> modelled direction
    after: dict[str, str] = {}
    for side in ("Left", "Right"):
        s = lambda b, side=side: side + b                               # noqa: E731
        out = 1.0 if side == "Left" else -1.0
        upper, lower = src[s("LowerArm")] - src[s("UpperArm")], src[s("Hand")] - src[s("LowerArm")]
        hinge = np.cross(upper, lower) * out
        rest_hinge = np.array([0.0, -1.0, 0.0])
        hand_along, across = src[s("MiddleProximal")] - src[s("Hand")], src[s("IndexProximal")] - src[s("LittleProximal")]
        hand_rest = _frame(dst[s("MiddleProximal")] - dst[s("Hand")], dst[s("IndexProximal")] - dst[s("LittleProximal")])
        turn[s("Hand")] = _frame(hand_along, across) @ hand_rest.T
        rest_arm = _frame([out, 0, 0], rest_hinge)
        turn[s("UpperArm")] = _frame(upper, hinge) @ rest_arm.T
        bent = _frame(lower, hinge) @ rest_arm.T
        # The forearm shares the turn of the wrist with the hand: half of it each side.
        rolled = _turn(turn[s("Hand")] @ [out, 0, 0], lower) @ turn[s("Hand")]
        half = _frame(lower, bent @ [0, 0, 1] + rolled @ [0, 0, 1])
        turn[s("LowerArm")] = half @ _frame([out, 0, 0], [0, 0, 1]).T
        for bone, child in (("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("Hand", "MiddleProximal")):
            after[s(bone)] = s(child)
        for bone, child in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot")):
            after[s(bone)] = s(child)
            turn[s(bone)] = _turn(dst[s(child)] - dst[s(bone)], src[s(child)] - src[s(bone)])
        for digit in DIGITS:
            chain = [f"{digit}{j}" for j in (("Metacarpal", "Proximal", "Distal", "Tip") if digit == "Thumb"
                                             else ("Proximal", "Intermediate", "Distal", "Tip"))]
            for bone, child in zip(chain, chain[1:]):
                after[s(bone)] = s(child)
                held = turn[s("Hand")]
                turn[s(bone)] = _turn(held @ (dst[s(child)] - dst[s(bone)]), src[s(child)] - src[s(bone)]) @ held
    # The skeleton in the pose the mesh was modelled in: each bone's rest -> posed matrix.
    posed: dict[str, NDArray] = {}
    for n in names:
        parent = skeleton[n].parent
        m = np.eye(4)
        m[:3, :3] = turn[n]
        head = dst[n] if parent is None else posed[parent][:3, :3] @ dst[n] + posed[parent][:3, 3]
        m[:3, 3] = head - turn[n] @ dst[n]
        posed[n] = m
    at = {n: posed[n][:3, :3] @ dst[n] + posed[n][:3, 3] for n in names}

    # Where each bone takes the mesh's points: linear parts and offsets, then blended by the weights.
    count = len(vertices)
    size = k * float(spec.get("head", 1.0))
    z0 = float(src["LeftUpperLeg"][2])
    crown = np.array([0.0, top, 0.0])
    head_y = lambda y: height + size * (y - top)          # noqa: E731
    ys = [floor, src["LeftUpperLeg"][1], src["LeftUpperArm"][1], src["Neck"][1], src["Head"][1], top]
    yd = [0.0, dst["LeftUpperLeg"][1], dst["LeftUpperArm"][1], max(dst["Neck"][1], dst["LeftUpperArm"][1] + 0.02),
          head_y(src["Head"][1]), height]
    wide = [dst["LeftUpperLeg"][0] / src["LeftUpperLeg"][0], dst["LeftUpperArm"][0] / src["LeftUpperArm"][0]]
    y = vertices[:, 1]
    sx = np.interp(y, [src["LeftUpperLeg"][1], src["LeftUpperArm"][1]], wide)
    neck = np.clip((y - src["LeftUpperArm"][1]) / (src["Neck"][1] - src["LeftUpperArm"][1]), 0, 1)
    sx = np.where(np.abs(vertices[:, 0]) < 0.09, sx * (1 - neck) + size * neck, sx)       # the neck keeps the head's scale
    trunk = np.column_stack([sx * vertices[:, 0], np.interp(y, ys, yd), k * (vertices[:, 2] - z0)])
    slope = (np.interp(y + 1e-3, ys, yd) - np.interp(y - 1e-3, ys, yd)) / 2e-3
    trunk_j = np.zeros((count, 3, 3))
    trunk_j[:, 0, 0], trunk_j[:, 1, 1], trunk_j[:, 2, 2] = sx, slope, k

    bones = base.bones
    j, w = d["joints"].astype(np.int64), d["weights"].astype(np.float64)
    out = np.zeros((count, 3))
    jac = np.zeros((count, 3, 3))
    eye = src["LeftEye"] * [0, 1, 1]
    to_head = lambda p: np.array([0.0, height, k * (src["Head"][2] - z0)]) + size * (p - crown - [0, 0, src["Head"][2]])   # noqa: E731
    for i, bone in enumerate(bones):
        share = np.where(j == i, w, 0.0).sum(axis=1)
        rows = np.flatnonzero(share > 0)
        if not len(rows):
            continue
        p = vertices[rows]
        if bone in TORSO:
            moved, linear = trunk[rows], trunk_j[rows]
        elif bone == "Head":
            moved, linear = to_head(p), np.broadcast_to(np.eye(3) * size, (len(rows), 3, 3))
        elif bone.endswith(("Foot", "Toes")):
            side = "Left" if bone.startswith("Left") else "Right"
            foot = np.flatnonzero(vertices[:, 1] < floor + 0.03)
            heel, toe = float(vertices[foot, 2].min()), float(vertices[foot, 2].max())
            length = float(skeleton.landmarks["toe_tip"][2] - skeleton.landmarks["heel"][2]) / (toe - heel)
            ankle = src[f"{side}Foot"]
            scale = np.array([(length + k) / 2, dst[f"{side}Foot"][1] / (ankle[1] - floor), length])
            origin = at[f"{side}Foot"] * [1, 0, 0] + [0, 0, float(skeleton.landmarks["heel"][2])]
            drop = at[f"{side}Foot"][1] - dst[f"{side}Foot"][1]        # (the legs stand apart as modelled: a little lower hips)
            moved = origin + scale * (p - [ankle[0], floor, heel]) + [0, drop, at[f"{side}Foot"][2]]
            linear = np.broadcast_to(np.diag(scale), (len(rows), 3, 3))
        else:
            child = after[bone]
            along = src[child] - src[bone]
            reach = float(np.linalg.norm(dst[child] - dst[bone]) / np.linalg.norm(along))
            thick = k
            if "Arm" in bone:
                thick *= float(girth.get("arm", 1.0))
            elif "Leg" in bone:
                thick *= float(girth.get("leg", 1.0))
            else:
                thick *= float(np.linalg.norm(dst["LeftMiddleProximal"] - dst["LeftHand"])
                               / (k * np.linalg.norm(src["LeftMiddleProximal"] - src["LeftHand"]))) ** 0.7
            a = _unit(along)
            m = thick * np.eye(3) + (reach - thick) * np.outer(a, a)
            moved, linear = at[bone] + (p - src[bone]) @ m.T, np.broadcast_to(m, (len(rows), 3, 3))
        out[rows] += share[rows, None] * moved
        jac[rows] += share[rows, None, None] * linear

    index = np.array([names.index(b) for b in bones])
    w = w / w.sum(axis=1, keepdims=True)
    joints = index[j]
    mats = np.array([posed[n] for n in names])
    blend = np.einsum("vk,vkij->vij", w, mats[joints])
    unpose = np.linalg.inv(blend[:, :3, :3])
    rest = np.einsum("vij,vj->vi", unpose, out - blend[:, :3, 3])
    return Fitted(out, rest, joints, w, unpose, jac, (size, to_head(eye)), src, at, mats)


def triangles(quads: NDArray, vertices: NDArray) -> NDArray:
    """Quads split along their shorter diagonal, as (2n, 3), the two halves of a quad ``n`` apart."""
    a = np.linalg.norm(vertices[quads[:, 0]] - vertices[quads[:, 2]], axis=1)
    b = np.linalg.norm(vertices[quads[:, 1]] - vertices[quads[:, 3]], axis=1)
    first = np.where((a <= b)[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
    second = np.where((a <= b)[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])
    return np.vstack([first, second])


def vertex_normals(vertices: NDArray, faces: NDArray) -> NDArray:
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    total = np.zeros_like(vertices)
    for c in range(3):
        np.add.at(total, faces[:, c], n)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


__all__ = ["BaseMesh", "Fitted", "expression_deltas", "fit", "load_base", "morph", "triangles", "vertex_normals", "meshops"]
