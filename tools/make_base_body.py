"""Pack the MakeHuman base mesh (CC0) into the slider body geogen's people are built from.

    git clone --depth 1 https://github.com/makehumancommunity/makehuman /tmp/makehuman
    python tools/make_base_body.py /tmp/makehuman/makehuman/data assets/characters/base/person.npz

Reads the base mesh, the morph targets listed below and the default rig's joints and weights
(all released as CC0 1.0 in September 2020: see the header of each file) and writes one compressed
.npz read by ``generators/basebody.py``. No MakeHuman code is used. Units: metres (their mesh is in
decimetres); x the body's left, y up, z forward, as ours.

Parts: body, eyes, lashes, teeth, tongue and ``cloth`` (their tights helper: a stocking over the
whole body, morphed with it, which fitted garments are cut from).
"""

from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

import numpy as np

PARTS = {"body": ["body"], "eyes": ["helper-l-eye", "helper-r-eye"],
         "lashes": [f"helper-{s}-eyelashes-{i}" for s in "lr" for i in (1, 2)],
         "teeth": ["helper-upper-teeth", "helper-lower-teeth"], "tongue": ["helper-tongue"],
         "cloth": ["helper-tights"]}
SCALE = 0.1                    # decimetres -> metres
DRAWN = 11500                 # triangles in the body as drawn (the base has 26.8k)
QUANTUM = 2e-5                 # m per step of a stored offset
FINGERS = {2: "Index", 3: "Middle", 4: "Ring", 5: "Little"}

# Sliders with two ends, by name: (target file that adds, target file that takes away).
_two = lambda folder, stem, up="incr", down="decr": (f"{folder}/{stem}-{up}", f"{folder}/{stem}-{down}")  # noqa: E731
SLIDERS = {
    **{f"nose_{n}": _two("nose", f"nose-{t}") for n, t in {
        "width": "scale-horiz", "depth": "scale-depth", "length": "scale-vert", "volume": "volume",
        "tip_width": "point-width", "flare": "flaring", "bridge": "width1"}.items()},
    "nose_hump": _two("nose", "nose-hump"), "nose_tip": _two("nose", "nose-point", "up", "down"),
    "nose_curve": _two("nose", "nose-curve", "convex", "concave"),
    "chin_width": _two("chin", "chin-width"), "chin_height": _two("chin", "chin-height"),
    "chin_prominent": _two("chin", "chin-prominent"), "chin_bones": _two("chin", "chin-bones"),
    "jaw_drop": _two("chin", "chin-jaw-drop"), "double_chin": _two("neck", "neck-double"),
    "head_width": _two("head", "head-scale-horiz"), "head_fat": _two("head", "head-fat"),
    "head_age": _two("head", "head-age"),
    "forehead": _two("forehead", "forehead-nubian"), "brow_height": _two("eyebrows", "eyebrows-trans", "up", "down"),
    "brow_ridge": _two("eyebrows", "eyebrows-trans", "forward", "backward"),
    "brow_angle": _two("eyebrows", "eyebrows-angle", "up", "down"),
    "lip_upper": _two("mouth", "mouth-upperlip-volume"), "lip_lower": _two("mouth", "mouth-lowerlip-volume"),
    "lip_upper_height": _two("mouth", "mouth-upperlip-height"), "lip_lower_height": _two("mouth", "mouth-lowerlip-height"),
    "mouth_width": _two("mouth", "mouth-scale-horiz"), "mouth_corners": _two("mouth", "mouth-angles", "up", "down"),
    "smile_lines": _two("mouth", "mouth-laugh-lines", "in", "out"),
    "neck_width": _two("neck", "neck-scale-horiz"), "neck_depth": _two("neck", "neck-scale-depth"),
    "waist": _two("measure", "measure-waist-circ"), "hips": _two("measure", "measure-hips-circ"),
    "thighs": _two("measure", "measure-thigh-circ"), "bust_size": _two("measure", "measure-bust-circ"),
    "upper_arms": _two("measure", "measure-upperarm-circ"), "calves": _two("measure", "measure-calf-circ"),
    "glutes": _two("buttocks", "buttocks-volume"), "belly": _two("stomach", "stomach-tone", "decr", "incr"),
    "paunch": _two("stomach", "stomach-pregnant"), "v_shape": _two("torso", "torso-vshape"),
    "pectorals": _two("torso", "torso-muscle-pectoral"), "torso_width": _two("torso", "torso-scale-horiz"),
    "torso_depth": _two("torso", "torso-scale-depth"),
    "bust_height": _two("breast", "breast-trans", "up", "down"),
}
# Sliders over a left and a right target file.
for name, stem, up, down in [("eye_size", "eyes/{s}-eye-scale", "incr", "decr"),
                             ("eye_open", "eyes/{s}-eye-height2", "incr", "decr"),
                             ("eye_tilt", "eyes/{s}-eye-corner2", "up", "down"),
                             ("eye_spacing", "eyes/{s}-eye-trans", "out", "in"),
                             ("epicanthus", "eyes/{s}-eye-epicanthus", "in", "out"),
                             ("eye_bags", "eyes/{s}-eye-bag", "incr", "decr"),
                             ("eyelid", "eyes/{s}-eye-eyefold", "down", "up"),
                             ("cheek_bones", "cheek/{s}-cheek-bones", "incr", "decr"),
                             ("cheek_volume", "cheek/{s}-cheek-volume", "incr", "decr"),
                             ("ear_size", "ears/{s}-ear-scale", "incr", "decr"),
                             ("ear_wing", "ears/{s}-ear-wing", "incr", "decr"),
                             ("shoulder_muscle", "armslegs/{s}-upperarm-shoulder-muscle", "incr", "decr")]:
    SLIDERS[name] = tuple([f"{stem.format(s=s)}-{end}" for s in "lr"] for end in (up, down))
HEAD_SHAPES = ["oval", "round", "square", "diamond", "rectangular", "triangular", "invertedtriangular"]
EXPRESSIONS = {f"{side}_{n}": f"eye-{side}-{t}" for side in ("left", "right")
               for n, t in {"blink": "closure", "wide": "opened-up", "squint": "slit"}.items()}
EXPRESSIONS |= {f"{side}_{n}": f"eyebrows-{side}-{t}" for side in ("left", "right")
                for n, t in {"brow_down": "down", "brow_up": "up", "brow_inner_up": "inner-up", "brow_outer_up": "extern-up"}.items()}
EXPRESSIONS |= {"mouth_open": "mouth-open", "smile": "mouth-corner-puller", "mouth_down": "mouth-depression",
                "mouth_wide": "mouth-retraction", "pout": "mouth-protusion", "purse": "mouth-pursing",
                "lips_part": "mouth-parling", "press": "mouth-compression", "grin": "mouth-upward-retraction",
                "sneer": "nose-compression"}


def our_bone(name: str) -> str:
    """The Godot humanoid profile bone that a bone of the MakeHuman rig moves with."""
    base, _, side = name.partition(".")
    pre = {"L": "Left", "R": "Right"}.get(side, "")
    if base in ("root", "pelvis", "spine05"):
        return "Hips"
    if base in ("spine04", "spine03"):
        return "Spine"
    if base == "spine02":
        return "Chest"
    if base in ("spine01", "breast"):
        return "UpperChest"
    if base.startswith("neck"):
        return "Neck"
    if base in ("clavicle", "shoulder01"):
        return pre + "Shoulder"
    for stem, ours in {"upperarm": "UpperArm", "lowerarm": "LowerArm", "upperleg": "UpperLeg", "lowerleg": "LowerLeg",
                       "foot": "Foot", "toe": "Toes", "wrist": "Hand", "metacarpal": "Hand"}.items():
        if base.startswith(stem):
            return pre + ours
    if base.startswith("finger"):
        digit, joint = int(base[6]), int(base[8])
        if digit == 1:
            return pre + "Thumb" + ("Metacarpal", "Proximal", "Distal")[joint - 1]
        return pre + FINGERS[digit] + ("Proximal", "Intermediate", "Distal")[joint - 1]
    return "Head"                 # the face's muscles, jaw, tongue and eyes: the face moves by morphs


# Our bones' heads in the source rig: {bone: (rig bone, head | tail)}; left side only.
JOINTS = {"Hips": ("spine05", "head"), "Spine": ("spine04", "head"), "Chest": ("spine02", "head"),
          "UpperChest": ("spine01", "head"), "Neck": ("neck01", "head"), "Head": ("head", "head"),
          "LeftShoulder": ("clavicle.L", "head"), "LeftUpperArm": ("upperarm01.L", "head"),
          "LeftLowerArm": ("lowerarm01.L", "head"), "LeftHand": ("wrist.L", "head"),
          "LeftUpperLeg": ("upperleg01.L", "head"), "LeftLowerLeg": ("lowerleg01.L", "head"),
          "LeftFoot": ("foot.L", "head"), "LeftToes": ("foot.L", "tail"), "LeftEye": ("eye.L", "head"),
          "LeftThumbMetacarpal": ("finger1-1.L", "head"), "LeftThumbProximal": ("finger1-2.L", "head"),
          "LeftThumbDistal": ("finger1-3.L", "head"), "LeftThumbTip": ("finger1-3.L", "tail")}
for _k, _f in FINGERS.items():
    JOINTS |= {f"Left{_f}Proximal": (f"finger{_k}-1.L", "head"), f"Left{_f}Intermediate": (f"finger{_k}-2.L", "head"),
               f"Left{_f}Distal": (f"finger{_k}-3.L", "head"), f"Left{_f}Tip": (f"finger{_k}-3.L", "tail")}


def read_obj(path: Path):
    vertices, uvs, faces, group = [], [], {}, None
    for line in path.open():
        key, _, rest = line.partition(" ")
        if key == "v":
            vertices.append([float(x) for x in rest.split()[:3]])
        elif key == "vt":
            uvs.append([float(x) for x in rest.split()[:2]])
        elif key == "g":
            group = rest.strip()
        elif key == "f":
            corners = [[int(x) for x in c.split("/")[:2]] for c in rest.split()]
            faces.setdefault(group, []).append(corners)
    return np.array(vertices), np.array(uvs), {g: np.array(f) - 1 for g, f in faces.items()}


def thin(v: np.ndarray, faces: np.ndarray, worth: np.ndarray, target: int) -> np.ndarray:
    """``faces`` with edges collapsed onto one of their ends until ``target`` are left: the drawn mesh keeps
    a subset of the vertices, so weights, sliders and expressions still fit. The least change of shape
    (quadric error, times ``worth`` per vertex) goes first; open edges stay."""
    faces = [tuple(int(i) for i in f) for f in faces]
    at: list[set[int]] = [set() for _ in v]
    quad = np.zeros((len(v), 4, 4))
    count: dict[tuple[int, int], int] = {}
    for n, f in enumerate(faces):
        a, b, c = v[list(f)]
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal)
        plane = np.append(normal, -normal @ a) / max(area, 1e-15)
        for i in f:
            at[i].add(n)
            quad[i] += area * np.outer(plane, plane)
        for i, j in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            count[min(i, j), max(i, j)] = count.get((min(i, j), max(i, j)), 0) + 1
    locked = np.zeros(len(v), bool)
    for e, n in count.items():
        if n == 1:
            locked[list(e)] = True
    version = np.zeros(len(v), int)
    alive = [True] * len(faces)
    left = len(faces)

    def cost(i: int, j: int) -> float:                      # of moving i onto j
        p = np.append(v[j], 1.0)
        return (float(p @ quad[i] @ p) + 2e-3 * float(np.sum((v[i] - v[j]) ** 2)) ** 1.5) * worth[i]

    heap = [(cost(i, j), i, j, 0, 0) for e in count for i, j in (e, e[::-1]) if not locked[i]]
    heapq.heapify(heap)
    while left > target and heap:
        _, i, j, vi, vj = heapq.heappop(heap)
        if version[i] != vi or version[j] != vj or not at[i]:
            continue
        shared = at[i] & at[j]
        ring = lambda k: {x for n in at[k] for x in faces[n]} - {k}     # noqa: E731
        if len(shared) != 2 or len(ring(i) & ring(j)) != 2:
            continue
        good = True
        for n in at[i] - shared:
            old = v[list(faces[n])]
            new = v[[j if x == i else x for x in faces[n]]]
            a, b = np.cross(old[1] - old[0], old[2] - old[0]), np.cross(new[1] - new[0], new[2] - new[0])
            longest = max(np.sum((new[k] - new[k - 1]) ** 2) for k in range(3))
            if a @ b < 0.5 * np.linalg.norm(a) * np.linalg.norm(b) or np.linalg.norm(b) < 0.12 * longest:
                good = False
                break
        if not good:
            continue
        for n in shared:
            alive[n] = False
            left -= 1
            for x in faces[n]:
                at[x].discard(n)
        for n in list(at[i]):
            faces[n] = tuple(j if x == i else x for x in faces[n])
            at[j].add(n)
        at[i] = set()
        quad[j] += quad[i]
        version[j] += 1
        for x in ring(j):
            if not locked[j]:
                heapq.heappush(heap, (cost(j, x), j, x, version[j], version[x]))
            if not locked[x]:
                heapq.heappush(heap, (cost(x, j), x, j, version[x], version[j]))
    return np.array([f for f, on in zip(faces, alive) if on])


def drawn_faces(v: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """The body as drawn: about a third of the base's triangles, most of them in the face."""
    tri = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
    worth = np.ones(len(v))
    face = (y > 0.6) & (z > 0.07) & (x < 0.065)
    worth[face] = 30.0
    worth[face & (np.abs(y - 0.7286) < 0.014) & (x > 0.01)] = 1e5          # eyelids
    worth[face & (np.abs(y - 0.661) < 0.017) & (x < 0.03)] = 1e5           # lips
    worth[(y > 0.74) & ~face & (z > 0.02)] = 6.0                             # the hairline
    worth[y < v[:, 1].min() + 0.1] = 0.3                                     # feet are in shoes
    return thin(v, tri, worth, DRAWN)


def main(data: Path, out: Path) -> None:
    vertices, uvs, groups = read_obj(data / "3dobjs/base.obj")
    rig = json.loads((data / "rigs/default.mhskel").read_text())
    joint_rows = {}
    for bone, (name, end) in JOINTS.items():
        joint_rows[bone] = np.array(rig["joints"][rig["bones"][name][end]])
    # Keep the parts' vertices and the joints' marker cubes.
    faces = {part: np.concatenate([groups[g] for g in names]) for part, names in PARTS.items()}
    keep = np.unique(np.concatenate([f[..., 0].ravel() for f in faces.values()] + list(joint_rows.values())))
    new = np.full(len(vertices), -1)
    new[keep] = np.arange(len(keep))

    names: list[str] = []
    dense = np.zeros((len(vertices), 64))
    for bone, pairs in json.loads((data / "rigs/default_weights.mhw").read_text())["weights"].items():
        ours = our_bone(bone)
        if ours not in names:
            names.append(ours)
        rows = np.array([p[0] for p in pairs], dtype=int)
        np.add.at(dense[:, names.index(ours)], rows, [p[1] for p in pairs])
    dense = dense[:, : len(names)]
    bare = np.flatnonzero(dense.sum(axis=1) < 0.5)            # some of the stocking: as the skin under it
    from scipy.spatial import cKDTree

    body = np.unique(faces["body"][..., 0])
    dist, near = cKDTree(vertices[body]).query(vertices[bare], k=6)
    w = 1 / np.maximum(dist, 1e-3) ** 2
    dense[bare] = np.einsum("vk,vkj->vj", w / w.sum(axis=1, keepdims=True), dense[body][near])
    dense = dense[keep] / np.maximum(dense[keep].sum(axis=1, keepdims=True), 1e-9)

    targets: dict[str, list[tuple[str, float]]] = {}
    for sex in ("female", "male"):
        for age in ("young", "old"):
            for m in ("min", "average", "max"):
                for f in ("min", "average", "max"):
                    targets[f"body/{sex}/{age}/{m}/{f}"] = [(f"macrodetails/universal-{sex}-{age}-{m}muscle-{f}weight", 1)]
            for ancestry in ("african", "asian", "caucasian"):
                targets[f"ancestry/{ancestry}/{sex}/{age}"] = [(f"macrodetails/{ancestry}-{sex}-{age}", 1)]
        targets[f"proportions/{sex}"] = [(f"macrodetails/proportions/{sex}-young-averagemuscle-averageweight-idealproportions", 1)]
    for end in ("max", "min"):
        targets[f"slider/cup/{'+' if end == 'max' else '-'}"] = [
            (f"breast/female-young-averagemuscle-averageweight-{end}cup-averagefirmness", 1)]
    for name, ends in SLIDERS.items():
        for sign, files in zip("+-", ends):
            targets[f"slider/{name}/{sign}"] = [(f, 1) for f in ([files] if isinstance(files, str) else files)]
    for shape in HEAD_SHAPES:
        targets[f"slider/head_{shape}/+"] = [(f"head/head-{shape}", 1)]
    for name, stem in EXPRESSIONS.items():                     # averaged over the three source faces
        for sex in ("female", "male"):
            targets[f"face/{name}/{sex}"] = [(f"expression/units/{a}/{sex}-young-{stem}", 1 / 3) for a in ("african", "asian", "caucasian")]
            if not (data / f"targets/{targets[f'face/{name}/{sex}'][0][0]}.target").exists():
                targets[f"face/{name}/{sex}"] = [(f"expression/units/{a}/{stem}", 1 / 3) for a in ("african", "asian", "caucasian")]

    starts, rows, deltas, missing = [0], [], [], []
    for name, files in targets.items():
        total = np.zeros_like(vertices)
        for stem, share in files:
            path = data / "targets" / f"{stem}.target"
            if not path.exists():
                missing.append(f"{name}: {stem}")
                continue
            table = np.array([[float(x) for x in ln.split()] for ln in path.open() if ln.strip() and not ln.startswith("#")])
            if len(table):
                np.add.at(total, table[:, 0].astype(int), share * table[:, 1:4])
        q = np.round(total[keep] * SCALE / QUANTUM)
        hit = np.flatnonzero(np.abs(q).max(axis=1) > 0)
        assert np.abs(q).max(initial=0) < 32767, name
        rows.append(hit.astype(np.uint16))
        deltas.append(q[hit].astype(np.int16))
        starts.append(starts[-1] + len(hit))
    if missing:
        raise SystemExit("no target file for:\n  " + "\n  ".join(missing))

    order = np.argsort(-dense, axis=1)[:, :4]
    weights = np.take_along_axis(dense, order, axis=1)
    arrays = {"vertices": np.round(vertices[keep] * SCALE, 6).astype(np.float32), "uv": uvs.astype(np.float32),
              "bones": np.array(names), "joints": order.astype(np.uint8),
              "weights": np.round(weights / weights.sum(axis=1, keepdims=True), 4).astype(np.float32),
              "target_names": np.array(list(targets)), "target_starts": np.array(starts, dtype=np.uint32),
              "target_rows": np.concatenate(rows), "target_deltas": np.concatenate(deltas), "quantum": np.array(QUANTUM),
              "joint_names": np.array(list(joint_rows)),
              "joint_rows": np.array([np.resize(new[r], 8) for r in joint_rows.values()], dtype=np.uint16)}
    for part, f in faces.items():
        arrays[f"{part}_quads"] = new[f[..., 0]].astype(np.uint16)
        arrays[f"{part}_quad_uvs"] = f[..., 1].astype(np.uint16)
    arrays["body_drawn"] = drawn_faces(arrays["vertices"].astype(float), arrays["body_quads"].astype(int)).astype(np.uint16)
    np.savez_compressed(out, **arrays)
    print(f"{out}: {len(keep)} vertices, {len(targets)} targets, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
