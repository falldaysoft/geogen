"""The README's people: the cast of `people_poses` in the Godot runtime, each in their own pose, as
one sheet. Run from the repository root (docs/make_screenshots.sh does):

    .venv/bin/python docs/make_people_shot.py docs/images/godot_people.png
"""

import sys
import tempfile
from pathlib import Path

from PIL import Image

from geogen.export import export_scene
from geogen.motion import write_motions
from geogen.registry import SceneRegistry
from geogen.runtime_client import run_script

SCENE = "people_poses"
# name: (seconds into the pose, the motions that make it)
CAST = {
    "mia": (1.2, ["stand_easy", "hand_on_hip"]), "zoe": (1.8, ["stand_easy_right", "hair_touch"]),
    "ana": (0.8, ["stand_easy", "wave"]), "leo": (1.2, ["stand_easy_right", "arms_crossed"]),
    "ivy": (1.2, ["stand_easy_right", "think"]), "ada": (0.9, ["stand_easy", "laugh"]),
    "sam": (1.0, ["stand_easy", "point"]), "eve": (0.6, ["surprised"]),
    "noa": (0.85, ["dance_arms_up"]), "rui": (1.2, ["stand_easy", "hands_clasped"]),
    "joe": (1.2, ["hands_on_hips"]), "kim": (2.6, ["sit_ground"]),
}
COLUMNS = 6
BATCH = 6           # people a launch: a long one can stall if the window is covered
ATTEMPTS = 4


def shoot(names: list[str], places: dict, generated: str, folder: Path) -> None:
    steps = [{"cmd": "wait_ready"}, {"cmd": "window.size", "args": {"width": 1280, "height": 900}},
             {"cmd": "hud.overlay", "args": {"visible": False}}, {"cmd": "wait", "args": {"seconds": 0.3}}]
    for name in names:
        x, _, z = places[name]
        seconds, motions = CAST[name]
        steps += [{"cmd": "motion.start", "args": {"node": name, "motion": m, "params": {"duration": 60}}} for m in motions]
        steps.append({"cmd": "wait", "args": {"seconds": seconds}})
        low = name == "kim"             # (sitting on the ground)
        shot = {"from": [x - 0.75, 1.1 if low else 1.2, z - 3.7], "at": [x, 0.5 if low else 0.92, z], "fov": 21 if low else 31}
        steps.append({"cmd": "capture.screenshot", "args": {**shot, "path": str(folder / f"{name}.png")}})
    try:
        run_script(steps, SCENE, generated=generated, engine_args=(), timeout=45, stop_on_error=False)
    except Exception as error:          # what is missing is shot again
        print("retrying:", str(error)[:120])


def sheet(files: list[Path], width: int, height: int, out: Path) -> None:
    grid = Image.new("RGB", (width * COLUMNS, height * -(-len(files) // COLUMNS)))
    for i, file in enumerate(files):
        image = Image.open(file).convert("RGB")
        w = round(image.height * width / height)
        left = (image.width - w) // 2
        grid.paste(image.crop((left, 0, left + w, image.height)).resize((width, height), Image.LANCZOS),
                   (i % COLUMNS * width, i // COLUMNS * height))
    grid.save(out)


def main(out: Path) -> None:
    folder = Path(tempfile.mkdtemp(prefix="geogen_people_")).resolve()
    registry = SceneRegistry()
    registry.discover()
    scene = registry[SCENE]()
    export_scene(scene, folder / f"{SCENE}.glb")
    write_motions(folder)
    places = {name: scene.find(name).world_transform()[:3, 3].tolist() for name in CAST}
    for _ in range(ATTEMPTS):
        left = [n for n in CAST if not (folder / f"{n}.png").exists()]
        for i in range(0, len(left), BATCH):
            shoot(left[i:i + BATCH], places, str(folder), folder)
    sheet([folder / f"{n}.png" for n in CAST], 400, 720, out)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images/godot_people.png"))
