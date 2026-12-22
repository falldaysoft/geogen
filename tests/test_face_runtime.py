"""People's faces move in the Godot runtime (npc_face.gd, geogen.118): they blink, their expression
follows their mood, and their mouths move while they talk."""

import pytest

pytestmark = [pytest.mark.godot, pytest.mark.xdist_group("test_face_runtime")]
FULL = {n: 1.0 for n in ("hunger", "rest", "hygiene", "social", "order", "bladder", "curiosity", "fun")}


@pytest.fixture(scope="module")
def pair(godot_runtime, scene_export):
    rt = godot_runtime("household_pair", scene_export("household_pair"))
    rt.call("wait_ready")
    rt.call("time.pause")
    return rt


def face(rt, name):
    return next(n for n in rt.call("npcs.list") if n["npc"].startswith(name))["face"]


def seen(rt, name, seconds, step=0.05):
    """The most each expression came to while ``seconds`` passed."""
    most = {}
    for _ in range(int(seconds / step)):
        rt.call("time.advance", seconds=step, scale=1)
        for key, value in face(rt, name).items():
            most[key] = max(most.get(key, 0.0), value)
    return most


def needs(rt, **people):
    for name, low in people.items():
        rt.call("npcs.needs", npc=name, needs={**FULL, **low})


def test_a_face_shows_the_mood_and_blinks(pair):
    needs(pair, ana={}, ben={})
    happy = seen(pair, "ana", 8.0)
    assert happy["smile"] > 0.2 and happy.get("sad", 0) < 0.1
    assert happy["blink"] > 0.5
    needs(pair, ana={n: 0.05 for n in FULL}, ben={})
    pair.call("time.advance", seconds=2, scale=1)
    assert face(pair, "ana").get("sad", 0) > 0.5


def test_a_mouth_moves_while_its_owner_talks(pair):
    needs(pair, ana={"social": 0.05}, ben={"social": 0.3})
    most = {True: 0.0, False: 0.0}
    for _ in range(1500):
        pair.call("time.advance", seconds=0.1, scale=1)
        for n in pair.call("npcs.list"):
            talking = n["feeling"]["talking"]
            most[talking] = max(most[talking], n["face"].get("talk", 0.0))
        if most[True] > 0.5:
            return
    raise AssertionError(f"no mouth opened far: {most}")
