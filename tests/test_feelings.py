"""What people feel, readable on screen without words (`feelings:`, geogen.115.7): the definition, the
walks and idles of a mood, and the balloons, pops, gaits and voices in the Godot runtime."""

import re

import numpy as np
import pytest

from geogen.generators.clips import gait_of
from geogen.layout import LayoutLoader
from geogen.npc import FEELING_ICONS, _feelings, load_definition
from helpers import ASSETS

SCRIPTS = ASSETS.parent / "runtime" / "godot" / "scripts"
MOODS = {"walk_tired", "walk_happy", "idle_tired", "idle_happy"}


# --- the definition -------------------------------------------------------------------------------

def test_the_householder_has_a_picture_for_every_need():
    npc = load_definition(ASSETS / "npcs" / "householder.yaml")
    feelings = npc["feelings"]
    assert set(npc["needs"]) <= set(feelings["thinks"])
    assert len({feelings["thinks"][n] for n in npc["needs"]}) == len(npc["needs"])      # no two alike
    assert [g["name"] for g in feelings["gaits"]] == ["tired", "happy"]
    assert feelings["voice"]["pitch"][0] < feelings["voice"]["pitch"][1]


@pytest.mark.parametrize("spec, message", [
    ({"moods": {}}, "keys are"),
    ({"thinks": {"hunger": "sandwich"}}, "no such icon"),
    ({"gaits": {"tired": {"speed": 0.5}}}, "expected"),
    ({"gaits": {"tired": {"below": {"sleep": 0.3}}}}, "neither a need nor mood"),
    ({"gaits": {"tired": {"below": {"mood": 0.3}, "speed": 0}}}, "speed is more than 0"),
    ({"voice": {"words": 3}}, "voice is true or"),
    ({"voice": {"pitch": [0, 100]}}, "more than 0"),
])
def test_feelings_are_checked(spec, message):
    with pytest.raises(ValueError, match=message):
        _feelings(spec, {"hunger": {}}, "someone: feelings")


def test_the_runtime_draws_every_icon_a_definition_may_name():
    text = (SCRIPTS / "thought_icons.gd").read_text()
    drawn = set(re.findall(r'^    "(\w+)": "<', text, re.M))
    assert drawn == FEELING_ICONS


# --- the body -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def moody():
    return LayoutLoader().load(ASSETS / "characters/humanoid.yaml", params={"preset": "feminine", "moods": 1})


def test_only_a_body_asked_for_moods_carries_them(moody):
    names = {c.name for c in moody.clips}
    plain = {c.name for c in LayoutLoader().load(ASSETS / "characters/humanoid.yaml").clips}
    assert MOODS <= names and names - MOODS == plain
    assert gait_of("walk_tired") == "walk" and gait_of("idle_happy") == "idle" and gait_of("stir") not in ("walk", "idle")


@pytest.mark.parametrize("name", ["walk_tired", "walk_happy"])
def test_the_feet_of_a_moods_walk_stay_planted(moody, name):
    walk = next(c for c in moody.clips if c.name == name)
    speed, times = walk.meta["speed"], np.linspace(0, walk.duration, 91)[:-1]
    ankle = []
    for t in times:
        walk.apply(moody, t)
        ankle.append(moody.find("LeftFoot").world_transform()[:3, 3] + [0, 0, speed * t])
    assert np.ptp(np.array(ankle)[times / walk.duration < 0.36], axis=0).max() < 0.004


def test_the_tired_hang_their_heads_and_the_happy_bounce(moody):
    clips = {c.name: c for c in moody.clips}

    def track(name, joint):
        clip, out = clips[name], []
        for t in np.linspace(0, clip.duration, 40):
            clip.apply(moody, t)
            out.append(moody.find(joint).world_transform()[:3, 3])
        return np.array(out)

    for kind in ("walk", "idle"):               # the head forward of the hips, and lower
        tired, plain = track(f"{kind}_tired", "Head"), track(kind, "Head")
        ahead = lambda name, head: (head - track(name, "Hips"))[:, 2].mean()         # noqa: E731
        assert ahead(f"{kind}_tired", tired) > ahead(kind, plain) + 0.03
        assert tired[:, 1].mean() < plain[:, 1].mean() - 0.005
    for kind in ("walk", "idle"):
        assert np.ptp(track(f"{kind}_happy", "Hips")[:, 1]) > np.ptp(track(kind, "Hips")[:, 1]) + 0.01
    swing = {n: np.ptp(track(n, "LeftHand")[:, 2]) for n in ("walk_tired", "walk", "walk_happy")}
    assert swing["walk_tired"] < swing["walk"] < swing["walk_happy"]


# --- in the runtime -------------------------------------------------------------------------------

FULL = {n: 1.0 for n in ("hunger", "rest", "hygiene", "social", "order", "bladder", "curiosity", "fun")}
runtime = [pytest.mark.godot, pytest.mark.xdist_group("test_feelings")]


def person(rt, name):
    return next(n for n in rt.call("npcs.list") if n["npc"].startswith(name))


def feeling(rt, name):
    return person(rt, name)["feeling"]


def set_needs(rt, **people):
    for name, needs in people.items():
        rt.call("npcs.needs", npc=name, needs={**FULL, **needs})


def until(rt, done, seconds=40.0, step=0.5):
    for _ in range(int(seconds / step)):
        got = done()
        if got:
            return got
        rt.call("time.advance", seconds=step, scale=1)
    raise AssertionError(f"not within {seconds} s: {[(n['npc'], n['doing'], n['feeling']) for n in rt.call('npcs.list')]}")


def thinks(rt, name, icon):
    return lambda: (t := feeling(rt, name)["thought"]) and t["icon"] == icon and t


@pytest.fixture(scope="module")
def pair(godot_runtime, scene_export):
    rt = godot_runtime("household_pair", scene_export("household_pair"))
    rt.call("wait_ready")
    rt.call("time.pause")           # the world runs only inside time.advance
    return rt


@pytest.mark.usefixtures("pair")
class TestRuntime:
    pytestmark = runtime

    def test_a_need_that_presses_is_over_their_head(self, pair):
        for need, icon in (("hunger", "food"), ("rest", "bed")):
            set_needs(pair, ana={need: 0.1}, ben={})
            assert until(pair, thinks(pair, "ana", icon))["why"] == need
        # On screen from above (as when directing), not only in the report.
        head = person(pair, "ana")["head"]
        pair.call("capture.camera", mode="fixed", **{"from": [head[0] + 1, 5, head[2] + 3], "at": head})
        until(pair, lambda: any(b["npc"].startswith("ana") and b["icon"] == "bed" for b in pair.call("hud.thoughts")["balloons"]))
        assert pair.call("hud.thoughts", enabled=False)["balloons"] == []
        pair.call("hud.thoughts", enabled=True)

    def test_mood_shows_in_the_walk(self, pair):
        for gait, needs in (("tired", {"rest": 0.15}), ("happy", {})):
            def walking():
                set_needs(pair, ana=needs, ben={})          # (kept so, and sent about: the tired would sit down)
                pair.call("npcs.force", npc="ana", option="self/wander")
                a = person(pair, "ana")
                return a["feeling"]["gait"] == gait and a["clip"] == f"walk_{gait}"
            until(pair, walking, seconds=90)
        set_needs(pair, ana={"hunger": 0.1}, ben={})       # content on the whole, but nobody bounces hungry
        until(pair, lambda: feeling(pair, "ana")["gait"] == "")

    def test_asking_shows_what_they_are_after(self, pair):
        set_needs(pair, ana={}, ben={})
        said = feeling(pair, "ben")["syllables"]
        pair.call("hud.direct", select="ben")
        pair.call("time.advance", seconds=0.5, scale=1)
        assert feeling(pair, "ben")["thought"]
        until(pair, lambda: feeling(pair, "ben")["syllables"] > said, seconds=3)

    def test_each_has_a_voice_of_their_own(self, pair):
        a, b = feeling(pair, "ana")["voice"], feeling(pair, "ben")["voice"]
        assert a != b and 120 <= min(a["pitch"], b["pitch"]) and max(a["pitch"], b["pitch"]) <= 260

    def test_a_chat_goes_well_or_badly(self, pair):
        def chatting():
            return next((n for n in pair.call("npcs.list") if "chat: wait" in n["doing"]), None)
        set_needs(pair, ana={"social": 0.05}, ben={"social": 0.3})
        wants = until(pair, lambda: next((t for n in ("ana", "ben") if (t := feeling(pair, n)["thought"]) and t["icon"] == "person"), None),
                      seconds=120)
        assert wants["badge"] == "company" and wants["person"].startswith("household_pair:")
        until(pair, chatting, seconds=60)
        until(pair, lambda: feeling(pair, "ana")["talking"] or feeling(pair, "ben")["talking"], step=0.2, seconds=10)
        until(pair, lambda: feeling(pair, "ana")["thought"].get("badge") == "heart", seconds=60, step=0.25)
        for name in ("ana", "ben"):                             # both of them, about each other
            f = feeling(pair, name)
            assert {"sign": 1, "icon": "heart"} in f["pops"] and f["cheer"] > 0.15
            assert f["thought"]["person"] == f"household_pair:{'ben' if name == 'ana' else 'ana'}"

        set_needs(pair, ana={"social": 0.05}, ben={"social": 0.3})
        until(pair, chatting, seconds=200)
        set_needs(pair, ana={}, ben={"rest": 0.05})             # worn out: poor company
        until(pair, lambda: feeling(pair, "ana")["thought"].get("badge") == "heartbreak", seconds=60, step=0.25)
        for name in ("ana", "ben"):
            f = feeling(pair, name)
            assert {"sign": -1, "icon": "heartbreak"} in f["pops"] and f["cheer"] < -0.15
