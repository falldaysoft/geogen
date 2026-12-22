"""A life (geogen.111): what stays changed about a person. Walter's seed tin is out of his reach;
the same seed run twice, the only difference is whether someone lifts it down."""

from pathlib import Path

import pytest

from geogen import npc as npc_module

EXAMPLE = Path(__file__).parent.parent / "examples" / "dollhouse"
SCENE = "walters_week"

pytestmark = pytest.mark.xdist_group("test_life")


def _person(rt, who):
    return next(n for n in rt.call("npcs.list") if n["npc"].removesuffix("_npc") == who)


def _launch(godot_runtime, generated):
    rt = godot_runtime(SCENE, generated)
    rt.call("wait_ready")
    rt.call("time.pause")
    rt.call("time.clock", time="09:00")
    return rt


def _week(rt, visits=4, seconds=300):
    """Each visit: some hours with them, then away for two days (the letterbox's skip)."""
    log = []
    for visit in range(visits):
        for _ in range(seconds // 30):
            rt.call("time.advance", seconds=30, scale=8)
        walter, ada = _person(rt, "walter"), _person(rt, "ada")
        log.append((visit, walter["life"]["chapter"], walter["life"]["practice"], ada["life"]["chapter"],
                    walter["relations"], walter["position"], ada["position"], walter["doing"], ada["doing"]))
        print(log[-1], flush=True)
        rt.call("time.skip", days=1)
        rt.call("time.skip", until="09:00")     # what the letterbox does
    return log


def test_a_life_is_checked_when_it_is_loaded():
    needs = {"social": npc_module._need({}, {}, "test")}
    life = npc_module._life({"practice": {"craft": {"from": ["work"]}}, "chapters": [
        {"name": "start", "until": {"practice": {"craft": 0.5}}},
        {"name": "after", "becomes": {"needs": {"social": {"decay": 0.01}}, "home": {"rects": [[0, 0, 1, 1]]}}},
    ]}, needs, "test")["life"]
    assert life["practice"]["craft"]["per_use"] == 0.05
    assert life["chapters"][1]["becomes"]["needs"]["social"] == {"decay": 0.01}     # only what it changes
    for bad in ({"chapters": []},
                {"chapters": [{"name": "a", "until": {"practice": {"unknown": 1}}}]},
                {"chapters": [{"name": "a", "becomes": {"needs": {"hunger": {"decay": 1}}}}]},
                {"chapters": [{"name": "a", "becomes": {"home": {"rects": [[0, 1]]}}}]},
                {"chapters": [{"story": "no name"}]}):
        with pytest.raises(ValueError):
            npc_module._life(bad, needs, "test")


@pytest.mark.godot
def test_lifting_the_tin_down_changes_his_life(godot_runtime, project_export):
    generated = project_export(EXAMPLE, SCENE)
    rt = _launch(godot_runtime, generated)
    rt.call("player.carry", prop="*tin*")
    rt.call("player.teleport", pos=[-14.6, 0.05, -6.2])
    rt.call("time.advance", seconds=0.5, scale=1)       # (it is carried along with the player)
    rt.call("player.drop")
    _week(rt, visits=5)        # (a visit to spare: who sets out to see whom, and when, is up to them)
    walter, ada = _person(rt, "walter"), _person(rt, "ada")
    assert walter["life"]["chapter"] == "a_neighbour" and ada["life"]["chapter"] == "over_the_fence"
    assert [line["chapter"] for line in walter["life"]["story"]] == ["first_shoots", "the_garden_again", "a_neighbour"]
    assert any("sow" in option for option in walter["used"]) and any("admire" in option for option in ada["used"])
    assert walter["relations"]["walters_week:ada"] >= 0.34
    # Neighbours, not housemates: neither has used anything in the other's house.
    assert not any(option.startswith(("fridge_2", "range_2")) for option in walter["used"])
    assert not any(option.startswith(("fridge#", "range#")) for option in ada["used"])
    # Who he has become is in the save, and comes back with it.
    saved = rt.call("state.save")
    assert saved["npcs"][walter["uid"]]["life"]["chapter"] == 3
    rt.call("state.load", state=saved)
    rt.call("time.advance", seconds=1, scale=1)
    again = _person(rt, "walter")
    assert again["life"]["chapter"] == "a_neighbour" and len(again["life"]["story"]) == 3


@pytest.mark.godot
def test_left_alone_he_stays_as_he_was(godot_runtime, project_export):
    generated = project_export(EXAMPLE, SCENE)
    rt = _launch(godot_runtime, generated)
    _week(rt)
    walter = _person(rt, "walter")
    assert walter["life"]["chapter"] == "keeping_to_himself" and walter["life"]["story"] == []
    assert not any("sow" in option for option in walter["used"])


def test_personal_goals_are_checked():
    spec = {"chapters": [{"name": "start"}], "practice": {"botany": {"from": ["flowers"]}}}
    goal = {"practice": "botany", "target": 0.5}

    def load(entry):
        return npc_module._life({**spec, "goals": {"learn": entry}}, {}, "test")["life"]["goals"]["learn"]

    assert load(goal) == {**goal, "priority": 0.5, "retry": 30.0}
    for bad in ({"practice": "unknown"}, {"target": 0}, {"target": 1.1}, {"priority": True},
                {"retry": -1}, {"priority": float("nan")}, {"typo": "oops"}):
        with pytest.raises(ValueError, match="goal learn"):
            load({**goal, **bad})


@pytest.mark.godot
def test_first_garden(godot_runtime, project_export):
    import json
    from helpers import schema_validate

    rt = godot_runtime("first_garden", project_export(EXAMPLE, "first_garden"))
    rt.call("wait_ready")
    rt.call("time.pause")
    rt.call("time.clock", time="10:00")
    uid = _person(rt, "ana")["uid"]

    def goals():
        return _person(rt, "ana")["life"]["goals"]

    def advance(seconds):
        rt.call("time.advance", seconds=seconds, scale=4)
        return goals()

    # Start at a fresh decision with all needs met, irrespective of startup frames.
    saved = rt.call("state.save")
    saved.pop("characters", None)  # a travelling character's state would override the scene copy
    person = saved["npcs"][uid]
    person["needs"] = dict.fromkeys(person["needs"], 1.0)
    person.pop("seat", None)
    person["life"] = {}
    rt.call("state.load", state=saved)
    first = advance(1)
    assert first["study_flowers"]["status"] == "active", first
    assert first["plant_seeds"]["status"] == "blocked"
    assert first["meditate"]["status"] == "paused"
    assert first["study_flowers"]["progress"] == 0
    saved = rt.call("state.save")
    schema_validate(saved, json.loads((EXAMPLE.parents[1] / "docs/schema/geogen-save.v1.schema.json").read_text()))
    advance(5)
    rt.call("state.load", state=saved)
    assert goals() == first
    again = advance(1)
    assert again["plant_seeds"]["retry_in"] < first["plant_seeds"]["retry_in"]
    assert again["study_flowers"]["status"] == "active"
    rt.call("npcs.direct", npc="ana", option="sofa#0")
    assert goals()["study_flowers"]["reason"] == "player order"
    # Reload at a decision boundary with urgent hunger, then let her resume on her own.
    saved["characters"]["character:ana_green"]["needs"]["hunger"] = 0.2
    rt.call("state.load", state=saved)
    hungry = advance(1)
    assert hungry["study_flowers"]["reason"] == "urgent: hunger", hungry
    resumed = False
    for _ in range(60):
        now = advance(5)
        resumed |= now["study_flowers"]["status"] == "active"
        if now["study_flowers"]["status"] == "complete":
            break
    assert resumed
    assert now["study_flowers"]["status"] == "complete", now
    assert now["plant_seeds"]["progress"] == 0
    assert now["meditate"]["status"] == "active", now
    # At the daily cap she keeps the completed goal and defers further practice.
    later = rt.call("state.save")
    actor = later["characters"]["character:ana_green"]
    actor["life"]["today"]["mindfulness"] = 3
    actor["life"]["practice"]["mindfulness"] = 0.3
    actor["needs"] = dict.fromkeys(actor["needs"], 1.0)
    later["npcs"][uid].pop("seat", None)
    rt.call("state.load", state=later)
    capped = advance(1)
    assert capped["meditate"]["reason"] == "daily cap", capped
    assert capped["study_flowers"]["status"] == "complete"
    assert capped["study_flowers"]["progress"] == pytest.approx(0.2)
    actor["life"]["today"].clear()
    rt.call("state.load", state=later)
    rt.call("time.clock", time="23:00")
    assert advance(1)["meditate"]["reason"] == "routine: night"
