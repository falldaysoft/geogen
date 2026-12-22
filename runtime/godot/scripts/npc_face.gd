class_name GeogenFace
extends RefCounted
## An NPC's face: the expression morphs of its `face` mesh (generators/fitted.py: blink, smile, sad,
## angry, surprised, talk, laugh, brows). It blinks, its mouth and brows move while it has its voice
## (GeogenFeelings), and it shows its mood: a smile when things go well, a frown when they don't, and a
## flash (a laugh, or anger) when something just did. It only shows: nothing reads it, and its random numbers are its own.

const BLINK_EVERY := [2.2, 5.5]   ## s between blinks
const BLINK := 0.16               ## s one takes
const EASE := 4.0                 ## how fast an expression comes and goes (share per s)
const FLASH := 1.8                ## s the face shows what just happened
const HAPPY := 0.62               ## a mood over this smiles, more the further over
const LOW := 0.38                 ## and under this looks down
const LIFT := 1.7                 ## the brows' rate while talking: they mark the odd word
const JAW := 9.0                  ## syllables' openings of the mouth, rad/s times two pi's worth

var npc: GeogenNpc
var _meshes: Array[Dictionary] = []   # {mesh, index: {expression: blend shape}}
var _now := {}                        # expression -> weight
var _rng := RandomNumberGenerator.new()
var _time := 0.0
var _blink_at := 1.0
var _flash_at := -10.0
var _flash := ""
var _seen := 0


static func attach(to: GeogenNpc) -> GeogenFace:
    if to.body == null:
        return null
    var out := GeogenFace.new()
    out.npc = to
    out._rng.seed = hash(str(to.name) + "/face")
    for node in to.body.find_children("*", "MeshInstance3D", true, false):
        var mesh := (node as MeshInstance3D).mesh as ArrayMesh
        if mesh == null:
            continue
        var index := {}
        for i in mesh.get_blend_shape_count():
            index[str(mesh.get_blend_shape_name(i))] = i
        if index.has("blink"):
            out._meshes.append({"mesh": node, "index": index})
            for name in index:
                out._now[name] = 0.0
    out._blink_at = out._rng.randf_range(0.0, BLINK_EVERY[1])
    return null if out._meshes.is_empty() else out


func step(delta: float) -> void:
    _time += delta
    var want := _expression()
    for name in _now:
        if name not in ["blink", "talk", "brows"]:
            _show(name, move_toward(_now[name], float(want.get(name, 0.0)), EASE * delta))
    if _time > _blink_at + BLINK:
        _blink_at = _time + _rng.randf_range(BLINK_EVERY[0], BLINK_EVERY[1])
    _show("blink", sin(PI * clampf((_time - _blink_at) / BLINK, 0.0, 1.0)))
    var talking := npc.feelings != null and npc.feelings.talking()
    var open := 0.25 + 0.75 * absf(sin(_time * JAW) * sin(_time * JAW * 0.37 + 1.0)) if talking else 0.0
    _show("talk", move_toward(_now.get("talk", 0.0), open, 9.0 * delta))
    var lift := maxf(0.0, sin(_time * LIFT) + 0.6 * sin(_time * LIFT * 2.3 + 2.0) - 0.3) if talking else 0.0
    _show("brows", move_toward(_now.get("brows", 0.0), minf(lift, 1.0), EASE * delta))


## What it shows, {expression: weight}.
func _expression() -> Dictionary:
    if npc.feelings == null:
        return {}
    var pops := int(npc.feelings.counts["plus"]) + int(npc.feelings.counts["minus"])
    if pops != _seen:
        _seen = pops
        if not npc.feelings.pops.is_empty():
            _flash = "laugh" if int(npc.feelings.pops[-1]["sign"]) > 0 else "angry"
            _flash_at = _time
    if _time - _flash_at < FLASH:
        return {_flash: 1.0}
    var mood := npc.feelings.mood()
    if mood > HAPPY:
        return {"smile": clampf((mood - HAPPY) / (1.0 - HAPPY), 0.0, 1.0) * 0.5}
    if mood < LOW:
        return {"sad": clampf((LOW - mood) / LOW + 0.3, 0.0, 1.0)}
    return {}


func _show(name: String, weight: float) -> void:
    if not _now.has(name) or absf(_now[name] - weight) < 0.001:
        return
    _now[name] = weight
    for m in _meshes:
        (m["mesh"] as MeshInstance3D).set_blend_shape_value(m["index"][name], weight)


## The expressions on it now, for the control API.
func report() -> Dictionary:
    var out := {}
    for name in _now:
        if _now[name] > 0.01:
            out[name] = snappedf(_now[name], 0.01)
    return out
