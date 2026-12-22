class_name GeogenFeelings
extends RefCounted
## What shows of how an NPC feels (geogen.115.7; its `feelings:`, npc.py FEELING_KEYS): the thought
## over its head, the pops when something goes well or badly, how its mood walks and stands, and a
## voice with no words. It listens to the NPC's trace and reads its needs, plan and life; it never
## decides anything and draws from random numbers of its own, so people choose as they would without
## it (a gait does change how fast they walk). hud_thoughts.gd draws `showing()` and `pops`.
##
## A thought: {icon, person (who it is about, or null), badge (a small second icon, ""), kind:
## goal | need | hope | chat, why (for the report)}.

const SHOW := 6.0                 ## s a thought stays up
const AGAIN := 3.0                ## s between a thought and showing a need that is low (again)
const HOPE_EVERY := 45.0          ## s between thinking of what they hope for while at a loose end
const POP := 2.6                  ## s a pop takes to rise and fade
const FILLED := 0.1               ## a need that rose by this much during an option has been filled
const LOW := 0.25                 ## a need with no `urgent` level is low under this
const CHEER := 0.2                ## what a chat adds to the mood that shows (or takes from it)
const CHEER_FADES := 90.0         ## s it lasts, fading
const GAIT_EVERY := 0.5           ## s between looks at which gait it is
const GAIT_HOLD := 0.04           ## past its level by this before a gait is left (it doesn't flicker)
const TALK_NEAR := 2.5            ## m between two people talking to each other
const TALK_GAP := [0.35, 1.1]     ## s from one's babble to the other's
const SYLLABLES := [3, 8]         ## in one go
const GRUNT := 2                  ## ...when greeted, clicked, pleased or put out
const MOUTH := 4                  ## of the shared syllables, how many are this person's

var npc: GeogenNpc
var time := 0.0                   ## s it has been showing things: the world's time, but at its real pace when that is sped up
var pops: Array[Dictionary] = []  ## up now: {sign: 1 | -1, icon, at (`time`)}
var gait := ""                    ## "" for its plain walk
var cheer := 0.0
var pitch := 0.0                  ## Hz (0: no voice)
var pace := 0.0                   ## syllables a second
var syllables := 0                ## said so far
var counts := {"thoughts": 0, "plus": 0, "minus": 0}
var _spec: Dictionary
var _rng := RandomNumberGenerator.new()
var _queue: Array[Dictionary] = []   # thoughts waiting their turn; the first is up once it has `until`
var _goal := {}                   # the last goal thought of: shown again when they are asked
var _goal_key := ""
var _began := {}                  # the needs as the option in hand began
var _again_at := 0.0
var _hope_at := 0.0
var _gait_at := 0.0               # (the NPC's clock: a gait is part of the simulation)
var _failed_at := -10.0            # `time` of the last failure popped: its plan being dropped isn't another
var _mouth: Array[int] = []
var _tune := 0.0                  # how much its voice goes up and down
var _saying: Array[float] = []    # the pitches still to come
var _next_at := 0.0
var _talk_at := 0.0
var _my_turn := true
var _player: AudioStreamPlayer3D = null


static func attach(to: GeogenNpc) -> GeogenFeelings:
    if not to.definition.has("feelings"):
        return null
    var out := GeogenFeelings.new()
    out.npc = to
    out._spec = to.definition["feelings"]
    out._rng.seed = hash("feelings/%d" % int(to.definition.get("seed", 0)))
    var voice: Dictionary = out._spec.get("voice", {})
    if not voice.is_empty():
        # (Evenly in octaves, as pitch is heard.)
        out.pitch = float(voice["pitch"][0]) * pow(float(voice["pitch"][1]) / float(voice["pitch"][0]), out._rng.randf())
        out.pace = out._rng.randf_range(float(voice["pace"][0]), float(voice["pace"][1]))
        out._tune = out._rng.randf_range(0.06, 0.2)
        for i in MOUTH:
            out._mouth.append(out._rng.randi() % GeogenSound.SYLLABLE_COUNT)
    out._again_at = out._rng.randf_range(0.0, AGAIN)
    to.traced.connect(out._on_event)
    return out


## The mood that shows: the mean of the needs, and what the last chat did to it.
func mood() -> float:
    return clampf(npc.mood() + cheer, 0.0, 1.0)


## What its gait makes of its walking speed.
func speed() -> float:
    for g in _spec["gaits"]:
        if g["name"] == gait:
            return float(g["speed"])
    return 1.0


func step(delta: float) -> void:
    time += delta / maxf(Engine.time_scale, 1.0)
    cheer = move_toward(cheer, 0.0, CHEER / CHEER_FADES * delta)
    pops = pops.filter(func(p): return time - float(p["at"]) < POP)
    if npc.clock >= _gait_at:
        _gait_at = npc.clock + GAIT_EVERY
        gait = _gait_now()
        if npc.animator != null:
            npc.animator.gait = gait
    if not _queue.is_empty() and _queue[0].has("until") and time >= float(_queue[0]["until"]):
        _queue.pop_front()
        _again_at = time + AGAIN
    if not _queue.is_empty() and not _queue[0].has("until"):
        _queue[0]["since"] = time
        _queue[0]["until"] = time + SHOW
        counts["thoughts"] += 1
    if _queue.is_empty() and time >= _again_at and npc._pose != "lie":
        _again_at = time + SHOW + AGAIN
        var need := lowest()
        if need != "":
            _think({"icon": icon_of(need), "kind": "need", "why": need})
    _talk()
    _speak()


## The thought to draw over its head, {} for none.
func showing() -> Dictionary:
    return _queue[0] if not _queue.is_empty() and _queue[0].has("until") and not npc.away and not npc.absent else {}


## Somebody wants to know (a click, a greeting): what it is after now, then what it hopes for.
func asked() -> void:
    _queue.clear()
    var need := lowest()
    if not _goal.is_empty():
        _think(_goal.duplicate())
    if need != "" and icon_of(need) != str(_goal.get("icon", "")) and str(_goal.get("badge", "")) != icon_of(need):
        _think({"icon": icon_of(need), "kind": "need", "why": need})
    var hope := _hope()
    if not hope.is_empty() and not _same(hope, _goal):
        _think(hope)
    if _queue.is_empty():
        _think({"icon": "idea", "kind": "goal", "why": "nothing in mind"})
    babble(GRUNT, 0.0)


## The need that has got lowest under its `urgent` level (as a share of it), "" with none.
func lowest() -> String:
    var worst := ""
    var share := 1.0
    for need in npc.needs:
        if icon_of(need) == "":
            continue
        var level := float(npc.needs[need]) / maxf(float(npc.definition["needs"][need].get("urgent", LOW)), 0.01)
        if level < share:
            share = level
            worst = need
    return worst


func icon_of(what: String) -> String:
    return str(_spec["thinks"].get(what, ""))


# --- what it is after ---------------------------------------------------------------------------

func _on_event(event: Dictionary) -> void:
    match str(event.get("event", "")):
        "decide":
            _began = npc.needs.duplicate()
            if event.get("reason", "") == "ran out":
                var need := str(event["chosen"]).get_file()
                pop(-1, icon_of(need))
            elif npc._chain.is_empty():          # (one on a plan thought of it when it made it)
                _after_option(str(event["chosen"]))
        "plan":
            _began = npc.needs.duplicate()
            _new_goal(_plan_thought(event))
        "done":
            _done()
        "fail":
            _failed()
        "replan":
            # Dropped for something more pressing isn't a failure; a step that can't be done any more is.
            if str(event.get("reason", "")).ends_with("isn't possible any more"):
                _plan_failed()
        "greet":
            asked()


## With no plan: what the option chosen gives; at a loose end, what they hope for.
func _after_option(id: String) -> void:
    var option: Dictionary = npc._option
    if option.is_empty() or str(option.get("id", "")) != id:
        return
    if option.has("activity"):
        _goal = {}
        _goal_key = ""
        var hope := _hope()
        if time >= _hope_at and not hope.is_empty() and _queue.is_empty():
            _hope_at = time + HOPE_EVERY
            _think(hope)
        return
    _new_goal(_about([option], option.get("advertises", {}), ""))


func _plan_thought(event: Dictionary) -> Dictionary:
    return _about(npc._chain.get("steps", []), event.get("fills", {}), str(npc._chain.get("intention", "")))


## What doing ``steps`` is for: the person it goes to, the goal of its life it serves, or the need
## it fills that is felt most (what is missing of it counts, not only how much it gives).
func _about(steps: Array, fills: Dictionary, intention: String) -> Dictionary:
    for option in steps:
        if option.has("person") and is_instance_valid(option["person"]):
            return {"icon": "person", "person": option["person"], "badge": icon_of("social"), "kind": "goal",
                "why": "see %s" % WorldLoader.npc_uid(option["person"])}
    if intention != "":
        var icon := _practice_icon(str(npc.definition["life"]["goals"][intention]["practice"]))
        if icon != "":
            return {"icon": icon, "kind": "goal", "why": intention}
    var best := ""
    var most := 0.0
    for need in fills:
        var level := float(npc.needs.get(need, 1.0))
        var felt := float(fills[need]) * GeogenPlanner.urgency(level)
        if level < float(npc.definition["needs"].get(need, {}).get("urgent", 0.0)):
            felt *= 4.0
        if icon_of(need) != "" and felt > most:
            most = felt
            best = need
    return {"icon": icon_of(best), "kind": "goal", "why": best} if best != "" else {}


## Shown when it isn't the one they had already.
func _new_goal(thought: Dictionary) -> void:
    var key := "%s/%s" % [thought.get("icon", ""), thought.get("why", "")]
    if thought.is_empty() or key == _goal_key:
        return
    _goal = thought
    _goal_key = key
    # The new goal takes the place of an older one or of a need; a chat's afterglow is seen out.
    _queue = _queue.filter(func(t): return t["kind"] == "chat")
    _think(thought.duplicate())
    # What presses while they are after something else comes straight behind it.
    var need := lowest()
    if need != "" and not icon_of(need) in [str(thought["icon"]), str(thought.get("badge", ""))]:
        _think({"icon": icon_of(need), "kind": "need", "why": need})


## What they hope for in this chapter of their life, from what the chapter says in data (the
## `hopes` line itself is words): the person it waits for them to know, the things it has them
## pursue, the first goal still open, or what it has made them like or need more.
func _hope() -> Dictionary:
    if not GeogenLife.has(npc):
        return {}
    var now := GeogenLife.chapter(npc)
    var why: String = "hopes: " + str(now.get("hopes", ""))
    for who in now.get("until", {}).get("knows", {}):
        var other := GeogenLife._person(npc, str(who))
        if other != null:
            return {"icon": "person", "person": other, "badge": "heart", "kind": "hope", "why": why}
    if not now.has("hopes"):
        return {}
    var tags: Array = (now.get("pursues", {}) as Dictionary).keys()
    tags.append_array((now.get("becomes", {}).get("preferences", {}) as Dictionary).keys())
    tags.append_array((now.get("becomes", {}).get("needs", {}) as Dictionary).keys())
    var icon := _first_icon(tags)
    var priority := 0.0
    var goals: Dictionary = npc.definition["life"].get("goals", {})
    for key in (goals if icon == "" else {}):
        if npc.life["goals"][key]["status"] != "complete" and float(goals[key]["priority"]) > priority:
            var found := _practice_icon(str(goals[key]["practice"]))
            if found != "":
                icon = found
                priority = float(goals[key]["priority"])
    return {"icon": icon, "badge": "heart", "kind": "hope", "why": why} if icon != "" else {}


func _practice_icon(practice: String) -> String:
    return _first_icon(npc.definition["life"]["practice"].get(practice, {}).get("from", []))


func _first_icon(whats: Array) -> String:
    for what in whats:
        if icon_of(str(what)) != "":
            return icon_of(str(what))
    return ""


static func _same(a: Dictionary, b: Dictionary) -> bool:
    return a.get("icon", "") == b.get("icon", "") and a.get("person") == b.get("person")


func _think(thought: Dictionary) -> void:
    _queue.append({"person": null, "badge": ""}.merged(thought, true))


# --- how it went --------------------------------------------------------------------------------

## A small plus or minus over its head, by what it is about.
func pop(sign_: int, icon: String) -> void:
    if icon == "":
        return
    pops.append({"sign": sign_, "icon": icon, "at": time})
    counts["plus" if sign_ > 0 else "minus"] += 1


func _done() -> void:
    if npc._option.has("person"):
        if not npc._option.get("interrupted", false):
            _chatted(npc._partner)
        else:
            _broken_off()
        return
    var best := ""
    var most := FILLED
    for need in npc.needs:
        var rose := float(npc.needs[need]) - float(_began.get(need, npc.needs[need]))
        if rose >= most and icon_of(need) != "":
            most = rose
            best = need
    pop(1, icon_of(best) if best != "" else "")


func _failed() -> void:
    if npc._option.has("person"):
        _broken_off()
    else:
        _plan_failed()


## Company that came to nothing: a chat that had begun was cut short, which is felt by both; one never
## got to (the way was blocked, they had gone) is only a plan that failed.
func _broken_off() -> void:
    if npc._fill > 0.0 and is_instance_valid(npc._partner):
        _failed_at = time
        _chatted(npc._partner, false)
    else:
        _plan_failed()


func _plan_failed() -> void:
    if time - _failed_at < 1.0:
        return
    _failed_at = time
    var about := str(_goal.get("icon", "idea"))
    pop(-1, str(_goal.get("badge", "")) if about == "person" else about)
    _goal_key = ""                          # (setting out on it again is news)


## A chat is over, for both of them. It went well unless it was cut short, or one of them was out of
## sorts: worn out or miserable, and poor company, as whoever is watching can see from how they stand.
## (Only what shows: they know each other better for it either way.)
func _chatted(other: GeogenNpc, whole := true) -> void:
    if not is_instance_valid(other):
        return
    var well := whole and not out_of_sorts() and (other.feelings == null or not other.feelings.out_of_sorts())
    felt_chat(other, well)
    if other.feelings != null:
        other.feelings.felt_chat(npc, well)


func felt_chat(other: GeogenNpc, well: bool) -> void:
    cheer = CHEER if well else -CHEER
    pop(1 if well else -1, "heart" if well else "heartbreak")
    _queue.clear()
    _think({"icon": "person", "person": other, "badge": "heart" if well else "heartbreak", "kind": "chat",
        "why": "a good chat" if well else "a chat that went badly"})
    babble(GRUNT, 0.35 if well else -0.35)


# --- the body -----------------------------------------------------------------------------------

func _gait_now() -> String:
    for g in _spec["gaits"]:
        var slack := GAIT_HOLD if g["name"] == gait else 0.0
        var below: Dictionary = g["below"]
        var above: Dictionary = g["above"]
        if below.keys().any(func(k): return _level(k) < float(below[k]) + slack) \
                or (not above.is_empty() and above.keys().all(func(k): return _level(k) > float(above[k]) - slack)):
            return str(g["name"])
    return ""


## Whether it goes about in a gait for when something is low.
func out_of_sorts() -> bool:
    return _spec["gaits"].any(func(g): return g["name"] == gait and not g["below"].is_empty())


func _level(what: String) -> float:
    return mood() if what == "mood" else float(npc.needs.get(what, 1.0))


# --- the voice ----------------------------------------------------------------------------------

## Two people together take turns; the one who came over keeps the time.
func _talk() -> void:
    var other := npc._partner
    if pitch <= 0.0 or not npc._option.has("person") or not is_instance_valid(other) or time < _talk_at \
            or npc.global_position.distance_to(other.global_position) > TALK_NEAR:
        return
    var who: GeogenFeelings = self if _my_turn or other.feelings == null else other.feelings
    _my_turn = not _my_turn
    var n := _rng.randi_range(SYLLABLES[0], SYLLABLES[1])
    who.babble(n, _rng.randf_range(-0.15, 0.25))
    _talk_at = time + n / maxf(who.pace, 1.0) + _rng.randf_range(TALK_GAP[0], TALK_GAP[1])


## Say ``n`` syllables, the pitch going up (or down) by ``rise`` of itself on the way.
func babble(n: int, rise: float) -> void:
    if pitch <= 0.0 or not _saying.is_empty():
        return
    var lift := lerpf(0.92, 1.08, mood())
    for i in n:
        var along := float(i) / maxi(n - 1, 1)
        _saying.append(pitch * lift * (1.0 + rise * along) * (1.0 + _rng.randf_range(-_tune, _tune)))


func talking() -> bool:
    return not _saying.is_empty()


func _speak() -> void:
    if _saying.is_empty() or time < _next_at:
        return
    if _player == null:
        _player = GeogenWorldEmitters.make_player(null, {"offset": [0, 0, 0], "volume_db": -6.0, "range": 45.0})
        _player.name = "Voice"
        npc.add_child(_player)
    _player.position = npc.to_local(npc.head_point())
    _player.stream = GeogenSound.syllable_stream(_mouth[_rng.randi() % _mouth.size()])
    _player.pitch_scale = clampf(_saying.pop_front() / GeogenSound.SYLLABLE_PITCH, 0.3, 3.0)
    _player.play()
    syllables += 1
    # The worn out drawl, the cheerful chatter.
    _next_at = time + 1.0 / (pace * lerpf(0.75, 1.2, mood()))


## The NPC report's `feeling`.
func report() -> Dictionary:
    var up := showing()
    var shown := {}
    if not up.is_empty():
        var person = up["person"]
        shown = {"icon": up["icon"], "badge": up["badge"], "kind": up["kind"], "why": up["why"],
            "person": WorldLoader.npc_uid(person) if is_instance_valid(person) else ""}
    return {"thought": shown, "waiting": maxi(_queue.size() - 1, 0), "goal": str(_goal.get("why", "")), "low": lowest(),
        "gait": gait, "mood": snappedf(mood(), 0.01), "cheer": snappedf(cheer, 0.01),
        "pops": pops.map(func(p): return {"sign": p["sign"], "icon": p["icon"]}), "counts": counts.duplicate(),
        "voice": {"pitch": snappedf(pitch, 0.1), "pace": snappedf(pace, 0.01)}, "syllables": syllables, "talking": talking()}
