class_name GeogenHudThoughts
extends Control
## HUD panel: what people feel, over their heads (geogen.115.7). A thought balloon with a picture of
## what they are after (someone they want to see: that person's face), pops that rise and fade when
## something has gone well (+) or badly (-), and a flicker of speech while they talk. It holds no
## feelings of its own: everything is read from each NPC's GeogenFeelings.
##
## Balloons are about the same size on screen however far the view is, and move up off one another.
## On foot, one behind a wall isn't drawn; while directing, the view is into roofless rooms, so all are.

const RADIUS := 0.042             ## of the window's height: a balloon seen from NEAR m
const NEAR := 9.0
const SCALE := [0.62, 1.15]       ## how small and how large distance makes one
const REACH_FOOT := 25.0          ## m further than this from a player on foot, nothing is drawn
const REACH_ABOVE := 140.0
const FADE := 0.25                ## s a balloon takes to come and go
const RAYS_EVERY := 0.25          ## s between looks at who is behind a wall
const LIFT := 0.32                ## m over the head's joint that a balloon's tail begins
const COLORS := {"back": Color(1, 1, 1, 0.96), "edge": Color(0.17, 0.18, 0.23), "need": Color(0.93, 0.3, 0.22),
    "chat": Color(0.91, 0.27, 0.42), "plus": Color(0.2, 0.68, 0.33), "minus": Color(0.86, 0.24, 0.2)}
const PORTRAIT := 160             ## px
const PORTRAIT_LAYER := 1 << 18   ## the render layer only a portrait's camera looks at (19)

var enabled := true
var _hud: GeogenHud
var _hidden := {}                 # npc instance id -> behind a wall at the last look
var _since_rays := 0.0
var _faces := {}                  # npc instance id -> Texture2D
var _studio: SubViewport = null
var _sitting := false             # a portrait is being taken
var _drawn: Array[Dictionary] = []   # what is up now: {npc, thought?, pop?, at: Vector2, r, alpha}


func _init() -> void:
    name = "thoughts"
    mouse_filter = Control.MOUSE_FILTER_IGNORE


func hud_attach(hud: GeogenHud) -> void:
    _hud = hud
    hud.world.world_loaded.connect(func(_aabb: AABB): _faces.clear())


func _directing() -> bool:
    var direct = _hud.panel("direct")
    return direct != null and direct.active


func _process(delta: float) -> void:
    visible = enabled and _hud.modal == null and not _hud.covered()
    if not visible:
        _drawn.clear()
        return
    _since_rays += delta
    if _since_rays >= RAYS_EVERY:
        _since_rays = 0.0
        set_physics_process(true)
    _place()
    queue_redraw()


## Who is behind a wall (in a physics frame: it casts rays).
func _physics_process(_delta: float) -> void:
    set_physics_process(false)
    _hidden.clear()
    var camera := get_viewport().get_camera_3d() if is_inside_tree() else null
    if camera == null or _directing():
        return
    var space := _hud.world.get_world_3d().direct_space_state
    for npc in _hud.world.npcs:
        if is_instance_valid(npc) and npc.feelings != null and _up(npc) \
                and camera.global_position.distance_to(npc.global_position) < REACH_FOOT:
            var query := PhysicsRayQueryParameters3D.create(camera.global_position, npc.head_point(), 1)
            _hidden[npc.get_instance_id()] = not space.intersect_ray(query).is_empty()


static func _up(npc: GeogenNpc) -> bool:
    return not npc.feelings.showing().is_empty() or not npc.feelings.pops.is_empty() or npc.feelings.talking()


# --- where they go ------------------------------------------------------------------------------

func _place() -> void:
    _drawn.clear()
    var camera := get_viewport().get_camera_3d() if is_inside_tree() else null
    if camera == null:
        return
    var view := get_viewport_rect().size
    var reach := REACH_ABOVE if _directing() or camera != _player_camera() else REACH_FOOT
    for npc in _hud.world.npcs:
        if not is_instance_valid(npc) or npc.feelings == null or npc.away or npc.absent or not _up(npc) \
                or _hidden.get(npc.get_instance_id(), false):
            continue
        var head: Vector3 = npc.head_point() + Vector3.UP * LIFT
        var distance := camera.global_position.distance_to(head)
        if camera.is_position_behind(head) or distance > reach:
            continue
        var r := RADIUS * view.y * clampf(sqrt(NEAR / maxf(distance, 0.1)), SCALE[0], SCALE[1])
        var foot := camera.unproject_position(head)
        if not Rect2(Vector2.ZERO, view).grow(r).has_point(foot):
            continue
        var entry := {"npc": npc, "foot": foot, "r": r, "distance": distance, "at": foot + Vector2(r * 0.55, -r * 1.75),
            "talking": npc.feelings.talking(), "thought": npc.feelings.showing(), "alpha": 1.0}
        if not entry["thought"].is_empty():
            var thought: Dictionary = entry["thought"]
            entry["alpha"] = clampf(minf(npc.feelings.time - thought["since"], thought["until"] - npc.feelings.time) / FADE, 0.0, 1.0)
            if is_instance_valid(thought["person"]):
                _want_face(thought["person"])
        _drawn.append(entry)
    # Nearest first, each later one moved up until it is clear of those before it.
    _drawn.sort_custom(func(a, b): return a["distance"] < b["distance"])
    for i in _drawn.size():
        if _drawn[i]["thought"].is_empty():
            continue
        for tries in 6:
            var clear := true
            for j in i:
                var gap: float = (_drawn[i]["r"] + _drawn[j]["r"]) * 1.05
                if not _drawn[j]["thought"].is_empty() and (_drawn[i]["at"] as Vector2).distance_to(_drawn[j]["at"]) < gap:
                    var across: float = absf(_drawn[i]["at"].x - _drawn[j]["at"].x)
                    _drawn[i]["at"].y = _drawn[j]["at"].y - sqrt(maxf(gap * gap - across * across, 0.0)) - 0.5
                    clear = false
            if clear:
                break
        _drawn[i]["at"].y = maxf(_drawn[i]["at"].y, _drawn[i]["r"] + 4.0)


func _player_camera() -> Camera3D:
    var who = _hud.player()
    return who.get("camera") if who != null else null


# --- drawing ------------------------------------------------------------------------------------

func _draw() -> void:
    for i in range(_drawn.size() - 1, -1, -1):       # the nearest over the rest
        var entry := _drawn[i]
        if not entry["thought"].is_empty():
            _draw_balloon(entry)
        elif entry["talking"]:
            _draw_speech(entry)
    for entry in _drawn:
        _draw_pops(entry)


func _draw_balloon(entry: Dictionary) -> void:
    var thought: Dictionary = entry["thought"]
    var at: Vector2 = entry["at"]
    var r: float = entry["r"]
    var alpha: float = entry["alpha"]
    var edge := Color(COLORS.get(thought["kind"], COLORS["edge"]), alpha)
    var back := Color(COLORS["back"], COLORS["back"].a * alpha)
    var line := maxf(r * 0.07, 1.5)
    # The tail: smaller and smaller puffs down to the head.
    var from: Vector2 = entry["foot"]
    var way := at + (from - at).normalized() * r
    for puff in [[0.35, 0.17], [0.85, 0.1]]:
        var p: Vector2 = way.lerp(from, puff[0])
        draw_circle(p, r * puff[1] + line, edge, true, -1.0, true)
        draw_circle(p, r * puff[1], back, true, -1.0, true)
    # The cloud: lumps round a disc, all their edges first and then all their insides.
    for pass_ in 2:
        var grow := line if pass_ == 0 else 0.0
        var color := edge if pass_ == 0 else Color(back, alpha)
        for k in 8:
            draw_circle(at + Vector2.from_angle(TAU * (k + 0.5) / 8.0) * r * 0.68, r * 0.36 + grow, color, true, -1.0, true)
        draw_circle(at, r * 0.8, color, true, -1.0, true)
    var tint := Color(1, 1, 1, alpha)
    var face = _faces.get(thought["person"].get_instance_id()) if is_instance_valid(thought["person"]) else null
    if face is Texture2D:
        _draw_disc(at, r * 0.76, face, alpha)
        draw_arc(at, r * 0.76, 0.0, TAU, 40, Color(COLORS["edge"], alpha), line * 0.8, true)
    else:
        _draw_icon(at, r * 0.62, str(thought["icon"]), tint)
    if str(thought["badge"]) != "":
        var corner := at + Vector2(r * 0.72, r * 0.62)
        draw_circle(corner, r * 0.42 + line * 0.8, edge, true, -1.0, true)
        draw_circle(corner, r * 0.42, Color(1, 1, 1, alpha), true, -1.0, true)
        _draw_icon(corner, r * 0.29, str(thought["badge"]), tint)


func _draw_icon(at: Vector2, half: float, icon: String, tint: Color) -> void:
    draw_texture_rect(GeogenThoughtIcons.texture(icon), Rect2(at - Vector2(half, half), Vector2(half, half) * 2.0), false, tint)


func _draw_disc(at: Vector2, r: float, texture: Texture2D, alpha: float) -> void:
    var points := PackedVector2Array()
    var uvs := PackedVector2Array()
    for k in 40:
        var d := Vector2.from_angle(TAU * k / 40.0)
        points.append(at + d * r)
        uvs.append(Vector2(0.5, 0.5) + d * 0.5)
    draw_colored_polygon(points, Color(1, 1, 1, alpha), uvs, texture)


## Someone saying something, by picture: a speech balloon whose dots jump as the syllables come.
func _draw_speech(entry: Dictionary) -> void:
    var r: float = entry["r"] * 0.62
    var at: Vector2 = entry["foot"] + Vector2(r * 0.6, -r * 1.3)
    var line := maxf(r * 0.1, 1.5)
    var tail := PackedVector2Array([at + Vector2(-r * 0.6, r * 0.25), at + Vector2(-r * 0.05, r * 0.6), entry["foot"]])
    draw_polyline(PackedVector2Array([tail[0], tail[2], tail[1]]), COLORS["edge"], line * 2.0, true)
    for pass_ in 2:
        var grow := line if pass_ == 0 else 0.0
        var color: Color = COLORS["edge"] if pass_ == 0 else Color.WHITE
        draw_circle(at + Vector2(-r * 0.45, 0), r * 0.62 + grow, color, true, -1.0, true)
        draw_circle(at + Vector2(r * 0.45, 0), r * 0.62 + grow, color, true, -1.0, true)
        draw_rect(Rect2(at - Vector2(r * 0.45, r * 0.62 + grow), Vector2(r * 0.9, (r * 0.62 + grow) * 2.0)), color)
    draw_colored_polygon(tail, Color.WHITE)
    for k in 3:
        var hop: float = maxf(sin(entry["npc"].feelings.time * TAU * entry["npc"].feelings.pace * 0.5 - k * 1.1), 0.0)
        draw_circle(at + Vector2((k - 1) * r * 0.48, -hop * r * 0.28), r * 0.15, COLORS["edge"], true, -1.0, true)


func _draw_pops(entry: Dictionary) -> void:
    var r: float = entry["r"] * 0.5
    for i in entry["npc"].feelings.pops.size():
        var one: Dictionary = entry["npc"].feelings.pops[i]
        var t := clampf((entry["npc"].feelings.time - one["at"]) / GeogenFeelings.POP, 0.0, 1.0)
        var alpha := clampf((1.0 - t) * 3.0, 0.0, 1.0)
        var size_ := r * minf(1.0, 0.4 + t * 8.0)
        var at: Vector2 = entry["foot"] + Vector2(-entry["r"] * 1.5 - i * r * 2.6, -t * entry["r"] * 1.8)
        var color := Color(COLORS["plus" if one["sign"] > 0 else "minus"], alpha)
        var white := Color(1, 1, 1, alpha)
        draw_circle(at, size_ * 1.12, white, true, -1.0, true)
        draw_circle(at, size_, color, true, -1.0, true)
        draw_line(at - Vector2(size_ * 0.55, 0), at + Vector2(size_ * 0.55, 0), white, size_ * 0.3)
        if one["sign"] > 0:
            draw_line(at - Vector2(0, size_ * 0.55), at + Vector2(0, size_ * 0.55), white, size_ * 0.3)
        var beside := at + Vector2(-size_ * 1.75, 0)
        draw_circle(beside, size_ * 0.95, white, true, -1.0, true)
        _draw_icon(beside, size_ * 0.68, str(one["icon"]), white)


# --- portraits ----------------------------------------------------------------------------------

## Someone's face is wanted: take it once, one at a time, while they are up (never of a sleeper).
func _want_face(who: GeogenNpc) -> void:
    if _sitting or _faces.has(who.get_instance_id()) or DisplayServer.get_name() == "headless" \
            or who._skeleton == null or not who._pose in ["stand", "sit"]:
        return
    _sitting = true
    _take_face(who)


func _take_face(who: GeogenNpc) -> void:
    if _studio == null:
        _studio = SubViewport.new()
        _studio.size = Vector2i(PORTRAIT, PORTRAIT)
        _studio.render_target_update_mode = SubViewport.UPDATE_DISABLED
        _studio.msaa_3d = Viewport.MSAA_4X
        var eye := Camera3D.new()
        eye.fov = 24.0
        eye.cull_mask = PORTRAIT_LAYER
        var light := Environment.new()           # the same light on everyone, whatever room or hour
        light.background_mode = Environment.BG_COLOR
        light.background_color = Color(0.72, 0.85, 0.93)
        light.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
        light.ambient_light_color = Color.WHITE
        light.ambient_light_energy = 0.9
        eye.environment = light
        _studio.add_child(eye)
        add_child(_studio)
    _studio.world_3d = _hud.world.get_world_3d()
    var parts := who.body.find_children("*", "VisualInstance3D", true, false)
    for part: VisualInstance3D in parts:
        part.layers |= PORTRAIT_LAYER
    var camera := _studio.get_child(0) as Camera3D
    var bone := who._skeleton.find_bone("Head")
    var head: Transform3D = who._skeleton.global_transform * who._skeleton.get_bone_global_pose(bone)
    var middle := head.origin + Vector3.UP * 0.09
    var ahead := Basis(Vector3.UP, who._yaw() + 0.35) * Vector3.BACK     # a little from one side
    camera.look_at_from_position(middle + ahead * 0.95, middle)
    camera.make_current()
    _studio.render_target_update_mode = SubViewport.UPDATE_ONCE
    await RenderingServer.frame_post_draw
    await RenderingServer.frame_post_draw
    var image := _studio.get_texture().get_image()
    if is_instance_valid(who):
        if image != null and not image.is_empty():
            image.generate_mipmaps()
            _faces[who.get_instance_id()] = ImageTexture.create_from_image(image)
        for part in parts:
            if is_instance_valid(part):
                part.layers &= ~PORTRAIT_LAYER
    _sitting = false


## What is displayed: {visible, enabled, balloons: [{npc, icon, badge, kind, person, screen, radius,
## portrait}], pops: [{npc, sign, icon}], talking: [npc]}.
func hud_report() -> Dictionary:
    var out := {"visible": visible and enabled, "enabled": enabled, "balloons": [], "pops": [], "talking": []}
    if out["visible"]:
        _place()
    else:
        _drawn.clear()
    for entry in _drawn:
        var npc: GeogenNpc = entry["npc"]
        var thought: Dictionary = entry["thought"]
        if not thought.is_empty():
            var person = thought["person"]
            out["balloons"].append({"npc": String(npc.name), "icon": thought["icon"], "badge": thought["badge"],
                "kind": thought["kind"], "person": WorldLoader.npc_uid(person) if is_instance_valid(person) else "",
                "screen": [entry["at"].x, entry["at"].y], "radius": entry["r"],
                "portrait": is_instance_valid(person) and _faces.has(person.get_instance_id())})
        for one in npc.feelings.pops:
            out["pops"].append({"npc": String(npc.name), "sign": one["sign"], "icon": one["icon"]})
        if entry["talking"]:
            out["talking"].append(String(npc.name))
    return out
