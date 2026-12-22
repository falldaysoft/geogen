# Scenes

Composed scenes: view one with `python -m geogen.main -s NAME`, nest one with `scene: <file>`. `--inspect` prints the resolved tree.

| Scene | What it is | Runtime |
| --- | --- | --- |
| [hotel](#hotel) | The hotel (hotel_building.yaml) with its staff: a receptionist works the front desk and takes breaks on the lobby seating. | test |
| [vending_machine](#vending_machine) | A vending machine to play with. |  |
| [archetype_gallery](#archetype_gallery) | Character archetypes (assets/characters/archetypes/): one row per archetype, eight seeded people each (a path scatter draws a seed per copy). |  |
| [bedtime](#bedtime) | A hotel guest goes to bed at 23:00 and sleeps there until 07:00. |  |
| [bird_test](#bird_test) | Birds on a lawn: the test scene for flying and perching (geogen.100.5). |  |
| [cat_test](#cat_test) | A cat in a room: the test scene for four-legged bodies (geogen.100). |  |
| [city](#city) | The busy city showcase: a 5 x 4 grid with avenues through the middle, the hotel, an apartment block and an office tower as landmarks, two parks, shops along the avenues and houses on the side streets. | showcase |
| [clothing_fit](#clothing_fit) | Clothing-fit stress test: the exaggerated `hourglass` body (big bust, wide hips, narrow waist) in every outfit. |  |
| [cottage](#cottage) | Brick cottage: house shell with a front door and windows on every side. | showcase |
| [crop_test](#crop_test) | Review scene for the crop generator: wheat, carrots and pumpkins (rows, back to front) at growth 0.15, 0.5, 0.8 and 1 (left to right). | test |
| [crossroads](#crossroads) | A small street grid for traffic: 2 x 2 blocks (parks, no buildings) with an avenue, parked cars, moving traffic and a few pedestrians. | test |
| [crowd_test](#crowd_test) | Crowd budget test (geogen.11.5.17): the crossroads grid with 50 pedestrians (npcs/pedestrian.yaml, townsfolk bodies) and its traffic. |  |
| [dining_set](#dining_set) | Dining set: table with 4 chairs. | test |
| [emitter_yard](#emitter_yard) | Review scene for emitters (geogen/emitters.py), one of each kind round a small yard. | test |
| [farm](#farm) | A small farm: a fenced field of eight plots, a seed machine and a produce counter on the yard, and a shed to sleep in. | showcase |
| [flow_test](#flow_test) | Spawned items (geogen.flows) at their simplest: a spawner drops parcels on a belt, which hands them to a second belt at right angles, whose end takes them in; a second spawner sends rovers driving round a gravel lane to a sink of their own; a raid gate sends two waves of raiders (6 hp) down a lane past a turret. | test |
| [hotel_floor_furnished](#hotel_floor_furnished) | A generated hotel guest floor with every room furnished from its archetype. |  |
| [hotel_room](#hotel_room) | Furnished hotel suite (hand-placed; the furnishing solver, geogen-3cc.6, will do this from room archetypes). | test |
| [hotel_room_auto](#hotel_room_auto) | The hotel suite furnished automatically from its rooms' archetypes (assets/room_types/*.yaml); compare scenes/hotel_room.yaml (by hand). | test |
| [hotel_showcase](#hotel_showcase) | The showcase hotel (assets/hotel.yaml: lobby, three furnished guest floors, stairs and a working lift, a receptionist at the desk) on a short street: a paved forecourt with lamps, benches and planters, taxis waiting at the kerb, guests upstairs, people strolling past, and a travel door back to the hub. | showcase |
| [house_plot](#house_plot) | House plot - a yard with a house. |  |
| [household_microwave](#household_microwave) | scenes/household_test.yaml with a counter and a microwave on it: the same hungry person plans fridge > microwave > table here, because it is quicker than the range. |  |
| [household_pair](#household_pair) | Two people who live together and a sofa: the test scene for company (geogen.101.6). |  |
| [household_play](#household_play) | scenes/household_pair.yaml played by directing its people (geogen.101.10): `play:` says there is no walking player. |  |
| [household_test](#household_test) | One hungry person and a kitchen: the test scene for plans (the dollhouse, geogen.101). |  |
| [hub](#hub) | The hub: a round plaza with one labelled portal per showcase scene, spread evenly round the far (-Z) side, 11 m out (angles from -Z: +-84, 15.3 degrees apart, for twelve portals; re-space them when a showcase is added). | showcase |
| [humanoid_lineup](#humanoid_lineup) | Humanoid bodies for review: feminine, neutral and masculine presets next to a chair and a door for scale. | test |
| [humanoid_walk](#humanoid_walk) | One feminine humanoid for clip review. |  |
| [island](#island) | The island showcase: a small island in the sea. | showcase |
| [kitchen_work](#kitchen_work) | Marco cooks at a range and chops at a prep counter. |  |
| [level_crossing](#level_crossing) | A railway crossing a road: a two-lane road (a route), a line with two stations, barriers where they cross, traffic on the road and a commuter train. | test |
| [lighthouse_keepers](#lighthouse_keepers) | NPCs on a spiral stair (test). |  |
| [main_street](#main_street) | The main street showcase: one lively high street (the east-west avenue of a small 3 x 2 grid). | showcase |
| [mechanism_test](#mechanism_test) | Mechanisms on a lawn: a gate to push through, a seesaw with a pumpkin on one end, a chain with a lantern, a lift to ride and a windmill turning. | test |
| [motion_gallery](#motion_gallery) | The motion gallery (geogen.103.18): a row of people of different builds and ages on a stage, facing +Z toward the default camera, for the runtime's motion gallery panel (hud_motion_gallery.gd,. | showcase |
| [motion_test](#motion_test) | Motions in the runtime (geogen.103.12): two people on rugs for motion files (assets/motions/) run by the runtime's motion rig: `motion.start` through the control API, or `--motion` at launch. | test |
| [park](#park) | The park showcase: a railed park entered by a gate at the south end. | showcase |
| [people_expressions](#people_expressions) | The same two people wearing every expression (body.looks in characters/humanoid.yaml), to compare them. |  |
| [people_faces](#people_faces) | Faces to look at closely: features, make-up, ages and expressions (docs/make_people_shot.py shoots the poses; this is for the heads). |  |
| [people_gallery](#people_gallery) | A row of humanoid variants for review: body types stacked on the gender presets (params: {preset: [feminine, curvy]}), proportions, hair styles and colours, skin tones and outfits. |  |
| [people_poses](#people_poses) | People being themselves: a build, an outfit and an expression each, for looking at together. |  |
| [people_sizes](#people_sizes) | One woman at every bust size, then the largest in each cut of top and dress: how clothes take the extremes. |  |
| [plot_test](#plot_test) | Review scene for the farm plot: in front, an empty plot to plant by dropping a packet of seeds on it, and a seed machine (free) to get one from; behind, plots showing every stage (wheat, carrots and pumpkins by row; planted, sprouting and grown by column). | test |
| [portraits](#portraits) | Heads for face review: presets, ages, skin tones, eye colours and every common hair style side by side, close enough to frame together. |  |
| [quest_yard](#quest_yard) | A plaza for trying quests and the quest HUD (docs/quests.md). | showcase |
| [rail_loop_test](#rail_loop_test) | Test scene for city exits and a loop railway: a 2 x 2 grid whose avenues run on out of town across a railway looping round it (four level crossings), two stations on the straights and two trains. | test |
| [restaurant](#restaurant) | The restaurant showcase: assets/restaurant_building.yaml on a street corner. | showcase |
| [room_with_furniture](#room_with_furniture) | Room with furniture - demonstrates nested scene composition. |  |
| [seated_fit](#seated_fit) | Seats for clothing/pose fit review: an armchair, a dining chair and a sofa in a row (clipping QA, geogen/clipping.py). |  |
| [street](#street) | Street scene - hierarchical composition. |  |
| [street_side](#street_side) | One side of a street - sidewalk with house plots behind it. |  |
| [terrain_test](#terrain_test) | Terrain review: an island with palms kept to gentle ground above the beach, rocks on the steep slopes and a flattened pad for a building. |  |
| [town](#town) | A small town district: a 3 x 2 street grid with a commercial avenue down the middle (shop rows with flats above, the odd office), a hotel and an apartment block as landmarks, a park, and houses on the side streets. | showcase |
| [traffic_scale](#traffic_scale) | 150 vehicles on a grid. |  |
| [trees](#trees) | Tree demo scene. |  |
| [vehicle_lineup](#vehicle_lineup) | Vehicles for review: the car presets in a few paints, a van and a bus. |  |
| [wants_places](#wants_places) | A room of places with different qualities, for what wants weigh in a place. |  |
| [wants_test](#wants_test) | A resident in one room with things to carry: the test scene for wants (geogen.97). |  |
| [christmas_eve](#christmas_eve) | Christmas Eve at a small house (geogen.110). | showcase |
| [christmas_test](#christmas_test) | Two people, a tree to bring in and a box of ornaments: the test scene for working together (geogen.110). | test |
| [group_test](#group_test) | Groups (geogen.87.3) at their simplest: two groups of three park visitors on a paved square with benches round it and two picnic tables. |  |
| [state_test](#state_test) | Review scene for state, events and conditions (docs/rules.md): every piece of the rules layer in one small yard. | test |
| [wants_house](#wants_house) | A house-proud person in a two-room flat: wants about the state of things. |  |

## hotel

`scene: hotel.yaml` · [source](../../assets/hotel.yaml)

The hotel (hotel_building.yaml) with its staff: a receptionist works the
front desk and takes breaks on the lobby seating. Scenes place it whole
(`scene: hotel.yaml`), so wherever the hotel stands it is staffed; its
rooms are hotel/building/<room>, the receptionist hotel/receptionist.

**Places**: `building: {asset: hotel_building.yaml}`; `receptionist: {npc: npcs/hotel_staff.yaml}`

**Slots**: front_desk

## vending_machine

`scene: vending_machine.yaml` · [source](../../assets/vending_machine.yaml)

A vending machine to play with. Press A-D on its column and that slot's product drops
into the tray at the bottom, a physics prop to pick up (E), carry off and put down
anywhere. Every press gives another (up to 40 of each in the world); one waits while
the last of its kind is still where it appears. Origin: on the ground under the machine;
it faces +Z.

What it sells is params, a slot at a time (a at the top): `<slot>` is the item
(items/<id>.yaml; "" leaves the slot empty: sold out), with the cabinet's `<slot>_label`,
`<slot>_price` (gold, from the buyer's purse: actor.gold; 0 is free), `<slot>_stock`
(the shelf's shape: can, bag, bar, packet) and `<slot>_tint`; plus `colour` and `title`.
The defaults are drinks and snacks for free (Cola, Lemonade, Crisps, Chocolate bar),
placed by the quest yard and outside the restaurant; the farm's seed machine is one
selling seed packets.

| Param | Default | Notes |
| --- | --- | --- |
| `colour` | `car_red` |  |
| `title` | `DRINKS & SNACKS` |  |
| `a` | `cola` |  |
| `a_label` | `Cola` |  |
| `a_price` | `0` |  |
| `a_stock` | `can` |  |
| `a_tint` | `car_red` |  |
| `b` | `lemonade` |  |
| `b_label` | `Lemonade` |  |
| `b_price` | `0` |  |
| `b_stock` | `can` |  |
| `b_tint` | `taxi_yellow` |  |
| `c` | `crisps` |  |
| `c_label` | `Crisps` |  |
| `c_price` | `0` |  |
| `c_stock` | `bag` |  |
| `c_tint` | `car_blue` |  |
| `d` | `chocolate_bar` |  |
| `d_label` | `Chocolate bar` |  |
| `d_price` | `0` |  |
| `d_stock` | `bar` |  |
| `d_tint` | `maroon` |  |

**Places**: `cabinet: {asset: vending_cabinet.yaml}`; `chute_a: {asset: vend_chute.yaml}`; `chute_b: {asset: vend_chute.yaml}`; `chute_c: {asset: vend_chute.yaml}`; `chute_d: {asset: vend_chute.yaml}`

## archetype_gallery

`scene: scenes/archetype_gallery.yaml` · [source](../../assets/scenes/archetype_gallery.yaml)

Character archetypes (assets/characters/archetypes/): one row per archetype,
eight seeded people each (a path scatter draws a seed per copy). Faces +Z.

**Places**: `young_woman: {archetype: characters/archetypes/young_woman.yaml}`; `young_man: {archetype: characters/archetypes/young_man.yaml}`; `older_woman: {archetype: characters/archetypes/older_woman.yaml}`; `older_man: {archetype: characters/archetypes/older_man.yaml}`; `office_worker: {archetype: characters/archetypes/office_worker.yaml}`; `hotel_staff: {archetype: characters/archetypes/hotel_staff.yaml}`

## bedtime

`scene: scenes/bedtime.yaml` · [source](../../assets/scenes/bedtime.yaml)

A hotel guest goes to bed at 23:00 and sleeps there until 07:00.

The test scene for a routine block that keeps an NPC to its bed and holds it
there (npcs/hotel_guest.yaml's night block: only: [bed], hold: true). Run it
from 22:58 with a short day to watch the guest turn in and get up again.

**Places**: `room: {scene: scenes/hotel_room.yaml}`; `guest: {npc: npcs/hotel_guest.yaml}`

**Spawns**: start

## bird_test

`scene: scenes/bird_test.yaml` · [source](../../assets/scenes/bird_test.yaml)

Birds on a lawn: the test scene for flying and perching (geogen.100.5).

Sparrows (npcs/sparrow.yaml) hop about the grass pecking, fly up to the
benches' backs and sit there a while, and fly across when somewhere is too far
to hop. Their body and clips are characters/sparrow.yaml.

**Places**: `ground_plane: {asset: ground.yaml}`; `bench_w: {asset: bench.yaml}`; `bench_e: {asset: bench.yaml}`; `maple: {asset: maple_tree.yaml}`; `birds: {npc: npcs/sparrow.yaml}`

**Slots**: bench_e, bench_w, ground, maple

**Spawns**: start

## cat_test

`scene: scenes/cat_test.yaml` · [source](../../assets/scenes/cat_test.yaml)

A cat in a room: the test scene for four-legged bodies (geogen.100).

Two cats (npcs/cat.yaml; Smokey is people/smokey.yaml, smaller and grey) wander
the room and stand about, nap on the sofa (jumping up to it) and carry a
toy mouse about in their mouths, and climb the cat tree's post to nap on its
top. Their body, walk and idle are all declared in
characters/cat.yaml.

**Places**: `room: {asset: room.yaml}`; `sofa: {asset: sofa.yaml}`; `cat: {npc: npcs/cat.yaml}`; `smokey: {character: people/smokey.yaml}`; `cat_tree: {asset: cat_tree.yaml}`; `toy: {asset: toy_mouse.yaml}`

**Spawns**: start

## city

`scene: scenes/city.yaml` · [source](../../assets/scenes/city.yaml)

The busy city showcase: a 5 x 4 grid with avenues through the middle, the
hotel, an apartment block and an office tower as landmarks, two parks,
shops along the avenues and houses on the side streets. The avenues run on
out of town (city exits) and cross a railway that loops round the whole
district, with two stations and two trains on the timetable. Dense traffic
with signals, parked cars and a crowd on the pavements. Streamed export.

**Places**: `hub_portal: {asset: portal.yaml}`; `commuter_a: {train: trains/commuter.yaml}`; `commuter_b: {train: trains/commuter.yaml}`; `traffic: {traffic: traffic/town.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Slots**: hub_portal

**Spawns**: from_hub, start

**Features**: city, railways

## clothing_fit

`scene: scenes/clothing_fit.yaml` · [source](../../assets/scenes/clothing_fit.yaml)

Clothing-fit stress test: the exaggerated `hourglass` body (big bust, wide
hips, narrow waist) in every outfit. Review with

```yaml
python -m geogen.main -s clothing_fit -r out.png --views front,iso --zoom 3.2
```

**Places**: `nude: {asset: characters/humanoid.yaml}`; `casual: {asset: characters/humanoid.yaml}`; `jeans_tee: {asset: characters/humanoid.yaml}`; `dress: {asset: characters/humanoid.yaml}`; `skirt_sweater: {asset: characters/humanoid.yaml}`; `shorts_tee: {asset: characters/humanoid.yaml}`; `casual_f: {asset: characters/humanoid.yaml}`

**Slots**: s0, s1, s2, s3, s4, s5, s6

## cottage

`scene: scenes/cottage.yaml` · [source](../../assets/scenes/cottage.yaml)

Brick cottage: house shell with a front door and windows on every side.
Each window/door cuts its own opening into the wall it is placed on.

| Param | Default | Notes |
| --- | --- | --- |
| `hub_portal` | `1` | the portal back to the hub (0 where the cottage is part of something bigger) |
| `gallery` | `1` | the people gallery on the front lawn (0 for a plain cottage) |
| `resident_quest` | `0` | the resident holds "lights out" from the start and does it (an NPC quest) |
| `quest` | `1` | the resident's "lights out" quest (0 where the cottage is part of something bigger) |
| `lived_in` | `1` | a bathroom, a kitchen, two bedrooms in 4 m more of house on the east side, and two |

**Places**: `house: {asset: house_peaked.yaml}`; `door: {asset: door.yaml}`; `window_front_left: {asset: window.yaml}`; `window_front_right: {asset: window.yaml}`; `window_front_bedroom: {asset: window.yaml}`; `window_left: {asset: window.yaml}`; `window_right: {asset: window.yaml}`; `window_right_back: {asset: window.yaml}`; `window_back_left: {asset: window.yaml}`; `window_back_right: {asset: window.yaml}`; `dining: {scene: scenes/dining_set.yaml}`; `bookshelf: {asset: bookshelf.yaml}`; `book_1: {asset: book.yaml}`; `book_2: {asset: book.yaml}`; `book_3: {asset: book.yaml}`; `book_4: {asset: book.yaml}`; `book_5: {asset: book.yaml}`; `book_6: {asset: book.yaml}`; `armchair: {asset: armchair.yaml}`; `bath_wall_west: {asset: partition_wall.yaml}`; `bath_wall_south: {asset: partition_wall.yaml}`; `bath_door: {asset: door.yaml}`; `shower: {asset: shower.yaml}`; `toilet: {asset: toilet.yaml}`; `washstand: {asset: vanity.yaml}`; `fridge: {asset: fridge.yaml}`; `sink: {asset: kitchen_sink.yaml}`; `range: {asset: kitchen_range.yaml}`; `bed_wall: {asset: partition_wall.yaml}`; `bed_divider: {asset: partition_wall.yaml}`; `bedroom_door_a: {asset: door.yaml}`; `bedroom_door_b: {asset: door.yaml}`; `bed_a: {asset: bed.yaml}`; `bed_b: {asset: bed.yaml}`; `nightstand_a: {asset: nightstand.yaml}`; `bedroom_light_a: {asset: ceiling_light.yaml}`; `bedroom_light_b: {asset: ceiling_light.yaml}`; `dining_light: {asset: ceiling_light.yaml}`; `sitting_light: {asset: ceiling_light.yaml}`; `reading_lamp: {asset: floor_lamp.yaml}`; `dining_switch: {asset: light_switch.yaml}`; `sitting_switch: {asset: light_switch.yaml}`; `lamp_switch: {asset: light_switch.yaml}`; `ana: {character: people/ana.yaml}`; `bea: {character: people/bea.yaml}`; `resident: {npc: npcs/resident.yaml}`; `gallery: {scene: scenes/people_gallery.yaml}`; `hub_portal: {asset: portal.yaml}`

**Slots**: house, lawn, west_lawn

**Spawns**: from_hub, front_path

## crop_test

`scene: scenes/crop_test.yaml` · [source](../../assets/scenes/crop_test.yaml)

Review scene for the crop generator: wheat, carrots and pumpkins (rows, back to front)
at growth 0.15, 0.5, 0.8 and 1 (left to right).

**Places**: `wheat_1: {asset: crop_patch.yaml}`; `wheat_2: {asset: crop_patch.yaml}`; `wheat_3: {asset: crop_patch.yaml}`; `wheat_4: {asset: crop_patch.yaml}`; `carrot_1: {asset: crop_patch.yaml}`; `carrot_2: {asset: crop_patch.yaml}`; `carrot_3: {asset: crop_patch.yaml}`; `carrot_4: {asset: crop_patch.yaml}`; `pumpkin_1: {asset: crop_patch.yaml}`; `pumpkin_2: {asset: crop_patch.yaml}`; `pumpkin_3: {asset: crop_patch.yaml}`; `pumpkin_4: {asset: crop_patch.yaml}`

**Slots**: carrot_1, carrot_2, carrot_3, carrot_4, pumpkin_1, pumpkin_2, pumpkin_3, pumpkin_4, wheat_1, wheat_2, wheat_3, wheat_4

## crossroads

`scene: scenes/crossroads.yaml` · [source](../../assets/scenes/crossroads.yaml)

A small street grid for traffic: 2 x 2 blocks (parks, no buildings) with an
avenue, parked cars, moving traffic and a few pedestrians. The traffic is
assets/traffic/town.yaml, the pedestrians npcs/pedestrian.yaml. Used by the
traffic runtime tests (tests/test_traffic_runtime.py); quick to export.

**Places**: `traffic: {traffic: traffic/town.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Spawns**: start

**Features**: city

## crowd_test

`scene: scenes/crowd_test.yaml` · [source](../../assets/scenes/crowd_test.yaml)

Crowd budget test (geogen.11.5.17): the crossroads grid with 50 pedestrians
(npcs/pedestrian.yaml, townsfolk bodies) and its traffic. Measure with the Godot
runtime's --simulate (and --npc-limit=N for the curve); see "Crowd budget" in
runtime/godot/README.md.

**Places**: `traffic: {traffic: traffic/town.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Spawns**: start

**Features**: city

## dining_set

`scene: scenes/dining_set.yaml` · [source](../../assets/scenes/dining_set.yaml)

Dining set: table with 4 chairs
Chairs are attached at the table's seat attachment points
This scene can be placed into larger scenes (rooms, houses)

**Places**: `table: {asset: table.yaml}`; `chairs: {asset: chair.yaml}`

## emitter_yard

`scene: scenes/emitter_yard.yaml` · [source](../../assets/scenes/emitter_yard.yaml)

Review scene for emitters (geogen/emitters.py), one of each kind round a small yard.
The fountain's water, the chimney's smoke, the steam vent
(E on its wheel shuts it off: `bind` on the part's `running`) and a rain shower.
In the runtime catalogue's test group.

**Places**: `ground: {asset: plaza.yaml}`; `fountain: {asset: pond.yaml}`; `chimney: {asset: chimney_stack.yaml}`; `vent: {asset: steam_vent.yaml}`; `rain: {asset: rain_cloud.yaml}`

**Slots**: chimney, fountain, rain, vent

**Spawns**: start

## farm

`scene: scenes/farm.yaml` · [source](../../assets/scenes/farm.yaml)

A small farm: a fenced field of eight plots, a seed machine and a produce counter on the
yard, and a shed to sleep in. Buy a packet of seeds (gold, from the machine), carry it to
a plot and drop it on the soil to plant it; the crop grows on the game clock, a stage
every six hours, and keeps growing while you are away. Sleep in the shed to skip to the
morning, harvest the grown plot (E) and sell the crop at the counter. The HUD shows your
gold and the time; the "First harvest" quest walks through it once.

**Places**: `ground: {asset: ground.yaml}`; `field: {asset: farm_field.yaml}`; `plot_1: {asset: farm_plot.yaml}`; `plot_2: {asset: farm_plot.yaml}`; `plot_3: {asset: farm_plot.yaml}`; `plot_4: {asset: farm_plot.yaml}`; `plot_5: {asset: farm_plot.yaml}`; `plot_6: {asset: farm_plot.yaml}`; `plot_7: {asset: farm_plot.yaml}`; `plot_8: {asset: farm_plot.yaml}`; `seeds: {scene: vending_machine.yaml}`; `counter: {asset: produce_counter.yaml}`; `shed: {asset: farm_shed.yaml}`; `hub_portal: {asset: portal.yaml}`; `tree_1: {asset: maple_tree.yaml}`; `tree_2: {asset: maple_tree.yaml}`; `tree_3: {asset: pine_tree.yaml}`; `tree_4: {asset: maple_tree.yaml}`

**Slots**: counter, field, hub_portal, plot_1, plot_2, plot_3, plot_4, plot_5, plot_6, plot_7, plot_8, seeds, shed, tree_1, tree_2, tree_3, tree_4

**Spawns**: from_hub

## flow_test

`scene: scenes/flow_test.yaml` · [source](../../assets/scenes/flow_test.yaml)

Spawned items (geogen.flows) at their simplest: a spawner drops parcels on a belt, which
hands them to a second belt at right angles, whose end takes them in; a second spawner
sends rovers driving round a gravel lane to a sink of their own; a raid gate sends two
waves of raiders (6 hp) down a lane past a turret. The yard's HUD counts it all. Review: -s flow_test -r out.png; runtime: godot ... -- --scene flow_test.

**Places**: `ground: {asset: ground.yaml}`; `parcels: {asset: spawner.yaml}`; `belt_a: {asset: conveyor.yaml}`; `belt_b: {asset: conveyor.yaml}`; `garage: {asset: spawner.yaml}`; `raid_gate: {asset: spawner.yaml}`; `turret: {asset: turret.yaml}`

**Slots**: belt_a, belt_b, garage, parcels, raid, turret

**Spawns**: start

## hotel_floor_furnished

`scene: scenes/hotel_floor_furnished.yaml` · [source](../../assets/scenes/hotel_floor_furnished.yaml)

A generated hotel guest floor with every room furnished from its archetype.

**Places**: `floor: {asset: hotel_floor.yaml}`

**Spawns**: lift

## hotel_room

`scene: scenes/hotel_room.yaml` · [source](../../assets/scenes/hotel_room.yaml)

Furnished hotel suite (hand-placed; the furnishing solver, geogen-3cc.6,
will do this from room archetypes). Positions are metres on each room's
floor surface: u runs west -> east, v south -> north. Furniture keeps
clear of the door swing arcs recorded in the rooms' door_swings.

**Places**: `suite: {asset: hotel_suite.yaml}`; `bed: {asset: bed.yaml}`; `nightstand_south: {asset: nightstand.yaml}`; `nightstand_north: {asset: nightstand.yaml}`; `lamp_south: {asset: table_lamp.yaml}`; `lamp_north: {asset: table_lamp.yaml}`; `art: {asset: wall_art.yaml}`; `rug: {asset: rug.yaml}`; `tv_console: {asset: tv_console.yaml}`; `tv: {asset: tv.yaml}`; `wardrobe: {asset: wardrobe.yaml}`; `floor_lamp: {asset: floor_lamp.yaml}`; `curtains: {asset: curtains.yaml}`; `shower: {asset: shower.yaml}`; `toilet: {asset: toilet.yaml}`; `vanity: {asset: vanity.yaml}`; `mirror: {asset: wall_mirror.yaml}`; `towel_rail: {asset: towel_rail.yaml}`; `room_key: {asset: room_key.yaml}`

**Spawns**: entry

## hotel_room_auto

`scene: scenes/hotel_room_auto.yaml` · [source](../../assets/scenes/hotel_room_auto.yaml)

The hotel suite furnished automatically from its rooms' archetypes
(assets/room_types/*.yaml); compare scenes/hotel_room.yaml (by hand).

**Places**: `suite: {asset: hotel_suite.yaml}`; `room_key: {asset: room_key.yaml}`

**Spawns**: entry

## hotel_showcase

`scene: scenes/hotel_showcase.yaml` · [source](../../assets/scenes/hotel_showcase.yaml)

The showcase hotel (assets/hotel.yaml: lobby, three furnished guest floors,
stairs and a working lift, a receptionist at the desk) on a short street: a
paved forecourt with lamps, benches and planters, taxis waiting at the kerb,
guests upstairs, people strolling past, and a travel door back to the hub.

The hotel's street door is on its south side (-Z, entrance_spawn at z = -10).

**Places**: `hotel: {scene: hotel.yaml}`; `forecourt: {asset: sidewalk.yaml}`; `road: {asset: road.yaml}`; `far_walk: {asset: sidewalk.yaml}`; `notice: {asset: info_plinth.yaml}`; `hub_door: {asset: travel_door.yaml}`; `taxi_1: {asset: vehicles/car.yaml}`; `taxi_2: {asset: vehicles/car.yaml}`; `lamp_fw: {asset: street_lamp.yaml}`; `lamp_fe: {asset: street_lamp.yaml}`; `lamp_aw: {asset: street_lamp.yaml}`; `lamp_ae: {asset: street_lamp.yaml}`; `bench_w: {asset: bench.yaml}`; `bench_e: {asset: bench.yaml}`; `planter_w: {asset: planter.yaml}`; `planter_e: {asset: planter.yaml}`; `tree_1: {asset: maple_tree.yaml}`; `tree_2: {asset: maple_tree.yaml}`; `tree_3: {asset: maple_tree.yaml}`; `tree_4: {asset: maple_tree.yaml}`; `guest_101: {npc: npcs/hotel_guest.yaml}`; `guest_207: {npc: npcs/hotel_guest.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Slots**: bench_e, bench_w, far_walk, forecourt, guest_101, guest_207, hub_door, lamp_ae, lamp_aw, lamp_fe, lamp_fw, notice, planter_e, planter_w, road, taxi_1, taxi_2, tree_1, tree_2, tree_3, tree_4

**Spawns**: from_hub

## house_plot

`scene: scenes/house_plot.yaml` · [source](../../assets/scenes/house_plot.yaml)

House plot - a yard with a house
The plot is oriented with "front" facing +X (toward the street/road)
Contains a yard (ground) and a house

**Places**: `house: {scene: scenes/cottage.yaml}`

**Slots**: house

## household_microwave

`scene: scenes/household_microwave.yaml` · [source](../../assets/scenes/household_microwave.yaml)

scenes/household_test.yaml with a counter and a microwave on it: the same hungry person
plans fridge > microwave > table here, because it is quicker than the range. Nothing else
differs (geogen.101.5).

**Places**: `kitchen: {scene: scenes/household_test.yaml}`; `counter: {asset: kitchen_counter.yaml}`; `microwave: {asset: microwave.yaml}`

**Spawns**: start

## household_pair

`scene: scenes/household_pair.yaml` · [source](../../assets/scenes/household_pair.yaml)

Two people who live together and a sofa: the test scene for company (geogen.101.6).

Nobody is told to talk. Each has a `social` need and offers a chat (npcs/householder.yaml
`offers:`); whoever wants company walks over to the other, who turns to them, or stays on
the sofa and looks up. Both get it, and they know each other a little better for it.

**Places**: `room: {asset: kitchen.yaml}`; `sofa: {asset: sofa.yaml}`; `ana: {npc: npcs/householder.yaml}`; `ben: {npc: npcs/householder.yaml}`

**Spawns**: start

## household_play

`scene: scenes/household_play.yaml` · [source](../../assets/scenes/household_play.yaml)

scenes/household_pair.yaml played by directing its people (geogen.101.10): `play:` says there is
no walking player. Only the household named can be told what to do; the guest sees to herself.

**Places**: `home: {scene: scenes/household_pair.yaml}`; `fridge: {asset: fridge.yaml}`; `guest: {npc: npcs/householder.yaml}`

## household_test

`scene: scenes/household_test.yaml` · [source](../../assets/scenes/household_test.yaml)

One hungry person and a kitchen: the test scene for plans (the dollhouse, geogen.101).

Nobody is told to cook. The fridge gives raw food, the range takes it and gives a meal, a
chair at the table takes the meal (and leaves a dirty plate, which the sink takes): Ana
finds the chain. scenes/household_microwave.yaml is this room with a microwave on the
counter, which is quicker than the range, so there she plans through that instead.

**Places**: `room: {asset: kitchen.yaml}`; `fridge: {asset: fridge.yaml}`; `range: {asset: kitchen_range.yaml}`; `sink: {asset: kitchen_sink.yaml}`; `table: {asset: table.yaml}`; `chair: {asset: chair.yaml}`; `ana: {npc: npcs/householder.yaml}`

**Spawns**: start

## hub

`scene: scenes/hub.yaml` · [source](../../assets/scenes/hub.yaml)

The hub: a round plaza with one labelled portal per showcase scene, spread
evenly round the far (-Z) side, 11 m out (angles from -Z: +-84, 15.3 degrees apart, for twelve portals;
re-space them when a showcase is added). Each portal lands at its scene's
`from_hub` spawn, and every showcase has a portal or travel door back here
that lands in front of its own portal (`from_<name>`). It's the runtime
catalogue's default scene; tests/test_hub.py checks the round trips.

**Places**: `plaza: {asset: plaza.yaml}`; `name_plinth: {asset: info_plinth.yaml}`; `portal_cottage: {asset: portal.yaml}`; `portal_hotel: {asset: portal.yaml}`; `portal_restaurant: {asset: portal.yaml}`; `portal_main_street: {asset: portal.yaml}`; `portal_quests: {asset: portal.yaml}`; `portal_city: {asset: portal.yaml}`; `portal_town: {asset: portal.yaml}`; `portal_park: {asset: portal.yaml}`; `portal_island: {asset: portal.yaml}`; `portal_farm: {asset: portal.yaml}`; `portal_motions: {asset: portal.yaml}`; `portal_christmas: {asset: portal.yaml}`; `signpost: {asset: signpost.yaml}`; `lamp_e: {asset: street_lamp.yaml}`; `lamp_w: {asset: street_lamp.yaml}`; `lamp_ne: {asset: street_lamp.yaml}`; `lamp_nw: {asset: street_lamp.yaml}`; `bench_e: {asset: bench.yaml}`; `bench_w: {asset: bench.yaml}`; `planter_e: {asset: planter.yaml}`; `planter_w: {asset: planter.yaml}`; `planter_se: {asset: planter.yaml}`; `planter_ne: {asset: planter.yaml}`; `planter_nw: {asset: planter.yaml}`

**Slots**: bench_e, bench_w, centre, lamp_e, lamp_ne, lamp_nw, lamp_w, planter_e, planter_ne, planter_nw, planter_se, planter_w, portal_christmas, portal_city, portal_cottage, portal_farm, portal_hotel, portal_island, portal_main_street, portal_motions, portal_park, portal_quests, portal_restaurant, portal_town, sign

**Spawns**: from_christmas, from_city, from_cottage, from_farm, from_hotel, from_island, from_main_street, from_motions, from_park, from_quests, from_restaurant, from_town, start

## humanoid_lineup

`scene: scenes/humanoid_lineup.yaml` · [source](../../assets/scenes/humanoid_lineup.yaml)

Humanoid bodies for review: feminine, neutral and masculine presets next to
a chair and a door for scale.

**Places**: `feminine: {asset: characters/humanoid.yaml}`; `neutral: {asset: characters/humanoid.yaml}`; `masculine: {asset: characters/humanoid.yaml}`; `chair: {asset: chair.yaml}`; `door: {asset: door.yaml}`

**Slots**: a, b, c, chair, door

## humanoid_walk

`scene: scenes/humanoid_walk.yaml` · [source](../../assets/scenes/humanoid_walk.yaml)

One feminine humanoid for clip review:

```yaml
python -m geogen.main -s humanoid_walk -r strip.png --clip walk --filmstrip 8 --view side
```

**Places**: `person: {asset: characters/humanoid.yaml}`

## island

`scene: scenes/island.yaml` · [source](../../assets/scenes/island.yaml)

The island showcase: a small island in the sea. You arrive by the hub portal
on the south beach beside a timber jetty with a rowing boat at its landing;
gravel paths climb to two cottages (the western one has a resident) and on
along the ridge to the lighthouse on the eastern headland, which you can
climb to the gallery. Palms line the beaches, pines cover the hill, rocks
sit on the steep ground. The ground is assets/island_grounds.yaml (its pads
and paths are in this scene's frame; heights below come from it).

**Places**: `grounds: {asset: island_grounds.yaml}`; `jetty: {asset: jetty.yaml}`; `boat: {asset: rowing_boat.yaml}`; `cottage_a: {scene: scenes/cottage.yaml}`; `cottage_b: {scene: scenes/cottage.yaml}`; `lighthouse: {asset: lighthouse.yaml}`; `bench_beach: {asset: bench.yaml}`; `hub_portal: {asset: portal.yaml}`; `palms: {asset: palm_tree.yaml}`; `pines: {asset: pine_tree.yaml}`; `rocks: {asset: rock_large.yaml}`

**Slots**: bench_beach, boat, cottage_a, cottage_b, hub_portal, jetty, lighthouse

**Spawns**: from_hub, start

## kitchen_work

`scene: scenes/kitchen_work.yaml` · [source](../../assets/scenes/kitchen_work.yaml)

Marco cooks at a range and chops at a prep counter.

The test scene for NPC work clips (stir, chop over the humanoid's work_counter
pose), for stepping up to a counter past the navmesh (`go_to` `close`) and for
hands on the real top. Marco is people/marco.yaml, the restaurant's chef.

**Places**: `kitchen: {asset: kitchen.yaml}`; `range: {asset: kitchen_range.yaml}`; `counter: {asset: prep_counter.yaml}`; `marco: {character: people/marco.yaml}`

**Spawns**: start

## level_crossing

`scene: scenes/level_crossing.yaml` · [source](../../assets/scenes/level_crossing.yaml)

A railway crossing a road: a two-lane road (a route), a line with two
stations, barriers where they cross, traffic on the road and a commuter train.
Trains lower the barriers (runtime/godot/scripts/train.gd); cars wait for them.

**Places**: `traffic: {traffic: traffic/town.yaml}`; `commuter: {train: trains/commuter.yaml}`

**Spawns**: start

**Features**: routes, railways

## lighthouse_keepers

`scene: scenes/lighthouse_keepers.yaml` · [source](../../assets/scenes/lighthouse_keepers.yaml)

NPCs on a spiral stair (test). The lighthouse with two keepers whose homes
are at the other end of the stair from where they start: the keeper starts
on the ground and lives on the gallery deck, so their first walk climbs the
stair; the lookout starts on the gallery and lives on the ground in front of
the door, so theirs comes down it.

**Places**: `lighthouse: {asset: lighthouse.yaml}`; `keeper: {npc: npcs/resident.yaml}`; `lookout: {npc: npcs/resident.yaml}`

**Slots**: keeper, lookout

**Spawns**: start

## main_street

`scene: scenes/main_street.yaml` · [source](../../assets/scenes/main_street.yaml)

The main street showcase: one lively high street (the east-west avenue of a
small 3 x 2 grid). Shop rows line it on both sides with furnished shops
(a cafe, a grocer, a bookshop, a clothes shop), fascia signs and awnings;
the side streets have houses. Parked cars, traffic with signals where the
avenue crosses the side streets, a bus shelter, pedestrians, and a portal
back to the hub.

**Places**: `bus_shelter: {asset: bus_shelter.yaml}`; `hub_portal: {asset: portal.yaml}`; `traffic: {traffic: traffic/town.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Slots**: bus_stop, hub_portal

**Spawns**: from_hub, start

**Features**: city

## mechanism_test

`scene: scenes/mechanism_test.yaml` · [source](../../assets/scenes/mechanism_test.yaml)

Mechanisms on a lawn: a gate to push through, a seesaw with a pumpkin on one end, a
chain with a lantern, a lift to ride and a windmill turning. A catalogue test scene for
geogen.mechanism: every moving thing is a rigid body on a joint the runtime simulates.

**Places**: `lawn: {asset: ground.yaml}`; `gate: {asset: swing_gate.yaml}`; `seesaw: {asset: seesaw.yaml}`; `pumpkin: {asset: pumpkin.yaml}`; `chain: {asset: hanging_chain.yaml}`; `lift: {asset: lift_platform.yaml}`; `windmill: {asset: windmill.yaml}`

**Slots**: chain, gate, lift, pumpkin, seesaw, windmill

**Spawns**: start

## motion_gallery

`scene: scenes/motion_gallery.yaml` · [source](../../assets/scenes/motion_gallery.yaml)

The motion gallery (geogen.103.18): a row of people of different builds and ages on a stage,
facing +Z toward the default camera, for the runtime's motion gallery panel (hud_motion_gallery.gd,
M; this scene opens it by itself): pick a motion from the catalogue (every file in
assets/motions/) and everyone plays it at once, or one of them does. The row stands on the
right half of a wide stage centred on the origin, so the camera's middle leaves it clear of the
list on the left of the screen. A showcase: the hub's Motions portal lands in front of the row
(`from_hub`, looking at them); M or Esc closes the list to walk to the portal back.

**Places**: `stage: {asset: rug.yaml}`; `ines: {archetype: characters/archetypes/young_woman.yaml}`; `tomas: {archetype: characters/archetypes/young_man.yaml}`; `ruth: {archetype: characters/archetypes/older_woman.yaml}`; `walter: {archetype: characters/archetypes/older_man.yaml}`; `priya: {archetype: characters/archetypes/office_worker.yaml}`; `ines_table: {asset: table.yaml}`; `ines_mug: {asset: mug.yaml}`; `ines_plate: {asset: plate.yaml}`; `tomas_table: {asset: table.yaml}`; `tomas_mug: {asset: mug.yaml}`; `tomas_plate: {asset: plate.yaml}`; `ruth_table: {asset: table.yaml}`; `ruth_mug: {asset: mug.yaml}`; `ruth_plate: {asset: plate.yaml}`; `walter_table: {asset: table.yaml}`; `walter_mug: {asset: mug.yaml}`; `walter_plate: {asset: plate.yaml}`; `priya_table: {asset: table.yaml}`; `priya_mug: {asset: mug.yaml}`; `priya_plate: {asset: plate.yaml}`; `ines_chair: {asset: chair.yaml}`; `tomas_chair: {asset: chair.yaml}`; `ruth_chair: {asset: chair.yaml}`; `walter_chair: {asset: chair.yaml}`; `priya_chair: {asset: chair.yaml}`; `hub_portal: {asset: portal.yaml}`

**Slots**: a, a_chair, a_table, b, b_chair, b_table, c, c_chair, c_table, d, d_chair, d_table, e, e_chair, e_table, hub_portal, stage

**Spawns**: from_hub

## motion_test

`scene: scenes/motion_test.yaml` · [source](../../assets/scenes/motion_test.yaml)

Motions in the runtime (geogen.103.12): two people on rugs for motion files (assets/motions/) run
by the runtime's motion rig: `motion.start` through the control API, or `--motion` at launch.
Facing +Z, toward the default camera. Behind them a pair at hugging distance for two-person
motions (hug: each with the other as `partner`), facing each other, as hug's role places them.

**Places**: `left_rug: {asset: rug.yaml}`; `right_rug: {asset: rug.yaml}`; `ines: {archetype: characters/archetypes/young_woman.yaml}`; `tomas: {archetype: characters/archetypes/young_man.yaml}`; `ana: {archetype: characters/archetypes/older_woman.yaml}`; `ben: {archetype: characters/archetypes/older_man.yaml}`

**Slots**: left, pair_a, pair_b, right

## park

`scene: scenes/park.yaml` · [source](../../assets/scenes/park.yaml)

The park showcase: a railed park entered by a gate at the south end. Gravel
paths loop round a pond with a fountain and lead to a playground, a
bandstand and a picnic area; benches, lamps, bins and trees throughout, and
visitors who keep to the paths and use the benches and picnic tables.
(The grounds, paths and railings are assets/park_grounds.yaml.)

**Places**: `grounds: {asset: park_grounds.yaml}`; `gate: {asset: park_gate.yaml}`; `pond: {asset: pond.yaml}`; `playground: {asset: playground.yaml}`; `bandstand: {asset: bandstand.yaml}`; `signpost: {asset: signpost.yaml}`; `hub_portal: {asset: portal.yaml}`; `bench_0: {asset: bench.yaml}`; `bench_1: {asset: bench.yaml}`; `bench_2: {asset: bench.yaml}`; `bench_3: {asset: bench.yaml}`; `bench_x0: {asset: bench.yaml}`; `bench_x1: {asset: bench.yaml}`; `picnic_0: {asset: picnic_table.yaml}`; `picnic_1: {asset: picnic_table.yaml}`; `picnic_2: {asset: picnic_table.yaml}`; `lamp_0: {asset: street_lamp.yaml}`; `lamp_1: {asset: street_lamp.yaml}`; `lamp_2: {asset: street_lamp.yaml}`; `lamp_3: {asset: street_lamp.yaml}`; `lamp_4: {asset: street_lamp.yaml}`; `lamp_5: {asset: street_lamp.yaml}`; `lamp_6: {asset: street_lamp.yaml}`; `lamp_7: {asset: street_lamp.yaml}`; `lamp_8: {asset: street_lamp.yaml}`; `bin_0: {asset: trashcan.yaml}`; `bin_1: {asset: trashcan.yaml}`; `bin_2: {asset: trashcan.yaml}`; `bin_3: {asset: trashcan.yaml}`; `maples_ne: {asset: maple_tree.yaml}`; `pines_nw: {asset: pine_tree.yaml}`; `maples_se: {asset: maple_tree.yaml}`; `pines_sw: {asset: pine_tree.yaml}`; `maples_w: {asset: maple_tree.yaml}`; `bushes: {asset: bush.yaml}`; `visitors: {npc: npcs/park_visitor.yaml}`; `rosa: {character: people/rosa.yaml}`

**Slots**: bandstand, bench_0, bench_1, bench_2, bench_3, bench_x0, bench_x1, bin_0, bin_1, bin_2, bin_3, gate, hub_portal, lamp_0, lamp_1, lamp_2, lamp_3, lamp_4, lamp_5, lamp_6, lamp_7, lamp_8, picnic_0, picnic_1, picnic_2, playground, pond, rosa, sign

**Spawns**: from_hub

## people_expressions

`scene: scenes/people_expressions.yaml` · [source](../../assets/scenes/people_expressions.yaml)

The same two people wearing every expression (body.looks in characters/humanoid.yaml), to compare them.

**Places**: `happy: {asset: characters/humanoid.yaml}`; `laughing: {asset: characters/humanoid.yaml}`; `playful: {asset: characters/humanoid.yaml}`; `coy: {asset: characters/humanoid.yaml}`; `sad: {asset: characters/humanoid.yaml}`; `angry: {asset: characters/humanoid.yaml}`; `surprised: {asset: characters/humanoid.yaml}`; `worried: {asset: characters/humanoid.yaml}`; `smug: {asset: characters/humanoid.yaml}`; `thoughtful: {asset: characters/humanoid.yaml}`; `disgusted: {asset: characters/humanoid.yaml}`; `neutral: {asset: characters/humanoid.yaml}`

**Slots**: angry, coy, disgusted, happy, laughing, neutral, playful, sad, smug, surprised, thoughtful, worried

## people_faces

`scene: scenes/people_faces.yaml` · [source](../../assets/scenes/people_faces.yaml)

Faces to look at closely: features, make-up, ages and expressions (docs/make_people_shot.py shoots the poses; this is for the heads).

**Places**: `mia: {asset: characters/humanoid.yaml}`; `zoe: {asset: characters/humanoid.yaml}`; `ivy: {asset: characters/humanoid.yaml}`; `ada: {asset: characters/humanoid.yaml}`; `ana: {asset: characters/humanoid.yaml}`; `leo: {asset: characters/humanoid.yaml}`; `sam: {asset: characters/humanoid.yaml}`; `joe: {asset: characters/humanoid.yaml}`

**Slots**: ada, ana, ivy, joe, leo, mia, sam, zoe

## people_gallery

`scene: scenes/people_gallery.yaml` · [source](../../assets/scenes/people_gallery.yaml)

A row of humanoid variants for review: body types stacked on the gender
presets (params: {preset: [feminine, curvy]}), proportions, hair styles and
colours, skin tones and outfits. The cottage places it on the front lawn; faces +Z.

**Places**: `petite_bob: {asset: characters/humanoid.yaml}`; `slim_ponytail: {asset: characters/humanoid.yaml}`; `curvy_long: {asset: characters/humanoid.yaml}`; `tall_bun: {asset: characters/humanoid.yaml}`; `heavy_crop_f: {asset: characters/humanoid.yaml}`; `lanky_buzz: {asset: characters/humanoid.yaml}`; `athletic_crop: {asset: characters/humanoid.yaml}`; `stocky_bald: {asset: characters/humanoid.yaml}`; `heavy_grey: {asset: characters/humanoid.yaml}`; `tall_long_m: {asset: characters/humanoid.yaml}`; `hourglass: {asset: characters/humanoid.yaml}`

**Slots**: athletic_crop, curvy_long, heavy_crop_f, heavy_grey, hourglass, lanky_buzz, petite_bob, slim_ponytail, stocky_bald, tall_bun, tall_long_m

## people_poses

`scene: scenes/people_poses.yaml` · [source](../../assets/scenes/people_poses.yaml)

People being themselves: a build, an outfit and an expression each, for looking at together. Their
poses are motions, started in the runtime (motion.start: stand_easy with hand_on_hip, wave, ...).

**Places**: `mia_rug: {asset: rug.yaml}`; `zoe_rug: {asset: rug.yaml}`; `ana_rug: {asset: rug.yaml}`; `leo_rug: {asset: rug.yaml}`; `ivy_rug: {asset: rug.yaml}`; `ada_rug: {asset: rug.yaml}`; `sam_rug: {asset: rug.yaml}`; `eve_rug: {asset: rug.yaml}`; `noa_rug: {asset: rug.yaml}`; `rui_rug: {asset: rug.yaml}`; `joe_rug: {asset: rug.yaml}`; `kim_rug: {asset: rug.yaml}`; `mia: {asset: characters/humanoid.yaml}`; `zoe: {asset: characters/humanoid.yaml}`; `ana: {asset: characters/humanoid.yaml}`; `leo: {asset: characters/humanoid.yaml}`; `ivy: {asset: characters/humanoid.yaml}`; `ada: {asset: characters/humanoid.yaml}`; `sam: {asset: characters/humanoid.yaml}`; `eve: {asset: characters/humanoid.yaml}`; `noa: {asset: characters/humanoid.yaml}`; `rui: {asset: characters/humanoid.yaml}`; `joe: {asset: characters/humanoid.yaml}`; `kim: {asset: characters/humanoid.yaml}`

**Slots**: ada, ada_rug, ana, ana_rug, eve, eve_rug, ivy, ivy_rug, joe, joe_rug, kim, kim_rug, leo, leo_rug, mia, mia_rug, noa, noa_rug, rui, rui_rug, sam, sam_rug, zoe, zoe_rug

## people_sizes

`scene: scenes/people_sizes.yaml` · [source](../../assets/scenes/people_sizes.yaml)

One woman at every bust size, then the largest in each cut of top and dress: how clothes take the extremes.

**Places**: `b0_rug: {asset: rug.yaml}`; `b1_rug: {asset: rug.yaml}`; `b2_rug: {asset: rug.yaml}`; `b3_rug: {asset: rug.yaml}`; `vneck_rug: {asset: rug.yaml}`; `cami_rug: {asset: rug.yaml}`; `crop_rug: {asset: rug.yaml}`; `strapless_rug: {asset: rug.yaml}`; `gown_rug: {asset: rug.yaml}`; `sun_rug: {asset: rug.yaml}`; `b0: {asset: characters/humanoid.yaml}`; `b1: {asset: characters/humanoid.yaml}`; `b2: {asset: characters/humanoid.yaml}`; `b3: {asset: characters/humanoid.yaml}`; `vneck: {asset: characters/humanoid.yaml}`; `cami: {asset: characters/humanoid.yaml}`; `crop: {asset: characters/humanoid.yaml}`; `strapless: {asset: characters/humanoid.yaml}`; `gown: {asset: characters/humanoid.yaml}`; `sun: {asset: characters/humanoid.yaml}`

**Slots**: b0, b0_rug, b1, b1_rug, b2, b2_rug, b3, b3_rug, cami, cami_rug, crop, crop_rug, gown, gown_rug, strapless, strapless_rug, sun, sun_rug, vneck, vneck_rug

## plot_test

`scene: scenes/plot_test.yaml` · [source](../../assets/scenes/plot_test.yaml)

Review scene for the farm plot: in front, an empty plot to plant by dropping a packet of
seeds on it, and a seed machine (free) to get one from; behind, plots showing every stage (wheat,
carrots and pumpkins by row; planted, sprouting and grown by column).

**Places**: `plot: {asset: farm_plot.yaml}`; `seeds: {scene: vending_machine.yaml}`; `wheat_1: {asset: farm_plot.yaml}`; `wheat_2: {asset: farm_plot.yaml}`; `wheat_3: {asset: farm_plot.yaml}`; `carrot_1: {asset: farm_plot.yaml}`; `carrot_2: {asset: farm_plot.yaml}`; `carrot_3: {asset: farm_plot.yaml}`; `pumpkin_1: {asset: farm_plot.yaml}`; `pumpkin_2: {asset: farm_plot.yaml}`; `pumpkin_3: {asset: farm_plot.yaml}`

**Slots**: c1, c2, c3, p1, p2, p3, plot, seeds, w1, w2, w3

## portraits

`scene: scenes/portraits.yaml` · [source](../../assets/scenes/portraits.yaml)

Heads for face review: presets, ages, skin tones, eye colours and every
common hair style side by side, close enough to frame together. Faces +Z.
-r out.png --frame Head --view front --fov 10 --resolution 2400x600 (a narrow
field of view so the heads at the ends face the camera too)

**Places**: `young_woman: {asset: characters/humanoid.yaml}`; `young_man: {asset: characters/humanoid.yaml}`; `dark_afro: {asset: characters/humanoid.yaml}`; `freckled_ponytail: {asset: characters/humanoid.yaml}`; `older_woman: {asset: characters/humanoid.yaml}`; `older_man: {asset: characters/humanoid.yaml}`

**Slots**: dark_afro, freckled_ponytail, older_man, older_woman, young_man, young_woman

## quest_yard

`scene: scenes/quest_yard.yaml` · [source](../../assets/scenes/quest_yard.yaml)

A plaza for trying quests and the quest HUD (docs/quests.md).

```yaml
The round  - starts with the game: three plinths in order, and an optional detour.
Lamps out  - greet the steward (E): three switches at the board (a count), then report back.
The dash   - step onto the start square: reach the finish square within six seconds, or fail.
```

A vending machine by the portal hands out drinks and snacks to carry about.
Progress lasts for the session: restart the runtime to play them again.
The portal on the north side leads back to the hub.

**Places**: `plaza: {asset: plaza.yaml}`; `hub_portal: {asset: portal.yaml}`; `vending: {scene: vending_machine.yaml}`; `name_plinth: {asset: info_plinth.yaml}`; `plinth_1: {asset: info_plinth.yaml}`; `plinth_2: {asset: info_plinth.yaml}`; `plinth_3: {asset: info_plinth.yaml}`; `start_plinth: {asset: info_plinth.yaml}`; `finish_plinth: {asset: info_plinth.yaml}`; `pad_1: {asset: floor_pad.yaml}`; `pad_2: {asset: floor_pad.yaml}`; `pad_3: {asset: floor_pad.yaml}`; `pad_start: {asset: floor_pad.yaml}`; `pad_finish: {asset: floor_pad.yaml}`; `board: {asset: switch_board.yaml}`; `lamp_1: {asset: floor_lamp.yaml}`; `lamp_2: {asset: floor_lamp.yaml}`; `lamp_3: {asset: floor_lamp.yaml}`; `switch_1: {asset: light_switch.yaml}`; `switch_2: {asset: light_switch.yaml}`; `switch_3: {asset: light_switch.yaml}`; `steward: {npc: npcs/resident.yaml}`

**Slots**: board, finish_sign, hub_portal, lamp_1, lamp_2, lamp_3, marker_1, marker_2, marker_3, name, pad_1, pad_2, pad_3, pad_finish, pad_start, start_sign, steward, switch_1, switch_2, switch_3, vending

**Spawns**: from_hub, start

## rail_loop_test

`scene: scenes/rail_loop_test.yaml` · [source](../../assets/scenes/rail_loop_test.yaml)

Test scene for city exits and a loop railway: a 2 x 2 grid whose avenues
run on out of town across a railway looping round it (four level
crossings), two stations on the straights and two trains. See scenes/city.yaml.

**Places**: `train_a: {train: trains/commuter.yaml}`; `train_b: {train: trains/commuter.yaml}`; `traffic: {traffic: traffic/town.yaml}`

**Spawns**: start

**Features**: city, railways

## restaurant

`scene: scenes/restaurant.yaml` · [source](../../assets/scenes/restaurant.yaml)

The restaurant showcase: assets/restaurant_building.yaml on a street corner.
Diners at the tables, in the booths and at the bar, a host by the door, a
bartender and a chef at work, people walking past, and a portal back to
the hub on the grass beside the building.

The building is centred on the origin: street door on the south side
(entrance_spawn at z = -8.75), dining room and bar at the front, kitchen
and restrooms behind.

**Places**: `building: {asset: restaurant_building.yaml}`; `south_walk: {asset: sidewalk.yaml}`; `west_walk: {asset: sidewalk.yaml}`; `south_road: {asset: road.yaml}`; `west_road: {asset: road.yaml}`; `hub_portal: {asset: portal.yaml}`; `lamp_1: {asset: street_lamp.yaml}`; `lamp_2: {asset: street_lamp.yaml}`; `lamp_3: {asset: street_lamp.yaml}`; `bench: {asset: bench.yaml}`; `vending: {scene: vending_machine.yaml}`; `fascia: {asset: fascia_sign.yaml}`; `planter_1: {asset: planter.yaml}`; `planter_2: {asset: planter.yaml}`; `car_1: {asset: vehicles/car.yaml}`; `car_2: {asset: vehicles/car.yaml}`; `host: {npc: npcs/hotel_staff.yaml}`; `bartender: {npc: npcs/hotel_staff.yaml}`; `chef: {character: people/marco.yaml}`; `diner_1: {npc: npcs/diner.yaml}`; `diner_2: {npc: npcs/diner.yaml}`; `diner_3: {npc: npcs/diner.yaml}`; `diner_4: {npc: npcs/diner.yaml}`; `diner_5: {npc: npcs/diner.yaml}`; `rosa: {character: people/rosa.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Slots**: bartender, bench, car_1, car_2, chef, diner_1, diner_2, diner_3, diner_4, diner_5, diner_6, fascia, host, hub_portal, lamp_1, lamp_2, lamp_3, planter_1, planter_2, south_road, south_walk, vending, west_road, west_walk

**Spawns**: from_hub

## room_with_furniture

`scene: scenes/room_with_furniture.yaml` · [source](../../assets/scenes/room_with_furniture.yaml)

Room with furniture - demonstrates nested scene composition
A room containing a dining set

**Places**: `dining_set: {scene: scenes/dining_set.yaml}`

**Slots**: back_wall_center, corner_back_left, corner_back_right, room_center

## seated_fit

`scene: scenes/seated_fit.yaml` · [source](../../assets/scenes/seated_fit.yaml)

Seats for clothing/pose fit review: an armchair, a dining chair and a sofa in a
row (clipping QA, geogen/clipping.py). Render people sitting on them with

```yaml
python -m geogen.main -s seated_fit -r out.png --affordances --views front,side
```

**Places**: `armchair: {asset: armchair.yaml}`; `chair: {asset: chair.yaml}`; `sofa: {asset: sofa.yaml}`

**Slots**: armchair, chair, sofa

## street

`scene: scenes/street.yaml` · [source](../../assets/scenes/street.yaml)

Street scene - hierarchical composition
A residential street with houses on both sides

Structure:

```yaml
street
├── road (center)
├── left_side (street_side scene, mirrored)
│   ├── sidewalk
│   ├── plot_1 → house_plot → house
│   └── plot_2 → house_plot → house
├── right_side (street_side scene)
│   ├── sidewalk
│   ├── plot_1 → house_plot → house
│   └── plot_2 → house_plot → house
└── street_furniture + trees
```

**Places**: `ground_plane: {asset: ground.yaml}`; `road: {asset: road.yaml}`; `left_side: {scene: scenes/street_side.yaml}`; `right_side: {scene: scenes/street_side.yaml}`; `lamp_1: {asset: street_lamp.yaml}`; `lamp_2: {asset: street_lamp.yaml}`; `lamp_3: {asset: street_lamp.yaml}`; `lamp_4: {asset: street_lamp.yaml}`; `fire_hydrant: {asset: fire_hydrant.yaml}`; `park_bench: {asset: bench.yaml}`; `maple_1: {asset: maple_tree.yaml}`; `maple_2: {asset: maple_tree.yaml}`; `pine_1: {asset: pine_tree.yaml}`; `maple_3: {asset: maple_tree.yaml}`

**Slots**: bench, ground, hydrant, lamp_back_left, lamp_back_right, lamp_front_left, lamp_front_right, left_side, right_side, road, tree_left_1, tree_left_2, tree_right_1, tree_right_2

## street_side

`scene: scenes/street_side.yaml` · [source](../../assets/scenes/street_side.yaml)

One side of a street - sidewalk with house plots behind it
Oriented with sidewalk along the front (+Z edge), plots behind
This scene is meant to be placed and rotated by the parent street

**Places**: `sidewalk: {asset: sidewalk.yaml}`; `plot_1: {scene: scenes/house_plot.yaml}`; `plot_2: {scene: scenes/house_plot.yaml}`

**Slots**: furniture_back, furniture_front, plot_back, plot_front, sidewalk

## terrain_test

`scene: scenes/terrain_test.yaml` · [source](../../assets/scenes/terrain_test.yaml)

Terrain review: an island with palms kept to gentle ground above the beach,
rocks on the steep slopes and a flattened pad for a building.

**Places**: `island: {asset: island_terrain.yaml}`; `trees: {asset: maple_tree.yaml}`; `rocks: {asset: rock_large.yaml}`

**Spawns**: beach

## town

`scene: scenes/town.yaml` · [source](../../assets/scenes/town.yaml)

A small town district: a 3 x 2 street grid with a commercial avenue down
the middle (shop rows with flats above, the odd office), a hotel and an
apartment block as landmarks, a park, and houses on the side streets.
Lamps, trees, benches and hydrants line the sidewalks; cars are parked along
the kerbs, traffic drives the streets and townsfolk stroll the sidewalks.

**Places**: `commuter: {train: trains/commuter.yaml}`; `hub_portal: {asset: portal.yaml}`; `traffic: {traffic: traffic/town.yaml}`; `pedestrians: {npc: npcs/pedestrian.yaml}`

**Slots**: park_portal

**Spawns**: from_hub, start

**Features**: city, railways

## traffic_scale

`scene: scenes/traffic_scale.yaml` · [source](../../assets/scenes/traffic_scale.yaml)

150 vehicles on a grid. Traffic at scale (geogen.9.6): 6 x 5 park blocks with avenues,
no buildings or street furniture (quick to export), for the runtime's per-frame budget
(tests/test_traffic_runtime.py) and for looking at far fleets.

**Places**: `traffic: {traffic: traffic/town.yaml}`

**Spawns**: start

**Features**: city

## trees

`scene: scenes/trees.yaml` · [source](../../assets/scenes/trees.yaml)

Tree demo scene

**Places**: `ground_plane: {asset: ground.yaml}`; `pine_tree: {asset: pine_tree.yaml}`; `maple_tree: {asset: maple_tree.yaml}`

**Slots**: ground, maple, pine

## vehicle_lineup

`scene: scenes/vehicle_lineup.yaml` · [source](../../assets/scenes/vehicle_lineup.yaml)

Vehicles for review: the car presets in a few paints, a van and a bus. Faces +X.

**Places**: `sedan: {asset: vehicles/car.yaml}`; `hatchback: {asset: vehicles/car.yaml}`; `estate: {asset: vehicles/car.yaml}`; `taxi: {asset: vehicles/car.yaml}`; `sedan_red: {asset: vehicles/car.yaml}`; `van: {asset: vehicles/van.yaml}`; `bus: {asset: vehicles/bus.yaml}`

**Slots**: bus, estate, hatchback, sedan, sedan_red, taxi, van

## wants_places

`scene: scenes/wants_places.yaml` · [source](../../assets/scenes/wants_places.yaml)

A room of places with different qualities, for what wants weigh in a place.
(The test scene for geogen.97.6.)

A can lies on the floor. Tomas puts things up out of the way, so it goes as
high and as tucked in as he can reach, whatever that turns out to be. The
sofa is soft (its tag), the lamp is warm (tagged here: it is lit) and so is
what is near it, and the sun warms what it reaches by day.

**Places**: `room: {asset: room.yaml}`; `table: {asset: table.yaml}`; `bookshelf: {asset: bookshelf.yaml}`; `sofa: {asset: sofa.yaml}`; `lamp: {asset: table_lamp.yaml}`; `can: {asset: soda_can.yaml}`; `tomas: {character: people/tomas.yaml}`

**Spawns**: start

## wants_test

`scene: scenes/wants_test.yaml` · [source](../../assets/scenes/wants_test.yaml)

A resident in one room with things to carry: the test scene for wants (geogen.97).

A can stands on the table and a pumpkin on the floor. Knock something to the
floor and the resident picks it up and puts it on whatever will hold it.

**Places**: `room: {asset: room.yaml}`; `table: {asset: table.yaml}`; `bookshelf: {asset: bookshelf.yaml}`; `chair: {asset: chair.yaml}`; `can: {asset: soda_can.yaml}`; `pumpkin: {asset: pumpkin.yaml}`; `resident: {npc: npcs/resident.yaml}`

**Spawns**: start

## christmas_eve

`scene: scenes/christmas_eve/scene.yaml` · [source](../../assets/scenes/christmas_eve/scene.yaml)

Christmas Eve at a small house (geogen.110). The truck is in the driveway with a tree in its bed.
Nobody is told what to do: Nell and Tom both want the tree decorated, and everything they do
comes from what the tree, the box and the ornaments need.

**Places**: `house: {asset: cozy_house.yaml}`; `roof: {asset: cozy_roof.yaml}`; `snow_south: {asset: snow_patch.yaml}`; `snow_north: {asset: snow_patch.yaml}`; `snow_west: {asset: snow_patch.yaml}`; `snow_east: {asset: snow_patch.yaml}`; `driveway: {asset: driveway.yaml}`; `hub_portal: {asset: portal.yaml}`; `truck: {asset: vehicles/pickup_truck.yaml}`; `fir: {asset: netted_tree.yaml}`; `fireplace: {asset: fireplace.yaml}`; `rug: {asset: rug.yaml}`; `sofa: {asset: sofa.yaml}`; `armchair: {asset: armchair.yaml}`; `lamp: {asset: floor_lamp.yaml}`; `tree: {asset: christmas_tree.yaml}`; `cupboard: {asset: ornament_cupboard.yaml}`; `nell: {character: people/nell.yaml}`; `tom: {character: people/tom.yaml}`

**Slots**: drive, fir, hub_portal, roof, snow_east, snow_north, snow_south, snow_west, truck

**Spawns**: from_hub, start

## christmas_test

`scene: scenes/christmas_test/scene.yaml` · [source](../../assets/scenes/christmas_test/scene.yaml)

Two people, a tree to bring in and a box of ornaments: the test scene for working together
(geogen.110). Nobody is told what to do. Both want the tree decorated; Nell fetches and sets up,
because Tom `skips` those errands, and then both hang the ornaments.

**Places**: `room: {asset: xmas_room.yaml}`; `tree: {asset: christmas_tree.yaml}`; `fir: {asset: netted_tree.yaml}`; `cupboard: {asset: ornament_cupboard.yaml}`; `sofa: {asset: sofa.yaml}`; `nell: {character: people/nell.yaml}`; `tom: {character: people/tom.yaml}`

**Spawns**: start

## group_test

`scene: scenes/group_test/scene.yaml` · [source](../../assets/scenes/group_test/scene.yaml)

Groups (geogen.87.3) at their simplest: two groups of three park visitors on a paved square
with benches round it and two picnic tables. Each group's leader wanders where it likes; the
others wander near it, walk back (rejoin) when they've drifted apart, and take the seat beside
a groupmate's. Review: -s group_test -r out.png; runtime: godot ... -- --scene group_test
--timescale=8 --simulate=240 (the report's `group` and `apart`).

**Places**: `square: {asset: square.yaml}`; `bench_n: {asset: bench.yaml}`; `bench_e: {asset: bench.yaml}`; `bench_w: {asset: bench.yaml}`; `picnic: {asset: picnic_table.yaml}`; `picnic_2: {asset: picnic_table.yaml}`; `visitors: {npc: npcs/park_visitor.yaml}`

**Slots**: bench_e, bench_n, bench_w, picnic, picnic_2

**Spawns**: start

## state_test

`scene: scenes/state_test/scene.yaml` · [source](../../assets/scenes/state_test/scene.yaml)

Review scene for state, events and conditions (docs/rules.md): every piece of the
rules layer in one small yard. In the runtime catalogue's test group.

```yaml
- Two copies of one puzzle scene (lever_puzzle.yaml, private to this folder), each
  with its own `solved` (instance state), a signal and inputs the yard wires.
- The right lever starts jammed (an input driven on a new game) and says so when
  tried (`refused`); solving the left one frees it (a wire).
- With both solved (a watch over `all(...)`), the barrier lifts two seconds later
  (`after`); only rules move it.
- The lamp by the switch is bound to it (switch: {light}); the lamp by the barrier
  is bound to the clock and the puzzles (`bind`).
- Stepping into the yard's middle greets you once (a place, `once`), and the
  quest (quests/two_levers.yaml) walks the whole thing.
- The lever by the sign puts it all back as it started (`reset`, `reset_quest`).
```

**Places**: `ground: {asset: plaza.yaml}`; `puzzle_a: {scene: lever_puzzle.yaml}`; `puzzle_b: {scene: lever_puzzle.yaml}`; `barrier: {asset: crossing_barrier.yaml}`; `barrier_lamp: {asset: floor_lamp.yaml}`; `board: {asset: switch_board.yaml}`; `switch: {asset: light_switch.yaml}`; `switch_lamp: {asset: floor_lamp.yaml}`; `sign: {asset: info_plinth.yaml}`; `reset_lever: {asset: lever.yaml}`

**Slots**: barrier, barrier_lamp, puzzle_a, puzzle_b, reset_lever, sign, switch, switch_lamp, switch_post

**Spawns**: start

## wants_house

`scene: scenes/wants_house/scene.yaml` · [source](../../assets/scenes/wants_house/scene.yaml)

A house-proud person in a two-room flat: wants about the state of things.
(The test scene for geogen.97.5 and for perception, geogen.99.1.)

The flat's rooms each have a ceiling light with a switch by every door (the
floor plan's finishes), all on. Hana puts out the light of a room nobody is
in and shuts doors left standing open (people/hana.yaml).

**Places**: `flat: {asset: flat.yaml}`; `armchair: {asset: armchair.yaml}`; `side_table: {asset: table.yaml}`; `can: {asset: soda_can.yaml}`; `hana: {character: people/hana.yaml}`

**Spawns**: start
