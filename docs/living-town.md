# A living town

Design proposal for Geogen and its [Dollhouse example](../examples/dollhouse/). The project room on bots.fallday.ca tracks implementation under the `living-town` label.

**The player should be able to leave someone alone for a week, come back, and understand what changed in their life and why.** They can watch the neighbourhood, direct a resident, or change something in the world and see who adapts.

Imagine Jo wants to make a friend and improve her cooking. She meets Priya at the park and decides to see her again. On Tuesday Jo is too hungry to wait at the café. She goes home to cook. On Wednesday she goes back because she still wants to see Priya. If Priya has other plans, Jo may invite someone else or give up. Each choice should make sense from both people's perspectives.

That is one possible result. The scene supplies people, opportunities and constraints. The simulation decides who meets and what follows.

## Delivery plan

| Epic | Question to answer | Depends on |
| --- | --- | --- |
| geogen.115 · A week on Lark Lane | Can nine residents sustain distinct lives and influence each other without player direction? | Existing Dollhouse |
| geogen.116 · Work and money | Can one resident missing a shift change what other households do? | 115 |
| geogen.117 · Persistent town population | Can we follow the same resident across a generated town while districts load and unload? | 115 and the existing town generator epic, geogen.114 |

Start with 115. After the week is convincing, 116 and 117 can proceed independently. Agree on stable identifiers for places, households and residents with 114 early. A hand-built street should offer the same information to a resident as a generated one.

## The first playable week

Create a separate scene derived from [Lark Lane](../examples/dollhouse/assets/scenes/lark_lane.yaml). Keep its four homes, nine named people and player controls. Preserve the original scene and [Walter's Week](../examples/dollhouse/assets/scenes/walters_week.yaml) as small regression cases.

Give each resident two or more competing goals, a routine and a reason to leave home. Reuse goal definitions across residents with different preferences, targets and starting circumstances. Include a resident who values solitude. A successful week for that person might involve finishing a project and making just one visit.

| Place | What it offers in the first week | What it tests |
| --- | --- | --- |
| Park | Shared garden, benches and company | Strangers meeting while pursuing different goals |
| Café | Food and seats during opening hours | A meeting place with limited capacity |
| Grocer | Ingredients to carry home | An errand with a useful result in another location |

Use free services in the first week. Give at least one household a reason to fetch an ingredient it cannot get from its fridge. Keep ordinary meals available at home. Defer prices, jobs, population generation and off-screen shortcuts until the baseline works.

### Decision model

The [householder](../assets/npcs/householder.yaml) already has needs and routines. The [planner](../src/geogen/planner.py) finds short chains of actions. [Walter](../examples/dollhouse/assets/people/walter.yaml) shows how practice, relationships and authored chapters can change a person over days. Keep all three. Add a way to remember several unfinished outcomes between decisions.

| Timescale | Example | Responsibility |
| --- | --- | --- |
| Days or weeks | Become a better cook | A goal stores a desired outcome, priority, progress and completion condition. |
| Today | Get an ingredient before the grocer closes | An intention records the next useful outcome, target, time window and retry policy. |
| Minutes | Walk to the shop, collect food, carry it home | Travel and the existing local planner select feasible actions. |
| Now | Eat, rest, or follow a player order | Current needs, routine constraints and direction can interrupt an intention. |

At a decision point, evaluate progress against observed outcomes. Find a small set of opportunities for active goals. Estimate travel, waiting and remaining time. Add the value of progress to the existing option score once, taking care with chapter bonuses for the same action. Keep the planner's search local and bounded.

Keep an intention while it remains useful. Reconsider it after an interruption, a missed time window or a change in availability. Release reservations on cancellation. Back off failed attempts until a relevant change or retry time. A closed grocer can delay an errand without erasing the cooking goal. Award progress for a completed action or observed state change, never for selecting a plan.

Persist goals, targets, progress and pending intentions by stable ID. Recheck availability on load. Keep existing chapter-only saves usable. Define goals and their effects in project data. Put reusable decision rules in Geogen, with Python reference cases and matching Godot traces where both implement the same decision. These are proposed semantics, with the file format left to the implementation.

### Trying the first goal type

The [first garden scene](../examples/dollhouse/assets/scenes/first_garden.yaml) isolates personal goals in one household. [Ana](../examples/dollhouse/assets/people/ana_green.yaml) has no seeds, so planting has to wait. She can study flowers or practise meditation while waiting. Use the control API’s `npcs.list` to inspect `life.goals` for the decision, score or reason for pausing, and current progress.

```sh
.venv/bin/python -m geogen.main --project examples/dollhouse -s first_garden --export-godot
godot --path runtime/godot -- --generated="$PWD/examples/dollhouse/generated" --scene first_garden
```

For example, this goal is complete after two successful observations. The target is a practice level between zero and one. Priority gives relevant actions extra value in the planner. Retry is the delay in simulation seconds before reconsidering a blocked goal.

```yaml
life:
  chapters:
    - { name: first_garden }
  practice:
    botany: { from: [flowers], per_use: 0.1 }
  goals:
    study_flowers: { practice: botany, target: 0.2, priority: 0.8, retry: 30 }
```

Practice goals require a planner. The current implementation uses tags on completed actions as evidence of practice. Goals involving a specific person, place or appointment belong to the next stages.

### Goals on the whole street

[A week on Lark Lane](../examples/dollhouse/assets/scenes/lark_lane_week.yaml) (geogen.115.6) is the street with two practice goals for each of the nine people (`people/week/`, copies of the originals so Lark Lane and Walter's Week stay as they were). Walter's beds start bare and his seed tin is within his reach. Jo wants to cook in a house that has only a microwave, so that goal can never start. There are no public places yet: everyone's goals are met at home, and only Walter's flowers bring anyone across a fence.

```sh
.venv/bin/python -m geogen.main --project examples/dollhouse -s lark_lane_week --export-godot
godot --path runtime/godot -- --generated="$PWD/examples/dollhouse/generated" --scene lark_lane_week
```

### Places and people

Home currently limits many options, including potential conversation partners. Ada's chapter expands her home toward Walter's flowers. That works for two neighbours. Across town, give a resident explicit access to known destinations and evaluate local opportunities on arrival.

Each place supplies an ID, entrance, available services, access rules and opening times. Reuse existing work regions, visits, navigation and object affordances. Discovery of a public service grants no access to private kitchens or beds along the route. If a seat fills during travel, check alternatives on arrival.

Both people decide whether they can participate. A successful encounter can create a reason to seek out that particular person later. A declined invitation releases both people. Record enough of the encounter to explain the next choice. Start with one shared activity and a visible reaction. More elaborate conversation, animation and dialogue can follow once the encounter has consequences.

### What the player sees

Use the same decision record in the resident panel and control API. Keep a bounded history so a player returning after a few days can connect the events. For example, a selected resident might show the following.

> **Jo · Wednesday morning**  
> Walking to the café to see Priya.  
> They met in the park on Monday. Yesterday Jo went home to eat before Priya arrived.  
> Also working on cooking · 2 of 5 meals prepared.

The report should identify the concrete opportunity, competing need or failed condition behind that explanation. A tester should be able to distinguish a missed meeting from a navigation failure.

### Acceptance experiment

Run the same scene and seed twice through the Godot control API. Advance seven simulated days without orders or player help. Use accelerated active simulation. The existing day skip repeats habits and would obscure whether new decisions occurred. In the second run, close the café during a known visit window. Keep everything else initially identical.

| Evidence | Passing result |
| --- | --- |
| Daily summary per person | All nine maintain basic routines and make autonomous attempts toward personal goals. Report stalled goals and repeated failures. |
| Decision history | An urgent need interrupts an intention and the resident later resumes or deliberately revises it. |
| Social history | A cross-household encounter changes a later choice. A focused comparison without that encounter confirms the cause. |
| Closure comparison | Affected residents choose another destination, postpone or abandon the visit with an observable reason. No endless retries or leaked reservations. |
| Access and persistence | No unauthorized use of private furniture. A separate save/load during an unfinished intention preserves progress and produces no duplicate rewards. |
| Player review | Inspect a few moments in the HUD and explain what each resident is doing and why without reading a trace. |

Keep focused cases in the default test tier and the full week in an explicit long run. Use additional seeds to detect dependence on one lucky meeting. Judge the outcomes above across seeds, allowing the people and order of events to vary.

## Beyond the street

**Work and money (116).** Start with a single café shift, a wage, a purchase and a household balance. Compare a staffed day with a missed shift. Customers should adapt to unavailable service, and the household ledger should explain the difference in income and spending. Check that loading during a transaction cannot pay twice. Keep basic needs attainable when funds run out.

**Generated population (117).** Let 114 supply lots, homes, workplaces, public services and reachable entrances. Coordinate assignments in one place so each bed and job has a consistent occupant. Generate residents, ties and goals from a seed, checking that each has plausible opportunities. Keep one persistent record per resident. Treat the visible body as a temporary representation of that record.

Start by measuring the fully simulated street. Then compare it with a version in which one district is unloaded. Advance distant travel, commitments and meaningful outcomes as events. Reconcile arrivals, shared meetings and inventory changes exactly once. Measure frame time, simulation time per day, memory and differences in daily outcomes at increasing populations before choosing a population target.

## Getting started

Run `fdbot task list --label living-town` for the current breakdown. The independent starting points are `geogen.115.1` for goal persistence and `geogen.115.2` for public places. The first integration test is a resident whose trip is interrupted and who tries again when the destination becomes available.
