# Why social interactions in The Sims feel believable, and what geogen can take from it

Research notes, 7 December 2026. Nothing was built for this.

## How far to trust this

Several primary sources could not be read this session: the archived Maxis design documents (VitaBoy, character animation) returned 404, and Don Hopkins's Medium posts, Richard Evans's personality paper, the Game Maker's Toolkit transcript, the Sims wiki and most PC Gamer and GamesRadar article bodies refused automated fetches. No GDC video was watched. Each claim below is marked:

- **[read]** I read the source this session (listed at the end).
- **[snippet]** I saw only a search-result excerpt or headline.
- **[background]** from my general knowledge of the games and their modding communities, not re-verified. Treat these as leads to check before building on them.

## The short answer

The Sims does not have smarter characters than its rivals. It has five things working together, and the rivals usually have two or three:

1. **A social interaction is a staged two-person performance, not two people playing clips near each other.** Both parties are moved into a known formation, turned to face, and then play animation authored as a pair, with the outcome shown on both bodies.
2. **Every hidden number is shown.** Speech balloons with topic icons, thought bubbles, plus and minus signs over heads, mood in the posture and walk. The player never has to guess whether a joke landed.
3. **The level of abstraction is consistent.** Gibberish speech, icon topics, cartoon acting. The player's imagination supplies the conversation, and nothing on screen contradicts it.
4. **The behaviour is data that designers can write in bulk**, hung on objects and people as advertisements, so there are hundreds of interactions with small variations rather than a few expensive ones.
5. **The AI is deliberately shallow and locally coherent**, with randomness, and the player supplies the story.

inZOI raised visual realism without raising the staging and feedback to match. Paralives has a fresh conversation mechanic but thin autonomy. Second Life has no simulation under its animations at all.

## What the designers said

**Seeming intelligent beats being intelligent.** Matt Brown's 2006 talk on The Sims 2 AI was titled "The Power of Projection and Mass Hallucination". The notes give the slogan "Big A, little i". Complicated hidden reasoning reads to players as randomness, so it is not worth building. Behaviour only needs to make sense against what came just before and after; players build the long story themselves. Consistency is what makes players ascribe personality. One anecdote: a careful model for which urinal a Sim picks was replaced by a random number, and players invented personalities for it just the same. The talk also says the authoring tools mattered more than the AI. **[read]**

**Smart objects, dumb people.** Will Wright's framing is that the people are simple and the environment is smart: objects advertise what they offer (a fridge promises hunger relief), and a Sim scores the advertisements against its eight motives. **[snippet]** A former Sims designer, Charles London, adds the production side: each object carries its own behaviour, animation and sound, which is what made expansion packs and mods practical. **[read]** A person is also an object, so social interactions are advertisements other Sims carry. **[background]**

**Gibberish on purpose.** Simlish exists so players respond to emotion rather than words and do not tire of repeated lines. Real languages (Ukrainian, Navajo, Tagalog, Estonian) were tried and dropped. The Sims had roughly 3,000 to 4,000 voice events; The Sims 2 had over 50,000 lines. **[read]** Wright's later summary, that imagination fills in the conversation, is from a search excerpt. **[snippet]**

**Where the model runs out.** Richard Evans, AI lead on The Sims 3, names three limits in his later Versu paper **[read]**:

- Each Sim decides alone. Coordination between two Sims lasts one speech act (an opening and a response), and there is no continuity from one action to the next.
- A Sim's estimate of an action is far simpler than what the action does: it sees "bladder relieved", not the routing, the occupied bathroom and the frustrated exit.
- 3D animation makes adverbs expensive. A shy Sim hosting a party should have answered the door *reluctantly*, but that needs a new door animation and a new walk cycle for every adverb.

His answer in Versu was the "social practice": a shared object (a conversation, a dinner) that says what each participant may do next, while each still chooses for themselves.

## How each game advanced

**The Sims (2000).** Motives, advertisements and object-owned behaviour. The animation system (VitaBoy) had skeletons, suits (meshes) and skills (animations), and could run different skills on the same skeleton at once. **[snippet]** Socials were single exchanges: walk up, face, play a paired animation, accept or reject depending on relationship, mood and personality, with icon speech balloons. **[background]**

**The Sims 2 (2004).** The animation engine could play many actions and gestures at once, with a very large animator investment. **[snippet]** It added facial expression, head look-at, reaching by IK, memories, wants and fears, and separate short and long term relationship scores. **[background]** The design stance stayed "projection": short authored story fragments scored against the Sim's personality. **[read]**

**The Sims 3 (2009).** Up to five traits from about eighty **[snippet]**, each working as conditions that add, remove or reweight behaviour so that personality is "clearly manifest in autonomous behavior". The social model was fully data driven: designers wrote hundreds of interactions and thousands of production rules, tuned with live in-game visualisation. **[read, abstract only]** Conversations gained a running mood (friendly, boring, flirty, awkward) that gated what could be said next, and paired animations were aligned with a "jig", an invisible placed object both Sims route to. **[background]**

**The Sims 4 (2014).** Three changes aimed squarely at social believability:

- *Multitasking.* Interactions are defined by constraints (position, facing, animation slot, posture, what the hands carry, surfaces, line of sight). Two interactions can run together if the intersection of their constraints is not empty. A Sim has a set of active interactions and a queue; short sub-actions are picked by weighted random choice from whatever is compatible with everything running. It is cooperative multitasking, an illusion of doing several things at once. Animation supplies position, posture and carry constraints; tuning supplies geometry. So a Sim can sit, drink, watch TV and talk. **[read, slide text]**
- *Synchronised multi-actor animation* that survives a simulation running at low or variable rates, by decoupling presentation from simulation. **[read, abstract only]**
- *Emotion on the body.* Emotion gates which socials are offered, and an angry Sim changes the way they walk and move. **[read]**

Conversations became persistent groups with their own geometry. Modders tune files for social geometry and groups, and one well-known mod exists because the stock tuning makes Sims hop between chairs and get pulled into group chats; it narrows the facing arc from 360 to 240 degrees so nobody turns to talk to a person behind them, and makes the speaker look at each listener. **[read]** Another reports that the jig blocks routing so passers-by walk around a talking pair. **[snippet]** The lesson: even in The Sims the "effortless" result is a lot of tuning, and it still misfires.

## Why the others fall short

**inZOI.** Krafton's own player survey put "awkwardness" (unnatural relationships, interactions and emotions) among the top complaints. **[snippet]** PC Gamer's reviewer called Zoi-to-Zoi interaction "incredibly stilted" with tonally jarring topics. **[snippet]** London calls it polished but largely humourless, and says direct control of characters loses the sense of an inner life. **[read]** Animations do not adapt to body shape, so limbs clip. **[snippet]** My reading: realistic faces and readable text dialogue remove the gap that imagination fills in The Sims, so every missing reaction and repeated line is noticed.

**Paralives** (early access since May 2026). Conversations use a hand of cards drawn from mood and the conversation's direction, on a meter that stops interaction spam. Reviewers like it. **[read]** They also call autonomous behaviour barebones and the social content thin. **[snippet]** It solved the player's side of conversation before the Sims-to-Sims side.

**Second Life.** There is no behaviour layer. Animations are overrides and pose balls that replace whole animation states, combined only by upload priority, and nothing generates a reaction in the other avatar. **[snippet for the mechanics; the conclusion is mine]**

## A Sims 1 developer's view (comment supplied by Steve)

A forum comment signed "irk/Eric Hedman", who says he worked on the original game and its expansion packs alongside programmers Don Hopkins and Patrick Barrett III, and prototyped pets with Ben Thompson. I have not verified the identity; the points stand on their own:

- The recurring mistake, in his words, is "favoring realism and looks over interaction". He puts EA, Life By You, inZOI, the Second Life offshoots and IMVU in that group.
- Two-person contact was the hard part. He describes "how much failure and sadness" went into making handshakes between Sims work, on a grid and at under ten frames a second, and says it took "lots and lots of trial and error to make things feel good and fun".
- Social animation needs commitment and planning, and a dedicated interaction prototyping effort. Without experience, the pull is to spend on world building and expansion instead.
- Later teams assume it is easy because it was done before, and rarely ask the people who did it.
- Trying to do everything at once is what makes it very hard. He thinks Paralives has gone further on social than others of its kind, and hopes it goes deeper on person to person.

This matches the findings above (staging and paired animation are the core; realism is a trap) and adds a process lesson: the result came from iterating on individual interactions until they felt right, not from a system design.

## What this means for geogen

Geogen already has most of the machinery the later Sims games needed, in places in a better form:

- **Advertisements and autonomy:** affordances with `advertises`, needs with urgency, wants, a planner that chains affordances. The planner also sees `requires`, `takes`, `gives` and `sets`, which is a step past the estimate problem Evans describes.
- **People as objects:** `offers:` is exactly "an affordance a person carries".
- **Multitasking:** motion channels with require, claim, prefer and share, overlays that pause and resume, and layered motions over walk clips are the same idea as Sims 4 constraints, working at the animation layer.
- **Object-owned contact:** grips and `touch:` points on assets, IK to them, QA across body extremes. Because reaches are solved rather than baked, geogen should not get inZOI's body-shape clipping.
- **Direction:** the order queue and `play: {as: people}`.

The gap is the social performance itself. Today `chat` is: walk to a pace short of the partner, face, look, wait; the partner waits turned towards them. That is the single speech act without the speech. In priority order:

1. **Make a conversation a shared object.** A small runtime-neutral "practice" (Python reference plus traces, like the planner) that holds the participants, a running mood, and whose turn it is. Each turn picks a short exchange by weighted random choice from those the mood, relationship and traits allow. This gives continuity and coordination, the two things Evans says The Sims lacks.
2. **Stage it.** Reserve a formation on the floor before anyone moves: check clear space, give each participant a spot and facing, keep others' paths out of it. Two people face each other; three or more stand on an arc; a seated person stays seated and joins by gaze (already the case). Limit the facing arc so nobody talks to someone behind them.
3. **Pair the motions.** Let a motion's role bind another person and their contacts (a hand, a shoulder) and run both bodies from one clock. Handshake, hug and high five then come from the existing IK and grips.
4. **Always show the reaction.** Every exchange needs an accept and a reject on the listener, plus idle listening (nod, laugh, lean in, glance away) on the gaze and overlay channels. The 36 emotes are the raw material.
5. **Add the feedback layer.** Icon balloons for topic and thought, plus or minus over the head, non-verbal vocal sounds. This is cheap and is probably the biggest single gain; it also suits the stylised faces already chosen.
6. **Use the adverb advantage.** Motions are parametric, so "reluctantly", "angrily" or "tired" can be parameters (speed, lean, head drop, gesture size, walk timing) rather than new assets. This is the one place geogen can do something The Sims found too expensive.
7. **Talk while doing.** A conversation should claim only the gaze and prefer a hand, so it runs over eating, sitting and carrying.
8. **Extend review tooling to two actors.** Per-scenario metrics such as facing error, distance held, share of time with gaze on the partner, and dead time with nobody moving. Brown's point that tools mattered more than AI applies.

A process note from the Sims 1 developer's comment: start with one interaction, a handshake, and iterate on it in the review tool until it feels right across body sizes before generalising. The handshake was the hard case for them and it exercises steps 2, 3 and 4 together.

Things to avoid: deeper reasoning the player cannot see, realism in faces or dialogue text, and long authored conversation scripts.

## Sources

Read this session:

- [Notes on Matt Brown's AIIDE 2006 talk on The Sims 2 AI](https://www.kmjn.org/notes/sims2_ai.html)
- [Evans and Short, "Versu: A Simulationist Storytelling System" (2014)](https://www.cs.uky.edu/~sgware/reading/papers/evans2014versu.pdf)
- [Ingebretson and Rebuschatis, "Concurrent Interactions in The Sims 4", GDC 2014 slides](https://www.slideshare.net/clairehyunjunglee/concurrent-interactions-in-sims4-by-peter-ingebretson) and [coverage of the talk](https://simscommunity.info/2014/03/21/multitasking-in-the-sims-4/)
- [Richard Evans, "Modeling Individual Personalities in The Sims 3", GDC 2010 (abstract)](https://gdcvault.com/play/1012294/Modeling-Individual-Personalities-in-The)
- [Brian Bell, "Multi-Actor Behavior Sequencing in The Sims 4", GDC 2014 (abstract)](https://gdcvault.com/play/1020202/Multi-Actor-Behavior-Sequencing-in)
- [Game Developer, "The art of injecting emotion into The Sims 4"](https://www.gamedeveloper.com/design/the-art-of-injecting-emotion-into-i-the-sims-4-i-)
- [Shacknews, "How The Sims 4 is aiming for more subtle sim behavior"](https://shacknews.com/article/80862/how-the-sims-4-is-aiming-for-more-subtle-sim)
- [Wikipedia, "Simlish"](https://en.wikipedia.org/wiki/Simlish)
- [Mod The Sims, "Less 'Musical Chairs', No Group Chat"](https://db.modthesims.info/d/541132/less-musical-chairs-no-group-chat-v4-1-15-55.html)
- [FRVR, interview with former Sims designer Charles London](https://frvr.com/blog/news/og-the-sims-designer-explains-why-theres-no-real-competitors-created-a-business-around-the-relentless-delivery-of-content/)
- [Punished Backlog, Paralives early access preview](https://punishedbacklog.com/paralives-preview-early-access/)

Seen only as search excerpts or headlines:

- [PC Gamer on inZOI's player survey](https://www.pcgamer.com/games/life-sim/inzois-biggest-problems-right-now-are-overwhelmingly-the-fact-its-lacking-simulation-content-and-its-painfully-awkward-social-interactions-player-survey-reveals) and [PC Gamer's inZOI critique](https://www.pcgamer.com/games/life-sim/inzois-attempt-to-do-everything-has-left-it-a-shallow-imitation-of-the-sims-and-im-not-sure-it-understands-what-makes-those-games-so-special-in-the-first-place/)
- [GamesRadar inZOI review](https://www.gamesradar.com/games/simulation/inzoi-review)
- [PC Gamer on Paralives early access](https://www.pcgamer.com/games/life-sim/paralives-early-access-features/)
- [GameSpot, The Sims 2 Designer Diary #3](https://www.gamespot.com/articles/the-sims-2-designer-diary-3/1100-6075605/)
- [Evans, "Representing Personality Traits as Conditionals"](https://philarchive.org/archive/EVARPT)
- [Second Life wiki, Animation Priority](https://wiki.secondlife.com/wiki/Animation_Priority)
- [TechRadar on Simlish](https://techradar.com/news/simlish-how-an-improv-game-turned-into-the-most-recognisable-language-in-gaming)

Worth reading by hand, since they refused automated access: Don Hopkins's posts at donhopkins.medium.com, the Maxis design document archive (VitaBoy overview, Tech Design chapter 12), and the GDC Vault videos of the Evans, Ingebretson and Bell talks.
