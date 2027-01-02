# 0028 Conditional edges on the unified Event graph

| Field | Value |
|---|---|
| Status | Implemented. Pending review. |
| Decisions | Extends [0008](0008-canonical-normalization.md), [0011](0011-eventeffect-guards.md), [0017](0017-edge-derivation-native-then-haiku.md), [0021](0021-pipeline-superstructure-card-strategy-engine.md) and [0026](0026-unified-event-graph.md). |
| Code | [Extraction](../../pipeline/pipeline/transforms/strategy/card_extraction.py), [schema](../../pipeline/pipeline/transforms/strategy/card_rules.py), [fragments](../../pipeline/pipeline/transforms/strategy/fragments.py), [bindings](../../pipeline/pipeline/transforms/strategy/bindings.py), [walk](../../pipeline/pipeline/transforms/strategy/conditional_edges.py), [projection](../../pipeline/pipeline/transforms/strategy/relay.py) |
| Tests | From `plugins/make-magic/pipeline` run `uv run --extra dev pytest pipeline/transforms/strategy/tests/{test_conditional_edges,test_bindings,test_fragments}.py`. |

## The question

A land search and a landfall trigger share an Event. Can the **same land** satisfy both?
For Farseek the producer asks for a Plains, Island, Swamp or Mountain. Hazezon asks
for a Desert you control. A deck with an ordinary Plains and an unrelated Desert has
no qualifying fetch from Farseek. A single land with both types would qualify. Testing
the sorcery or joining the names of the two attributes loses this distinction.

## Decision

Keep a detail when it changes which static interactions are possible. Keep other details
in the source evidence. Leave payment, availability and the actual game state conditional.
No agent chooses the outcome of an edge during traversal.

1. Native actions come from card characteristics. Phase A supplies missing ability information
   in **one extraction per Oracle identity**. The [instruction prompt](../../pipeline/pipeline/transforms/strategy/prompts/extract_instructions.md)
   sees one intrinsic source with numbered lines. Each branch pairs at most one trigger with
   one output. Multiple branches can cite the same line. There is no global join of every
   trigger on the card with every result. A line must be represented, explicitly ignored as
   irrelevant, or marked unsupported. A line with partial support can have branches and a gap.
2. A fragment constrains the participating object. It is a bounded, local subset of Scryfall
   syntax. Use type terms, single-color inclusion, numeric mana value or power/toughness,
   negation, grouping and conjunction or disjunction. Empty means no extra card restriction.
   A fragment error blocks every dependent instruction. The compiler matches effective characteristics
   on a single object. A combined face, absent color, variable power or unspecified X cannot
   establish a comparison. This language is separate from the carrier query in ADR 0009.
3. Identity, controller or player, origin, ordinal, token status and other bindings belong to
   the Event. An additional guard can compare named participants, inspect another object
   or ask for characteristics at resolution. Never fall back from a missing object to the
   ability's source. A contradiction blocks the branch. A missing required fact leaves it
   unresolved. Only an affirmative match admits a path. Setup prose has no executable role.
4. Phase B binds positions in the supplied deck. A source can affect itself, select a card,
   create a token with its own characteristics or act on a player. A created creature token
   can supply creature entry. A Treasure cannot. Normal actions and activated abilities have
   separate identities. Follow a path with `graph.downstream(path)` to continue through its
   exact receiving branch, including when two abilities share a holder.
5. A spell cast or copied can reach the shared spell-on-stack Event. A copy cannot supply
   a cast. Each projection keeps object identity and checks its own ordinal. An unspecified
   controller can match either side only if one concrete actor satisfies both endpoints.
6. `identify_engines` exposes the qualified graph and narrows covered catalog pairs in the
   relay walk. A match needs one witnessed supplier and listener in the claimed direction.
   Missing coverage and standalone reusable attributes retain structural candidates.
   Only `report.conditional.paths` proves an individual link under its listed conditions.
   The aggregated engine view and its SCCs describe topology. They cannot prove an
   executable combo. The frozen `compute_facts` and `resolve` path remains independent.

[0033](0033-card-filters-and-bound-predicates.md) assigns each restriction
to its evaluator. The graph binds the land that entered, a fragment checks
its Desert subtype, and a controller comparison uses the bound player.
Both checks must hold for the same entry.

### Attachment roles and evidence

Keep CardAttributes and Events as the two kinds of node in the engine graph.
Use the [role bindings](../../pipeline/pipeline/transforms/strategy/attachment_roles.py)
and [shared rules](../../pipeline/pipeline/transforms/strategy/attachment_rules.py)
to check a concrete path. Only a producer can supply a new choice of object.
A listener can restrict the choice. Use one object for every reference to the
same role. The source of an instruction can differ from the object it moves.

| Interaction | Main participant | Other evidence |
|---|---|---|
| An Equipment attaches | Recipient | `Path.linked` identifies the Equipment. Its controller can differ from the recipient's controller. |
| An Aura enters attached | The entry concerns the Aura | An explicit recipient selector on the entry identifies the proposed recipient. The attachment Event uses the reverse orientation. |
| The enchanted creature taps | Tapped creature | `attached_to=$object` on this holder requires a legal attachment route. Two Auras need separate evidence. |
| The enchanted creature deals damage | Victim | `attached_to=$dealer` checks the actual dealer. A different spell can cause the damage. |
| The result names the attaching object or dealer | That same object | `Path.inherited` keeps the participant of the incoming branch. Use `downstream` to follow it. |

An Aura spell supplies a possible attachment through Enchant. All Enchant
restrictions apply together. An omitted restriction leaves a gap. A separate
Equip activation can supply a different price or a different target restriction.
A third party can move an Equipment independently of its Equip restriction.
Check protection on the pair and Shroud on targeted routes. Keep the activation,
its price and the recipient together. A derived token uses its own holder identity.

A current attachment is a prerequisite. It never emits a fresh attachment Event.
`Path.attachment_routes` cites possible enabling actions. These are alternative
ways to meet each holder's requirement. They do not add deck slots or imply
payment. The tap and untap checks use the same recipient. A repeated paid use
does not establish an infinite loop.

An instruction's `conditions` can explain an encoded restriction or cite a
remaining prerequisite. Admission can require a literal citation. Traversal
cannot use the text as proof. If an action both returns an Aura and attaches
something, require recipient evidence on the entry before admitting that path.
Co-occurrence alone cannot identify who attaches to whom. A missing selector
leaves that return unresolved even if another ordinary entry is legal.
A recipient filter can establish static eligibility. It does not establish
identity across an arbitrary sequence of earlier zone changes.

These checks cover supported object bindings. They do not infer a missing
target, resolve arbitrary changes of control, or determine a player's choice.
The deck walk retains the existing player roles. It cannot distinguish two
specific opposing seats. Unsupported Fortification and Reconfigure cases
remain unresolved. The author uses extraction version 13 and derivation
version 12. Refresh stale records explicitly. Replaying earlier answers tests
the reader independently of changes to the author prompt.

Run the offline cases in `tests/test_attachment_{rules,paths,participants}.py`.

## A target and the action selecting it

Keep CardAttributes and Events as the graph nodes. The join binds the targeting action,
its controller, the selected permanent and that permanent's controller together.
A source-relative restriction must hold for the same assignment as the listener.
`opposing_targeters` explicitly sets the perspective of the selected sources for a
targeting comparison. No card silently becomes an opponent's action in a deck walk.
An actor-preserving result on a player follows the targeting controller. A result on
the same object follows the selected permanent.

Use an authored `became-target` output, or the shared Equip activation or Aura cast
rule. An effect on a permanent alone does not prove targeting. A cast-only listener
needs a cast spell. A redirect requires an eligible original action. A redirector's
own cost and controller cannot supply that action. Check Shroud, unconditional Hexproof
and supported protection qualities on the selected object. An unknown protection
quality stays unresolved. Recheck the selection on matching battlefield results of the
same action and mode, including a derived death. This join uses the exact printed
selector fragment. It cannot establish arbitrary identity across different selectors.

Ward triggers on the targeting action. Its counter requires that same action, a compatible
kind, a counterable object and an unpaid Ward cost. A copy can be countered without
putting a card in the graveyard. Direct queries and downstream traversal use the same
bound action. There is no generic Ward output on every spell in the deck. Unsupported
external actions cannot be named as deck objects.

### Responses to a targeting action

The once-per-card author identifies which spell or ability the response can select,
whether it must have a single target, and which player or controlled permanent it
can protect. Keep the printed command with its effect. The original instruction
supplies targeting, required count and player evidence. Preserve an unknown count
for variable or optional choices. A card filter still uses a Scryfall fragment.
The reader can reject a contradictory citation. It cannot invent a missing restriction.

Call `graph.response(response, action, target=old, replacement=new)` on admitted
branches. Use the original selector branch for a permanent and a player role for
a targeted player. Both permanent arguments are printed positions. In this comparison
`opposing_targeters` identifies the opposing positions, including proposed objects.
The query checks one specified slot on demand. It never enumerates configurations
or treats the responder as a generic source of counters.

- `selected` says whether the response can select the original action. A spell
  with no targets can be selected by an unrestricted change but has nothing to move.
- `possible` checks the proposed change or conditional counter. Both the original
  and replacement must meet the same selector and permissions. A change must use a
  different position. A restricted counter checks the selected action's kind and
  protected participant. Missing evidence stays unknown.
- `paths` lists triggered responses to a newly chosen permanent from the original
  source and controller. Changing a target never supplies a new cast. Ward can
  follow the original action. These are conditional paths, without a resolution order.

The query does not establish a complete legal combination of multiple choices,
arbitrary copy chains, active protection grants, or a separate result's right to
use an earlier result's object. A common action and equal card filters alone cannot
establish that last relationship.

For direct targeting benchmarks, distinguish a surviving positive witness, a conflict
between runnable selectors, and a reviewed absence. Only an independent expectation
with its required source evidence can certify absence. Missing or partial evidence
cannot earn a negative. Keep these judgments separate from the response query.

Run `tests/test_{response_contract,target_responses,target_verification}.py` offline.
See [Comprehensive Rules](https://magic.wizards.com/en/rules) 115.7, 115.9 and 702.21.

## Earlier Events can enable an outcome

Use `requires` on the instruction for a shared prerequisite, including the activation
payment, or on an effect for a local prerequisite. Each authored scope allows one positive
earlier Event in the current turn. Preserve its exact printed clause and the trigger
or schedule separately. Validate the citation against the owning ability. The clause
never selects an Event or passes a predicate at traversal time. Extraction supplies the
participant, actor, fragment and applicable zone or token restriction.

`ConditionalGraph.requirements` exposes potential suppliers and unresolved candidates
separately for each dependent branch. Creating a token can support an end-step draw.
It does not fire that draw. A prerequisite cannot start a relay. One eligible supplier
does not establish a printed threshold, actual payment, order of play or probability.
Absence of a supplier in the deck cannot rule out an external occurrence. For a
restriction on the selected object itself use the participant guard. A cast-entry guard
can distinguish native cast entry from direct placement without tracking a game.

For a recognized counter win on the holder, reuse the existing counter-use and
counter-kind checks on the admitted win ability. Derive an `on-holder` requirement
for `counter-placed` with that kind on that same permanent. This requirement can
span turns. Only the reader can create it. Preserve the threshold in the cited
source. A placement may contribute to it, and proliferate may add to an existing
counter. Neither establishes a win. Unknown kinds and other goal wordings still
need separate evidence.

Conditions outside these checks remain visible and conditional. A surviving output
alone cannot demonstrate complete coverage. A verification obligation can require
the exact prior inputs, including an empty list when none should exist. Omit that
field to preserve older comparisons. Test dropping a requirement while keeping
its prose, changing the actor and inventing a direct trigger independently.

Run the offline cases in `tests/test_{targeting,target_permissions,prior_events,required_event_contract}.py`.

### How a branch reaches the engine report

A demonstrated input can add a producer under its trigger-to-output direction.
Group the witnesses by card position. Count T'Challa once for cast-to-counter even if
28 different spells can supply the input. Reuse the stack's node admission rule and
commander weight. One-way support gives the deck a producer without creating an
unconditional reverse connection.

Check return paths on vertices keyed by deck position, line and branch. Where the
complete set of catalog gate carriers has an extraction, only a witnessed cycle can
keep that relay shortcut. A witnessed cycle can also supply a relay when the
catalog lacks the gate. These additions live in a deck-local copy of the catalog.
They never change the shared data. The coarser structural fallback remains available
where evidence is incomplete. A role derived from a specific source supersedes the
older inferred role for that source, including after an explicit negative correction.

## Evidence and limits

| Case | Required distinction |
|---|---|
| Kilo | Paying a tap cost with Kilo or tapping Kilo with an effect can supply the trigger. A land tapping itself cannot. Tapping a creature does not activate an ability it was granted. |
| T'Challa | Entry or attack produces Vibranium. Your `t:artifact mv>=4` cast places counters. The cast has no route to the token branch. |
| Chani | Ordinary entry and the conditional Desert bonus are siblings. To check the second use the same object's characteristics at resolution. Never assume that a type grant persisted. |
| Gimli | Test `t:legendary` on the new creature and compare its identity with the listener. A legendary source cannot make an ordinary token legendary by association. |

A validated response establishes the source, allowed structure and executable tests.
The author can still misunderstand an ability, omit a clause on a covered line or label it
irrelevant. Keep these records provisional. The local evaluator has no access to a board,
a remote query service or an inference backend. An unresolved branch is a request for
specific additional evidence. A positive path claims compatibility under its prerequisites.
Neither path counts nor cycles certify assembly, frequency or an infinite result.

### Source coverage and mechanical meaning

Coverage asks whether the author accounted for each numbered line. Semantic completeness
asks whether the evidence preserves the distinctions that can change an answer within
the supported scope. A record can cover every line and still omit a condition such as
“if it isn't a token.” A faithful record can also face an unknown participant fact.
These failures belong to extraction and Event binding respectively.

On the initial response, record unaccounted line numbers as unsupported. Never infer
that a missing line was irrelevant. Admit a partial answer only when independent
evidence survives the normal checks. A shared header gates its modes, including
consecutive bullets whose author left out the header reference. The outline can
withhold a proposed interaction. It cannot supply a missing trigger or cost.

Vaultborn Tyrant illustrates the boundary. An omitted first line leaves a visible
coverage gap while the entry branches and conditional copy remain usable. The
nontoken restriction on the death trigger still requires evidence at the Event.
See [the captured regression and controls](../../pipeline/pipeline/transforms/strategy/tests/test_extraction_omissions.py).

### Admission by independent source group

The modern author supplies instructions. The [archive prompt](../../pipeline/pipeline/transforms/strategy/prompts/extract_card_branches.md)
only supports replay of older branch captures. Validate the whole response first.
If validation fails, isolate groups connected by a shared printed line, header or mode.
Apply the same checks to each group and then to the assembled record. Reject malformed
envelopes, ambiguous source references and repairs with no useful evidence. A failed
group leaves unsupported lines and a reason. Keep the original instruction indices
so the remaining costs and branches have stable identities. Never discard a filter
to save a result. An omitted or rejected group cannot overwrite a current record.

### Derive the distinction that changes an answer

- An entering object carries its origin and known tapped status across typed and
  general entry projections. A tapped entry supplies no tap transition.
- Record the source kind, cost and result separately. CR 605 classifies the whole
  ability. A mana result can come from a spell, a loyalty ability or a landfall
  trigger. None qualifies as a mana ability. A listener that checks CR 106.12a
  requires the producing holder's own tap symbol and a qualifying mana ability.
  Incomplete activation evidence leaves this distinction unresolved.
- A supported standalone keyword has a source line, name and printed parameter
  where applicable. A reviewed definition generates the ordinary instructions.
  Use the same checks for each derived result. A grant has its own recipient.
  Reject a contradictory parameter or a second expansion of the same receipt.
  A missed keyword leaves a gap. Never invent an ability from a card tag.
- Use the [pinned rules](../../pipeline/pipeline/transforms/strategy/data/rule_sources.json)
  and a tested interpretation. A new definition needs a positive example, a
  disqualifying neighbor, a variant without reminder text where applicable and a
  path through the actual consumer. Check the keyword and its expansion separately.
  Apply the same scope to each side of any direct-text comparison.

## Storage and refresh

`ProvisionalAttributeStore.cards` stores a whole record per Oracle ID under
`cards/<sha256 of oracle_id>.json`. Record the lines, input fingerprint, model ID and
extraction version. Reuse also includes empty and explicitly partial results. Input or
extraction-version changes invalidate reuse. A deck role, a new neighbor or a derivation
change only requires a fresh walk. Phase A takes a per-identity lock on POSIX, rechecks
the cache and publishes by atomic rename after validation. Failed replacements preserve
the prior record. Recovery applies only to a fresh answer. A forced refresh with
omissions cannot replace a current record, and cache reads still require full line
accounting. A stale record never supplies a branch. Shared CardAttribute and
Spellbook records retain their JSONL format and independent verification lifecycle.

See the [consumer contract](../strategy-engine-output-contract.md#conditional-event-paths)
for opt-in extraction, deterministic replay and correction.

## Token holders and conditional copies

[ADR 0029](0029-shared-mechanics.md) extends this binding to intrinsic token
instructions and additional cast payments. It separates the shared card definition
from the individual creation routes and deck positions.

A creator and the object it creates can pay different costs. A token row describes
a holder template per producing branch, with multiplicity. Trace an intrinsic mana
route to the maker and rule. Trace a continuous grant to its own branch. A spell
filter belongs to that mana route. Two routes requiring the same tap are alternatives.

An activated choice references its header and mode. Require consistent known payments.
A selection copies one eligible surviving template at a time. This finite expansion
preserves alternative sources without taking a transitive closure of copies of copies.
Use the normal Event join for entry. Do not pool modes, assume that a cost was paid,
or interpret a return path as proof of a repeatable combo.

A death observation binds the victim and damage participants on both sides of the join.
Use the trigger's guards, including identity, control and the supplied turn relation.
Derive supported inherited self-entry branches only on a positive match. Their printed
source is still the original card. Their holder is the newly created token. Check
external listeners against the resulting types. Keep spell copying separate. Contradicted
inputs suppress the result even if a definition is unavailable. Missing evidence can
leave an explicit replacement type visible as a conditional template without certifying
the inherited ability. Withhold expansion of a partial instruction on a disputed line.

These are deck-local derivations on the unified Event graph. CardAttributes, Event
identity, parity fixtures and Engine election use the existing contracts. The
[consumer guide](../strategy-engine-output-contract.md#token-evidence) describes the
supported slice and its limits. Run `pytest -k 'rule_derivation or rule_sources or selected_face'`
from the pipeline package to exercise the controls.

## Verify meaning separately from admission

A source can be well formed while its effect is incomplete. Compare the resulting
[qualified graph](../../pipeline/pipeline/transforms/strategy/conditional_edges.py) with
[independent source obligations](../../pipeline/pipeline/transforms/strategy/semantic_verification.py).
A positive example requires an eligible branch. A negative example requires every
matching branch to reject the participant. Missing branches and unknown facts fail
verification. Check the payment, the corresponding Event, and the consequence on the
same numbered instruction separately. They can fail independently.

- A graveyard origin does not imply entry. A return to the battlefield projects to the
  eligible entry Events on the selected object. Keep the origin and the actual subject.
  A return to hand does not supply entry.
- A static grant can have its own recipient restriction. For a known Fabricate grant
  to nontoken creatures you control, bind the eligible printed holder before deriving
  the counter and Servo alternatives. Keep the grantor's position, line and branch in
  `granted_by`. A permission does not prove activation or a chosen mode. Named grants
  without a supported definition supply no invented effect.
- A transfer from a land you control to a creature has two participants. A guard checks
  the land and its controller. Restricting the creature to your side changes the answer.

The [source panels and replay instructions](../../pipeline/pipeline/transforms/strategy/tests/fixtures/semantic/README.md)
are part of the ordinary offline suite. They test the reviewed scope. Admission without
independent expectations still cannot certify semantic completeness.
