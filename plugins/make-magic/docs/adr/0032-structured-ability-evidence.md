# 0032 Preserve card evidence across changes to the extraction contract

| Field | Value |
|---|---|
| Status | Accepted for development. Runtime promotion requires paired fresh evidence. |
| Builds on | [0028](0028-conditional-event-edges.md), [0029](0029-shared-mechanics.md), [0030](0030-source-ability-identity.md) and [0031](0031-named-results.md) |
| Producer | [Author](../../pipeline/pipeline/transforms/strategy/card_extraction.py), [declarations](../../pipeline/pipeline/transforms/strategy/ability_contract.py) and [compiler](../../pipeline/pipeline/transforms/strategy/ability_compiler.py) |
| Consumer | [Observation](../../pipeline/pipeline/transforms/strategy/graph_observation.py) and [benchmark](../../pipeline/pipeline/transforms/strategy/benchmark_contract.py) |

## Why a fresh author matters

A new reader can process every old answer while the new author forgets a
previously verified mechanic. A valid response can also join the wrong
participants. Test the author and reader together, replay identical bytes
to isolate reader changes, and preserve the reason for each lost witness.

## Decision

Use the existing Event names in the complete card declaration. The four
ability kinds carry their own inputs. Named declarations and result references
identify participants. One ability can have several triggers and several
effects. Preserve the original ability and its cited lines through each
projection. Ability identity belongs on the edges of the existing graph.
Joining through a shared ability node alone would let a result in one
mode borrow the price or participant of another. Declare each Participant
where it is supplied and reuse its reference within the permitted scope.

Generate the provider schema from the Pydantic declaration. A live author
requires structured generation. Reject malformed responses before writing
a record. Keep archived instruction replay explicit and separate from
live generation. A failed refresh must preserve the usable record.

Put `kind` first on every ability and `event` first on each Event shape.
Give shared fields a consistent relative order. Keep this order in the
Pydantic models and include it in the author fingerprint. JSON objects
compare equally across key orders, but a provider can generate them in
different sequences. Verify the emitted wire order separately from the
semantic result.

Compilation checks the source, resolved references and executable filters.
A missing shared payment invalidates every dependent effect. A missing
result prevents using that result as a supplier. Keep independent verified
evidence and report the gap. Some historical checks still operate at line
granularity. Keep that limitation visible until the evidence for each
dependent effect can replace them.

For canonical extraction 45 and derivation 71, keep a known operation
when only one eligibility test is unavailable. Attach that test to its
binding as described in [0033](0033-card-filters-and-bound-predicates.md).
The compiler reports its source line and JSON pointer. The card remains
incomplete. A warning in `unsupported` documents a limitation and has no
executable meaning. A refresh that introduces a new unresolved restriction
needs review even if the same line already had a warning.

Distinguish a possible interaction from a completed occurrence. A loss
of life can supply a trigger. To read how much life was lost, require
the positive amount on the matching occurrence. Zero produces no loss.
An absent amount supplies no completed loss. A cast's effective X can
specify the loss for each opponent without establishing the sum of the
losses across opponents.

A shared mechanical rule can expand a declared operation. A land-play
allowance is evidence of permission. It cannot serve as the land entering
the battlefield. A redirection to the source still needs an original action
for which the source is an eligible replacement. These are static checks.
The graph does not decide what happened during a game.

## What counts as proof

Observe the compiled card before pairing it with listeners. Ask the real
graph about specific assignments, dependencies and exclusions. Count an
unknown separately from a checked incompatibility. Preserve the distinct
identity of each ability even if two outputs produce the same Event.

Report each failure at the boundary that owns it.

| Question | Disposition |
|---|---|
| Can a faithful declaration reach the required consumer? | A missing representation or unsupported operation is a platform gap. Keep the obligation visible. |
| Is this declaration valid? | Reject an invalid citation, incompatible reference or out-of-scope operand. Identify the dependency and preserve independent results. |
| Does this assignment qualify? | A demonstrated mismatch is false. Missing required evidence is unknown. Zero is evidence. |
| Is the declared rule faithful to the card? | Compare behavior with independent whole-card expectations, including near misses. A valid declaration can still be wrong. |

Run the reviewed declaration and the extracted one through the same
consumer. A platform gap and an authoring error can coexist. Verify familiar
compositions with regression and transfer cases. Reserve additional
interpretation for genuine novelty.

Use complete public fixtures and adverse controls. For a positive, remove
a required supplier, change an eligibility restriction, then restore the
original evidence. An unrelated witness must never rescue the changed
assignment. Basic and Linked can help locate missing evidence. They omit
some restrictions and can count different representations of a mechanic
as different facts. Neither projection certifies a whole card.

Keep independent answers to these questions.

| Question | Necessary evidence |
|---|---|
| What does the card do? | Review every source clause against the rules, including exclusions and shared dependencies. Keep the expectation even if the schema lacks a way to express it. |
| Does the reference encode that interpretation? | Trace each obligation to the typed declaration or a shared rule. Mark an unrepresentable obligation explicitly. A correct interpretation can have an incomplete encoding. |
| Does a fresh extraction preserve it? | Compare the full first delivery with those obligations. A valid schema and clean compilation can both miss an ability. |
| Can the graph use it? | Exercise positive assignments, wrong participants and missing suppliers through the consumer. Restore the evidence and require the witness to return. |
| Is the result stable? | Replay identical bytes to isolate deterministic changes. Repeat fresh inference on the same sources to measure author variability. Report individual gains and losses even when the total is flat. |
| Does the change transfer? | Test independently selected unfamiliar cards and exclusions. Once used for tuning, a case serves as a regression control. |

Pin the inputs, schema, prompt, versions, reference revision and delivery
receipts. Preserve raw replies separately from any migration or repair.
Report missing deliveries against the full roster and compare paired
answers on their common denominator. A deliberately difficult panel
can expose a regression without estimating its prevalence.

## Participant evidence

Resolve every typed card through the same path. A selection can supply a
later object, its owner or its controller before a move. Renaming the
result, changing the action kind or adding an independent ability must
preserve that identity. The recipient of a benefit and the creature whose
power determines its size must have compatible evidence.

A trigger that refers to a particular earlier result must observe that
result on a qualifying participant. Returning that card keeps its identity.
Selecting another target after the trigger fires permits a new choice.
An unrelated producer of the same Event cannot satisfy the dependency.

Keep a token's definition separate from evidence that its maker can create
it. Prove the maker's dependencies before allowing another action to use
the token. Each creation route retains its own controller assignments.
Resolve dependent creation routes until no new controller is supported.
An isolated cycle supplies no starting evidence. Deck order has no bearing
on the outcome.

### A choice establishes one binding

A declaration under an ability's `targets` names a Participant. Its
eligible domain, count, grouping and targeting flag answer different
questions. Choosing one Dwarf and attaching any number of Equipment
to it establishes one shared recipient, even if no Equipment is chosen.
Only targeting supplies a targeting Event. Two candidates with the same
printed characteristics can still represent different occurrences.

Use [participants](../../pipeline/pipeline/transforms/strategy/participant_assignments.py)
on the compiled graph to test a proposed assignment. Supply the original
holder, the trigger's evidence and the correct snapshot when needed.
Resolve an announced X from its supplier. A missing X leaves the count
unknown. Zero is a known quantity. One valid assignment proves possibility.
Ruling out all options requires a complete pool. An absent match in a
partial deck search cannot prove that a mandatory choice was impossible.

Follow [0033](0033-card-filters-and-bound-predicates.md) for Scryfall
filters, graph binding and CEL evaluation. Traversal retains the witnesses
and their provenance.

An immediate cause comparison includes the ability and its holder.
Removing the cause leaves its comparison unknown. Preserve exact numeric
ordering and distinguish missing evidence from a failed evaluation.
A CEL error must surface explicitly. Leave game frequency and likely
choices to later analysis.

### Players supplied by the triggering Event

Derivation 34 keeps extraction version 22. Resolve a named player's
restrictions against the incoming Event on that ability. The same
conditions govern proposed members and the eligible pool for `each`.
A player role can stay symbolic. No game roster is required.

- On damage to a player, `distinct_from: ["trigger"]` excludes that
  recipient. A damage source with `{"from":"trigger","role":"source","via":null}`
  follows the original dealer, independently of the recipient and
  ability holder. This link does not make the next hit combat damage.
- For each player attacking the same defender, bind the group to the
  attack's player destination. Use a non-targeting named player
  declaration with count `each` and this eligibility guard.

```json
{
  "slot": "object",
  "fragment": "",
  "snapshot": "resolution",
  "mv_above": null,
  "bind": [{"fact": "attack_target", "op": "eq", "value": "$trigger_destination"}]
}
```

Supply resolution attackers to `graph.participants` as a candidate pool.
One occurrence must bind both its controller and the original defender.
Several qualifying attackers still give one membership per controller.
An enchantment's attachment restriction belongs on the incoming trigger.
A token creator references the selected player through the token's
`controller` role. A draw references that player as its `subject`.
The ordinary walk leaves a guarded reward unresolved when it lacks
the assignment. This also applies to effects of that token and any
proposed multiplier. A separate reward for the holder remains independent.

### Replacement on an occurrence

A [replacement](../../pipeline/pipeline/transforms/strategy/replacement_rules.py)
cites a printed clause. A local change links results in one ability.
For example, replacing the graveyard move on a successful counter
keeps the counter as a prerequisite and suppresses its displaced move.
Conditional alternatives can both be reachable. They remain exclusive
for a single occurrence. A false predicate blocks the affected route.

External modifiers qualify a pending occurrence. A token multiplier
keeps the producer, token characteristics and controller. Two distinct
eligible modifiers can modify the same creation. Applying one twice to
that occurrence must fail. Record the identities of modifiers applied
without selecting a particular game order. A multiplier alone supplies
no creation. The same principle keeps retention of unspent mana separate
from new production.

`PendingReplacement` uses the typed Event selector. The disposition
constrains what can happen to that Event. Adjustments and multipliers
change amounts, prohibitions block an operation, and substitutions
identify a supported alternate result. Prevention and damage dealt as
though the source had wither have distinct consequences. A supported
selector alone never authorizes an arbitrary transformation.

Enforce compatibility through the incoming occurrence, the disposition,
the result types, scoped references and applicable shared rules. A
substitution can introduce its own selection. A table of allowed Event
pairs would neither validate that selection nor establish its provenance.

Use `replace_pending` for a compiled producer and `external_damage`
for a supplied hit without a printed producer. The caller supplies
applicable modifiers and their order, including temporary prevention
effects. Keep the original source, recipient, amount and occurrence
through [damage resolution](../../pipeline/pipeline/transforms/strategy/damage_rules.py).
Successful prevention supplies `damage-prevented` with the preventer
and the amount actually prevented. An unpreventable hit cannot supply
that observation. `matches_outcome` checks the surviving result and
its producer. A pending proposal or a different sibling's receipt
cannot stand in for a completed result.

### Attacking and declaring an attacker

An entrant can be attacking the defender of a triggering attack.
`graph.attacking_entry` binds the entrant and defender to that combat.
It supplies no second attack declaration. `creature-unblocked` needs
evidence of the blocker declaration for that occurrence. A printed
`life-total-set` result preserves the player and value independently
of any combat damage assignment prohibition. Verify these distinctions
with the [combat controls](../../pipeline/pipeline/transforms/strategy/tests/test_combat_entry.py).

### One quantity has one supplier

Keep a fixed amount on the producing relationship. When several results
use X, link them to the same cast or activation. For a derived
amount, identify the exact supplying occurrence. Equal values from two
actions cannot establish shared identity.

Use one binding for each supplied fact across guards, amounts, costs and
modifiers. A guard can read the same counter balance as a removal quantity.
Passing a threshold does not supply the quantity. A consumer must support
the reference and its evidence window before inference can use it there.
See [0035](0035-canonical-cel-bindings.md) for the authoring and verification
requirements.

For variable costs, distinguish the symbol on the cost, the value chosen
for a particular cast or activation, any change to that value under a
shared rule and the payment actually made. The action owns the choice.
Keep the original choice available when the effective value changes.
A repeated symbol can refer to the same choice. Neither a second use
of the same ability nor a payment of the same amount supplies it.
In the canonical author contract, bind each reference on the field
that consumes it. Grim Hireling uses the chosen amount on the sacrifice
component and the effective amount on the signed change. Disorder in the
Court keeps the locked target bound separate from Investigate. The number
of successful exiles cannot supply either value. An X multiplier on a
spell-cast trigger modifies the triggering spell's effective value.
The [quantity tests](../../pipeline/pipeline/transforms/strategy/tests/test_wc_quantity_binding.py)
exercise zero, unavailable evidence, conflicting totals and other casts.
Continue to read older declarations with their original contract.

Declare a value with `ValueRef[Supplier, Property]`. Each consuming field
restricts the pair in the generated schema. Keep the role and relationship
inside `from` when the supplier is an object. A named count refers to a
selection on the same route. Keep exact, up to and each on the selection,
since the same number can have different consequences.

| Printed meaning | Reference | Evidence required |
|---|---|---|
| That much damage, or that many cards after prevention | `{"from":"trigger","property":"amount"}` | The matched damage or prevention receipt. |
| Mana spent to cast that spell | `{"from":"trigger","property":"mana-spent"}` | Payment on that cast by that caster. |
| Chosen X | `{"from":"action","property":"chosen_x"}` | The same activation or cast, before modifiers. |
| Effective X | `{"from":"action","property":"effective_x"}` | The same action and any applicable resolved modifier. |
| One plus the number paid for | `{"from":"payment","property":"action","plus":1}` | The named payment on this action. |
| Each creature in the selected group | `{"from":"group","property":"count"}` | Complete eligible membership at the requested snapshot. |
| This creature's power | `{"from":{"from":"self","role":null,"via":null},"property":"power"}` | The holder and required characteristics. |

One prevention receipt can supply both a draw and a placement. Each
recipient still needs its own proof. A different occurrence with the same
value fails. An absent value stays unknown even if the proposal includes
a plausible total. See the [binding and schema tests](../../pipeline/pipeline/transforms/strategy/tests/test_bound_values.py)
and [CEL boundary](0033-card-filters-and-bound-predicates.md).

- [Trigger quantities](../../pipeline/pipeline/transforms/strategy/tests/test_trigger_quantities.py)
  can read the damage of the triggering hit or mana spent on the triggering
  cast. An unknown amount leaves the underlying hit or cast available.
- [Population counts](../../pipeline/pipeline/transforms/strategy/tests/test_population_quantities.py)
  use a named selection at the required snapshot. An empty complete
  population supplies zero. An incomplete population cannot supply an exact
  count. Keep the sign of a change separate from its magnitude.
- [Paid spell resolution](../../pipeline/pipeline/transforms/strategy/provision_foundry.py)
  can check evidence linking a specific mana production to a proposed
  cast payment and the same spell's resolution. A later permission also
  needs the matching exile occurrence. A matching total alone proves none
  of these links.

These checks consume supplied facts. They introduce no `spends` edge,
general mana allocation, arithmetic language or simulation of a board.
Keep unsupported transformations in source evidence and withhold any
conclusion that depends on evaluating them.

### Result dependencies in direct construction

Use a participant reference when a later result selects the same object
or player. Each player who shuffles and then draws must keep their own
assignment. Use `requires[].succeeded` for an earlier success. A discard
can depend on a draw without selecting the drawing player as the card
to discard. A success dependency names one result in the same action,
mode and payment scope. It accepts no owner or attachment transformation.
Keep alternatives on the selection itself. A verified archive may use
`after` with an omitted role or an explicit action role. Migrate either
to the same named success on an offline copy. For example,
a shuffle can require a search while the land entry selects its `found`
object. Neither an unrelated action nor an unresolved selection can prove
that the search occurred.

Present both kinds of prerequisite through `CompiledGraph.requires(result)`.
An Event requirement accepts a qualifying occurrence in its scope. A
`succeeded` requirement points to the exact supplier in this graph. A missing
supplier remains unresolved. Presenting a requirement never establishes
success. Keep creator, participant identity and payment links distinct.

Use printed text for provenance. A terminal comma or period on a cited
clause may be included or omitted when the source supports that boundary.
Keep the original quote. Derive mechanical requirements from bound facts
and shared rules. For example, a Saga chapter numeral supplies its threshold
and the grant depends on a qualifying lore placement on that Saga. A prose
description of the crossing supplies no evidence that it occurred. Neither
tracking turns nor estimating how often a requirement holds belongs here.

A reference to an equipped or enchanted permanent can constrain a
trigger as well as a result. When the attached creature deals damage,
bind the source of damage. When it takes damage, bind the recipient.
Retain the original declaration and check attachment legality in traversal.
An unrelated participant, an unknown attachment and a verified assignment
must remain distinguishable.

Check an entry restriction on the earlier operation's own participant.
For example, putting a land onto the battlefield can enable life gain
if that land is a Cave. Keep the land entry available independently.
A Cave elsewhere in the deck cannot satisfy a Forest's entry. Leave
unsupported assignments and missing evidence unresolved.

An exile can move any card while only creatures exiled by that action
count toward a subsequent benefit. Apply the printed type restriction
to the witness for the benefit. Keep the broader exile available to other
listeners. A missing reference cannot authorize that benefit. Do not
compute how many cards moved or how much excess damage was dealt.

Keep a library owner's identity separate from control after a move.
A verified top-library operation can constrain the owner and the acting
player. A permission restricted to cards exiled by this source requires
its own named selection or a unique admitted exile on the same source.

A player receiving rad, experience or energy counters can supply both
a named Event and a generic placement. Both ports retain one Ability
identity, the same restrictions and the declared quantity when present.
Neither an object counter nor a poison counter establishes a player loss.

## How a declared interaction earns a witness

Bind the role to its Event in the generated schema. A damage trigger can
observe the dealer or recipient. A targeting trigger can observe the
target. A reference to a named result must also resolve to the right role
on that result. The schema checks the shape of a reference. The compiler
checks the supplier and its scope. Keep a missing independent participant,
such as a blocker, as a gap. Never substitute the observed object.

A copy and its original can satisfy a common spell-type predicate. This
does not establish identity or control for a dependent effect. Keep the
independent payoff. Match the original of a self-copying spell against the
spell that supplied the copy. For damage, distinguish the dealer from the
action that instructed it to deal damage.

Carry the source selection and the subsequent zone separately. A discard
selects in hand. A later use of the discarded card follows the ordinary
move to the graveyard even when the author omits that destination. Use
the same zone rules for references and observations. A conflicting
destination cannot support the ordinary route.

Prove each typed activation price before projecting effects. Both builders
carry the same receipt through the payment ports, including any selector,
count and requirement for another object. Evidence about a sibling cannot
pay the cost. Interpret a recognized whole-hand price as a requirement on
the action. One arbitrary discard cannot establish that requirement. The
graph does not select a hand, count a board or choose a value of X. The
archive reader can reconstruct missing fields only from a corroborated
price and its own payment ports.

## Comparing two builds

Use [compare_graphs](../../pipeline/pipeline/transforms/strategy/benchmark_continuity.py)
on the same roster in the same order. Pair exact witnesses first, once
each. Keep the cited action, holder, selected participants, linked
suppliers and payment scope. A newly admitted sibling may share an
existing price. Learning whether an ability is a mana ability can add
information without invalidating an earlier witness.

Read `assignments` for which interactions still appear, `paths` for
which proofs still hold and `changed_evidence` for retained observations
that need review. A weaker price can produce the same answer. Count that
as a changed proof and check the exclusions. A missing path alone never
proves incompatibility. Keep the signed differences for prerequisites,
unresolved assignments and source gaps alongside those for positive paths.

Treat an absent neutral holder or a false linked-face flag as the
historical default. Keep changes to component identity, amounts,
counter kinds and trigger restrictions visible in the evidence diff.

## Migration limits

Extraction version 28 uses the shared value reference. Derivation 44
can carry an incoming quantity into a counted player result or a token
creation. On verified historical copies, apply `migrate_values` before
parsing the current model. Preserve the entire object reference, any
printed offset and the scope of every payment. Reject a collection with
an alternative or transformed supplier. Do not migrate fresh responses
or rewrite stored answers. Replay cannot establish fresh author quality.

Extraction version 27 declares Event costs and pending dispositions.
Derivation version 43 carries component identity, damage receipts,
linked faces and combat bindings. Pydantic types own the descriptions
and examples used by the author. The provider schema wraps documented
references in a single-alternative `anyOf` where the provider forbids
siblings of `$ref`. Verify generated examples and provider compatibility
with [guidance tests](../../pipeline/pipeline/transforms/strategy/tests/test_author_guidance.py).
Source citations, resolved names and compatible assignments still
need deterministic checks. The direct builder remains opt-in.

Extraction version 22 introduces named declarations and replacement
results. Derivation version 31 carries them into the direct graph.
Version 32 also resolves controllers supplied by earlier players and
exclusions tied to a triggering object. It binds an explicitly linked
self-copy to its own token result and permits a replacement on a verified
continuation of the same spell. Version 33 retains the intrinsic type
line for self-copy admission and cache reload. Missing source types must
leave an evidence gap. All three derivations use the same author.
The live contract admits only the new declaration shape. To compare
old replies, verify their original bytes against the old schema and use
[the offline migration](../../pipeline/pipeline/transforms/strategy/ability_migration.py)
on a derived copy. Preserve historical bounds exactly and keep the
original authoring and current admission results separate. The reader
cannot safely express a replacement. It must withhold the affected
ability to avoid restoring the displaced result.

When comparing historical witnesses, absent optional context and
an empty default are equivalent. Preserve a nonempty replacement,
participant binding or restriction in that comparison. Check the
ability to resolve concrete assignments separately.

The persisted input is the typed declaration. Extraction version 19
puts `event` first in each Event and preserves the order of shared keys.
The four ability shapes begin with `kind`. Hash the ordered schema with
the author contract so a change in generation order invalidates the cache.
Derivation version 23 accepts an explicit action role on an earlier
operation. This change only needs deterministic replay of version 19
declarations. Version 17 allowed role and Event pairs that the new wire
contract rejects. Record rejections in cross-version replay.
Keep historical replies immutable and separately label any diagnostic
that isolates a valid sibling from an invalid response.
[Builder selection](../../pipeline/pipeline/transforms/strategy/graph_builder.py)
reads `MAKE_MAGIC_GRAPH_BUILDER` at use time. Keep it fixed during one
build. A replay can switch builders between builds in one process. An
unknown value is an error.

- `reader` (default) projects declarations through the instruction reader.
  Use this setting for archived instruction records as well.
- `direct` binds typed declarations to graph edges. It skips the intermediate
  Action and Branch records, including during token expansion. A legacy
  instruction record has no typed declaration and cannot use this path.
  Unset the variable to replay the same typed cache through the reader.

Both paths resolve references, check source evidence and apply shared
mechanical rules. A result can still use the common Effect and Endpoint
values during binding. The direct path retains the source declaration on
the graph. An unrepresentable dependency must leave a gap, including on a
token. An unresolved edge cannot authorize a downstream interaction.

Replay identical answers to detect reader losses. A wider schema cannot
recover a missing reference from prose. Test edited declarations separately
and keep those results out of the scored replay. Require independent review
of discrepancies and fresh paired corpus evidence before retiring the
earlier path or relying on the results for Strategy work.

## Development baseline and review

Use the direct builder for new extraction work. Version 26 supplies the
declarations and derivation 42 binds them. Retire the comparison with
PR #192. Keep its results in the archive. Exclude that comparison from
new evaluation runs, optimization targets and release decisions.

Check each extraction against independently reviewed whole-card references.
Test the graph separately with executable interactions and exclusions.
Preserve verified mechanics as regression tests. Use the broader corpus
to check delivery, stability and transfer to unfamiliar cards. Verify a
suspected loss against the card source and the affected interaction.

The runtime still defaults to the reader. Keep testing both paths on the
same saved inputs, including historical records without a declaration.
Before changing the runtime default, account for lost verified facts,
check held-out interactions and replay the complete decks. An aggregate
gain cannot excuse the loss of an established interaction.

### Diagnose before asking for another answer

Set `MAKE_MAGIC_GRAPH_BUILDER=direct` in the development process.
[compile_card](../../pipeline/pipeline/transforms/strategy/direct_graph.py)
returns the admitted abilities, source lines with gaps and diagnostics in
one pass. Each diagnostic distinguishes the author's own omissions from
compiler findings. Source lines start at one. JSON pointers use zero-based
indices in the submitted document, even when paragraphs share a payment.
A missing declaration can have a source line without a pointer.
Preserve a failed predicate's expected and observed operands at the check
that rejected it. Preserve the original gap reason for existing callers.

[Repair](../../pipeline/pipeline/transforms/strategy/extraction_repair.py)
is an explicit review operation. Pair the exact previous response bytes
with their original card input. The caller must verify the bytes against
the capture receipt. Typed equality alone cannot authenticate the original
serialization. Supply the stored `CardRecord` as `original` and the
dictionary returned by `card_input` as `source`. The API verifies the source fingerprint, schema
and typed document before dispatch. The response alone has no card ID.

```python
from pipeline.transforms.strategy.extraction_repair import propose_repair, repair_prompt

prompt = repair_prompt(source, previous_bytes, record=original)
proposal = propose_repair(source, previous_bytes, backend, record=original)
```

The first call builds the prompt locally. The second requests one complete
proposal under the original response schema. It includes the failed document
as untrusted data and only the compiler's findings. A clean card or a card
with only declared omissions cannot trigger this request. A selection
that still needs a joint assignment retains its distinctness guard. It
provides no reason to rewrite the source. No normal cache read, graph
build or initial extraction requests a retry.

Review both packets, changed evidence, new gaps, new author omissions,
ignored lines, changed token definitions and changes to the original
triggers. Compare missing declarations by source and content because
an inserted ability can move their pointers. Compare each admitted
result with its selection counts and restrictions. A warning can reflect
a rewritten reference. Clearing a gap can still remove a payment or
change who controls a returned permanent. Inspect the original source
and independently check the mechanics before accepting a change.
Keep the original and the proposal separate. Score first answers and review
attempts separately. Neither operation writes a replacement to the store.

## Early comparison before a full run

Run `python -m tools.mechanical_panel inputs.json panel.json --round 1`
from the pipeline package in the development environment. Record the
round and the input fingerprint before opening either author's answers.
Use the same ordered list of 256 unique Oracle IDs across both arms and
repeats. Increment the round for a new experiment. Keep the targeted
regression suite separate, even when a card also appears in the draw.

Use this panel to detect delivery or admission problems. Preserve native
inputs, partial answers and rejections. Keep the matched receipts so a
reviewer can distinguish a changed answer from a changed consumer.

## Independent evidence for whole cards

Measure the reviewed mechanical obligations on each source. Keep each
claim ID stable across representations. Observe an eligible case and its
counterexample through the public consumer. Preserve missing evidence.
Remove or change the relevant supplier and restore it. Verify both the
dependent result and an independent sibling. A grant alone cannot prove
that a cast occurred.

Use [probe checks](../../pipeline/tools/whole_card_grading.py) to locate
lost witnesses, changed proofs and failed exclusions. A shared exercise
can supply evidence for several questions. Give each claim its own
assertion and retain a link to the source, receipt and evidence. A passing
subset cannot close the remaining questions. Report missing controls
separately from a contradicted claim. Require controls before clearance.

[Archive replay](../../pipeline/tools/mechanical_retention.py) checks only
explicit requirements and exclusions within one delivery. Keep the
archive projections for that purpose. They omit restrictions and identity.
Neither archive totals nor ratios over selected probes establish semantic
accuracy. Preserve the original reports with the build that produced them.

## Rules carried by an ability

A spell can give permission to cast an exiled card without requiring anyone
to cast it. Emitting a second spell-cast Event would let a downstream trigger
fire on that permission alone. A cost reduction presents the same problem
if represented as mana production.

The canonical author contract gives each rule one owner. Cite its printed
clause. Keep ordinary Events, elections and payments on the same declaration.
Reserve the historical `provision` and `consequence` envelopes for offline
decoding. The [typed results](../../pipeline/pipeline/transforms/strategy/ability_events.py)
expose the underlying rule to the compiler. Its identity comes from the
issuing ability and the surviving route. A second copy of an identical
grant on that route is an error. Preserve independent issuers, modes,
costs, scopes and conditions.

| Mechanical question | Canonical declaration |
|---|---|
| Which results depend on continued source presence? | Bind `source-presence` in the triggered ability's `requires`. Both boundaries apply to every dependent result. |
| What changes on a selected or returned object? | Use `change` for typed changes on one participant. A successful return can supply a new enchant restriction. Losing the old restriction can be independent. |
| What happens to the spell and its copy? | Bind `copy_targets` to the accepted copy. Bind `return_original` to the selected original. Success of the copy is a separate requirement only when printed. |
| What does a shared operation supply? | Use `operation` for a reciprocal exchange, meld, emblem creation or a turn skip. The operation owns its participant links. No extra deck membership or standalone reverse requirement is implied. |

See the [Aura](../../pipeline/pipeline/transforms/strategy/tests/test_wc_aura_links.py),
[copy](../../pipeline/pipeline/transforms/strategy/tests/test_wc_copy_links.py)
and [ownership](../../pipeline/pipeline/transforms/strategy/tests/test_wc_rule_ownership.py)
controls. A comparison must challenge the same binding through the graph
and compare the supplying evidence separately. A change to an authored
field name alone cannot establish a new interaction or erase one.

Use `regulate` for the terms that govern a proposed action or prohibit
a proposed occurrence. Use `replace` for a change to a pending Event.
Share the citation, source, holder, scope, Participant binding and CEL
interfaces. Keep the outcomes distinct. A regulation can grant access,
restrict it, set a limit or change the price. A replacement can change
what occurs during payment. A prohibition can make payment impossible.
[CR 614.17](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf#page=119)
explains why a prohibited payment and a payment modified to zero differ.
The [payment tests](../../pipeline/pipeline/transforms/strategy/tests/test_pending_payments.py)
exercise this distinction. Existing pending modifiers can carry a ban.
Give each rule one authoritative declaration and one applicable meaning.
The `regulate` edge retains the grant identity and eligibility. Traverse
that same edge from either direction. Do not add a reverse `require` to
record that the route used the grant. Keep independent prerequisites
and the trigger that enabled the grant on their own terms.

Bind an intrinsic use limit to its action. A separate effect can govern
other actions. Neither requires a new graph node. A once-per-turn cap can
exclude two uses of the same allowance in one turn. Do not store current
turns, use counts, player choices or probabilities in the mechanical graph.
Only evaluate timing and repetition to establish compatibility of a route.

Any ability kind can supply a permission or prohibition. Evaluate it
against a typed proposed action. The action kind establishes which rules
apply. For example, an activation restriction can exempt mana abilities
and leave triggers alone. Bind the actor, subject, holder and source
before evaluating the [CEL condition](0033-card-filters-and-bound-predicates.md).

Keep three questions separate when the text calls for them.

- **Duration** determines when the grant or effect ends, such as at
  cleanup or when its source leaves. Attach it to the affected result.
- **Timing** determines when the action is eligible, such as during
  the actor's turn or when they could cast a sorcery.
- **Use limit** identifies what counts as a use, the maximum, the reset
  window and who shares it. Bind usage evidence to the correct ability,
  holder or grant. Include the player only for a player-specific limit.

An eligibility query consumes no use. The price and consequences of one
action share its usage evidence. A new grant may have its own allowance.
Use supplied facts without reconstructing turn history. Current domain
queries cover specific windows and allowances. A general once-per-turn
limit still needs an executable binding wherever it is unsupported.

The direct builder exposes surviving rules through
[CompiledGraph.provisions](../../pipeline/pipeline/transforms/strategy/conditional_edges.py).
Each [bound result](../../pipeline/pipeline/transforms/strategy/ability_provisions.py)
retains the exact edge, declaration, source position, result index and
line. Use the corresponding domain query with explicit participant and
action evidence. An affirmative answer is conditional on the owning
route being available. Missing facts stay unknown. The legacy reader
cannot establish these rules.

For a permission linked to a prior exile, distinguish three questions.

1. Does a surviving declaration define that group on the same card?
2. Does the proposed card belong to that group for this source occurrence?
3. Does this proposed cast satisfy the window, card and spell restrictions?

A missing definition is a construction gap. A defined group can be empty.
A mana cost waiver leaves additional payments intact. The
[paid-spell tests](../../pipeline/pipeline/transforms/strategy/tests/test_provision_foundry.py)
exercise incorrect producers and unrelated exile occurrences. The
[selection tests](../../pipeline/pipeline/transforms/strategy/tests/test_provision_exile.py)
distinguish characteristics of a card from characteristics of its spell.

Evaluate reference fidelity independently from graph execution. A
faithful reference may still expose a missing graph consumer. A graph
with no reported gaps can still omit a mechanic. Preserve both results
and challenge the exact witness for each claim.

### Choices on a proposed action

Keep intrinsic modes, target bounds and optional costs on the action.
Use the same typed terms when a separate ability changes those choices
through `regulate`. The granting ability can be on the same card. Give
each change one declaration. Do not generate a regulation for every
choice, or use a later effect to repair an invalid target selection.

| Example | What the proposed action must preserve |
|---|---|
| Comet Storm | One target plus one for each multikicker election on this cast. The damage to each target uses the effective X. |
| Divine Resilience | One selection. Kicker changes exactly one creature you control to any number, including zero. |
| Jeska's Will | Controlling a commander as you cast the spell permits both modes together. Either mode alone remains legal. Only the mana mode needs a target opponent. |
| Deflecting Swat | A separate ability on this spell permits waiving the mana cost. Keep the ordinary route and any applicable additional costs. |

For casting, bind the chosen modes and elected costs before determining
required targets. Verify payment on that same cast. Choosing a cost
does not prove payment, and the total mana spent cannot identify the
choice. See [CR 601.2b–c and 601.2h](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt).
In the canonical contract, a conditional target or mode has one
`change` alongside its ordinary bounds. Bind the elected kicker count
and commander control to the [proposed cast](../../pipeline/pipeline/transforms/strategy/action_values.py).
Reuse that announcement at selection, payment and resolution. When both
bounds admit the same choice, missing evidence for the change alone
cannot exclude the choice. A separate self-waiver uses a `regulate`
edge. It changes the base price and preserves applicable additional costs.

A continuous prohibition on normal untapping also uses `regulate`.
Check the proposed action's cause. A restriction on turn-based untapping
does not prohibit an independent instruction to untap. A scheduled
trigger's intervening condition uses one CEL expression with distinct
holder evidence at trigger time and resolution. Neither check advances
a turn.

### Jointly required consequences

Share the eligibility check and its evidence across the consequences of
one operation. Each shared rule defines its own required parts. Preserve
ordinary observable Events, their Participants and their common cause.
If any required part is prohibited, none of the linked changes occur.
If a necessary fact is missing, withhold dependent claims. Independent
effects and prices keep their own evidence.

For a single counter move, bind the donor, recipient, counter kind and
amount once. Under Solemnity, Weapon Rack cannot place a counter on the
target creature, so the move cannot remove it from the artifact either.
Decimator Beetle has separate instructions. Spike Feeder removes a counter
as a cost. Neither pair constitutes a move. Never infer a joint operation
from equal amounts, shared targets or membership in the same activation.

Reuse the [exchange mechanism](../../pipeline/pipeline/transforms/strategy/provision_exchange.py)
for joint eligibility. Keep the resulting changes specific to each rule.
An exchange of life totals can produce unequal gains and losses after
replacement. See [CR 122.5 and 701.12](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt).
The [single-counter operation](../../pipeline/pipeline/transforms/strategy/provision_move.py)
shares an eligibility decision with the exchange implementation. Preserve
the common use and both receipts when the pair qualifies. A declaration
cannot duplicate the operation by restating the same source citation or
introduce an independent half without separate support. This rule does
not supply variable amounts or a general rollback mechanism.

### Choices during resolution

Extraction 25 and derivation 37 distinguish a choice from both activation
and Event occurrence. [CR 603.5](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf#page=96)
places an optional triggered effect's decision at resolution. The trigger
still fires. On a printed outcome, `optional` is true for a direct offer,
false for a compulsory result once reached and null when unclassified.
The same named choice can govern several commands. Reference its first
result through `optional` on the others. Independent choices have distinct
identities even if they produce the same Event.

Use `payment` to cite the accepted price in an "if you do" clause. Prefer
the existing cost representation when it describes that price. When the
price is itself an offered Event, give it a result name and refer to that
name from the consequence. Riddlesmith offers a draw. The discard depends
on taking the offer even if a replacement changes the draw, under
[CR 118.11 and 118.12](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.pdf#page=35).
A named success in `requires` depends on the referenced operation.
A prior Event predicate tests evidence in its own window. It cannot
prove a particular price was accepted.

A local choice must survive admission on the same route. Reject missing
suppliers, unrelated payments and attempts to join different choices.
Keep elected results visible to the ordinary graph walk. Traversal
establishes possibility and leaves the player's decision unresolved.
Only offline migration may insert null for missing pre-v25 result flags.
