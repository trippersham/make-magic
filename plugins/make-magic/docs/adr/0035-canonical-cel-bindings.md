# 0035 Give inference one binding per fact and bounded CEL over collections

| Field | Value |
|---|---|
| Status | Accepted. Canonical extraction 44 and graph derivation 70 support the cases below. |
| Extends | [0032 Structured evidence](0032-structured-ability-evidence.md), [0033 Bound predicates](0033-card-filters-and-bound-predicates.md) |
| Preserves | [0029 Shared mechanics](0029-shared-mechanics.md), [0034 Mechanical possibility](0034-mechanical-possibility.md) |

## Decision

Inference writes bounded, typed CEL directly over supplied values and
collections. Keep rules-defined mechanics in shared definitions. Give
every fact one authoritative binding in each scope. Reuse that binding
wherever the fact is legal. Do not add a parallel JSON predicate language.

Primal Amulet exposed the problem. Two conditions passed admission for
the same check on the artifact. One read `event.charge_counters`. The
other read `event.counter_kind` and `event.counter_count`. Each ignored
the other's evidence. Conflicting representations could allow and reject
the same transformation. Both versions also lacked an exact removal
amount. A correct threshold alone cannot fix that omission.

## Instructions for the author

Generate these instructions and examples from the same typed declarations
that supply the compiler. Show only the roles, properties, operations and
result types that the receiving field can use. Keep examples executable
against that exact schema version. Never teach an archived alias alongside
its replacement.

1. Identify the printed Ability and operation. Use its shared mechanic
   when one applies. Preserve the keyword and the source of each result.
2. Declare each Participant or collection once. Reuse its reference.
   Specify the bearer, supplying occurrence and evidence window when
   they affect meaning. Keep the holder separate from the Event source.
3. Use a Scryfall fragment for a supported single-card filter. Use CEL
   for comparisons, grouping and calculations over the bound evidence.
   Keep the comparison pool distinct from the selectable candidates.
4. For a direct read, use the typed value reference. For a condition,
   write one Boolean expression at the scope that owns the restriction.
   For a calculated amount, use the declared numeric result type. Never
   copy a shared guard onto each dependent result to simulate a link.
5. Retain payment, choice, target and prior-result references as links.
   Equal numbers, matching characteristics and repeated text cannot
   establish that two results used the same occurrence.
6. If the necessary operand or operation is unavailable, identify that
   gap at the affected clause. Preserve independent siblings. Never
   approximate with another field, an unconditional result or prose.

## One supplier, several legitimate uses

| Question | Binding | Distinction to preserve |
|---|---|---|
| How many counters of one kind are on this bearer? | Bearer, kind and window | A player and a permanent may each have several kinds. |
| How many counters did this Event place? | Amount on this placement | The balance includes earlier placements. |
| How many counters must leave? | Exact cost or amount on this instruction | A payment can require a fixed debit. An instruction can remove all of one kind. |
| Which X applies? | Chosen or effective value on the same action | Actual mana spent is a separate receipt. |
| Which cards contribute? | A bound selection, zone or group with a source | Cards sacrificed this way differ from all cards in a graveyard. |

For Primal Amulet, read the charge balance after the placement to test
the threshold and determine the amount to remove. Preserve one optional
choice for removal and transformation. Five charge counters meet the
threshold and supply five for removal. Gavel of the Righteous adds charge
counters but counts **all** counters for its bonuses. Do not infer the
scope of a read from the kind of the last placement.

Treat a counter kind as typed data. Support printed kinds such as
`+1/+1` and kinds supplied by a bound choice, as on Aven Courier.
Do not generate a field per kind. A string-keyed map alone cannot
validate a misspelling. Validate literal keys against their declared
domain and references against their supplier. Keep unknown kinds
distinct from known zero balances.

In version 44, a resolving self check reads `holder.counters["charge"]`.
A debit of all charge counters references the same holder and kind.
The [balance reader](../../pipeline/pipeline/transforms/strategy/counter_evidence.py)
requires consistent evidence for that occurrence. The
[offline adapter](../../pipeline/pipeline/transforms/strategy/ability_migration.py)
can rebind the old charge field on a verified charge band or resolving
self check. It cannot turn a threshold into a debit. A chosen kind and a
sum across all kinds still need their own suppliers.

## Bounds and meaning

The graph supplies collection membership, identity, groups, provenance
and completeness. CEL evaluates the relationship. Permit a collection
operation only when its element type, result type and maximum work are
known. Bound nested iteration as a whole. Check every branch before
execution. Never truncate a pool to meet a limit. Keep arbitrary lookups,
callbacks, reflection and unbound traversal outside the author contract.

For example, Cryptic Gateway needs overlap with each creature tapped.
Squire is a Human Soldier. Bird Maiden is a Human Bird. Aven Envoy is a
Bird Soldier. Aven Envoy shares a type with each of the other two. No
single type belongs to all three. Skemfar Shadowsage can count at most
two of these three together.

These CEL examples use complete lists of creature types. They illustrate
the difference in scope. The bounded CEL evaluator supports both forms
on supplied lists. The live author still needs slots for these two pools
before it can use them on a payment.

| Meaning | CEL over the supplied type lists |
|---|---|
| With each paid creature, possibly a different type | `paid.all(p, candidate.exists(t, t in p))` |
| One candidate type in every paid creature | `candidate.exists(t, paid.all(p, t in p))` |

The graph must establish that two distinct creatures paid the same
activation cost. A universal test on an empty list cannot prove payment.
Delirium can count two card types on one artifact creature.
A creature can fill at most one place in
a party, even if it has all four types. Keep the assignment rule shared.
See [CR 700.8](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)
and the [Delirium examples](https://magic.wizards.com/en/news/feature/duskmourn-house-of-horror-release-notes).

Retain a decisive witness in a partial pool. Four distinct known types
prove a lower bound of four. Three known types in an incomplete graveyard
leave that check unknown. Absence, exact counts, universal claims and
extrema require enough evidence to settle the particular question.
Never substitute the deck list for a graveyard or infer a sequence of turns.

The [collection binding](../../pipeline/pipeline/transforms/strategy/collection_evidence.py)
on a pending damage multiplier supplies a typed card list for its
controller's graveyard at that occurrence. Counting catalog types present
in the list gives each type one vote even when several cards share it.
The [CEL profile](../../pipeline/pipeline/transforms/strategy/cel_collections.py)
limits the size of each input and the work of nested expressions. It
rejects over-budget proposals before evaluation. Other uses need their
own typed suppliers and consumer checks.

## What a trigger observes

Use the subject of the trigger match to distinguish an individual
Participant from a collection within one Event occurrence. Do not add
a `frequency` key. Timing governs when a condition applies. Duration
governs how long it applies. Neither determines the subject of a match.

Slogurk observes each qualifying land card. The Gitrog Monster observes
one graveyard arrival containing at least one qualifying land card.
Both can use the same land filter. Retain the matching members and
their common occurrence. Two separate arrivals in one turn stay separate.
For Teo, Spirited Glider, a single attack declaration can include qualifying
attackers going to different defenders. Split by defender only when the
listener cares about the defender.

One known qualifying member establishes a possible connection. Do not
pick cards to mill, infer simultaneous arrivals from deck slots or count
expected triggers. The [combat implementation](../../pipeline/pipeline/transforms/strategy/combat_events.py)
groups `card-enters-graveyard` and `creature-attacks` observations by
supplied occurrence for `role: collection`. Keep the original receipts.
Validate a supplied producer, action and cause before applying the
listener's filters. For a card entering your graveyard the owner determines
the destination. The former controller can be another player.
The selection's `group_by` partitions choices by owner or controller
and cannot establish simultaneity.

## Enforcement and release checks

| Boundary | Required behavior |
|---|---|
| Author schema | Generate strict alternatives, descriptions and examples from Pydantic. Expose one supported route per fact in that scope. |
| Admission | Check the typed CEL tree, allowed operations, reference scope, result type, evidence window and work bound. Report the field path, failed constraint and allowed alternatives in that scope. |
| Graph construction | Bind the same mechanical fact to the same supplier and dependency. Keep independently meaningful conditions and original citations. |
| Traversal | Resolve the exact occurrence. Withhold the dependent claim on conflicting evidence. Distinguish unknown evidence, unsupported capability, invalid declarations and evaluation errors. |
| Semantic tests | Compare public behavior with independent card expectations. A well-typed wrong threshold is a semantic failure. Do not reconstruct the intended expression from Oracle wording. |

On retry, return the rejected declaration and the diagnostic to the
author. Preserve verified siblings. Never supply a gold answer, relax a
guard or drop a dependency to make the declaration pass.

Canonical identity belongs to the graph. Never key it by CEL source
text or assume arbitrary expressions are equivalent. If a required link
cannot be proved on every successful path, do not grant that link.

Before enabling a new author form, verify the full route from a generated
example to an actual consumer. Exercise the positive, exclusion, missing
and conflicting cases. Swap the bearer, kind, action or window one at a
time. Test a repeated type, an empty pool and an incomplete pool. Check
both a guard and a quantity when the same fact supplies both.

Replay supported historical forms through versioned adapters. Only
translate a legacy count when the bearer, kind and window are known.
Preserve sealed replies and report ambiguous cases. Compare fresh repeats
and unfamiliar real cards separately from compatibility. Verify graph
dependencies and decisions, including adverse examples with the same
Event topology. A clean compilation does not certify a whole card.
