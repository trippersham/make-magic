# 0033 Use Scryfall filters for cards and CEL for relationships between bound Participants

| Field | Value |
|---|---|
| Status | Accepted for supported predicates in the direct graph |
| Builds on | [0009 CardAttribute membership](0009-unified-card-attribute-query-model.md), [0028 Conditional edges](0028-conditional-event-edges.md) and [0032 Structured evidence](0032-structured-ability-evidence.md) |

## The decision

Inference names the Participants and their restrictions. The graph finds the
evidence for those names. Use the local Scryfall dialects to classify cards
and the Common Expression Language (CEL) to calculate supported quantities
and test relationships between supplied values. Starting with extraction
29 and derivation 45, the author writes Boolean CEL conditions directly.
The application declares the available fields, supplies their values and
owns shared calculations. This revises the earlier decision to have the
application author every CEL program.

[0035](0035-canonical-cel-bindings.md) extends this decision to bounded
queries over supplied collections. The scalar profile below describes
the existing implementation. Keep the extended operations out of live
guidance until their bindings and consumers pass the acceptance checks.

Suppose an ability chooses one Dwarf and attaches any number of Equipment
to it. Two Dwarves can each pass the same type filter. Attaching the first
Equipment to one and the second to the other still violates the choice.
Declare the Dwarf once. Bind that selection even when the Equipment set is
empty. Every attachment must refer to that same selection. Making the
filter more precise cannot establish which occurrence was chosen.

## Where a new restriction belongs

| Question | Implementation | Evidence it may use |
|---|---|---|
| Which cards carry a CardAttribute? | [Catalog query](../../pipeline/pipeline/transforms/strategy/query.py) | Printed card data, including exact tags with their ancestors. |
| Does this subject qualify? | [Event fragment](../../pipeline/pipeline/transforms/strategy/fragments.py) | One effective subject and face at the required snapshot. For example, `t:desert` on the entering land. |
| Which objects or players are we comparing? | [Participant declarations](../../pipeline/pipeline/transforms/strategy/ability_participants.py) and [assignments](../../pipeline/pipeline/transforms/strategy/participant_assignments.py) | Named roles, selections, groups, controller, occurrence, supplying action and evidence completeness. |
| Do their supplied values satisfy this relationship? | [Typed guards](../../pipeline/pipeline/transforms/strategy/typed_guards.py) and [checked CEL](../../pipeline/pipeline/transforms/strategy/cel_program.py) | Supported arithmetic, comparisons, Boolean combinations, membership, coverage and exclusion. |
| How can that evidence arise? | Native graph traversal and shared mechanical rules | Source checks, joins, costs, grants, replacements, ordered selection and provenance. |

The catalog and fragment grammars each have a bounded vocabulary. An empty
fragment adds no restriction. A malformed fragment is an error. A missing
characteristic stays unknown under negation. Never substitute the printed
face for an absent resolution snapshot. Keep references to other objects
and invented query fields out of Scryfall fragments.

When the test is expressible but the current inquiry lacks a value,
keep the ordinary fragment or CEL condition. When the author cannot
express an eligibility test, add a separate `unavailable` guard at its
binding. Keep the known tests. The description explains what is missing
and never runs as a predicate. A known exclusion still excludes. A
complete alternative can still qualify.

Place a shared restriction on the trigger or payment and a local one
on the affected selection or result. For example, South Pole Voyager's
life gain can qualify while its conditional draw remains unresolved.
A search can qualify without finding a card. A restriction on the
searching player still applies to that search.

A Participant can denote a collection. Keep eligibility, count, grouping
and targeting independent. For a selection from each player's library,
[the library rules](../../pipeline/pipeline/transforms/strategy/library_selection.py)
establish each owner, prefix and stopping point. A comparison alone cannot
supply library order. A known witness can establish possibility in a partial
pool. A conclusion that depends on exhausting that pool needs completeness.

## Authoring a condition

Consider an artifact search capped by the effective X of this cast at
resolution.

```json
{
  "fragment": "t:artifact",
  "slot": "object",
  "snapshot": "resolution",
  "condition": "candidate.resolution.mana_value <= action.effective_x"
}
```

The fragment and condition must both pass. A null condition leaves only
the filter. A missing resolution snapshot or a missing value for this
cast leaves this comparison unknown. Reject a value from another cast.
Zero is evidence. Use `action.chosen_x` when the original choice controls
the price. Neither the amount paid nor the damage dealt supplies X.

Use a [Participant guard](../../pipeline/pipeline/transforms/strategy/ability_participants.py)
for selection and an [action restriction](../../pipeline/pipeline/transforms/strategy/ability_events.py)
for a check with a specific evidence window. For example, one restriction
can require `event.players_lost >= 3` at both trigger and resolution.
A duration still identifies when an effect expires. A named selection
still identifies its supplier. Printed clauses remain evidence only.

The [Pydantic fields](../../pipeline/pipeline/transforms/strategy/typed_guards.py)
supply the names, types, identity domains, runtime adapters and author
guidance. JSON Schema constrains the response shape. Pydantic invokes the
CEL compiler before a condition can reach the graph. A new operand needs
a declared type, an authoritative supplier, and tests with the supplier
absent or exchanged. Adding a new combination of existing fields requires
no new comparison model.

Validate the source citation, declared types, reference scope, applicable
evidence window and shared game rules deterministically. An operand that
cannot exist for the selected action is an invalid reference. An available
operand whose value was not supplied for this inquiry is unknown. A valid
relationship the graph cannot yet bind is a [capability gap](0032-structured-ability-evidence.md).

Guide inference with typed field descriptions and examples. Leave the
choice of the printed comparison to the author. Whole-card tests must
distinguish a valid condition with the wrong threshold from the intended
one. Avoid reconstructing the expected CEL expression from Oracle wording
in the compiler. Existing checks that require a particular printed
comparison need independent behavioral coverage before migration.

For example, derivation 46 supplies `event.keyword` from the particular
activation's recognized rule. An activation without a rule identifier
does not prove the absence of a keyword. Both equality and inequality
remain unknown. A different recognized keyword is a checked mismatch.
Other results of that activation do not inherit the identifier. The
current schema admits the field on other Events, so a missing binding
there still yields unknown. See the [activation controls](../../pipeline/pipeline/transforms/strategy/tests/test_ability_keywords.py).

The [scalar compiler](../../pipeline/pipeline/transforms/strategy/cel_program.py)
accepts bounded Boolean expressions with scalar comparisons, list membership
and conditional expressions. It checks even unreachable arms. It rejects
undeclared names, cross-domain identities, arbitrary functions, dynamic
lookups, comprehensions and presence tests. The runtime receives validated
values as data. It can decide a disjunction with one true operand even if
another is missing. Only the CEL runtime decides a condition.

Expose only fields appropriate to the condition. A candidate filter has
no access to play history or probabilities. Scope a pair condition to
two named Participants on one action and mode. For overlap of permanent
types, generate a bounded CEL disjunction from the reviewed type domain.
Each term checks membership of the same type in both supplied lists.
A missing list supplies no evidence of an empty set. Keep the two
identities through selection and each dependent outcome. This design
requires list suppliers for both Participants.

Some graph operations need independent proof of a relationship. A listener
requiring the same source must exclude unrelated sources on every successful
arm. Finding the field name somewhere in a condition proves too little.
Inspect the [checked CEL tree](https://github.com/cel-expr/cel-spec/tree/18643d305660e8db1c6f13d6d176c33b5241edda/proto/cel/expr)
for necessary relationships. Retain the whole program for evaluation. If
a required proof cannot be established, withhold the dependent operation.
This conservative check can reject a logically equivalent phrasing.

Use the [offline migration](../../pipeline/pipeline/transforms/strategy/ability_migration.py)
for saved v28 declarations. Never guess an unknown field, substitute
another supplier or change a sealed answer. The historical instruction
reader and token identity calculation retain compatibility with earlier
serializations. The live author accepts only the current schema.

## Calculations on bound evidence

Use the same [typed reference](0032-structured-ability-evidence.md#one-quantity-has-one-supplier)
wherever an operation needs a value. The consuming Event or selection
defines its domain. The graph resolves each reference, establishes
completeness and preserves the occurrence. An unchanged value travels
directly with its evidence. The application supplies the following shared
calculations. The same evidence requirements apply to authored CEL.

| Operation | CEL program | Graph prerequisite |
|---|---|---|
| Population size | `members.size()` | Complete set of distinct eligible occurrences. |
| Scale a batch or apply a signed rate | `amount * rate` | One bound amount and the printed factor. |
| Change a limit or reduce a batch | `amount + delta < 0 ? 0 : amount + delta` | Printed offset or applicable modifier on the proposed occurrence. |

Compile each program with typed inputs and check its return type.
Identifiers travel as data. CEL cannot choose a supplier, search cards,
complete a pool, select a modifier or issue a receipt. Missing evidence
withholds the dependent calculation. A known empty pool yields zero.
Signed integer arithmetic outside the runtime's 64-bit domain raises
an error. Never round through a double. Direct reads and comparisons
preserve wider exact integers. See the [adversarial controls](../../pipeline/pipeline/transforms/strategy/tests/test_bound_values.py).

## Why this boundary

- A card search can identify candidates. Equally eligible cards can have
  different owners, causes and payment receipts. Bind those facts before
  evaluating a restriction.
- We chose library-backed CEL over growing a second evaluator for comparisons
  and set predicates. Native domain checks and evidence adapters remain.
  Changing evaluators cannot recover a missing operand.
- A schema can validate a string while accepting an expression with an
  missing reference. Compile each condition against the closed field set.
  This catches invalid names and incompatible types. Independent examples
  still need to verify that the chosen condition expresses the source.
- Adapters must preserve exact numeric order and opaque identities across
  the runtime boundary. This costs more than comparing values directly.
  A new backend or platform needs its own parity evidence.

## Acceptance controls

A false decision requires evidence of failure. Missing operands leave the
dependent check unresolved, even for inequality. Preserve decisive results
from other evidence. Reject invalid references during admission. Surface CEL
compilation and execution errors to the caller. Silently switching evaluators
would make the same evidence yield different answers.

A card filter can narrow the candidate type. Bind ownership, current
control and the controller after entry separately. A controller test
cannot satisfy an owner requirement. Likewise a defending player's
role does not identify a concrete seat. Bind the attack destination's
kind and identity to the same combat. A player damage recipient cannot
also be an object from the permanent pool. Keep these facts on the
Participants so CEL receives the intended operands.

Run these controls when extending the boundary.

- [Fragments](../../pipeline/pipeline/transforms/strategy/tests/test_fragments.py)
  exercise supported subjects, invalid terms and missing characteristics.
- [Assignments](../../pipeline/pipeline/transforms/strategy/tests/test_participant_assignments.py)
  test split choices, incomplete pools, wrong suppliers and exact budgets.
- [Scoped evidence](../../pipeline/pipeline/transforms/strategy/tests/test_wc_scoped_evidence.py)
  checks incoming and outgoing paths, payment eligibility, independent
  results, refresh review and exact diagnostics.
- [Authored programs](../../pipeline/pipeline/transforms/strategy/tests/test_cel_program.py)
  check the admission boundary, required relationships and cast provenance.
- [Offline migration](../../pipeline/pipeline/transforms/strategy/tests/test_guard_migration.py)
  preserves supported legacy conditions and rejects invalid bindings.
- [CEL](../../pipeline/pipeline/transforms/strategy/tests/test_cel_predicates.py)
  checks adjacent integers around 2^53, mixed numeric types, opaque IDs,
  unknowns and evaluator faults.
- [Library Participants](../../pipeline/pipeline/transforms/strategy/tests/test_library_participants.py)
  check owner identity, order and incomplete evidence through the graph.
