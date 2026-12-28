# 0033 Use Scryfall filters for cards and CEL for relationships between bound Participants

| Field | Value |
|---|---|
| Status | Accepted for supported predicates in the direct graph |
| Builds on | [0009 CardAttribute membership](0009-unified-card-attribute-query-model.md), [0028 Conditional edges](0028-conditional-event-edges.md) and [0032 Structured evidence](0032-structured-ability-evidence.md) |

## The decision

Inference names the Participants and their restrictions. The graph finds the
evidence for those names. Use the local Scryfall dialects to classify cards
and the Common Expression Language (CEL) to calculate supported quantities
and test relationships between supplied values. The application owns the CEL programs. This supersedes the earlier choice
to implement these supported predicates entirely in Python.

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
| Do their supplied values satisfy this relationship? | [Typed guards](../../pipeline/pipeline/transforms/strategy/typed_guards.py) and [CEL predicates](../../pipeline/pipeline/transforms/strategy/cel_predicates.py) | Supported arithmetic, comparisons, Boolean combinations, membership, coverage and exclusion. |
| How can that evidence arise? | Native graph traversal and shared mechanical rules | Source checks, joins, costs, grants, replacements, ordered selection and provenance. |

The catalog and fragment grammars each have a bounded vocabulary. An empty
fragment adds no restriction. A malformed fragment is an error. A missing
characteristic stays unknown under negation. Never substitute the printed
face for an absent resolution snapshot. Keep references to other objects
and invented query fields out of Scryfall fragments.

A Participant can denote a collection. Keep eligibility, count, grouping
and targeting independent. For a selection from each player's library,
[the library rules](../../pipeline/pipeline/transforms/strategy/library_selection.py)
establish each owner, prefix and stopping point. A comparison alone cannot
supply library order. A known witness can establish possibility in a partial
pool. A conclusion that depends on exhausting that pool needs completeness.

## Calculations on bound evidence

Use the same [typed reference](0032-structured-ability-evidence.md#one-quantity-has-one-supplier)
wherever an operation needs a value. The consuming Event or selection
defines its domain. The graph resolves each reference, establishes
completeness and preserves the occurrence. Pass only the supplied values
to a program owned by the application. An unchanged value travels directly
with its evidence.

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
  impossible reference. Keep operators and operand types closed. Compile
  application-owned programs and pass identifiers and inference values as
  data. Never execute authored expressions.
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
- [CEL](../../pipeline/pipeline/transforms/strategy/tests/test_cel_predicates.py)
  checks adjacent integers around 2^53, mixed numeric types, opaque IDs,
  unknowns and evaluator faults.
- [Library Participants](../../pipeline/pipeline/transforms/strategy/tests/test_library_participants.py)
  check owner identity, order and incomplete evidence through the graph.
