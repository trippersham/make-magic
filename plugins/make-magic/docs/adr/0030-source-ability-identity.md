# 0030 Keep ability citations, actions and payments distinct

| Field | Value |
|---|---|
| Status | Implemented. Pending review. |
| Builds on | [0028 Conditional Event edges](0028-conditional-event-edges.md) and [0029 Shared mechanics](0029-shared-mechanics.md) |
| Evidence | [Identity controls](../../pipeline/pipeline/transforms/strategy/tests/test_ability_identity.py), [die results](../../pipeline/pipeline/transforms/strategy/tests/test_result_table.py) and [symbolic payments](../../pipeline/pipeline/transforms/strategy/tests/test_payment_expressions.py) |

## Decision

Keep the unified Event graph. Put evidence on each end of the path.
The instruction reader expands actions into branches. Each bound branch
is an `Ability`. The [direct builder](0032-structured-ability-evidence.md)
retains the typed declaration on its edges and skips that translation.
In both paths, one printed ability can supply several graph records.

An Oracle paragraph normally identifies an ability. A quotation can introduce a
separate activation. An ability can have several routes, and a spell can combine
several abilities in one action. See CR 113.2, 118.8, 602.1, 603.2, 700.2 and
706.3 in the [2026-11-06 rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt).

| What to group | Identity within one saved deck graph |
|---|---|
| Printed source | `source_id` contains deck position, holder, grant, numbered source line with its clause and occurrence number. Lines run across all faces. Modes and die rows point to the header. A separate additional casting cost retains its own citation. |
| One possible action | `action_id` pairs the holder or position with the instruction index. Rule-derived actions after the first use disjoint blocks of 128 above the author range. A token's local line 1 and its creator's line 1 have separate owners. |
| Shared payment | `payment_id` links the payment Events and the results that require them. It can be absent. `cost` describes what is required. A Spree receipt prices the selected modes individually. |
| One result | `key`, `line`, `evidence`, `mode` and `roll_range` preserve the particular branch and any alternative. |

These are local joins. Re-extraction may reorder instructions. A changed deck may
move a card. Use Oracle identity and source evidence to compare snapshots. Count
independent printed sources by position after accounting for shared dependencies.
Do not treat a token, trigger alternative, roll result or second payment Event as
another deck slot. Stable identifiers across snapshots remain an open
question. For a fixed ordered roster, [compare witnesses](0032-structured-ability-evidence.md#comparing-two-builds)
one to one so renumbering a local result does not by itself count as a loss.

## Why the distinctions matter

| Example | Graph reading |
|---|---|
| Roxanne | Entry and attack are two action routes from one printed trigger. Each creation route supplies its own Meteorite holder. |
| The Locust God | The draw and discard share one activation price. Splitting them produces the same two Event names and misstates the cost. |
| Harrow | Paying a land and resolving the spell cite different lines. One cast links the two. |
| Treasure Chest | One sacrifice and mana price cover the whole table. The 10–19 result supplies both life and cards. The 20 result belongs to a different possible roll. |
| A granted activation | The quoted price belongs to the inner action. Check the exact quotation. With no explicit quote, bind only a unique matching quoted price that the outer activation cannot supply. |

## What payment evidence proves

Keep three facts separate. `Cost` and `Payment` describe the price and its
scope. A receipt identifies which action paid that price. An observable
Event describes what can result after applicable replacements. A replaced
operation can satisfy a payment while a prohibition can prevent paying.
Counting emitted Events loses that distinction, the shared price of
several results, and prices that emit no Event.

Preserve mana, tap symbols, nonmana components and alternatives together
on the owning action. The graph can expose the resulting sacrifice to a
listener without treating every sacrifice as payment. A universal rewrite
of costs into Events remains open. See [payment evidence](../../pipeline/pipeline/transforms/strategy/tests/test_payment_evidence.py)
and [resolution choices](0032-structured-ability-evidence.md#choices-during-resolution).

## A cost can supply several Events

[Cost](../../pipeline/pipeline/transforms/strategy/ability_costs.py)
declares `mana`, `events`, `loyalty`, `crew_power` and `additional`.
The ordered Events identify the participants and any printed counts.
Keep a tap symbol distinct from selecting a permanent to tap.
Use a positive count when known and preserve an unspecified count.
Project supported costs into `token_rules.Cost` for existing consumers.
Reject ambiguous or lossy projections. Translate archived costs only
on an offline copy using `ability_migration.migrate_costs`.

Each primary payment Event has a one-based `payment_component` within
its `payment_id`. Derived consequences keep the cause and payment
identity. They never acquire another component number. For example, a
sacrifice can cause a departure. `graph.payments` includes both, while
`graph.payment_components` enumerates the actual price.

Before releasing a paid outcome, `replace_pending` checks prohibitions
against the price components of that action. Supply the selected
objects through `payments` when the price needs them. A sibling price
cannot substitute for the chosen occurrence. Reducing a placement of
one counter to zero can leave the cost payable. Forbidding placement
blocks the action and its downstream listeners. Missing evidence stays
unknown. No check estimates whether a player can afford the price.

See the [component](../../pipeline/pipeline/transforms/strategy/tests/test_payment_components.py)
and [permission](../../pipeline/pipeline/transforms/strategy/tests/test_pending_payments.py)
controls.

## Verification and limits

Supply an independently reviewed grouping to `verify_payments`. Compare multisets
of cited Events inside a multiset of payment groups. A single payment can have
zero Event costs, as with mana alone. A bare activation marker is evidence for
listeners. A marker supplies no additional effect. Check triggers, participants,
costs and qualified paths separately. A matched Event list cannot prove grouping.

A missing shared requirement blocks its dependent results. A cited missing trailing
alternative on a modal trigger can leave another supported route available. A die
row inherits its header and carries inclusive endpoints. An open upper endpoint
is represented by `None`. The graph makes no roll, choice or affordability claim.
Missing or ambiguous evidence stays visible. An incomplete header can still hide a
real result. This representation covers the supported source layouts, with no
guarantee that arbitrary prose or all keywords have been interpreted correctly.

The scoped rule catalog gives the extractor line references, rule numbers and
known limits. A reference is never enough to manufacture a branch. Adding a
mechanic to the executable catalog requires a source, a consumer and negative
controls. Keep model output out of the deterministic traversal.
