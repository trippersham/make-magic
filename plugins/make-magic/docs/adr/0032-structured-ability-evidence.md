# 0032 Preserve card evidence across changes to the extraction contract

| Field | Value |
|---|---|
| Status | Candidate. Adoption requires paired fresh evidence. |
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
ability kinds carry their own inputs. Selection slots and result references
identify participants. One ability can have several triggers and several
effects. Preserve the original ability and its cited lines through each
projection. Ability identity belongs on the edges of the existing graph.

Generate the provider schema from the Pydantic declaration. A live author
requires structured generation. Reject malformed responses before writing
a record. Keep archived instruction replay explicit and separate from
live generation. A failed refresh must preserve the usable record.

Compilation checks the source, resolved references and executable filters.
A missing shared payment invalidates every dependent effect. A missing
result prevents using that result as a supplier. Keep independent verified
evidence and report the gap. Some historical checks still operate at line
granularity. Keep that limitation visible until the evidence for each
dependent effect can replace them.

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

Use complete public fixtures and adverse controls. For a positive, remove
a required supplier, change an eligibility restriction, then restore the
original evidence. An unrelated witness must never rescue the changed
assignment. Keep Basic and Linked as historical comparisons. Neither
projection alone establishes an executable relationship.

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

## Migration limits

The persisted input is the typed declaration. The reader resolves local
references before expanding shared rules. Archived instructions resolve
their own names separately. Both paths use the same action validators and
intermediate Branch rows. Custom token definitions still serialize local
instructions for the holder catalog. An unrepresentable dependency must
leave a gap, including on a token.

Replay identical answers to detect reader losses. A wider schema cannot
recover a missing reference from prose. Test edited declarations separately
and keep those results out of the scored replay. Require independent review
of discrepancies and fresh paired corpus evidence before retiring the
earlier path or relying on the results for Strategy work.
