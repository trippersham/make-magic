# 0031 Preserve which card a result acts on

| Field | Value |
|---|---|
| Status | Implemented. Pending review. |
| Builds on | [0028 Conditional Event edges](0028-conditional-event-edges.md), [0029 Shared mechanics](0029-shared-mechanics.md) and [0030 Source ability identity](0030-source-ability-identity.md) |
| Evidence | [Contract tests](../../pipeline/pipeline/transforms/strategy/tests/test_result_contract.py), [participant paths](../../pipeline/pipeline/transforms/strategy/tests/test_result_paths.py), [Earthbend](../../pipeline/pipeline/transforms/strategy/tests/test_earthbend.py) and [exile destinations](../../pipeline/pipeline/transforms/strategy/tests/test_exile_destinations.py) |

## Decision

[0032](0032-structured-ability-evidence.md) describes the current typed declaration. The JSON examples here document the earlier instruction format retained for historical replay.

Keep the unified Event graph. A second effect can require the card selected,
found or moved by an earlier effect. Declare that dependency once during card
extraction. Validate the names when compiling the response. Reuse the graph's
existing participant checks to establish the eligible cards in a deck.

Consider the instruction “Exile a creature. Return that card to the battlefield
under its owner's control.” The following is the entire author response for
that one-line spell.

```json
{
  "instructions": [{
    "line": 1,
    "kind": "spell",
    "effects": [{
      "result_id": "gone",
      "output": {
        "event": "card-exiled", "subject": "deck", "actor": "either",
        "fragment": "t:creature", "origin": "battlefield"
      }
    }, {
      "relation": {"from": ["gone"]},
      "output": {
        "event": "creature-enters-battlefield", "subject": "deck", "actor": "either",
        "fragment": "", "origin": "exile",
        "guards": [{"bind": {"object_owner": "$actor"}}]
      }
    }]
  }],
  "unsupported": []
}
```

If the first command targets the creature, also author the targeting Event.
A creature with Shroud cannot pass that selection. Its characteristics alone
could satisfy the entry filter, so the second effect needs the first result's
evidence even in a deck with no exile listener. Two independent creature
choices must stay independent even if their filters match exactly.

## One contract for prompting and intake

From the pipeline package, export the schema installed with the current Event catalog.

```sh
uv run python -c 'import json; from pipeline.transforms.strategy.card_extraction import extraction_schema; print(json.dumps(extraction_schema(), indent=2))'
```

The live prompt includes the same [Draft 2020-12 schema](https://json-schema.org/draft/2020-12)
that the reader validates offline. The Pydantic author model supplies the
fields and definitions. The schema builder closes participant dictionaries,
constrains the comparison operators and reuses the instruction definition
inside a custom token. The historical instruction format forbids another
nested definition. [Direct construction](0029-shared-mechanics.md) can follow
a supported creation through a token holder.
Cache diagnostics and historical branch replay stay outside the wire format.

| Boundary | What it proves |
|---|---|
| JSON Schema | Complete document shape, required names, allowed fields, nested types, Event vocabulary and distinct names within a source list. |
| Ordered compilation | Each local declaration is unique. A use must cite one or more earlier declarations. Standard `enum` and `uniqueItems` validate the available names. JSON Schema `$ref` reuses schema definitions. It does not look up a card result. |
| Reader | Check the printed lines, allowed modes, die rows, payments, known transfers and keyword receipts. Quarantine a malformed instruction with its dependent group. Keep independent evidence and its original numbering. |
| Deck walk | Require a compatible participant at each dependency. Keep an unproven assignment unresolved. A shape-valid answer can still omit a relationship or choose the wrong source. |

Result names are local to one response. A token's own instructions have
their own scope. A list of sources admits **any one** compatible earlier
result. Declaration order can differ from Oracle line order. A card that
casts from two separate exile abilities can cite both in a single use.
A name cannot reach another card's extraction or another copy of the source.

## Graph semantics and limits

The compiler resolves names to original branch keys before deriving Event
aliases. `Branch.from_results` and `Ability.from_results` carry those keys.
Traversal checks earlier outputs in order. It keeps the source, holder, grant
and participant together. It follows the relevant controller through a
selection and subsequent operations on the same permanent. A zone change
can assign a new controller. A spell copy's provenance cannot supply the
original card. A delayed trigger with an explicit `object` equality to
`$target` needs a unique earlier single selection on that same printed
ability. A second independent target, including one selected by the delayed
action, cannot stand in for it.

Earthbend uses `{"output":null,"earthbend":true}` on the original action.
The reader verifies the command and expands its land selection, counter
placement and two conditional tapped returns. The selected land counts as a
creature for the placement. The two returns are alternatives after death or
exile. Preserve the printed amount, including X, in the citation. No game
state, probability or resolution is computed. A move from exile to hand or
library has its own `card-moved-from-exile` Event and must supply both zones.

The link identifies the card a rule can find across a move. New game objects
still follow CR 400.7. See also CR 108.3, 115, 700.2i, 701.66a and 706.3 in
the [pinned rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt).
Do not use a reference as proof of an arbitrary sequence, a payment actually
made, a copied object's identity or an unknown future trigger.

Extraction version 15 and derivation version 14 distinguish this evidence
from older caches. Refresh the intrinsic extraction to acquire missing
declarations. Replaying an old answer cannot create a declaration it omitted.
