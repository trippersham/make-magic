# 0029 Shared mechanical definitions, token cards and casting costs

| Field | Value |
|---|---|
| Status | Implemented. Pending review. |
| Builds on | [0026 Unified Event graph](0026-unified-event-graph.md) and [0028 Conditional Event edges](0028-conditional-event-edges.md) |
| Evidence | [Rule inventory](../../pipeline/pipeline/transforms/strategy/data/mechanic_inventory.json), [source pins](../../pipeline/pipeline/transforms/strategy/data/rule_sources.json) and [consumer tests](../../pipeline/pipeline/transforms/strategy/tests/test_shared_replay.py) |

## Decision

An object supplies characteristics and abilities. An action owns its costs, conditions
and effects. Each may participate in an Event. Keep a fact when it changes which
interactions are possible. A path does not assert payment, resolution, frequency
or any particular state of a game.

Consider Ulvenwald Mysteries. A qualifying death can produce a Clue. That Clue
can pay two mana and sacrifice itself to draw. The sacrifice can also trigger
Mysteries to make a Soldier. Collapsing the sequence into a death-to-draw edge
would bypass the payment and hide the second trigger. Assigning a draw
activation to every printed Clue would also be wrong. A subtype is a filter.
The rules for the created object or the printed card supply its abilities.

### Preserve the mechanic through expansion

Keep the exact keyword identifier, variant details and citation on the
declaring face and ability even after shared rules express every
consequence using ordinary Events. Group identifiers with CEL membership
on the specific activation. Do not add a separate keyword taxonomy.
Preserve the granting ability when another object gains the keyword.
This lets a consumer distinguish a printed ability, a grant, a
reference to the mechanic and an actual use. A catalog tag can help find
a card. It cannot identify which of its abilities was activated.

For example, a deck search for Assist should find the declaration even
when no payment is observed. A listener for another player helping to pay
for a spell needs the contributing player and the same cast's payment.
It can qualify through another permitted payment route. Likewise, keep a
Splice contribution linked to the host spell and eligible contributing
card without assuming a particular hand.

This is a retention requirement for [new and existing definitions](0025-event-granularity-grant-vs-use.md).
An unimplemented expansion must keep its declaration and report the gap.
Coverage is incomplete where only input metadata or free text survives.

### Exchange binds a pair

Use a shared exchange rule with two bound Participants. Check target
eligibility separately, including restrictions on the pair. Both sides
of the exchange need one joint witness. Neither side can establish an
independent change through this rule. Other instructions depend on the
exchange only when the ability makes them conditional on success. This
design requires no transaction log or play simulation. Selecting two
targets alone does not implement exchange.

## Two identities for one token

- A [TokenCard](../../pipeline/pipeline/transforms/strategy/token_card.py) is a specialized
  card definition. It has a normal card view, fragment matching, derived CardAttributes,
  numbered text and ordinary instructions. Its stable ID hashes normalized characteristics,
  instruction evidence and gaps. Separate author descriptions can remain distinct.
  The ID identifies this representation, with no guarantee across schema revisions.
- A creation route has a maker key, quantity if known, controller, entry conditions and
  a reference to that definition. Two makers producing one and ten Clues give one
  definition and two routes. The deck still has two printed sources. Multiple routes
  on the same printed source share that dependency. Count independent printed sources
  by position after considering all required supports.
- An intrinsic activation belongs to the holder on a specific route. A grant has its
  own source. Match guards against the holder, listener and affected object separately.
  A Meteorite deals its own damage even when a creature created it. A trigger for
  an artifact dealing damage can match. A trigger requiring a creature source cannot.
- Deck membership is still the resolved deck list. No synthetic slot, collection item,
  mana curve entry, opening-hand draw or independent redundancy is introduced. The
  conditional graph uses the existing Events and CardAttributes. This decision does
  not change Strategy ranking or Engine election.

The trade-off is one definition per distinct representation and one binding per
creation route. That keeps provenance and permits independent removal tests.
The number of candidate joins can grow with the number of routes and listeners.
It is independent of how many identical tokens an effect produces. This cannot
answer questions about simultaneous objects, resolving copies in layers, objects
stolen from an unknown opponent or the order of play.

### Direct construction can follow a holder through another creation

The [direct builder](../../pipeline/pipeline/transforms/strategy/direct_tokens.py)
can follow a custom holder to a predefined token it creates. In There and
Back Again, Smaug’s death can create fourteen Treasures. Keep the quantity on that
creation route. Bind the Treasure's tap and sacrifice price to its own holder.
This describes a possible activation. It neither creates fourteen deck entries
nor predicts that the player can spend fourteen mana.

A second maker of the same token cannot supply the missing death or grant.
Require a supported chain back to the original maker. For a self-copy, keep
the source type through cache reload. For an [inherited activation](../../pipeline/pipeline/transforms/strategy/ability_inheritance.py),
keep the donor, grant and recipient distinct. A missing or ambiguous link
leaves the dependent route unresolved. See the controls for
[nested creation](../../pipeline/pipeline/transforms/strategy/tests/test_nested_token_creation.py)
and [inherited abilities](../../pipeline/pipeline/transforms/strategy/tests/test_inherited_activations.py).

### A linked face needs both components

Treat [meld](../../pipeline/pipeline/transforms/strategy/provision_meld.py)
as a shared rule on the ability. Reuse the two named exile results and
the ordinary permanent entry. Give the resulting face a holder tied to
that entry and zero deck slots. Its printed abilities, including casting
restrictions, become available only through that holder.

[Resolution](../../pipeline/pipeline/transforms/strategy/meld_rules.py)
checks the catalog links, distinct objects, ownership and control at
the required points and both exile receipts. Preserve each exile verdict
if the combined entry fails. A missing face, a different print or a
stale occurrence cannot supply the linked abilities. The caller supplies
the relevant card records. This path does not establish support for
every occurrence in the legacy mechanic inventory.

The [controls](../../pipeline/pipeline/transforms/strategy/tests/test_meld.py)
include changing the partner, withholding an exile and replaying a
completed occurrence.

## A single payment per action

Model additional costs explicitly on the original spell. For Harrow the sacrifice
cites printed line 1 and the search cites line 2. Both reference one action, without
inventing a mode. An eligible land must still match the payment filter. Copying the
spell on the stack produces no additional sacrifice. For Spree each choice cites a
printed price. Sum the base cost once and each selected mode once. A common
payment and a set of mode prices are separate shapes of
[CastingCost](../../pipeline/pipeline/transforms/strategy/casting_costs.py).

Require the author to identify the relationship. Reject conflicting citations,
unlinked prices, duplicate choices and incomplete Spree price lists. An explicit
gap on an unsupported cost can preserve a cited effect as evidence while
withholding it from traversal. The selector prices fixed supported requirements
before external modifiers. Variable or alternative payments and the ability to
pay in a game remain separate questions.

## Storage and evolution

The durable record is the versioned intrinsic extraction per Oracle identity in
`~/.local/share/make-magic/machine_vocab/cards/<sha256-of-oracle-id>.json` by default.
It holds source lines, a fingerprint, model and version, and the instructions
including payment citations and custom token specifications. A predefined token
uses a rule key. The checked-in rule catalogs and the reader supply the expansion.
A deck read binds positions, deduplicates token definitions and builds conditional
paths in memory. No database migration or persisted graph is required.

Derivation version 7 checks the prerequisites of partial instructions on read.
Reuse extraction version 8 answers. Refresh earlier extractions explicitly. A normal read spends no inference. Store only intrinsic evidence. Keep
claims about a particular deck reproducible from the same records and catalog.
The price is rebuilding bindings on read. A future relational store can index the
same definition and route keys separately from deck membership.

## Scope and proof

The [pinned rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)
supply CR 111.3 and 111.10 for tokens, 118.8 and 601.2 for payments, 700.2 and
702.172 for Spree, and 707.10 for spell copies. The inventory accounts for every
heading in 111.10, 701 and 702 in this edition. Each has a disposition and a
limit. Coverage of the inventory and correctness of an extraction are separate
checks. A keyword may have only a characteristic predicate. Some entries have no
reviewed implementation.

The 22 predefined tokens have 12 static expansions and 10 partial definitions.
Incubator lacks its transformed face, Roles lack attached effects, Map lacks
Explore, and Junk lacks the play permission. Custom tokens can carry supported
abilities with source text. Unresolved text requires a gap. The instruction
reader cannot express nested creation. Preserve the separate bounded evidence
for Populate and death copies.
Apply source checks to contradict an unsupported claim. Avoid inferring missing
semantics with a second Oracle parser.

See the [reader contract](../strategy-engine-output-contract.md#token-evidence) and
[replay protocol](../../pipeline/pipeline/transforms/strategy/tests/fixtures/semantic/README.md).
For a supported mechanic require a positive consumer witness and a control
that would fail if identity, eligibility, cost or provenance were dropped.
