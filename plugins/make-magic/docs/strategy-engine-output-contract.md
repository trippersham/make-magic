# Strategy Engine — Output Contract

> Consumer-facing contract for the make-magic strategy engine.
> Covers what you get, how it's produced, its guarantees, and its failure modes.

| Field | Value |
|---|---|
| Status | **Production** (2026-11-15). Branch `feat/strategy-engine`, HEAD `8aad1c2`. |
| Governing ADRs | [0021](adr/0021-pipeline-superstructure-card-strategy-engine.md) (superstructure), [0014](adr/0014-engine-mass-election.md) (election), [0002](adr/0002-substantiveness-generic-evaluator.md) / [0020](adr/0020-event-substantiveness-producer-anchor.md) (substantiveness), [0022](adr/0022-concept-anchored-derived-adjacency.md) (adjacency) |
| P0 SHAs | engine `7a73aba9` · resolve `1e54293c` · full-corpus `188992d2` |

---

## Two tiers

The strategy engine resolves a deck at two tiers. **Tier 1 is always available and
has no external dependency.** Tier 2 enriches Tier 1 with a synthesised Engine.
Consumers MUST treat them as separate: Tier 1 is the deterministic foundation;
Tier 2 is a cached enrichment whose resolution depends on the `claude` CLI.

### Tier 1 — Deterministic strategy graph (frozen, P0-pinned)

Tier 1's output is the deterministic **strategy graph**: the substantive
attribute / event / eventeffect sub-graph and its ranked engine-unit set
(`engines.engine_units`). `archetype_identity` is **one projection** of that
graph into the shared archetype vocabulary for external comparison — a
classification the graph emits, not the graph itself (the richer structure is
the sub-graph and its engine units).

**Entry points:** `compute_facts(deck, combos, assets)` and `resolve(deck)`.

**Output:**

| Field | Type | Description |
|---|---|---|
| `archetype_identity` | `list[dict]` | The deck's identity in the **shared, community archetype vocabulary** — the ranked set of recognized archetypes (e.g. aristocrats, landfall, spellslinger, aggro) the deck substantively earns (member-count / density gated, ADR 0002), ordered by centrality (ADR 0014), each with confidence. This is the engine's **interoperability projection**: it maps the rich internal strategy graph onto the common taxonomy other tools, sites (EDHREC / DeckCheck), and players use, so a deck can be classified, compared against external sources, and communicated in shared terms (and it seeds the headline). A true, earned classification in its own right — distinct from, and coarser than, the full strategy graph it is quotiented from. |
| `engines.engine_units.ranked_units` | `list[dict]` | The elected engine-candidate set — strategy sub-units that cleared substantiveness gates at all grains (attribute 0004, event 0020, archetype 0002) and survived the mass-election ranking (0014). A set, not a singleton. (Renamed 2026-11-16 from `engines.engine_isolation.elected`; each unit carries `mass`/`interior_node`/`formation_mode`/`marginal`, ADR 0014.) |
| `core_combos` | `list[dict]` | Detected combos (Spellbook-sourced), each with `variant_id`, `label`, `result`, `requires`, `n_pieces`, `win`, `win_kind`. |
| headline strategy | `str \| None` | The human-readable headline label. NOT a stored field — derived via `naming.headline_strategy(rec)` = combo-override label when applied, else `archetype_identity[0]['strategy']`, else `None`. (The redundant `named_strategy` field was removed 2026-11-16, ADR 0014.) |
| `combo_override_applied` | `bool` | Whether a winning combo overrode the archetype-derived name. |

**Guarantees:**

- **Byte-deterministic.** Given the same deck input and the same engine-logic version, `compute_facts` and `resolve` produce byte-identical output. This is enforced by SHA-pinned P0 baselines (ADR 0003) that every CI run verifies.
- **Pure Python, no network.** Tier 1 requires only the hydrated DuckDB lake (card data + otag data) and the curated strategy assets shipped with the package. No LLM, no API key, no ambient auth.
- **P0 SHAs:** engine `7a73aba9`, resolve `1e54293c`, full-corpus `188992d2`. These reproduce from the live lake via `engine_parity_oracle.full_corpus_sha()`. Any code change that moves a SHA is a proof-carrying re-baseline (ADR 0003).

**Pipeline flow (Tier 1):**

```
deck + combos + assets
  → compute_facts()              # substantiveness at all grains → election → ranked candidates
    → elect_engine_units()         # mass election (0014) + B6 archetype-substantiveness gate
  → name_deck()                  # naming-layer resolution
  → strategy graph: ranked_units set (engine candidates)
       + archetype_identity (compatibility projection) + headline_strategy (derived)
```

### Tier 2 — Resolved Engine (cached, provisional)

**Entry point:** `engine_synthesis.resolve_engine(deck, combos, ...)`.

**Output (the `ResolvedEngine` dataclass):**

| Field | Type | Description |
|---|---|---|
| `strategy` | `str` | A 2-5 word label for the deck's core engine (e.g. "Artifact Mana-Loop Combo", "Enchantress Value Engine"). Never empty (R4 guarantee). |
| `win_condition` | `str` | How the deck wins (e.g. "Infinite mana into draw/drain outlets"). |
| `key_pieces` | `list[str]` | The 3-8 most important cards for the engine, guaranteed to be in the deck (R5 in-deck check). |
| `confidence` | `str` | `HIGH`, `MED`, or `LOW`. |

**Return shape:** `(engine: ResolvedEngine | None, meta: dict)`.

`meta['status']` tells you what happened:

| Status | Meaning | `engine` |
|---|---|---|
| `hit` | Fresh cached Engine returned. No LLM call made. | Present |
| `synthesized` | Cache miss. Backend produced a valid Engine (now cached). | Present |
| `miss` | Cache miss and synthesis is disabled (`allow_synth=False`) or no backend provided. | `None` |
| `error` | Synthesis attempted but failed (malformed output, out-of-deck key_pieces, timeout). | `None` |

---

## Runtime dependency

| Tier | Dependency | Notes |
|---|---|---|
| Tier 1 | Pure Python + hydrated DuckDB lake | No network, no LLM, no API key. |
| Tier 2 (cache hit) | Pure Python + `~/.local/share/make-magic/engine_cache/engines.jsonl` | Same as Tier 1 plus the local JSONL cache file. No LLM. |
| Tier 2 (cache miss) | `claude` CLI under ambient auth | Shells `claude -p --output-format json --model <model_id>`. No `ANTHROPIC_API_KEY` needed or used. The `claude` binary must be on `$PATH`. |

**If the `claude` CLI is unavailable**, Tier 2 degrades to `status='miss'` with `engine=None`. Tier 1 is unaffected. Consumers that need only the archetype identity and elected set can ignore Tier 2 entirely.

---

## Model choice

The synthesis backend requires an **explicit model id** passed to `ClaudeCliBackend(model=...)` or the `--model` flag of the materialization driver. Bare aliases (e.g. `sonnet`) are NOT reliably recognized and silently fall through to the session default. Use the explicit id.

| Model id | Quality | Cost/deck | Notes |
|---|---|---|---|
| `claude-sonnet-4-5` | Higher quality. Default. | ~$0.18 | Recommended for production materialization. |
| `haiku` / `claude-haiku-4-5` | Adequate for most decks. | ~$0.06 | Cost-validated on 17-deck sample. |

The model id is recorded in each cache record (`model_id` field) for traceability.

---

## Staleness invalidation (cache freshness)

A cached Engine is **fresh** if and only if BOTH conditions hold:

1. **`input_hash` matches.** A SHA-256 over the canonical role-B input (the deterministic output of `compute_facts` + `name_deck`). Because the input carries the full elected set, detected combos, and archetype identity, any engine-logic change (a new curated edge, a B1 combo-edge update, a B6 gate change, a deck edit) flows through to a different hash and **auto-invalidates** the cache. No manual version bump is needed for engine-logic changes.

2. **`synthesis_version` matches.** Bumped by hand only when the synthesis prompt/rules change (`roleb_prompt.md`). The current version is **2** (added `in_deck_cards` roster + strengthened R5 grounding).

**Implication:** adding a card to a deck, changing a curated edge, or updating any upstream engine logic automatically invalidates the cache for affected decks. Only a prompt rewrite requires a `SYNTHESIS_VERSION` bump.

---

## Graceful degradation

The engine is designed to never crash on unusual input:

- **Unknown mechanic / sparse deck:** The synthesis prompt instructs the model to ground in what it sees. On the 20-deck external validation (decks the engine never trained on, including 3 precons and a 19-card stub), the model produced defensible engines with `LOW` confidence rather than errors. The stub deck (19 cards, `welcoming-vampire`) grounded to "Small Creature Draw" LOW with 4 real cards.
- **No combos detected:** The engine falls back to the elected archetype candidates and commander identity. The derived headline (`naming.headline_strategy`) and `archetype_identity` (Tier 1) are always present.
- **Synthesis failure / timeout:** `resolve_engine` returns `(None, {'status': 'error', ...})`. The error is logged; the consumer can fall back to Tier 1.
- **Empty elected set:** Possible for decks with no substantive strategy sub-graph (e.g. a pile of good-stuff with no synergy). The naming layer produces a "defensible" fallback via the never-empty waterfall. Tier 2 synthesis handles this by grounding on the commander and card list.

**Validation record:** 187-deck full-corpus (7/7 B-test anchors RIGHT, 0 wrong, 0 empty, 0 genuine F4 violations). 20-deck external validation (fresh decks, 0 failures). 17-deck materialization sample (0 rejects, 0 failures, idempotency proven).

---

## Cache location and format

| Item | Value |
|---|---|
| Path | `~/.local/share/make-magic/engine_cache/engines.jsonl` (XDG data dir, same home as machine-vocab + DuckDB lakes) |
| Format | JSONL — one JSON object per line, human-inspectable, grep-able |
| Record fields | `slug`, `deck_name`, `input_hash`, `synthesis_version`, `engine` (the 4-field `ResolvedEngine`), `model_id`, `synthesized_at` (ISO-8601 UTC), `extraction_version`, `derivation_version` |
| Idempotency | `persist` / `persist_batch` deduplicate on `slug` (last-write-wins). A re-run is a no-op for already-fresh decks. |

The cache is a **Tier-2 provisional** artifact. It is never on the frozen P0 deterministic path and curated-base tests never consult it.

---

## Materialization driver

`scripts/materialize_engines.py` iterates decks, computes staleness keys, skips cache hits, synthesises misses via `claude -p`, validates, and persists. Sequential, idempotent, resumable.

Key flags: `--fixtures` (17 golden fixtures, lake-free), `--gauntlet` (170 lake-backed decks), `--slugs a,b` (allow-list), `--model` (explicit model id), `--dry-run` (extract + hash only, no LLM).

---

## Code paths (module index)

| Module | Role | Tier |
|---|---|---|
| `pipeline.transforms.strategy.facts` | `compute_facts`, `elect_engine_units` — the deterministic Tier-1 path | 1 |
| `pipeline.transforms.strategy.naming` | `name_deck` — naming-layer resolution | 1 |
| `pipeline.transforms.strategy.engine_synthesis` | `resolve_engine`, `build_synthesis_input`, backends, parse/validate | 2 |
| `pipeline.transforms.strategy.engine_cache` | `ResolvedEngine`, `EngineCacheRecord`, cache store, staleness key | 2 |
| `pipeline.transforms.strategy.roleb_prompt.md` | Vendored synthesis rules (v2) | 2 |
| `scripts/materialize_engines.py` | Batch materialization driver | 2 |
| `scripts/extract_roleb_inputs.py` | Role-B input extraction tool (delegates to `build_synthesis_input`) | 2 |

## Conditional Event paths

Use the same resolved deck input as `identify_engines`. Each entry in `cards` needs
`oracle_id`, `name`, `type_line`, `oracle_text`, `otags` and the available Scryfall fields
such as `keywords`, `cmc`, `mana_cost`, `colors`, `power` and `toughness`. Supply effective
characteristics when a particular face or token matters. Color identity cannot substitute
for colors. From the pipeline package directory, read existing local evidence with

```sh
uv run python -m pipeline.transforms.strategy.card_edges deck.json --store-dir ./vocab
```

To opt into extraction append `--model <explicit-model-id>`. The Claude CLI backend
receives individual card prompts with tools disabled. This requires ambient Claude CLI
access and a POSIX host. Use `--force` with a model on a one-card input for a targeted
correction. Omitting `--store-dir` selects the local machine vocabulary. Reads have no
provider dependency. An empty store produces no qualified paths and reports the missing
card positions.

In a service, inject the author once via `materialize_card_edges` and reuse the report API.

```python
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines

# Explicit hydration. backend.synthesize(prompt) returns the author's raw JSON string.
materialize_card_edges(deck['cards'], backend=backend, model_id=model_id, store_dir=directory)

# Offline on every subsequent deck, including decks using the same cards in other roles.
graph = identify_engines(deck, store_dir=directory).conditional
for path in graph.paths:
    print(path.source.card, path.event, path.subject, path.target.card, path.target.evidence)
```

The CLI prints this graph as JSON. `abilities` includes isolated branches, `paths` contains
witnesses and `unresolved` contains candidate joins missing a fact. `incomplete` names
zero-based card positions with missing, stale, unsupported or ambiguous source data.
Line zero denotes a native action. Positive line numbers refer to the supplied nonempty
Oracle lines. Follow only the matching ability when continuing a path. Endpoint fragments
are pasteable card tests. Player and identity bindings remain separate.

When an author skips a numbered line, look in `record.extraction.unsupported` for
the one-based line number and `record.lines[number - 1]` for the source. The card
stays in `incomplete` while the graph can use independent branches. A missing
header blocks its modes. A response with omissions and no independent evidence
fails validation. To replace a partial record, use an explicit correction that
accounts for every line. Cache reads never request a correction.

For additional evidence construct an `Observation` with an Event name, participant facts
(including the object ID and actor), a map of object IDs to effective characteristics
and an optional resolution map. Use `observation.check(endpoint, holder=instance_id)`
on the specific branch. The three outcomes are `True`, `False` and `None` for a missing
required fact. See [ADR 0028](adr/0028-conditional-event-edges.md) for what these checks prove.

### Verifying a consequence

One source can supply several routes. Verify the printed line, the action on the
correct holder and its qualified paths together. A token's sacrifice and draw
must share its creation route and payment. A Treasure cannot witness a Clue
sacrifice. A payment cannot serve as its own result. The
[offline controls](../pipeline/pipeline/transforms/strategy/tests/test_route_replay.py)
exercise these distinctions and change a toughness boundary without changing
topology. The controls have a fixed scope. They do not certify the whole card.

On a partial activation the reader checks the printed payment categories against
the supplied costs. An unrepresented requirement, including an exile payment
given only in prose, can block the dependent outcomes. Inspect the retained
instructions to distinguish this from a missing extraction. The check can
withhold a valid but unfamiliar payment. It does not reconstruct costs, check
affordability or prove all filters and quantities. An independently cited
scheduled Investigate command can survive an unsupported sibling when its
phase and complete variable restriction are present. A phase alone is insufficient.

### Where a mechanical claim is evaluated

Keep the printed operation, its required payments and expected listeners in
[one example](../pipeline/pipeline/transforms/strategy/tests/event_expectations.py).
Check each stage separately. An instruction score compares the admitted
operations. Use the [listener tests](../pipeline/pipeline/transforms/strategy/tests/test_event_expectations.py)
to verify what the assembled graph can explain. They read back saved synthetic
instructions and check both eligible and forbidden participants.

| Printed operation | Consequence to verify | Control |
|---|---|---|
| Destroy a target artifact | If that permanent reaches the graveyard it dies and leaves the battlefield. A card can also trigger graveyard entry. | The target must be an artifact. A token can die without being a card. Regeneration can replace destruction. |
| Return a permanent to hand | Its departure retains the affected object, source zone and payment. | Returning a card from a graveyard to hand cannot trigger a battlefield departure. |
| Search a library | The searching player can trigger an ability even if the search finds nothing. A second listener can select the eligible card. | Several eligible cards still represent one search. A different player's search cannot supply a restricted listener. |
| Tap, remove a counter and return the same permanent | The activation, each payment and the result share a holder and price. | Another permanent of the same type cannot pay a self-return. Omitting a required cost withholds the dependent result. |

For `relation="same"` on player Events, follow `graph.downstream(path)`.
It carries the witnessed role through successive effects. The opponent role
expresses a possible opponent. It cannot identify an individual in a multiplayer
game. Count actions by action ID. Multiple eligible objects, roles or conditional
consequences do not supply additional activations.

The [regressions](../pipeline/pipeline/transforms/strategy/tests/test_graph_consumers.py)
and [payment controls](../pipeline/pipeline/transforms/strategy/tests/test_return_payment.py)
use the same offline consumer. Their scope ends at mechanical possibility.
Inference quality needs separate evaluation against unseen source text.

### Admission and rule evidence

Extraction version 11 accepts complete printed keyword clauses. Derivation version 10
binds the action, its payment, and each affected object. Refresh older extractions
explicitly. A normal graph read remains offline. Use an isolated store for replay.

The author identifies a supported standalone clause on a numbered source line.
For example, the receipt for Flashback {2}{R} is
`{"line":1,"keyword":{"name":"flashback","clause":"Flashback {2}{R}"}}`.
The reader checks the citation and the price. The resulting cast originates in
the graveyard. A permission granted to a different card needs its own recipient.
A reference, a tag and a parenthesized reminder cannot authorize a cast.

Cite each distinct clause in a list once. Four printed occurrences of Cascade
give four source IDs even when they have the same spelling. A single clause
can also give several actions. Foretell has a setup payment and a later cast.
Both share a source ID. Use the action and payment IDs to separate them.

| What the player asks | Evidence to follow |
|---|---|
| Which permanents have shroud? | `graph.with_property('shroud', position=None)` returns printed properties. Inspect explicit grants separately. The property alone creates no Event. |
| Which cards can trigger a cycling listener? | `card-cycled` retains the holder and discard payment. A different discard has no such route. Typecycling uses a filtered search, reveal and shuffle in place of drawing. |
| Does making a Clue always trigger Investigate listeners? | Only an explicit Investigate command with its Clue receipt supplies that Event. A direct Clue creation still supplies the token's paid activation. |
| Which creature gets sacrificed at the next end step? | Mobilize links the delayed result to its specific maker through `created_by`. A different Warrior cannot stand in for that token. |
| How many cards must be exiled? | Inspect the payment's zone, filter and `exile_count`. The count constrains that payment. It contributes no additional source or proof of affordability. |

The [rule families](../pipeline/pipeline/transforms/strategy/corpus_rules.py)
cover a bounded set of printed forms. In the scoped rule facts, `standalone`
describes the keyword receipt and `ports` lists possible roles. An action,
a listener, a prohibition and a grant can all mention the same mechanic.
Check the bound branch before attributing a role to a particular card.
Inspect the selected face before using a multi-face source. A missing face
name or ambiguous boundary remains unresolved.

| Question | Inspect |
|---|---|
| Did the author cover this card? | Use the graph position in `incomplete`. Check `record.extraction.unsupported` for numbered lines. A validated record can still contain semantic mistakes. |
| Did the reader quarantine a group? | For a modern record, `record.raw.rejected` contains positions, lines and the reason. The surviving instructions retain their original IDs. |
| Which rule supplied the result? | Follow `keyword_rule`, `rule`, `granted_by` and `holder` from the ability to its source. The original card and printed line remain available. |
| What supplied mana? | `kind` identifies the instruction. `production` carries the symbol and spending filter. `quantity` is a fixed printed amount when known. A dependent type points back to the triggering production. |
| Which listeners can use it? | Check `is_mana_ability` and the path. A null classification cannot prove either side. The guard `tapped_for_mana` distinguishes a qualifying tap from a separate effect. |
| Did the player pay? | `cost` and `payment_id` describe a shared requirement. No graph path proves payment in a game. |

A single activation can supply several results and payment Events. Count the activation
once. A token's mana activation names its own holder. A Crew-enabled attack carries
the supporting type grant and conditions. It does not imply creature entry. Test
these distinctions with the [admission panel](../pipeline/pipeline/transforms/strategy/tests/test_admission_panel.py).

### Following an action from a path

Use `path.source` and `path.target` for the contributing branches. To show
all ways to trigger the same ability, group by `source_id`. To inspect the cost
and the results of one route use `graph.action_branches(path.source)`. Compare
`payment_id` only when present. See [ADR 0030](adr/0030-source-ability-identity.md)
for holder identity, alternate triggers and cross-line payments.

For example, an independent review of a mana-only activation on line 3 that
draws and discards can check its grouping without knowing the instruction order.

```python
from pipeline.transforms.strategy.semantic_verification import verify_payments

findings = verify_payments(graph, position, [[(3, 'draw-a-card'), (3, 'discard')]])
```

Include payment Events such as tapping when present. Each inner list represents
one payment on the inspected lines. A missing group, an extra group or a split
returns findings. Verify the price and the participants separately. An explicit
`activation` is available to activation listeners even when the effect has no
representable `output`. Inspect `roll_range` before combining results.

### Additional casting costs

Use `graph.casting_cost(position, modes, pay_optional=...)` on the conditional graph.
Omit `modes` for a common payment. Specify `pay_optional` only for an optional payment.
For Spree pass one or more distinct IDs from `ability.casting.modes`. The returned
`base_mana`, `additional` and `total_mana` describe a proposed cast before modifiers.
A null total means the numeric value is unresolved. A missing receipt or invalid
selection raises `ValueError`. Neither implies a free spell.

For a life-or-mana additional cost, pass `choice='life'` or `choice='mana'`.
A variable cost keeps the printed X linked to its result. A repeated optional
exile uses a separate N. A positive payment Event carries its own condition.
Traversal leaves an unresolved X comparison open. No current game is assumed.

For Harrow in slot 0, `graph.casting_cost(0).total_mana` is 3 and the additional
payment requires a land. Join the payment and search by `payment_id`. Inspect
`ability_line`, `line` and `mode` for their citations. A stack copy carries no
new payment. For Dance of the Tumbleweeds the two modes individually total 3
and 5 mana. Together they total 6.

### Token evidence

Supply a resolved `cards` array. For a multiface card the optional `selected_face` on
that card is the exact face name. Without an unambiguous choice its branches remain
unavailable. Load offline through `identify_engines(deck, store_dir=directory).conditional`
or run the same reader from the pipeline directory.

```sh
uv run python -m pipeline.transforms.strategy.card_edges deck.json --store-dir ./card-store
```

Read `token_cards` for distinct definitions and `tokens` for the creation routes
that reference them by `card_id`. A definition exposes `attributes`, `keywords`,
`lines`, `instructions`, rule citations and locally numbered `unsupported` lines.
The attribute reader uses the same catalog as printed cards. It never inherits
the creator's tags. An unresolved or conditional copy may lack a definition.
Use `holder` for the route that owns a token ability. Interpret the intrinsic
ability's line in the token definition and follow the maker key to the printed
source. For a proliferate enablement on a token, the recipient has no deck
position. Read its name from `subject`, its creation route from `target.holder`
and the source position from `target.position`. Only uses on that same holder
qualify. Untap reuse currently requires a printed recipient.
Count printed positions for deck size and shared dependencies. See
[ADR 0029](adr/0029-shared-mechanics.md) for the storage and identity rules.

Run `uv run python -m pipeline.transforms.strategy.mechanic_inventory` for the
checked inventory. Append a rule number or a quoted heading to inspect one entry.
An unsupported entry has no reviewed mechanical route. A partial entry explains
its limit. A characteristic entry supplies a predicate only.

The graph's `tokens` rows refer to `abilities` by `(position, line, branch)`. Deck
positions start at zero. A row represents a possible creation under the maker's
conditions. `quantity` counts objects per resolution where known. The row's
`mana` routes name the activation source, cost, symbol and restriction. A granted
activation belongs to the token while the grant applies. To check whether one unit
can contribute to a generic payment after activation, call
`route.ability.permits_generic('cast', spell)` or
`route.ability.permits_generic('activate', permanent)`. This tests spending
permission only. A tapped holder still needs a legal opportunity to activate.

`selection_result(action, survivors, paid=True, mode=action.mode)` in
`pipeline.transforms.strategy.token_derivation` checks an instruction against a list of
`Candidate(card, actor, token, maker)` objects remaining after payment. Use the
instruction for any eligible choice. A derived path with `template` needs the
matching maker key as well. An empty list means none remain. A missing list
means unknown. Each asserted payment applies to that instruction alone.
`token.can_pay_sacrifice(result)` checks whether a single controlled token fits
the sacrifice filter on that result, without claiming all costs are covered.

For a single death, the optional top-level `death` field on the deck takes facts
such as the following. Here slot 0 dealt damage and slot 1 died.

```json
{"victim":1,"actor":"you","dealer":0,"damaged":1,"this_turn":true,"dealer_controller":"you"}
```

The victim is a deck position. `actor` identifies its controller and
`dealer_controller` identifies control at damage time. Missing facts stay unknown.
A supported self-entry branch on the copy retains its source and names its new
`holder`. Follow the new holder for entry and the original position for source text.
This slice covers printed characteristics and self-entry effects on players. It
does not model arbitrary copy layers, optional moves through other zones, actual
payment, timing, or the order in which several effects resolve. Conditions in
prose explain prerequisites and cannot prove them.

#### Verify the sources

Download the [pinned Wizards rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)
locally. From the pipeline directory run

```sh
uv run python -m pipeline.transforms.strategy.sync_rule_sources CR.txt --check
```

Omit `--check` to refresh the pinned edition. Review the imported clause changes,
test a positive example and a disqualifying neighbor, then compute
`token_rules.verification(key, row, sources)` on the definition without its
`verification` field. An unreviewed mismatch fails loading. An absent definition
leaves the source instruction incomplete. A digest detects changed inputs and
cannot certify the accuracy of a model's interpretation.

### Source verification

Extraction version 5 adds `destination` on graveyard returns and `granted_keyword`
on ability grants. A continuous Fabricate grant to nontoken creatures you control
also requires `grant_amount`. Refresh older evidence through explicit extraction.
Derivation version 3 adds typed return projections and the Fabricate alternatives.
A derived branch's position identifies its recipient. For a derived grant, follow
`granted_by` to the source position, line and branch before citing its text.

Use `pipeline.transforms.strategy.semantic_verification.verify(graph, position, obligation)`
to test an independently supplied expectation on an existing conditional graph.
An empty result means this expectation passed. A finding distinguishes missing support,
a contradiction and an unknown observation. The caller supplies evidence and chooses when to check it.
An unreviewed card never acquires a verification status from the absence of a reported gap.
See [the executable cases](../pipeline/pipeline/transforms/strategy/tests/fixtures/semantic/README.md).
