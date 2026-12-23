# Source-based regression panels

Run from `plugins/make-magic/pipeline` with Python 3.12 or later.

```sh
uv run --extra dev pytest -q pipeline/transforms/strategy/tests/test_{semantic*,instructions}.py
```

The ordinary repository check discovers these tests. They use no account, inference service,
personal deck, local vocabulary, card lake, or files outside the checkout. The only substitute
is the provider that returns one saved reply per intrinsic source. Admission, persistence,
selected faces, rule expansion, participant checks and graph traversal are production code.

## Replaying the instruction contract

Each entry in [instructions-v7.json](instructions-v7.json) contains a first JSON reply and the digest
of the complete production prompt for a card in [cards.json](cards.json). The study used
isolated GPT-6.3 Astra authors at high reasoning effort. They received a single public card
and the production prompt. The harness saved the reply before reading the independent key.
A digest mismatch requires a new evaluation. Editing a reply in place erases the experiment.

Extraction version 7 stores the numbered instructions. The graph expands them deterministically
at read time. Keep a cost on the result it enables. A discard and the resulting draw share a
payment identity, while an unconditional gain on the same line has none. An edge describes a
possible interaction. No choice history, hand size or elapsed turn is required. A printed amount
does not imply available resources. See [test_instructions.py](../../test_instructions.py)
for payment, mode, role, omission, hostile input, and removal controls.

Graph reads skip stale records without making provider calls. Use an explicit author to
refresh older extractions. The Python replay option for archived branch replies requires
a separate store. Keep that store apart from a live collection.

The instruction panel checks the same 84 obligations and 235 participant examples as the
older replies. It also checks the Witch's Oven payment through a specific victim to Shelob.
Intruder Alarm, Glass-Cast Heart and Vibranium Mining Mech retain incomplete lines beyond
the reviewed obligations. A passing obligation establishes only that interaction.
Use `verify_inventory` for a closed list of direct results on a line and `verify` for
their participant restrictions and projected consequences. Both require an independent
expectation. Neither establishes completeness for a previously unseen card.

## What to read

- [cards.json](cards.json) contains 21 intrinsic card examples and their original captured replies.
  The short keys are fixture identifiers. The card data is a subset of the Scryfall inputs used
  during the December 2026 study. The replies came from independent single-card authors using
  the v4 prompt. They include intentional unsupported lines and a real omitted line.
- [reviewed.json](reviewed.json) contains the unedited new responses for the six sources whose
  original evidence fell short. Six isolated authors each saw just the v5 prompt and one card.
  The other 15 sources reuse the original response. Each run admits raw replies into a fresh
  store. No old cached record is re-labelled as a fresh extraction.
- [obligations.json](obligations.json) is independent of author labels. Each row names the source,
  numbered line, reason, branch selectors, expected facts and optional tests. Fields in one
  expectation must hold on the same branch. Examples can use different eligible branches.
  For a projected output, supply the participant in a positive example unless the token
  definition or an actual graph path already demonstrates the projection. For example,
  a return to the battlefield can supply a creature entry only for a returning creature.
  The two Populate-only sources need a separate token maker. Each face is selected independently.
- [edits.json](edits.json) contains 52 replacements of all branches on one original source line,
  preserving their order. The 36 deliberate faults must fail for the specified reasons. The 16
  equivalent edits must preserve all findings. The provider gets the replacement data alone.
  A Servo that loses its artifact type fails structural admission. The other faults exercise
  independent verification. Compare each edit to the original, including its known gaps.
- [Suite](../../test_semantic_verification.py) and [path controls](../../test_semantic_projection.py)
  cover the revised evidence, unknown observations, roles, distinct cards, the source of a grant,
  conditional alternatives, deck-level paths and persistence across reads.

## Regression contract

The 21 original replies miss eight of 84 obligations across six cards. Replay the six
new replies and the other 15 originals against the same 84 obligations and 235 examples.
All must pass. For the edits, require one admission failure, 34 faults with missing or
contradicted facts, one unresolved payment and 16 unchanged verdicts. A missing payment
witness blocks verification without proving that payment is impossible. The adversarial
tests also cover mistakes hidden by a correct sibling branch on the same line.

## Provenance and limits

The first source examiner saw the card texts and Event vocabulary for 12 cards. A separate
examiner saw the captured answers and authored edits without seeing the expectations. Two
fresh examiners repeated that split on the remaining nine. Before inspecting the keys, the
experimental checks flagged 17 of 20 faults and 12 of 16 respectively. One of those 12
represented missing evidence. Each panel had eight harmless edits and zero false alarms.
These figures are historical measurements, not targets for the offline suite.

The portable checks incorporate the subsequent review. Test who loses life, a nonartifact
recipient, graveyard eligibility separately from entry, and each sacrifice Event separately
from the payment it supplies. Distinguish the controller and identity of the second artifact.
A Vehicle in the attack example is already a creature. The destruction example uses the
battlefield as origin. A counter transfer uses a guard on its donor. For a projected entry,
test the entering object's actual type. A token count belongs on creation. Ordinary amounts
of life, cards drawn and counters are outside these assertions. The suite does not attempt
to model timing, the likelihood of assembly, arbitrary copied abilities or every card.

## Adding a case

1. Freeze a public source and a real provider reply. Preserve mistakes. Independently write
   down the smallest answer-changing effect and a qualifying and disqualifying observation.
2. Run the original and verify that the control fails for the intended reason. Include
   both the Event and the result of a payment when they have independent consequences.
   Use the same affected object through a chain. Missing facts must stay unresolved.
3. Add a separate reviewed reply if needed. Exercise a real consumer for a new projection.
   A harmful change should name the specific obligation it breaks. Include a harmless
   reordering or equivalent filter. Update the inventory in the test after reviewing the delta.
4. Keep a new blind evaluation separate from these fitted cases. A green replay says
   nothing about a new author response until it has been evaluated against independent claims.

The deletion test exercises the [58 archived outcomes](instructions.json) and
56 current inputs (54 effects and two keyword receipts). Remove each input
separately while preserving its siblings. A rejection, a newly incomplete source line, or a failed independent check
is required. Four deletions exposed gaps in the initial key. Three direct inventories
now cover the finality counter, the Vehicle activation, and Crew. Keep the distinction
between these fitted regression cases and fresh measurements on other mechanics.


## Admission and keyword panel

[admission-v7.json](admission-v7.json) holds 38 public card inputs, the prompt
digests and the first provider answers at the pinned prompt. The same isolated
author configuration supplied both v7 panels. Several cards overlap. The
[test](../../test_admission_panel.py) checks the 30 mana cases, two triggered
mana abilities and related paths after replay. It verifies the amount and holder
of six Firebending results. The expectations do not certify every clause.
For example, the Gitrog response identifies the optional land sacrifice as an
effect. The reader marks the payment gap. The [recovery checks](../../test_instruction_recovery.py)
also cover answers with an explicit land payment.

The archived v6 inputs remain separate. The test verifies the current prompt on
each source and exercises both generations of answers through the current reader.
Keep the original answers when adding another prompt generation. Compare direct
claims under identical exclusions on both sides. Test the full mechanics of each
supported keyword even when its reminder is absent from one printing.

## Shared mechanics panel

[shared-v8.json](shared-v8.json) holds the first isolated replies to 30 public
card inputs with the 22-definition catalog. The inputs include 16 candidates
selected by additional-cost wording or Spree and 14 token and listener probes.
Each answer came from one source-only request to GPT-6.3 Astra at high effort,
with tools disabled. The fixture stores the source fields, prompt SHA-256 and
parsed reply. The printed mana field travels with the deck input to price a cast.
There is no player, deck, session or provider credential in the fixture.

[Replay](../../test_shared_replay.py) checks prompt digests, cold admission,
offline rereads, the full partial roster, four Clue makers by three listeners,
the separate printed Clue, holder controls, shared payments and all ten Spree
selections. The roster includes twelve partial cards. A gap-free record means
the checks found no gap. This targeted panel cannot estimate unseen-card accuracy.
[Archived prefixes](prompt-prefixes-v6-v7.json) keep earlier prompt hashes
verifiable against their own input generations.
