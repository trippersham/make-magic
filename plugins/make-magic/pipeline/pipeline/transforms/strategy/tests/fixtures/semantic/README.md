# Source-based regression panels

Run from `plugins/make-magic/pipeline` with Python 3.12 or later.

```sh
uv run --extra dev pytest -q pipeline/transforms/strategy/tests/test_semantic*.py
```

The ordinary repository check discovers these tests. They use no account, inference service,
personal deck, local vocabulary, card lake, or files outside the checkout. The only substitute
is the provider that returns one saved reply per intrinsic source. Admission, persistence,
selected faces, rule expansion, participant checks and graph traversal are production code.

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
