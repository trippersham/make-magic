---
paths:
  - "**/pipeline/transforms/strategy/ability_*.py"
  - "**/pipeline/transforms/strategy/card_extraction.py"
  - "**/pipeline/transforms/strategy/direct_*.py"
  - "**/pipeline/transforms/strategy/extraction_repair.py"
  - "**/pipeline/transforms/strategy/participant_assignments.py"
  - "**/pipeline/transforms/strategy/typed_guards.py"
  - "**/pipeline/transforms/strategy/cel_predicates.py"
  - "**/pipeline/transforms/strategy/fragments.py"
  - "**/pipeline/transforms/strategy/query.py"
  - "**/pipeline/transforms/strategy/combat_events.py"
  - "**/pipeline/transforms/strategy/trigger_quantities.py"
---

# Extraction and graph evidence

Read the relevant decisions in `plugins/make-magic/docs/adr/` before changing these paths.

- Use 0032 for declaration, admission, quantity suppliers, repair and whole-card verification.
- Use 0033 for Scryfall queries, subject fragments, Participant bindings and CEL.
- Follow 0012 and 0025 for grouped Events, 0029 for token holders and 0030 for payment identity.

Update the governing record alongside any change to its decision.
