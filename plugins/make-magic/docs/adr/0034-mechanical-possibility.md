# 0034 Establish mechanical possibility from supplied evidence

| Field | Value |
|---|---|
| Status | Accepted |
| Builds on | [0029 Shared mechanics](0029-shared-mechanics.md), [0032 Structured evidence](0032-structured-ability-evidence.md) and [0033 Bound predicates](0033-card-filters-and-bound-predicates.md) |

## The decision

The graph establishes which mechanical relationships are possible, their
prerequisites, their participants and their direct consequences. It may
evaluate supplied evidence. It must never be required to reconstruct a
game state to establish those relationships.

Keep the source Ability, relevant Participants, conditions and dependencies
on the path. Preserve a quantity, choice, timing window or use limit when
it changes eligibility or identifies a consequence. A restriction such as
once each turn can rule out a repeatable interaction even when the graph
has no history of turns.

Evaluate a proposed interaction against the evidence available. A matching
witness establishes possibility under the stated conditions. Contradictory
facts can disqualify that witness. Missing evidence leaves the dependent
question unknown. Report an unsupported relationship separately. A missing
operand cannot license an unrestricted interaction.

## Where to stop

- A base power and toughness setting and a counter placement can each
  affect the same creature. Check the recipients, restrictions and changes
  independently. Computing its final stats requires a different question.
- Shelob, Child of Ungoliant grants abilities to other Spiders you control.
  Preserve the damage source, its controller, the victim and the turn
  restriction. Given a death, check whether the same other creature was
  dealt damage this turn by a Spider you controlled. Deathtouch alone
  supplies no death. Do not resolve damage or state-based actions to
  manufacture that evidence.
- Keep the link from the qualifying dead creature to the Food copy,
  including what it copies, the characteristic exceptions and the added
  activation. The relationship exists before a particular victim is
  supplied. Predicting a specific set of abilities copied in a game is
  outside this contract.
- A replacement may change the recipient or amount of a proposed Event.
  Preserve the possible modification and its source. Do not reconstruct
  the player's choice of order or the resulting board.

The agent can reason about a described game using these facts.
Accessibility estimates how often the prerequisites hold. A verified combo
can supply a separate witness. None of these responsibilities requires
the graph to simulate a game.

## Verification

Test the public consumer with a compatible witness and an incompatible
one. Remove relevant evidence to check uncertainty where applicable.
Supply premises only. For example, a death is a premise when testing
Shelob's trigger. The copy relationship is the result the graph must
supply. A test that supplies both cannot prove the relationship.

Keep prior questions and answers when correcting a benchmark. Record the
replacement for each affected question and replay it on the unchanged
implementation before crediting a production improvement. Track missing
evidence, unsupported capabilities and incorrect answers separately.
