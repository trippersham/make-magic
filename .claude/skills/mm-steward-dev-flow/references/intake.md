# Intake: groom work forward (only when flow is healthy)

The intake valve pulls raw Inbox issues down the funnel. It is the one valve **gated on flow health**: it opens *only when the governor says downstream has pull capacity*, so grooming never log-jams the top. Grooming is an activity the steward performs while issues sit in Inbox — there is no "Groomed" Status.

The gate is not re-derived here. `governor.select(board_rows, aging_rows, config, stall_counts, ranker)` returns a **GROOM** `Decision` **only** when the whole funnel is healthy enough to pull intake (the downstream stage has pull via `has_pull_capacity`, and the bottleneck is below `groom_threshold`), and its `InboxRanker` picks *which* Inbox card. Intake **consumes** that decision; it never re-implements the capacity test. The pure core of this valve lives in `scripts/intake.py`: `is_override_eligible(...)` (the four-bar predicate) and `plan_intake(decision, *, override_eligible)` (the pipeline as typed data). The steward **orchestrates** the rae-flow skills named below; it does not reimplement them, and every board mutation around intake ships in **propose-mode** (the decide/act split).

## The intake pipeline

For an Inbox issue, when and only when the governor returns GROOM (downstream under WIP), `plan_intake` lays out the ordered steps. A **WORK** step runs a rae-flow process skill; a **PROPOSE** step is a board move shown for human accept; a **PARK** step stops at a soft gate.

1. **Groom** *(WORK → `/managing-backlog`)* — the steward reads the raw issue and delegates ticket shaping (triage, estimate, the three-level content model, `ready` gating) to `/managing-backlog`. It does **not** write tickets itself.
2. **Propose prioritization** *(PROPOSE — Inbox → Prioritized)* — present "is this worth planning now?" for human review. Propose-mode.
3. **Draft a plan** *(WORK → `/planning`, then PROPOSE — Prioritized → Ready)* — invoke `/planning` to turn the design into an execution-ready plan with posture classification; present the *plan* for human review. This is the mid-funnel valve, invoked **only when Ready is under WIP**.
4. **Park at the next soft gate** *(PARK)* — or, for an override-eligible item, drive it down the override lane (below).

<consume-not-detect>
**Why delegate every step:** `/managing-backlog` already owns estimation and `ready` gating; `/planning` already owns posture classification. The steward's job is to decide *which* issue enters the pipeline next and *when to stop feeding it* — the governor's capacity test — not to re-derive the estimate or re-classify the posture. Consume the signals these skills emit; do not re-detect them.
</consume-not-detect>

## The override lane

The override lane is the one exemption to propose-mode (SKILL.md primary constraint). For an issue that clears **all four** bars, the steward may **autonomously run the pipeline skills to drive it to In Review** as the first human touchpoint. `is_override_eligible(card, *, estimate, open_questions, downstream_capacity, protected)` is the predicate; the four bars are **conjunctive** — any one failing sends the item back to the normal lane (park at the soft gate and escalate for human input):

1. **Estimate is XS/S** (from `/managing-backlog`) — a real `int`-counted ticket, with **zero open questions** as a strict `int == 0` (bar 3; an "unknown" `bool`/float/string never clears it).
2. **Low-risk / reversible** — *not* an `mm-change` protected path, schema, or release (the `protected` flag, strict `is False`).
3. **Zero open questions** on the ticket.
4. **Downstream stage under its WIP limit** (the governor's `has_pull_capacity`, strict `is True`).

Beyond the four bars, the **subject card's own state** disqualifies it: a `Done`, `blocked`, or `needs-info` card is never override-eligible. And `plan_intake` grants the lane only on a strict `override_eligible is True` **and** a concrete picked `issue_number` — a truthy-but-not-`True` value or a targetless GROOM falls back to the normal park lane.

- The **work** (running `/planning` → `/executing` → `/run-empirical-test` for diagnosis) is the autonomous part — doing the work and presenting a result *is* the override lane. In `plan_intake` these are the lane's `WORK` steps, preceded by a **`REGATE`** step: the four bars are re-evaluated AFTER the plan is drafted (with its real touched-path list in hand), because override eligibility was first computed before groom/plan. A failed re-gate drops the item back to the normal park-and-review lane.
- The **board mutations around it** (the Status moves, any escalation) still start in propose-mode — every `moves_to` step is a `PROPOSE`.
- The **lane stops at In Review.** `plan_intake` terminates the override lane at In Review; the In Review → Done hard gate has no override, so no step ever proposes a Done move. A human merges.

<override-rationale>
**Why only four-bar items, and only to In Review:** the economic rule is `cost(human attention + cost-of-delay) > cost(just doing it)` — true only for a small, reversible, unambiguous item with somewhere to land. For anything larger or riskier, interrupting the human twice up-funnel is cheaper than an autonomous mistake on a protected path. Presenting at In Review (not Done) preserves the human's merge as the final check, exactly as `mm-change` requires. The bar is conservative to start and loosens as the steward earns trust (staged autonomy, design §8).
</override-rationale>

## Starting a working session (two lanes)

| Lane | Who owns the session | How it starts |
|---|---|---|
| **Override / autonomous** | the steward (via a sub-agent) creates and **owns** the omnigent session — the sub-agent is the worker | fully hands-off kickoff (see the `mm-flow-sessions` skill) |
| **Human-driven (normal path)** | the human opens and drives the session | the steward **stages everything** (approved plan on the card, context ready) and only *messages* the session for check-ins |

Because identity is `local`, the steward can message a session the human created — proven empirically (design §12).

> Built in Phase B — the session spawn/drive/read wrappers and the many-to-many session↔issue map live in the `mm-flow-sessions` skill. Until they land, the override lane's "drive to In Review" is the pipeline *shape* (`plan_intake`) plus the in-session rae-flow skills; the omnigent session plumbing that carries it is the next phase.

## Do / do not

| Do | Do not |
|---|---|
| Open intake only when the governor confirms downstream pull capacity | Groom because Inbox looks big (see `references/governing.md`) |
| Delegate ticket writing to `/managing-backlog`, planning to `/planning` | Write tickets or classify posture yourself |
| Use the override lane only for all-four-bar items, stopping at In Review | Drive any item through the hard gate, or override a protected-path item |
| Stage the plan on the card for the human-driven lane | Open and drive a human's working session yourself on the normal path |
