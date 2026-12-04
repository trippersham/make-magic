# Roll-up: how the human is told

The roll-up is the steward's one output to the human: a **low-noise, high-signal, actionable synthesis** delivered in the standing steward session. It is deliberately **not** a mirror of GitHub's notification firehose.

The assembler is built as a **pure function** — `scripts/rollup.py`, `assemble(decision, proposals, counts, limits, escalation_ages, *, open_escalations=()) -> RollUp`. It emits **structured data and ordering only** — no prose, no voice. The chief-of-staff voice (design §10) belongs to the running steward agent (its bundle persona), applied when it *speaks* this structure to the human: **the skill owns the structure; the prompt owns the voice.**

> Still runtime wiring: the `/loop` or `/schedule` heartbeat that fires the sweep and the cadenced digest is an orchestration concern (SKILL.md and the agent bundle), not the assembler.

## When it fires

- On a **configured cadence** (e.g. morning standup / after lunch / EOD — set in `.claude/steward.yml`).
- **On demand** when the human says "standup me" (or asks "what's blocked", "what's waiting on me", "is work flowing").

The same `/loop` or `/schedule` heartbeat drives the background flow sweep and the cadenced digest.

## What it looks like

A few lines, ordered by what the human must *act on* first:

> "3 cards wait on you: prioritize #45; approve the plan for #50; #38 is blocked on a Scryfall schema answer. Flow: Ready-for-Execution at limit (3/3) — intake paused. 1 finished session archived (#31)."

Shape: **what waits on the human** (the action list) → **flow health** (where the funnel is jammed and what the governor did about it) → **what the steward did autonomously** (hygiene, override-lane results, auto-unmapped sessions).

## The three sections (what the assembler emits)

The `RollUp` is three ordered sections — **the order is the contract** (`RollUp.sections()` returns them in exactly this sequence):

1. **`items-awaiting-human`** — one `AwaitingItem{issue_number, kind, reason, age}` per thing waiting on the human: each escalation (`kind: escalation`; `reason` is its `stalled`/`needs-decision` label) and, on a GROOM sweep, the chosen prioritization (`kind: prioritization`; `reason: prioritize`). Escalations come from **two deduped sources** (a fresh proposal wins): this sweep's fresh `proposals`, and the **still-open** escalations the production path enumerates from the board via `escalate.open_escalations` (`open_escalations=`) — the latter is how an escalation accepted on an earlier sweep keeps rising even though it yields no fresh proposal (M3). **Ordered by `age` descending** (rising prominence), then escalation-before-prioritization, then issue number.
2. **`flow-health`** — a `StageWip{stage, count, limit, at_limit}` per funnel stage in funnel order, plus the `bottleneck`. An unbounded stage (limit 0 — Inbox/Done) is never `at_limit`.
3. **`autonomous-activity`** — the governor's `action` and, on a GROOM, the `groom_target` it would pull. (Bottom-of-funnel hygiene counts — closures, archives, auto-unmapped sessions — join this section with #132; the assembler does not synthesize them yet.)

`is_empty` is the "nothing awaits you" shortcut (the awaiting list is empty); the three sections **always** exist, so an idle sweep is a clean roll-up, not an absent object.

## The rules

<rollup-rationale>
**Why low-noise, not a notification mirror:** GitHub already sends a notification per event. A second firehose adds nothing and buries the two or three things that actually need a human. The roll-up's entire value is that the human can trust it to surface *only* what requires them — so it must batch, dedupe, and lead with the action list. A noisy roll-up trains the human to ignore it, which collapses the steward's only communication channel.
</rollup-rationale>

- **Per-card truth stays on the board** (label + assignee + one escalation comment, from `references/escalating.md`); the session *synthesizes* it. The roll-up is a disposable view, not the store.
- **Unresolved escalations rise in prominence over successive standups.** This is where escalating pressure is applied — *not* in ticket comment threads, which get exactly one comment per escalation event (`references/escalating.md`). An item the human has not acted on climbs the action list each roll-up until it is the loudest thing in the digest.
- **Batch everything.** Group related moves and escalations into the one periodic digest; never fire a message per event.
- **Always surface auto-unmapped sessions** ("N new ad-hoc sessions auto-unmapped") so the human can correct a reconciliation miss directly (the session map lives in the `mm-flow-sessions` skill).
- **Name the flow state, not just the cards** — "Ready at limit, intake paused" tells the human *why* nothing new is moving, which is itself signal.

<rising-pressure-rationale>
**Why the roll-up carries the pressure, not the ticket:** the ticket gets one durable escalation comment and no more — repetition there is noise that buries the record. Urgency instead accrues across the backlog over time, so the only place it can *grow* without adding noise is the synthesized digest the human reads whole. Letting a stalled item climb the action list each standup is the steward's lever for making an ignored decision progressively impossible to ignore, without ever touching the ticket thread again.
</rising-pressure-rationale>

## Rising prominence is a tiny per-item counter

An item unresolved across successive standups must rank above a fresh one, and the assembler makes that deterministic with an injected `escalation_ages` map (issue number → how many standups it has awaited the human). The **pure transition** `bump_escalation_ages(prev_ages, open_issue_numbers)` advances it each sweep — still-open items climb by one, resolved items drop out, a first appearance starts at 1 — exactly mirroring the governor's `bump_stall_counts`. `open_issue_numbers` is the union of this sweep's fresh escalations **and** the still-open ones from `escalate.open_escalations`, so an accepted-but-unresolved escalation keeps climbing rather than resetting the moment it stops being re-proposed. The **file persistence** of that counter in the steward store (`~/.local/share/backlog-steward/`, never the repo tree) is a thin wrapper kept **out** of the pure assembler, so `assemble` is unit-tested with injected ages. Because the counter only ever climbs while an item stays open and drops the moment it is resolved, an ignored decision becomes progressively louder in the digest without a single extra ticket comment.

## Do / do not

| Do | Do not |
|---|---|
| Lead with the human's action list; batch the rest | Mirror GitHub's per-event notifications |
| Let unresolved escalations climb the action list each standup | Apply escalating pressure by re-commenting on the ticket thread |
| Synthesize from board truth; keep the digest disposable | Store state only in the digest (it scrolls away) |
| Surface auto-unmapped sessions for human correction | Hide the steward's autonomous reconciliation choices |
| Fire on cadence and on "standup me" | Interrupt the human per escalation outside the cadence |
