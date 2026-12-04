# Governing: weighted task selection & jam detection

How the steward decides *what to do next* on each sweep. The governor adapts to board pressure — it never treats every ticket equally, and it never grooms the top while the bottom is jammed. All thresholds named here are fields in `.claude/steward.yml`; this reference gives the *logic*, the config gives the *numbers*.

The governor is built as a **pure selector** — `scripts/governor.py`, `select(board_rows, aging_rows, config, stall_counts, ranker) -> Decision`. It is a pure *consumer*: it does **not** gather its own inputs. The orchestrator (SKILL.md) runs the `mm-flow-metrics` views and the board read, then hands the governor already-gathered rows; keeping it import-clean of the measure and session skills is what makes it deterministic and offline-testable. Every threshold it reads is a field in `.claude/steward.yml` — do not hard-code a number here.

> Still later: the **brain-backed** `InboxRanker` (the running steward supplies it; a deterministic stub ships for tests — see below), and the **session-liveness** stall signal (abandoned sessions), which needs the live session pass that `mm-flow-sessions` owns (#132). #131's stall signal is **board + metrics only**.

## The selection loop

On each sweep the steward chooses an action weighted by where the board hurts most, not by backlog size:

1. **Read board state + derived views** (current Status, labels, per-stage counts, aging) from the measure layer (`mm-flow-metrics`).
2. **Find the bottleneck stage** — the one fullest-relative-to-its-WIP-limit, or slowest-draining (Theory of Constraints). The bottleneck is the constraint; everything upstream of it should *slow down*, not speed up.
3. **Act on the bottleneck, not the biggest pile.** If Ready-for-Execution is at limit, the constraint is downstream — escalate capacity, do **not** add more ready work. A full Inbox behind a jammed bottom is *correct*, not a problem to groom away.
4. **Open the intake valve only when downstream has pull capacity** (see below). This is the single most important anti-jam rule.

## Per-stage WIP limits

Each Status has an integer cap (config). WIP limits exist to keep the number of things *in flight* small enough that each one actually moves.

| Do | Do not |
|---|---|
| Hold grooming when the downstream stage is at its WIP limit | Groom intake forward because Inbox looks big |
| Let Inbox grow behind a jammed bottleneck | "Balance" the columns by pushing work down into a full stage |
| Treat `expedite` as the one sanctioned WIP override, capped at one in flight | Let multiple expedites bypass limits at once |

**Why:** pushing work into a stage that is already at its limit does not increase throughput — it increases work-in-progress, lengthens cycle time for *everything* in that stage, and hides the real constraint. Limiting WIP is how a Kanban system makes flow faster, not slower.

## The stall signal: aging WIP

A card stalls when it sits **in its current Status** past that stage's SLE (service-level expectation) — *not* when it is simply old.

- **Measure time-in-*current*-stage**, not calendar age. A three-week-old card that entered Ready yesterday is not stalled.
- **Debounce: require ≥2 consecutive aging signals** before acting. One noisy sample is not a stall.
- **Pause the clock while `blocked` or `needs-info` is set.** Waiting on an answer is not stalling; the `mm-flow-metrics` skill holds the interval-subtraction math.

<aging-rationale>
**Why debounce + pause:** without them the steward fires false stalls — it escalates a card the moment a sweep catches it mid-transition, or nags about a card that is legitimately parked on a human answer. False stalls train the human to ignore the roll-up, which defeats the whole point of a low-noise digest.
</aging-rationale>

## Jam signals by level

The funnel jams in three distinct places; each has a different correct response.

| Level | Signal | Correct response |
|---|---|---|
| **Top** | ungroomed Inbox rising **while** downstream is at-limit | **Hold grooming.** The top is not the problem; the bottleneck is downstream. |
| **Mid** | Ready-for-Execution over WIP, or aging unused | The constraint is downstream — **escalate capacity**, do not add ready work. |
| **Bottom** | aging In-Progress / In-Review past SLE, stale branches, abandoned sessions | **Escalate the specific item** (escalate valve) and run hygiene on finished work. |

<red-flags>
If you catch yourself thinking:
- "Inbox has 40 items, I should groom them" — **stop.** Check the bottleneck first; grooming a jammed board makes it worse.
- "This card is old, I'll escalate it" — **stop.** Age ≠ stall. Measure time-in-stage, debounce, and confirm the clock isn't paused on `blocked`.
- "Ready is full, let me plan more tickets to keep the queue warm" — **stop.** A full Ready stage means the constraint is *downstream*; adding ready work deepens the jam.
</red-flags>

## Decision tree

```text
Is the bottleneck stage at/over its WIP limit?
  yes → is it the bottom (In Progress / In Review)?
          yes → escalate the aging item + run hygiene
          no  → escalate capacity downstream; hold intake
  no  → does an Inbox item clear the override bar AND downstream has pull?
          yes → open intake valve (groom → prioritize → plan → park/override)
          no  → park at the soft gate + escalate for human input
```

## The ordered selector (ESCALATE → GROOM → HOLD)

Each sweep resolves to exactly one `Decision{action, target, eligible_set, bottleneck}`, chosen in a fixed, deterministic order:

1. **ESCALATE** — if any card is a confirmed stall (the debounced, blocked-paused signal above), escalate the **worst-over-SLE first** (largest active-age-minus-SLE; ties break on lowest issue number). A stall always wins the sweep.
2. **GROOM** — only when there is no stall **and** all three hold: an ungroomed, unpaused Inbox item exists; the stage downstream of Inbox (Prioritized for Planning) is under its WIP limit; and the bottleneck is below `groom_threshold` of its limit. The decision carries the deterministic **eligible candidate set** (`eligible_set`), not a lone pick.
3. **HOLD** — nothing to escalate, and flow is not healthy enough to groom.

`bottleneck` is reported on **every** decision, so a HOLD is always explainable ("held — In Progress at 2/2"). An empty or idle funnel yields no bottleneck (`None`), never a phantom one at the earliest stage.

## The deterministic gate and the one ranked seam

The whole control flow above is **deterministic and config-weighted** — the WIP math, the debounced stall, the ToC bottleneck, and the ordered selection are pure functions over `steward.yml`. The single non-deterministic judgment is **which** groom-eligible Inbox item to pull, and it is bounded twice over:

- the gate computes the eligible candidate set **deterministically** (the GROOM decision's `eligible_set`); the **brain ranks within that set** — it can never override an ESCALATE or a HOLD, and never sees a non-eligible card. The selector does **not** trust the ranker's return blindly: a pick that is not a member of the exact `eligible_set` it was handed (a rogue or buggy ranker, or a fabricated card) is a contract breach and the selector **raises** rather than emit a GROOM targeting a card the gate never cleared (M1);
- the resulting GROOM is a **proposal under propose-mode**, so a bad pick still needs a human accept.

The seam is the `InboxRanker` interface — `rank_inbox(eligible_set, context) -> chosen`. The selector calls it **only on a GROOM action** and **only over the gated eligible set**, never on ESCALATE or HOLD. A deterministic stub (`DeterministicInboxRanker`: priority-label → oldest active-age → lowest issue number) ships for tests and as a safe default; the running steward supplies a brain-backed ranker, scored behaviorally by the #134 bake-off, not here.

<ranker-seam-rationale>
**Why this seam and no other:** the part that must be safe and auditable — the gate — stays deterministic and unit-testable, so `(board, metrics, config) -> {action, eligible-set}` is reproducible. The one genuine judgment call, prioritization, goes to the brain, where it is visible, human-gated by propose-mode, and exactly what the bake-off measures. The governor never *depends* on the ranker for safety, only for the pick: on a GROOM with no ranker wired, it returns the eligible set and no target.
</ranker-seam-rationale>
