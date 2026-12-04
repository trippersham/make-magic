---
name: mm-steward-dev-flow
description: Use for ANY backlog flow-management or project-steward work in make-magic — governing how tickets move through the funnel, not doing the work inside them. This is the steward orchestrator the standing session runs. Covers watching the GitHub Projects v2 board for jams at top/mid/bottom, grooming and prioritizing intake, proposing plans, pulling ready work into sessions under WIP limits, escalating stalled or gated cards, and delivering the cadenced roll-up. It routes to three sub-skills — mm-flow-metrics (clock-free aging/cycle/lead/CFD), mm-flow-sessions (the omnigent session↔issue map), and mm-finish-session (reconcile → file → archive one finished session). Use when running the steward's background flow sweep, or when the user says "standup me", "what's blocked", "what's waiting on me", "prioritize #N", "approve the plan for #N", "what's stalled", "is work flowing", "groom the backlog", "escalate #N", or asks how the backlog is moving.
---

# Steward dev-flow: govern the flow, not the work

The steward is the **mayor above the department heads** — one long-lived session plus background sweeps that project-manage *flow* across make-magic's backlog. It keeps work moving through a defined funnel, detects jams at the top (ungroomed intake), middle (planned-but-not-started), and bottom (in-progress/review/abandoned sessions), and parks each card at the next human gate or escalates it. It is **not** responsible for the work inside any session — that belongs to the working sessions and `/executing`. Source of truth for every decision below: `design.md` in `~/.claude/plans/trippersham/make-magic/2026-11-24-backlog-steward/`.

This skill is the **entry point the standing session runs**. It holds the primary constraint, the governor, the three-valve overview, the cost contract, and the roll-up, then routes the detail to three sub-skills by name: `mm-flow-metrics` (the clock-free measure layer), `mm-flow-sessions` (the omnigent session substrate + session↔issue map), and `mm-finish-session` (finishing one working session cleanly).

## Primary constraint: never take a human-only action autonomously

<primary-constraint>
The steward **reasons to a proposal, and a thin apply-step enacts it** (the decide/act split). The reasoning step never mutates the board directly, and every board mutation — moves, labels, assignees, closures, escalations — **ships in propose-mode**: the steward shows what it *would* do, the human accepts, and an action type graduates to auto only after accumulated agreement (staged autonomy, the Dependabot/Renovate model).

These actions are **permanently human-gated — never autonomous, at any autonomy stage**:

<human-only-actions>
- **Merge / sign-off at the hard gate** (In Review → Done).
- **Closing an issue** — even one that looks done.
- **(Re)prioritizing or expediting beyond the override bar** (see Gates).
- **Assigning a person** to a card.
- **Deleting a branch or a worktree** (the `delete_worktree` on a session archive — see `mm-finish-session`).
- **Anything on an `mm-change` protected path** (schema, release, CI, the protected globs).
</human-only-actions>
</primary-constraint>

<rationale>
**Why:** these are either irreversible or they *are* the human's judgment — merging, closing, choosing what matters next, committing a person's time. An agent that enacts them directly removes the human's last check and cannot be safely rolled back. This mirrors `mm-change`, where the author never merges and a separate reviewer merges on a green `ci-ok`: a second actor is the final check before `main`. The decide/act split also makes the #102 runaway impossible — the reasoning pass that could loop expensively never has write authority.

**Do instead:** *propose* the board field/label change, the assignee, and a one-line status on the card; a human (or the thin apply-step, once that action type has graduated) enacts it, and the item folds into the next roll-up. Setting an **assignee** in particular is a human-only action — the steward proposes it, never sets it autonomously. Proposing is always allowed; enacting a human-only action is never.
</rationale>

<override-exemption>
**The one exemption — promoting work *through the process* is not gated by propose-mode.** For an override-eligible issue (see Gates), the steward may autonomously run the pipeline skills — `/planning`, `/executing`, `/run-empirical-test` for diagnosis — to advance it and present the result for review. Doing the work and presenting a result *is* the override lane. Only the **board mutations around it** (the status move, the escalation) start in propose-mode; the pipeline skills themselves do not. This is a narrow carve-out, not a general licence: it applies only to issues that clear all four bars below.
</override-exemption>

## Why a flow steward (and why it delegates)

Today nothing watches the backlog as a *system*, so stalls are invisible until a human goes looking, and re-entering stalled work is expensive. The steward makes flow legible and self-draining. Its leverage comes from **composing** the rae-flow skills, not reimplementing them — it **consumes the signals they already emit** rather than re-detecting them.

| Skill | Role | The steward composes by… |
|---|---|---|
| `/managing-backlog` | ticket creation, triage, estimate, `ready` gating | delegating all ticket writing; the steward owns only funnel position + flow |
| `/planning` | design → execution-ready plan; posture classification | invoking it as the **mid-funnel valve** (Prioritized → Ready), only when Ready is under WIP |
| `/executing` | the conductor: dispatch, review loops, discovery-to-ticket, BLOCKED/NEEDS_CONTEXT | handing it a ready ticket and **consuming** its discovery/blocker signals |
| `/implementing` | heads-down TDD execution | never invoked by the steward — `/executing` invokes it |
| `/collaborating` | ambiguous / interactive work | the **escalation target** for "needs a human decision" items |
| `/reviewing` | four-gate review | gating the In-Review column; CHANGES_REQUESTED is a bottom-funnel aging source |

<rationale>
**Why consume, not re-detect:** each skill already classifies its own state (an estimate, a posture, a BLOCKED signal, a review verdict). Re-deriving those from scratch would drift from the skill's own judgment and double the work. The steward decides *which* ticket enters `/planning` or `/executing` next, *when to stop feeding them*, and *when to escalate* — it does not duplicate their internals.
</rationale>

## The board & the funnel (shared vocabulary)

The board is a **GitHub Projects v2** board (chosen over labels-as-stages so WIP counts and jams are legible at a glance). Funnel stages are a single-select, ordered, mutually-exclusive **Status** field; cross-cutting state is **labels**.

```text
 Inbox ─soft─▶ Prioritized ─soft─▶ Ready for ──▶ In ──▶ In Review ─HARD─▶ Done
  raw          for Planning          Execution   Progress   PR up         merged
```

| Status | Meaning |
|---|---|
| **Inbox** | raw issue, not yet groomed / prioritized |
| **Prioritized for Planning** | prioritization decision made — worth planning |
| **Ready for Execution** | an approved plan exists — ready to pull into work |
| **In Progress** | a working session is open and work is underway |
| **In Review** | PR open, `/reviewing` complete, awaiting human merge |
| **Done** | merged / closed |

**Labels (orthogonal — ride on a card in any Status):** `blocked`, `needs-info`, `stalled`, `expedite`. `blocked`/`needs-info` **pause the aging clock** and feed the escalate valve; `stalled` is the debounced aging signal; `expedite` overrides WIP and is hard-capped at one in flight. **Grooming is an activity, not a Status** — the steward grooms issues while they sit in Inbox; there is no "Groomed" column.

## Gates & the override bar

<gates>
- **Inbox → Prioritized for Planning** — *soft gate.* The steward **proposes a prioritization**; the human reviews.
- **Prioritized → Ready for Execution** — *soft gate.* The steward **proposes a plan** (via `/planning`); the human reviews the plan.
- **Ready → In Progress** — **no human gate.** The steward pulls into work when WIP allows.
- **In Review → Done** — **HARD gate, no override.** A human merges / signs off. Never bypassed (mirrors `mm-change`).

**The soft-gate override (economic rule).** On a *soft* gate only, the steward may push through without waiting when `cost(human attention + cost-of-delay) > cost(just doing it)` — i.e. for a small item it is cheaper to solve it and present it at In Review as the **first** human touchpoint than to interrupt the human twice up-funnel. **Opening eligibility bar — conservative to start, all four required:**

1. Estimate is **XS/S** (from `/managing-backlog`).
2. **Low-risk / reversible** — *not* an `mm-change` protected path, schema, or release.
3. **Zero open questions** on the ticket.
4. The **downstream stage is under its WIP limit**.

Anything failing one condition **stops at the soft gate and escalates** for human input. The bar loosens over time as the steward earns trust (staged autonomy). The **hard gate has no override, ever.**
</gates>

## The governor: adapt to board pressure

The top-level loop is a **weighted task selector** (after GitHub Next's "weighted task selection") — it adapts what it does to board pressure instead of treating every task equally. Three rules drive it:

- **Groom the top only when the bottom has pull capacity.** The intake valve opens *only when downstream is under its WIP limit* — the single most important anti-jam rule.
- **Gate on the current bottleneck** (Theory of Constraints), not raw backlog size: act on the stage that is fullest-relative-to-limit or slowest-draining.
- **The stall signal is aging WIP** — time-*in-current-stage* past a per-stage SLE, **debounced (≥2 consecutive signals)**, with the clock **paused while `blocked`/`needs-info`**. Calendar age alone is never a stall.

<reference file="references/governing.md" section="The selection loop">
WIP limits, per-stage SLEs, the ToC bottleneck test, the top/mid/bottom jam signals, and the selection weighting live here. Read it when deciding what the sweep does next or diagnosing a jam. The aging/cycle inputs it reads come from `mm-flow-metrics`.
</reference>

Thresholds are **configuration, not code** — WIP limits, per-stage SLEs, the override-bar globs, the autonomy flags, the roll-up cadence, and the cost budgets live in a checked-in `.claude/steward.yml`. It sits under `.claude/` (where this repo keeps agent config), **not** `.github/`: it is steward config the skill reads, not an Actions workflow. *(> Built in Phase 0 — `.claude/steward.yml` does not exist yet; honor these as the fields it will carry, do not invent a schema.)*

## The three valves

<valves>
**Escalate valve (always allowed, never moves the card).** When a card parks at a gate or trips `blocked`/`stalled`, the steward *proposes* the board label + assignee + a one-line status on the card (per-card truth lives on the board; the assignee is a proposal because assigning a person is human-only) and folds the item into the next roll-up. `escalate` ≠ `expedite`: escalation asks a human to decide; expedite overrides WIP and is capped at one in flight.

**Intake valve (gated on flow health).** Pull raw Inbox issues forward — groom → propose prioritization → draft plan → park at the next soft gate (or, for override-eligible items, drive to In Review) — **only when the governor says downstream has pull capacity.** Never log-jam the top.

**Hygiene valve (bottom-of-funnel WIP reduction).** Split in two by scope. The **sweep half** (detect/propose, bounded by a hard per-run cap + incremental cursor) lives in this skill's `references/hygiene-sweep.md`: it flags stale cards/branches/sessions, reconciles merged PRs ↔ open issues and *proposes* closure, and runs one shared live-session pass. The **per-session finish action** — reconcile one session's work → file unfiled work as tickets → archive that session → update the board — is its own skill, `mm-finish-session`. The sweep detects; `mm-finish-session` acts on one session.
</valves>

<reference file="references/escalating.md" section="What the valve writes">
The exact field/label/assignee/one-liner the escalate valve writes, escalate-vs-expedite, and the one-in-flight expedite cap.
</reference>
<reference file="references/intake.md" section="The intake pipeline">
Grooming, the prioritization and plan proposals delegated to `/managing-backlog` and `/planning`, and the override lane that drives eligible items to In Review.
</reference>
<reference file="references/hygiene-sweep.md" section="The sweep's three detect/propose actions">
The sweep-level detect/propose half: stale flagging (surfacing only), merged-PR ↔ open-issue reconciliation, the shared live-session pass, and the per-run cap + cursor. It never closes, never deletes, and hands a Done card's session to `mm-finish-session`.
</reference>

## Comms, measurement, and the cost contract

The steward is **one standing session** that keeps its context clean by doing all heavy lifting through **ephemeral sub-agents** (the context firewall). Working sessions and the steward's own helpers both ride **omnigent** (harness/model-agnostic); identity is **`local`**, which lets the steward message *every* session including the human's. The session↔issue relationship is **many-to-many** — modeled as edges, reconciled passively into three sticky buckets (mapped / expressly-unmapped / not-ours), and **never** self-corrected by querying an unmapped session. All of that — session lifecycle verbs, the edge map, the three-bucket reconciliation, and the helper model — lives in `mm-flow-sessions`.

<cost-contract>
**The #102 cost contract (non-negotiable):** one `sys_session_list` pass per poll (match on `title` + `created_by_session_id` already in the row); **never loop `sys_session_get_info` across the list**; call `get_info` only on the one session about to be acted on; keep the persisted map so routine routing needs zero list calls; set a `cost_budget` backstop on the steward.

**Why:** the original hourly sweep died at session 68/102 by looping `get_info` over ~100 sessions — O(n²) context growth tripped the `$1` cost DENY before any real work. This contract makes that failure structurally impossible. The full contract, its proof on the live 137-session set, and the gather→classify split are in `mm-flow-sessions`.
</cost-contract>

All flow metrics are **derived at query time from an append-only event log of immutable timestamps** — the steward keeps **no running clock or counter** (the explicit anti-brittleness goal). The store, the two feeds, the interval-SQL views (aging / cycle / lead / time-in-state-minus-blocked / CFD), and the Status-regression canary all live in `mm-flow-metrics`. It owns a DuckDB `flow_event` table held **externally** in `~/.local/share/backlog-steward/` — **never** the repo tree and **never** make-magic's product card lake (`MAKE_MAGIC_DATA_DIR`). `mm-flow-sessions` keeps its session-map cache in the **same** external DuckDB file, each writer owning only its own tables.

- For aging / cycle / lead / CFD and the clock-free measure layer, use **`mm-flow-metrics`**.
- For spawning / driving / reading / reconciling omnigent sessions and the session↔issue map, use **`mm-flow-sessions`**.
- To finish one working session (reconcile → file → archive → update board), use **`mm-finish-session`**.

## The roll-up (how the human is told)

Delivered **in the standing steward session**, on a configured cadence and on demand ("standup me"). Deliberately **not** a mirror of GitHub's notification firehose — a low-noise, high-signal, actionable synthesis. Per-card truth stays on the board; the session *synthesizes* it.

<reference file="references/rollup.md" section="What it looks like">
The digest shape, the batching/anti-noise rules, and the `/loop` or `/schedule` heartbeat that drives the background sweep.
</reference>

## The sweep: gather → decide → propose → assemble → present

This is the loop the standing session runs each cadence, and on demand. The three built scripts — `scripts/governor.py`, `scripts/escalate.py`, `scripts/rollup.py` — are **pure consumers**: none of them imports the measure or session skills. **Gathering is the orchestrator's job (this skill); the scripts receive already-gathered data.** The agent runs the sub-skills' CLIs **by name** — it never imports across skills.

<sweep-loop>
1. **Gather** (by name; no cross-skill imports). Run the **`mm-flow-metrics`** CLIs for the board read (per-stage counts) and the `aging_wip` rows, and load `.claude/steward.yml`. For the autonomous-activity line (reconciliation / auto-unmapped sessions), run the **`mm-flow-sessions`** pass **once**. **#131's stall signal is board + metrics only** — the governor's gather enumerates **no** sessions (session-liveness stall is #132), so it honors the cost contract trivially.
2. **Decide.** Call `governor.select(board_rows, aging_rows, config, stall_counts, ranker) -> Decision`. On a GROOM, pass the brain-backed `InboxRanker` so the brain picks **within** the deterministically-gated `eligible_set`; on ESCALATE/HOLD the ranker is never called. A GROOM then enters the **intake valve**: `intake.plan_intake(decision, override_eligible=intake.is_override_eligible(target, estimate=…, open_questions=…, downstream_capacity=…, protected=…))` lays out the groom → propose prioritization → draft plan → park pipeline (or the four-bar override lane that drives to In Review). Every board move it names is a propose-mode proposal; see `references/intake.md`.
3. **Propose.** Call `escalate.build_escalations(board_rows, decision, comments_by_issue, *, steward_login)` (pure) for the full FRESH batch — the governor's aging-stall target **plus every gated (`blocked`/`needs-info`) card**, because a paused card never aging-stalls yet still needs a human decision. A card the steward already escalated (its own marker) yields no fresh proposal (escalate-once). Separately call `escalate.open_escalations(board_rows, comments_by_issue, *, steward_login)` for the still-open escalations (label + steward marker) that must keep rising even without a fresh proposal. `steward_login` is the authenticated `gh` login; dedup trusts only steward-authored markers.
4. **Assemble.** Advance the rising-prominence counter with `rollup.bump_escalation_ages(prev_ages, open_issue_numbers)` — `open_issue_numbers` is the union of the fresh batch and the open escalations (the store read/write around it is a thin wrapper — the steward store at `~/.local/share/backlog-steward/`) — then `rollup.assemble(decision, proposals, counts, limits, ages, open_escalations=open_escalations) -> RollUp` — **structured data + ordering only**.
5. **Present, then act.** Speak the roll-up in the chief-of-staff voice — the voice is the **bundle persona's**, applied to the structure the skill emits (the skill stays persona-free). Then the decide/act step below.
</sweep-loop>

<decide-act>
**Decide/act is a hard split, propose-mode is the default.** The sweep's reasoning only ever produces a **batch of proposals**; a thin apply-step enacts them.

- **Preview (default):** `escalate.apply(batch, writer, propose_mode=True)` with no graduated kinds emits the plan and makes **zero** writer calls (not even reads). The roll-up shows what the steward *would* do; the board is untouched.
- **Graduated:** a non-accept call carrying `auto_actions` enacts only those kinds, with the human-gated kinds (`NEVER_AUTO`) stripped.
- **Human accept:** on the human's explicit batch-accept, `escalate.apply(batch, writer, propose_mode=False)` enacts idempotently (reads current state first; a re-run is a no-op). The accept test is `propose_mode is False`, never `not propose_mode`, so a falsy-but-not-`False` value can never be read as an accept and enact the human-gated kinds. The `assign` kind never rides an autonomy-graduated batch — a changed assignee is enacted only on that explicit accept (`NEVER_AUTO`, see `references/escalating.md`).
</decide-act>

**On demand — "standup me".** The same gather → decide → assemble runs immediately when the human says "standup me" (or "what's blocked", "what's waiting on me", "is work flowing"), outside the cadence, and presents the current roll-up. The cadenced run is fired by the `/loop` or `/schedule` heartbeat (runtime wiring, not the assembler).

<reference file="references/governing.md" section="The ordered selector">
The exact decision order, the deterministic gate, and the one ranked `InboxRanker` seam the Decide step calls.
</reference>

## Orchestrator principles

<orchestrator-principles>
- **Propose, don't enact.** Board mutations are proposals in a batch; a thin idempotent apply-step enacts them after human acceptance. The only autonomy is promoting override-eligible issues through the process skills.
- **Keep your context clean.** Do heavy lifting in ephemeral sub-agents on a cheap/fast model and take back a one-line summary (see `mm-flow-sessions`). The standing session's context never fills with session chatter.
- **Consume signals, don't re-detect them.** Read the estimate, posture, BLOCKED, and review verdict the rae-flow skills already emit.
- **Obey the cost contract on every poll.** One list pass, never loop `get_info`, keep the persisted map.
- **Debounce before you act.** ≥2 consecutive aging signals, clock paused while blocked — never escalate on calendar age alone.
- **Batch and cadence all noise.** Group related moves and escalations into one periodic digest; idempotent writes; read existing labels first; hard per-run cap + incremental cursor.
- **Never auto-close, never auto-delete.** Stale is a surfacing label; closing and branch/worktree deletion are human-gated.
- **Runtime state is external and steward-owned.** Event log, session-map cache, sweep cursors all live under `~/.local/share/backlog-steward/`; the only in-repo steward artifact is `.claude/steward.yml`.
</orchestrator-principles>

## Reference index

| When you need to… | Read / invoke |
|---|---|
| Decide what the sweep does next, or diagnose a jam | `references/governing.md` |
| Escalate a stalled or gated card | `references/escalating.md` |
| Groom intake, propose a plan, or drive the override lane | `references/intake.md` |
| Detect/propose bottom-of-funnel hygiene on the sweep | `references/hygiene-sweep.md` |
| Produce the cadenced roll-up | `references/rollup.md` |
| Compute aging / cycle / lead / CFD without a clock | the `mm-flow-metrics` skill |
| Spawn / drive / read / reconcile omnigent sessions | the `mm-flow-sessions` skill |
| Finish one session: reconcile, file unfiled work, archive | the `mm-finish-session` skill |
