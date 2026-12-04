# Escalating: make a stalled or gated card loud

The escalate valve is **always allowed** — it is the one valve the governor never gates, because surfacing a problem is never itself a jam. Escalating **does not move the card**; it makes the card's status loud to the human and asks for a decision.

The escalate valve is built as a strict **decide/act split** in `scripts/escalate.py`:

- **decide (pure):** `build_escalation(card, decision, existing_comments, *, steward_login) -> EscalationProposal | None` turns an ESCALATE target into a proposed `{add_label, assignee, comment}` — or `None` when the decision is not an ESCALATE, or the steward itself has already escalated the ticket (a **steward-authored** marker comment — no re-escalation). It reads no I/O; `existing_comments` is injected by the caller. The production sweep collects the FULL fresh batch with `build_escalations(board_rows, decision, comments_by_issue, *, steward_login)`, which adds **every gated (`blocked`/`needs-info`) card** to the governor's single aging-stall target, because a paused card never aging-stalls yet still needs a human decision.
- **act (thin, idempotent):** `apply(proposals, writer, *, propose_mode, auto_actions) -> AppliedReport` has **three distinct, explicit modes**, never one overloaded bool:
  - **preview** (the default — no graduated kinds): emits the plan and makes **zero** writer calls (not even reads);
  - **graduated** (a non-accept call carrying `auto_actions`): enacts only those kinds, with the human-gated kinds (`NEVER_AUTO`) stripped;
  - **accept** (`propose_mode is False` — the explicit human accept): enacts every proposal idempotently through the injected writer — reading existing labels/assignees/comments first and writing only what is missing, so re-running the same batch adds no duplicate comment, label, or assignee.

  The accept test is `propose_mode is False`, **never** `not propose_mode`: a falsy-but-not-`False` value (`None`, `0`, `""`) must never be read as an accept, or it would enact every kind — the changed assignee included — bypassing the `NEVER_AUTO` gate.

The reasoning pass never enacts directly — it only builds proposals. The real writer shells to `gh` (comment bodies via stdin, never argv); unit tests inject a stateful spy.

## What the valve writes

When a card parks at a gate, or trips `blocked`/`stalled`, the steward proposes — on the ticket itself, because per-card truth lives on the board, not in the roll-up:

1. the board **label** that names the state (`blocked`, `needs-info`, `stalled`);
2. the **assignee** who owns the decision (proposed — assigning a *person* is human-gated, so this ships in propose-mode);
3. **one escalation comment** on the ticket: the human-readable "what this is waiting on," in plain language, plus a **pointer to the work the human can actually open from a public ticket** — the native PR or branch dev-link, or failing that the working **branch name**. **Never the session's `conversation_id`:** the session binding is local-only (see `mm-flow-sessions` `references/comms.md`), so on this **public** GPL repo a `conversation_id` in a ticket comment both leaks a local-only identifier and resolves to nothing for anyone but this host. Ignoring the `conversation_id` *key* is not enough — a session-named **branch** (e.g. `work/<conversation_id>`) carries the same id in the `linked_branch` field. The builder therefore **scrubs the final assembled comment text** against the known local-id shapes (the ULID-ish `01J…` form and bare/hex forms) and falls back to the public **issue link** when any matches, so no local id can reach a public comment. The PR/branch link is the public, durable way back into the work;

then **folds the item into the next roll-up** (`references/rollup.md`) so the human sees it batched, not as a notification.

<board-is-truth>
**Why on the ticket, not only in the roll-up:** the board is the durable, per-card source of truth; the roll-up is a synthesized, disposable view of it. If the escalation comment lived only in the digest, the state would vanish the moment the digest scrolled past. Writing it to the ticket means the human can open the board at any time and see exactly what each card waits on.
</board-is-truth>

## Escalate once; apply pressure in the roll-up

The steward posts **one** escalation comment per escalation event — and then **never re-escalates by appending more comments** to the ticket's history. One still-stalled issue earns one comment, not a growing thread.

The "already escalated" test matches the marker **only in a steward-authored comment** (`_steward_marker_present`, keyed on the writer's authenticated `login`). On a public repo anyone can paste the hidden marker into a comment; matching it by *any* author would let a troll permanently silence the steward on a card (a suppression DoS). A marker by any other author is ignored, so it can neither suppress a fresh escalation nor count a card as an open steward escalation.

A still-open escalation does **not** vanish from the roll-up once it is accepted and its marker lands. `build_escalations` stops producing a *fresh* proposal for it (escalate-once), but `open_escalations(board_rows, comments_by_issue, *, steward_login)` enumerates every card still carrying a `stalled`/`needs-decision` label **and** a steward-authored marker, and the roll-up surfaces those with rising age independent of whether this sweep re-proposed them. That is how an unresolved escalation keeps climbing the digest instead of silently disappearing.

<escalate-once-rationale>
**Why pressure lives in the roll-up, not the thread:** a single ticket comment is a durable, one-time "here is what this waits on," and it belongs on the card because per-card truth lives there. But *rising urgency* is a property of the whole backlog over time, not of one ticket, so it belongs where the human reads the backlog as a whole — the steward-session roll-up, where unresolved escalations rise in prominence over successive standups (`references/rollup.md`). Re-commenting on the ticket instead would bury the one durable record under repetition and train the human to mute the thread, destroying the signal the escalation exists to raise.
</escalate-once-rationale>

## The assignee is proposed, never auto-enacted

`build_escalation` proposes an `assignee` (defaulting to the card's current owner unless a caller overrides it); it is enacted **only** on the human's explicit batch-accept (propose-mode off) — accepting the batch *is* the human act. Unlike labels or moves, which graduate propose → auto over time (staged autonomy), the `assign` kind **never graduates**: it is in `NEVER_AUTO`, which `apply` strips from any `auto_actions` graduation set a later-phase caller passes. A changed assignee is therefore *structurally* incapable of riding an auto-graduated batch, and `autonomy.assign: auto` in `.claude/steward.yml` is a config error the loader rejects. Reaffirming the current assignee is a no-op; only a *changed* assignee is a gated write.

<assignee-gate-rationale>
**Why `assign` is held apart from the graduation curve:** labels and moves are reversible board bookkeeping the steward earns autonomy over through accumulated agreement. Committing a *person's* time is not bookkeeping — it is the human's call every time, independent of how much the steward has been trusted elsewhere. Putting `assign` in `NEVER_AUTO` (not just "propose for now") makes that permanent at the mechanism layer, so no future autonomy wiring can quietly promote it.
</assignee-gate-rationale>

## Escalate is not expedite

These two are constantly confused; keep them distinct.

| | Escalate | Expedite |
|---|---|---|
| **What it is** | surfacing — "a human needs to decide / prioritize this" | a priority override — jump the queue |
| **Mechanism** | label + assignee + one ticket comment + roll-up entry | the `expedite` label |
| **Effect on WIP** | none — the card does not move | **overrides WIP limits** |
| **Cap** | none (surfacing is cheap) | **hard-capped at one in flight** |
| **Who decides** | the steward surfaces; the human decides | the human sets `expedite`; the steward honors the cap |

<escalate-vs-expedite-rationale>
**Why the one-in-flight expedite cap:** an expedite that overrides WIP is a deliberate hole in the anti-jam rule. One hole is a sanctioned exception; several at once is just "no WIP limit," which reintroduces the jam the governor exists to prevent. Escalation has no cap because it changes nothing about flow — it only asks.
</escalate-vs-expedite-rationale>

## Where an escalation routes

- **"Needs a human decision" / ambiguous** → the escalation target is `/collaborating` (the rae-flow skill for interactive, judgment-call work).
- **Multiple humans** → single human today; `.github/areas.json` (the repo's reserved phase-2 reviewer auto-assign map) is the routing source when it is not. *(> Built in a later phase; `.github/areas.json` does not exist yet — do not reference it as present.)*

## Do / do not

| Do | Do not |
|---|---|
| Escalate freely — it is never gated by flow health | Move the card to a different Status as part of escalating |
| Post one escalation comment (with a PR/branch dev-link, or the branch name), then batch it into the roll-up | Fire a separate notification per escalation, or put the local-only `conversation_id` in a public ticket comment |
| Let unresolved pressure rise in the roll-up over successive standups | Re-escalate a still-stalled issue by appending more comments to its ticket thread |
| Honor the one-in-flight expedite cap | Let the steward set `expedite` itself to jump a queue (that is human-gated re-prioritization) |
| Pause the aging clock while `blocked`/`needs-info` is set | Escalate on calendar age before the debounced stall signal fires |
