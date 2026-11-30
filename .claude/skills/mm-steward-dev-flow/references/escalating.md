# Escalating: make a stalled or gated card loud

The escalate valve is **always allowed** — it is the one valve the governor never gates, because surfacing a problem is never itself a jam. Escalating **does not move the card**; it makes the card's status loud to the human and asks for a decision.

The escalate valve is built as a strict **decide/act split** in `scripts/escalate.py`:

- **decide (pure):** `build_escalation(card, decision, existing_comments) -> EscalationProposal | None` turns an ESCALATE target into a proposed `{add_label, assignee, comment}` — or `None` when the decision is not an ESCALATE, or the ticket already holds a steward escalation comment (no re-escalation). It reads no I/O; `existing_comments` is injected by the caller.
- **act (thin, idempotent):** `apply(proposals, writer, *, propose_mode, auto_actions) -> AppliedReport`. In propose-mode (the default) it emits the plan and makes **zero** writer calls; accepted (propose-mode off), it enacts each proposal idempotently through an injected writer — reading existing labels/assignees/comments first and writing only what is missing, so re-running the same batch adds no duplicate comment, label, or assignee.

The reasoning pass never enacts directly — it only builds proposals. The real writer shells to `gh` (comment bodies via stdin, never argv); unit tests inject a stateful spy.

## What the valve writes

When a card parks at a gate, or trips `blocked`/`stalled`, the steward proposes — on the ticket itself, because per-card truth lives on the board, not in the roll-up:

1. the board **label** that names the state (`blocked`, `needs-info`, `stalled`);
2. the **assignee** who owns the decision (proposed — assigning a *person* is human-gated, so this ships in propose-mode);
3. **one escalation comment** on the ticket: the human-readable "what this is waiting on," in plain language, plus a **pointer to the work the human can actually open from a public ticket** — the native PR or branch dev-link, or failing that the working **branch name**. **Never the session's `conversation_id`:** the session binding is local-only (see `mm-flow-sessions` `references/comms.md`), so on this **public** GPL repo a `conversation_id` in a ticket comment both leaks a local-only identifier and resolves to nothing for anyone but this host. The PR/branch link is the public, durable way back into the work;

then **folds the item into the next roll-up** (`references/rollup.md`) so the human sees it batched, not as a notification.

<board-is-truth>
**Why on the ticket, not only in the roll-up:** the board is the durable, per-card source of truth; the roll-up is a synthesized, disposable view of it. If the escalation comment lived only in the digest, the state would vanish the moment the digest scrolled past. Writing it to the ticket means the human can open the board at any time and see exactly what each card waits on.
</board-is-truth>

## Escalate once; apply pressure in the roll-up

The steward posts **one** escalation comment per escalation event — and then **never re-escalates by appending more comments** to the ticket's history. One still-stalled issue earns one comment, not a growing thread.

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
