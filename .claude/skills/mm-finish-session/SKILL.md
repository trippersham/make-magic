---
name: mm-finish-session
description: Use to finish ONE make-magic working session cleanly — reconcile its work against its issues and PRs, file any unfiled incomplete work as tickets, archive the session, and update the board. Human- or steward-invoked. This is the per-session finish action the steward's hygiene valve routes to (the sweep-level detection lives in mm-steward-dev-flow). Use when the user says "finish this session", "clean up finished sessions", "archive done sessions", "wrap up the session on #N", "close out this session", or "file the leftover work", or when the orchestrator detects a Done card whose mapped session is ready to archive. It never archives unreconciled work and never deletes a worktree without explicit human ok.
---

# Finish session: reconcile, file, archive — one session, cleanly

This skill drains **one** finished or abandoned working session out of the bottom of the funnel, cutting the human's context-switching cost. It is the **active per-session half** of the steward's hygiene valve: the `mm-steward-dev-flow` orchestrator's sweep (`hygiene-sweep.md`) *detects* a Done card's mapped session or an abandoned session and *routes it here*; this skill does the actual reconcile → file → archive → update. It consumes the session↔issue map that the `mm-flow-sessions` skill owns — it does not reimplement the map or the session verbs.

> Built in Phase 3 — the reconcile/eligibility logic is the TDD-built `scripts/finish_session.py`; closure and ticket-filing delegate to existing rae-flow skills. Archiving is one MCP call, `sys_session_update(session_id, archived=true)` — the universal archive for any `local`-owned session (verified live), behind an injected seam.

## Primary constraint: file first, verify before you archive, never auto-delete

<primary-constraint>
Finish a session in a **fixed order** and never skip ahead:

1. **Reconcile** the session's work against its mapped issues and PRs — what landed, what is merged (`Closes #N`), what is half-done.
2. **File every piece of unfiled incomplete work as a ticket FIRST** — anything abandoned in the session or on its branch (a branch / commit / PR carrying no `#N`, which `mm-change` requires) becomes a ticket at the right funnel Status (delegate the ticket writing to `/managing-backlog`, reusing `/executing`'s discovery-to-ticket flow). Nothing is dropped.
3. **Archive the session** with `sys_session_update(session_id, archived=true)` — only once the archive eligibility guard passes: the session is **not live** (no recent activity — a live runner is never stopped), is finished **as a whole**, every mapped issue landed or ticketed (only the `Inbox` / `Prioritized` / `Ready` / `Done` **allowlist** counts as parked — any other status, incl. `None`, is unknown, never assumed parked; and a reopened issue is not landed by a historical merge), corroborated against git/PR state and preferring it over the card title (the map is many-to-many, so one Done card is never enough). A session with only provisional title edges, or no trusted evidence at all, is surfaced to the human (`needs_human`), never archived. Resolve the backing session's liveness with the **per-session** `is_session_live(row, now)` (MISSING-MEANS-LIVE — the opposite polarity to the per-card stall signal) and pass it as the **required** `plan_finish(..., session_is_live=...)` / `apply_finish(..., session_is_live=...)` keyword; it is re-read at accept. One mechanism for every session the `local` user owns; see `references/finishing.md`.
4. **Update the board** — propose any closure of verifiably-done issues (closing is human-gated), note the archive in the roll-up.

**`delete_worktree` is not exposed by `sys_session_update`**, so the archive is **non-destructive by construction** — it never deletes a worktree. Branch/worktree deletion stays a separate, human-only act, never part of routine finish.
</primary-constraint>

<rationale>
**Why file before archive:** archiving stops the runner and hides the session; if unfiled work is still only in that session's context, archiving *loses it*. Filing it as a ticket first makes the work durable on the board before the session disappears, so the order is load-bearing, not cosmetic. **Why verify before archive:** "looks done" is not evidence — a merged `Closes #N` is verifiable, an idle session is not. Archiving an unreconciled session can hide work that was never captured. **Why archive is non-destructive:** `sys_session_update` does not expose `delete_worktree`, so the archive can never delete an on-disk worktree; branch/worktree deletion is a separate, destructive, human-only act. These mirror the orchestrator's primary constraint — closing and deleting are permanently human-gated.

**Do instead:** reconcile → file unfiled work as tickets → archive the session → propose closure + roll-up. Surface a stale worktree to the human instead of deleting it.
</rationale>

## Archiving a session (closes #103)

Archiving sets `archived: true` — it hides the session, stops its runner, and unpins it. There is **one mechanism for every session**, because identity is `local` and the steward owns every local session:

- **`sys_session_update(session_id, archived=true)` is the universal archive.** It archives any session the `local` user owns — own-spawned, human-created, or orphaned — in a single MCP call. No spawn-tree branch, no raw REST `PATCH`, no `local_server.sig`, no owner-auth channel to decide. Verified live, including on an orphaned session that `sys_session_close` had refused.
- **`sys_session_close` is not the archive path.** It only tombstones a **child** in the caller's own spawn tree to free that child's `(agent, title)` name slot; it does not stop a runner and never reaches a top-level working session.
- **`delete_worktree` is not exposed by `sys_session_update`**, so the archive is non-destructive by construction.

<reference file="references/finishing.md" section="Archiving a session (closes #103)">
The single `sys_session_update(archived=true)` mechanism (universal for any `local`-owned session), why `sys_session_close` only frees a child name slot, why `local_server.sig` is NOT auth, why archive is non-destructive (`delete_worktree` not exposed), the archive eligibility guard (session-wide completion, PR/branch over title edges), the propose/accept apply, the per-session filing flow, and the per-run cap + cursor. Read it before archiving any session.
</reference>

## Who the map hands you

The session to finish is identified by the `mm-flow-sessions` map (route on the immutable `conversation_id`), not by enumerating sessions. When a card hits Done, its mapped session is a **candidate** to finish — but because the map is **many-to-many**, that session can also own other active, already-ticketed work, so it is only archivable once it is complete **session-wide**, corroborated against git/PR rather than the card title. This solves the 102-accumulated-sessions problem from the *issue* side, not by blind enumeration. The one cheap `get_info` the cost contract allows (on the single session about to be archived) is the only MCP read this skill needs — and it **cannot reveal work that exists only in the session's conversation history**, so when the metadata is ambiguous, surface to the human rather than archive.

## Do / do not

| Do | Do not |
|---|---|
| File unfiled incomplete work as tickets before archiving | Archive a session while its work is still only in its context |
| Archive with `sys_session_update(session_id, archived=true)` — the one mechanism for any session | Reach for `sys_session_close` to archive — it only frees a child's name slot |
| Trust the archive as non-destructive (`delete_worktree` is not exposed) | Treat `local_server.sig` as loopback auth, or PATCH a session raw |
| Archive only on session-wide completion, corroborated against git/PR (prefer over title edges) | Archive because one mapped Done card looks finished while other live edges remain |
| Propose closure from a merged `Closes #N` | Close an issue autonomously, or close on staleness |
| Flag a stale worktree to the human | Delete a branch or a worktree as part of routine finish |

## Reference index

| When you need to… | Read / invoke |
|---|---|
| The single `sys_session_update` archive mechanism, the eligibility guard, filing flow, per-run cap | `references/finishing.md` |
| The pure reconcile/eligibility logic + the injected archive seam | `scripts/finish_session.py` (tested by `scripts/test_finish_session.py`) |
| The session↔issue map that identifies the session | the `mm-flow-sessions` skill |
| The sweep that detects and routes sessions here | the `mm-steward-dev-flow` skill |
| Write the tickets for unfiled work | `/managing-backlog` (via `/executing`'s discovery-to-ticket flow) |
