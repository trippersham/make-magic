---
name: mm-finish-session
description: Use to finish ONE make-magic working session cleanly — reconcile its work against its issues and PRs, file any unfiled incomplete work as tickets, archive the session, and update the board. Human- or steward-invoked. This is the per-session finish action the steward's hygiene valve routes to (the sweep-level detection lives in mm-steward-dev-flow). Use when the user says "finish this session", "clean up finished sessions", "archive done sessions", "wrap up the session on #N", "close out this session", or "file the leftover work", or when the orchestrator detects a Done card whose mapped session is ready to archive. It never archives unreconciled work and never deletes a worktree without explicit human ok.
---

# Finish session: reconcile, file, archive — one session, cleanly

This skill drains **one** finished or abandoned working session out of the bottom of the funnel, cutting the human's context-switching cost. It is the **active per-session half** of the steward's hygiene valve: the `mm-steward-dev-flow` orchestrator's sweep (`hygiene-sweep.md`) *detects* a Done card's mapped session or an abandoned session and *routes it here*; this skill does the actual reconcile → file → archive → update. It consumes the session↔issue map that the `mm-flow-sessions` skill owns — it does not reimplement the map or the session verbs.

> Built in Phase 3 — the merged-PR reconciliation is a TDD-built script bundled with the steward; closure and ticket-filing delegate to existing rae-flow skills. The archive mechanism is split: `sys_session_close` for the steward's own spawned sessions works today; the owner-authenticated PATCH for foreign/human sessions still needs its auth channel decided (an open Phase-3 question).

## Primary constraint: file first, verify before you archive, never auto-delete

<primary-constraint>
Finish a session in a **fixed order** and never skip ahead:

1. **Reconcile** the session's work against its linked issues and PRs — what landed, what is merged (`Closes #N`), what is half-done.
2. **File every piece of unfiled incomplete work as a ticket FIRST** — anything abandoned in the session or on its branch becomes a ticket at the right funnel Status (delegate the ticket writing to `/managing-backlog`, reusing `/executing`'s discovery-to-ticket flow). Nothing is dropped.
3. **Archive the session** only once the session is finished **as a whole** — every mapped issue's work landed or filed as a ticket, corroborated against git/PR state (the map is many-to-many, so one Done card is never enough). Use `sys_session_close` for a session the **steward itself spawned** (it archives and reaps the runner); a session the steward did **not** spawn (e.g. human-created) needs an owner-authenticated `PATCH {archived:true}` whose **auth channel is an open Phase-3 question — not `local_server.sig`** (see `references/finishing.md`).
4. **Update the board** — propose any closure of verifiably-done issues (closing is human-gated), note the archive in the roll-up.

**`delete_worktree` defaults to `false`** and runs **only on explicit human ok** — never by default, never as part of routine finish.
</primary-constraint>

<rationale>
**Why file before archive:** archiving stops the runner and hides the session; if unfiled work is still only in that session's context, archiving *loses it*. Filing it as a ticket first makes the work durable on the board before the session disappears, so the order is load-bearing, not cosmetic. **Why verify before archive:** "looks done" is not evidence — a merged `Closes #N` is verifiable, an idle session is not. Archiving an unreconciled session can hide work that was never captured. **Why never auto-delete a worktree:** branch/worktree deletion is destructive and irreversible; a wrongly-deleted worktree cannot be recovered, so it is always a human decision. These mirror the orchestrator's primary constraint — closing and deleting are permanently human-gated.

**Do instead:** reconcile → file unfiled work as tickets → archive the session → propose closure + roll-up. Leave `delete_worktree:false`; surface a stale worktree to the human instead of deleting it.
</rationale>

## Archiving a session (closes #103)

Archiving sets `archived: true` — it hides the session, prunes read-state, and reaps the runner's process cluster. There are **two mechanisms, chosen by who spawned the session**:

- **The steward's own spawned working sessions → `sys_session_close`.** For an eligible sub-agent child in the caller's spawn tree, close PATCHes `{"archived": true, …}` and the server's `_spawn_archive_stop` reaper stops the harness/tmux/bridge — so close **does** stop the runner here. It is guarded to sub-agents (`session_not_a_sub_agent` otherwise). No manual PATCH, no signature file.
- **A session the steward did NOT spawn (e.g. human-created) → owner-authenticated `PATCH {archived:true}`.** The route requires `LEVEL_OWNER`; the **auth channel for that call is an open Phase-3 question** — explicitly **not** `local_server.sig`, which is a config-signature sidecar (server-reuse drift detection), not an auth token.

<reference file="references/finishing.md" section="Archiving a session (closes #103)">
The two archive paths, why `sys_session_close` reaps an own-spawned child's runner (and refuses a foreign session), the owner-authenticated PATCH and its open Phase-3 auth channel, why `local_server.sig` is NOT auth, what `archived=true` does (hides, prunes read-state, reaps the runner, deferred-teardown Undo window), the `delete_worktree=false` default, the per-session filing flow, and the per-run cap + cursor. Read it before archiving any session.
</reference>

## Who the map hands you

The session to finish is identified by the `mm-flow-sessions` map (route on the immutable `conversation_id`), not by enumerating sessions. When a card hits Done, its mapped session is a **candidate** to finish — but because the map is **many-to-many**, that session can also own other active, already-ticketed work, so it is only archivable once it is complete **session-wide**, corroborated against git/PR rather than the card title. This solves the 102-accumulated-sessions problem from the *issue* side, not by blind enumeration. The one cheap `get_info` the cost contract allows (on the single session about to be archived) is the only MCP read this skill needs — and it **cannot reveal work that exists only in the session's conversation history**, so when the metadata is ambiguous, surface to the human rather than archive.

## Do / do not

| Do | Do not |
|---|---|
| File unfiled incomplete work as tickets before archiving | Archive a session while its work is still only in its context |
| Archive the steward's own spawned session with `sys_session_close` (it reaps the runner) | Treat `local_server.sig` as loopback auth, or PATCH a session with it |
| For a human/foreign session, use the owner-authenticated PATCH (auth channel = open Phase 3) | Assume `sys_session_close` archives a session the steward did not spawn (it returns `session_not_a_sub_agent`) |
| Archive only on session-wide completion, corroborated against git/PR | Archive because one mapped Done card looks finished while other live edges remain |
| Propose closure from a merged `Closes #N` | Close an issue autonomously, or close on staleness |
| Leave `delete_worktree:false`; flag a stale worktree to the human | Delete a branch or pass `delete_worktree:true` without explicit human ok |

## Reference index

| When you need to… | Read / invoke |
|---|---|
| The two archive paths, the open Phase-3 owner-auth channel, filing flow, per-run cap | `references/finishing.md` |
| The session↔issue map that identifies the session | the `mm-flow-sessions` skill |
| The sweep that detects and routes sessions here | the `mm-steward-dev-flow` skill |
| Write the tickets for unfiled work | `/managing-backlog` (via `/executing`'s discovery-to-ticket flow) |
