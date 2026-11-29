# Finishing: file unfiled work, then archive one session

The active per-session finish action. It runs on one session the `mm-flow-sessions` map identifies — reconcile its work, file what is unfiled as tickets, archive the session, update the board. It runs **bounded by a hard per-run cap and an incremental cursor** (shared with the orchestrator's sweep), so a batch of finishes can never run away.

> Built in Phase 3 — the merged-PR reconciliation is a TDD-built script bundled with the steward; closure and ticket-filing delegate to existing rae-flow skills. The archive mechanism is split (below): `sys_session_close` for the steward's own spawned sessions is confirmed and works today; the owner-authenticated PATCH for foreign/human sessions still needs its **auth channel** decided (an open Phase-3 question).

## The two finish actions (in order)

1. **File unfiled incomplete work as tickets** — anything abandoned in a session or on its branch becomes a ticket at the right funnel Status, reusing `/executing`'s discovery-to-ticket flow and delegating the ticket writing to `/managing-backlog`. This happens **first**, before archiving, so no work is lost when the session is hidden.
2. **Archive the finished working session** — only once the session is finished **as a whole**, not merely because one mapped card hit Done. The session↔issue map is **many-to-many**: a session whose Done card routed it here can *also* own other active, already-ticketed work, and archiving stops its runner for all of it. So before archiving, require **session-wide completion or a confirmed handoff** (every live edge landed or filed), and **corroborate against git/PR state, not the card title** — the title is a weak signal. Then archive it (paths below). This solves the 102-accumulated-sessions problem from the *issue* side, not by blind enumeration. Note the one permitted metadata `get_info` read **cannot reveal work that exists only in the session's conversation history** — when in doubt, surface to the human rather than archive.

Reconciling verifiably-done issues (merged `Closes #N`) produces a **proposed** closure — closing an issue is human-gated, so finish never closes autonomously; it folds the proposal into the roll-up (the `mm-steward-dev-flow` skill owns the roll-up).

<never-auto-close>
**Never close on staleness, never auto-delete.** Stale is a **surfacing label**, not an action. A merged `Closes #N` is *verifiable* evidence a card is done and can be *proposed* for closure; "nobody touched this in 30 days" is not — it may be legitimately parked, blocked on a human, or simply low-priority. Auto-closing on age destroys real work and trains the human to distrust the steward. Branch/worktree deletion is destructive and irreversible, so it is always human-gated.
</never-auto-close>

## Archiving a session (closes #103)

Archiving sets `archived: true` on the session, which hides it, prunes read-state, and reaps the runner's process cluster. **Which mechanism the steward uses depends on who spawned the session** — there are two paths, and the old "one owner-only REST PATCH authenticated by `local_server.sig`" design was wrong on both the auth and the close behavior.

**Path A — the steward's OWN spawned working sessions → `sys_session_close`.** The steward launches working sessions as children in its own spawn tree (`spawn: true`). For an eligible **sub-agent child**, `sys_session_close` **archives and reaps**: it PATCHes `{"archived": true, …}` on the child, which triggers the server's `_spawn_archive_stop` reaper to stop the child's harness / tmux / bridge cluster (`runner/tool_dispatch.py` ~:6811). It is **guarded to the caller's own spawn tree** — called on anything that is not a sub-agent child it returns `session_not_a_sub_agent` (`tool_dispatch.py` ~:6803) and changes nothing. So for the sessions the steward itself opened there is **no manual PATCH and no signature file**: `sys_session_close` is the entire mechanism.

**Path B — a session the steward did NOT spawn (e.g. a human-created working session) → owner-authenticated PATCH.** `sys_session_close` refuses these (`session_not_a_sub_agent`). Archiving one requires an **owner-authenticated** request:

```text
PATCH /v1/sessions/{conversation_id}
body: { "archived": true }
```

The route requires `LEVEL_OWNER` and authorizes via the request's auth provider (`server/routes/sessions/routes_core.py` ~:2834). The **authentication channel** by which the steward would make that owner call is an **open Phase-3 question** — it is **NOT** `local_server.sig`. `local_server.sig` is a *config-signature sidecar* for server-reuse drift detection (`host/local_server.py` ~:109, compared on reuse ~:614), **not** an auth token; never PATCH with it and never treat it as loopback auth.

- `archived=true` hides the session from the default view, prunes read-state, and reaps the runner's process cluster (path A does this via `_spawn_archive_stop`); the PATCH supports a deferred-teardown Undo window.
- **`delete_worktree` defaults to `false`** — it is destructive (deletes the on-disk worktree) and runs **only on explicit human ok**, never by default. The route accepts `delete_worktree` only together with `archived=true` (`routes_core.py` ~:2790).

> Built in Phase 3 — **path A (`sys_session_close`) works today**; path B still needs the owner-auth channel decided (the open question above). Until it is, the steward archives only the sessions it spawned and **surfaces foreign/human sessions to the human** instead of archiving them.

<archive-rationale>
**Why two paths, not one shim:** `sys_session_close` is tree-scoped — it archives and reaps only a sub-agent child *in the caller's own spawn tree*, and returns `session_not_a_sub_agent` for everything else. That boundary is exactly the split: it covers the steward's own spawned workers (path A) and deliberately excludes a human-created session (path B). Both paths ultimately set `archived:true` and reap the runner; what differs is **who is authorized to request it and how**. The earlier claim that close "cannot touch a top-level session and does not stop the runner" was false — for an eligible child it is precisely what stops the runner.
</archive-rationale>

## Do / do not

| Do | Do not |
|---|---|
| File unfiled work as tickets before you archive | Archive while work is still only in the session's context |
| Archive the steward's OWN spawned session with `sys_session_close` (it reaps the runner) | Treat `local_server.sig` as loopback auth, or PATCH a session with it |
| For a human/foreign session, use the owner-authenticated PATCH — and wait for the Phase-3 auth channel | Assume `sys_session_close` can archive a session the steward did not spawn (it returns `session_not_a_sub_agent`) |
| Archive only on session-wide completion, corroborated against git/PR | Archive because one mapped Done card looks finished, when other live edges remain |
| Propose closure from a merged `Closes #N` | Close any issue autonomously, or close on staleness |
| Flag a stale branch/worktree to the human | Delete a branch or pass `delete_worktree:true` without explicit human ok |
| Run under the shared per-run cap + cursor | Enumerate all sessions to find ones to finish |
