# Finishing: reconcile, file unfiled work, then archive one session

The active per-session finish action. It runs on one session the `mm-flow-sessions` map identifies — reconcile its work, file what is unfiled as tickets, archive the session, update the board. It runs **bounded by a hard per-run cap and an incremental cursor** (shared with the orchestrator's sweep), so a batch of finishes can never run away.

The reconcile/eligibility logic is the TDD-built `scripts/finish_session.py` (pure functions over already-gathered board rows, PR link state, and the session's edges + passive git signals). Closure and ticket-filing are **proposals** that delegate to the rae-flow skills; archiving is one MCP call behind an injected seam. The agent does the omnigent/`gh` reads; the script decides.

## The finish sequence (fixed order)

1. **Reconcile** the session's work against its mapped issues and PRs — what merged, what is half-done, what is abandoned. `propose_closures` emits a closure proposal for every still-open mapped issue a **merged** PR declares `Closes #N` for.
2. **File every piece of unfiled incomplete work as a ticket FIRST**, before archiving, so nothing is lost when the session is hidden. `detect_unfiled_work` flags any branch / commit / PR that carries **no** `#N` — which `mm-change` requires on real branches and PRs, so an unreferenced one is exactly abandoned work — and proposes a ticket at the funnel stage the work reached. The ticket **writing** delegates to `/managing-backlog` (reusing `/executing`'s discovery-to-ticket flow); the script owns the decision (what is unfiled, where it lands).
3. **Archive the session** with `sys_session_update(session_id, archived=true)` — only once the **archive eligibility guard** passes (below).
4. **Update the board** — fold the proposed closures and the archive into the roll-up (the `mm-steward-dev-flow` skill owns the roll-up). Closing an issue is human-gated, so finish never closes autonomously.

The order is load-bearing: archiving stops the runner and hides the session, so unfiled work still living only in the session's context would be lost. Filing it as a ticket first makes it durable on the board before the session disappears. `plan_finish` enforces this structurally — the file-unfiled result feeds the guard, so a session with unfiled work is never eligible until that work is filed.

<never-auto-close>
**Never close on staleness, never auto-delete.** Stale is a **surfacing label**, not an action. A merged `Closes #N` is *verifiable* evidence a card is done and can be *proposed* for closure; "nobody touched this in 30 days" is not — it may be legitimately parked, blocked on a human, or simply low-priority. The reconcile has no age path into `propose_closures` by design. Auto-closing on age destroys real work and trains the human to distrust the steward.
</never-auto-close>

## Archiving a session (closes #103)

`sys_session_update(session_id, archived=true)` is the **single, universal archive**. It archives **any** session the `local` user owns — own-spawned, human-created, or orphaned — stops its runner, and unpins it. There is **one** mechanism, not two: no spawn-tree branch, no raw REST `PATCH`, no `local_server.sig`, and no owner-auth channel to decide. Verified live, including on an orphaned session that `sys_session_close` had refused.

- **`sys_session_update(session_id, archived=true)`** is the archive verb for every lane — the autonomous lane's own working sessions and the human-primary lane's sessions alike. Because identity is `local`, the steward owns every local session, so the one call reaches them all.
- **`sys_session_close` is NOT the archive path.** It only tombstones a **child** in the caller's own spawn tree to free that child's `(agent, title)` name slot. It does not stop a runner and never reaches a top-level working session. Do not reach for it to archive.
- **`delete_worktree` is NOT exposed by `sys_session_update`.** The archive is therefore **non-destructive by construction** — it can never delete an on-disk worktree. Branch/worktree deletion stays a separate, destructive, human-only act; the finish action never deletes a worktree and never needs a `delete_worktree` flag.

<archive-rationale>
**Why one mechanism, not the old two-path model:** the earlier design split archiving into `sys_session_close` for own-spawned sessions and an owner-authenticated REST `PATCH` for foreign/human ones, and left the PATCH's auth channel an "open Phase-3 question." A live check settled it: `sys_session_update(archived=true)` archives any `local`-owned session directly through the MCP tool, so the split, the raw PATCH, and the `.sig` speculation all collapse. `local_server.sig` is a config-signature sidecar (server-reuse drift detection), never an auth token — never treat it as loopback auth.
</archive-rationale>

## The archive eligibility guard (session-wide completion)

Archive **only** when the session is complete **as a whole**, not merely because one mapped card hit Done. The session↔issue map is **many-to-many**: a session whose Done card routed it here can *also* own other active, already-ticketed work, and archiving stops its runner for all of it. `archive_eligibility` is the pure predicate:

- A session is eligible only when it is **not live** (see below), there is **no pending unfiled work**, and **every mapped issue** is either **landed** (closed by a merged PR — PR corroboration) or **parked/ticketed** on the board (Inbox, Prioritized, Ready, or blocked — captured, with no runner mid-execution on it).
- A **trusted** edge (source `git-commit` / `branch` / `pr` / `steward-seed`) to an issue still in an active stage (In Progress, In Review) and **not** landed **blocks** the archive — that is live work.
- **An absent card is UNKNOWN, not safe.** An unlanded mapped issue **missing from the board snapshot** (an open issue whose branch is not yet on the board, or a scoped/stale read) is unknown state, **not** evidence of parking. A **trusted** edge to such an absent issue **blocks**; a **title-only** edge to it is **provisional**. The session-wide-complete verdict is never emitted when an issue has no board evidence of parking.
- **Session liveness overrides board stage.** Board status is unreliable in the window before the `PROPOSE` move to In Progress is accepted, so a session with **recent activity** (`session_is_live`, resolved by the orchestrator from `mm-flow-sessions`' `session_liveness` / `last_activity_at` + the dormancy window) can **never** be eligible, whatever its mapped cards' stages — archiving it would stop a live runner working a still-`Ready for Execution` card. `archive_eligibility(..., *, has_unfiled_work, session_is_live=False)` and `plan_finish(..., *, session_is_live=False)` thread this signal (consume-not-detect; the script stays import-clean).
- **Corroborate against git/PR state, prefer it over the card title.** A title-derived `#N` can be a spurious false positive (comms.md: `smell#2` yields a bogus `#2` edge), so a **title-only** edge to an active card is **provisional** — surfaced to the human, never blocking, because jamming the archive on a phantom edge would leave the session un-archivable forever. GitHub stays the source of truth and corrects a wrong title edge on the next reconcile.
- The one permitted metadata read **cannot reveal work that exists only in the session's conversation history** — so when the metadata is ambiguous, surface to the human rather than archive.

The guard is **absolute**: `apply_finish` never archives an ineligible session, even on an explicit human accept. The blockers (active work, unfiled WIP) must be resolved first.

## Propose/accept: the archive is the one enacted write

`apply_finish(plan, writer, *, propose_mode=True)` gates the archive like the escalate apply:

- **propose-mode (default):** make **zero** archive calls — the plan is a dry-run folded into the roll-up.
- **accepted (`propose_mode is False`):** archive via the injected `ArchiveWriter.archive(conversation_id)` seam, but only if the guard passed. The accept test is `is False`, never `not propose_mode`, so a falsy-but-not-`False` value (None/0/"") can never be read as an accept.

The production `ArchiveWriter` is **agent-side**: the orchestrator holds the MCP tool and calls `sys_session_update(session_id=<conversation_id>, archived=true)`. There is no CLI to shell to, so no concrete writer ships in the script; tests inject a spy.

## Do / do not

| Do | Do not |
|---|---|
| File unfiled work as tickets before you archive | Archive while work is still only in the session's context |
| Archive with `sys_session_update(session_id, archived=true)` for any session | Reach for `sys_session_close` to archive — it only frees a child's name slot |
| Treat archive as non-destructive (`delete_worktree` is not exposed) | PATCH a session raw, or treat `local_server.sig` as loopback auth |
| Archive only on session-wide completion, corroborated against git/PR | Archive because one mapped Done card looks finished while other live edges remain |
| Prefer PR/branch edges; treat a title-only edge as provisional | Let a spurious title `#N` block an archive forever, or trust a title claim as landed |
| Propose closure from a merged `Closes #N` | Close any issue autonomously, or close on staleness |
| Flag a stale branch/worktree to the human | Delete a branch or a worktree as part of routine finish |
| Run under the shared per-run cap + cursor | Enumerate all sessions to find ones to finish |
