# Hygiene sweep: detect & propose, never act on one session

This is the **sweep half** of the hygiene valve — the board-wide detect/propose pass that finds finished and abandoned work at the bottom of the funnel. It **surfaces and proposes**; it never closes an issue, never deletes a branch, and never archives a session itself. The **per-session finish action** — reconcile one session's work, file unfiled work as tickets, archive that session, update the board — is the separate `mm-finish-session` skill. The sweep detects; `mm-finish-session` acts on one session.

This reference carries both halves: the **detect/propose logic** (the three actions below, the cost contract) and the **runner** that executes it — the ephemeral background sub-agent the standing steward session spawns (see "The sweep runner" below).

The sweep is **bounded by the `mm-flow-sessions` cost contract** — it reuses the ONE `sys_session_list` result the pass already has, and any individual `get_info` goes through `session_map.classify`'s bounded, cursor-tracked examine queue (new + online + not-yet-examined only, under `max_examine`, hard-capped by `MAX_EXAMINE_CAP`). The single source of truth for that contract is `mm-flow-sessions/references/comms.md` ("The cost contract"); this sweep does not restate or widen it.

> Built in Phase 3 — the reconcile logic is the TDD-built `mm-finish-session/scripts/finish_session.py` (its `propose_closures` is the closure detector the sweep reuses board-wide); closure and ticket-filing delegate to existing rae-flow skills. Archiving — which the finish action performs, not the sweep — is one MCP call, `sys_session_update(session_id, archived=true)`, the universal archive for any `local`-owned session (see `mm-finish-session/references/finishing.md`).

## The sweep's three detect/propose actions

1. **Propose closure of verifiably-done work** — reconcile merged PRs ↔ open issues (`Closes #N`) with `finish_session.propose_closures` and **propose** closure. A proposal is emitted only for a still-open card a **merged** PR declares `Closes #N` for; closing an issue is human-gated, so this ships in propose-mode and the sweep never closes.
2. **Detect a Done card's mapped session and hand it off** — when a card hits Done, its mapped session (from the `mm-flow-sessions` map) is a **candidate** to finish, not an automatically closeable target. The map is **many-to-many**: the same session can own this Done issue *and* other active, already-ticketed work, so archiving it would stop a live runner. The sweep therefore only **routes it to `mm-finish-session`**, whose archive eligibility guard must confirm **session-wide completion** — every mapped issue landed or ticketed, corroborated against git/PR state and preferring it over the card title — **before** it archives. The one permitted metadata read cannot see work that lives only in the session's conversation history, so an ambiguous session is surfaced to the human, not archived. This solves the 102-accumulated-sessions problem from the *issue* side, not by blind enumeration.
3. **Detect and flag unfiled / stale work** — a session whose branch / commit / PR carries no `#N` (which `mm-change` requires) holds abandoned, unfiled work: `finish_session.detect_unfiled_work` decides the funnel stage, and the sweep routes it to `mm-finish-session` (which delegates the ticket writing to `/managing-backlog`, reusing `/executing`'s discovery-to-ticket flow). Stale branches/sessions are **flagged** to the human only, folded into the next roll-up (`references/rollup.md`).

<never-auto-close>
**Never auto-close on staleness, never auto-delete.** Stale is a **surfacing label**, not an action. A merged `Closes #N` is *verifiable* evidence a card is done and can be *proposed* for closure; "nobody touched this in 30 days" is not — it may be legitimately parked, blocked on a human, or simply low-priority. Auto-closing on age destroys real work and trains the human to distrust the steward. Branch/worktree deletion is destructive and irreversible, so it is always human-gated (and the archive the finish action performs is non-destructive by construction — `sys_session_update` does not expose `delete_worktree`).
</never-auto-close>

## One shared live-session pass (the cost contract)

Every piece of the sweep feeds off **one** `sys_session_list` result + the **cached** session-map metadata, not a fresh enumeration each, and never a `get_info` loop over the list. Page `sys_session_list` once (cheap rows) and feed the rows straight to `session_map.classify`. The classifier decides which rows need an individual `get_info` — and it emits only a **bounded** examine queue: NEW (not already bucketed) + `runner_online == true` + **not-yet-examined** (the persisted `examined_at` cursor), under one `max_examine` budget for the whole pass, hard-capped by `MAX_EXAMINE_CAP`. Offline sessions are **never** `get_info`'d. This IS the `mm-flow-sessions` #102 cost contract — the sweep adds no second enumeration and no per-online-row `get_info`. The one result feeds **both** the closure/unfiled detection here **and** the session-map reconciliation + the stack-hygiene read (`scripts/stack_hygiene.py` from `main`, OBSERVE), so two consumers never double the enumeration cost or race on the same sessions.

<one-pass-rationale>
**Why one pass, not two:** every enumeration of the session set costs the cost-contract budget (one list pass + bounded `get_info`). Two independent sweeps double that cost for the same reads and risk two agents racing on the same sessions. One shared pass per sweep feeds every consumer from a single list, keeping the #102 contract intact.
</one-pass-rationale>

## The sweep runner: an ephemeral background sub-agent

The detect/propose logic above does not run itself. The standing steward session **spawns an ephemeral sub-agent** to execute one sweep pass, takes back a **one-line summary**, and never lets the per-session enumeration or the `stack_hygiene.py` output into its own air-traffic-control window. This is the design §5 **context firewall**: the standing session *triggers and consumes*; the sub-agent *gathers*.

<recreated-not-active>
**Status — recreated, hardened, steward-owned.** The prior hourly OBSERVE task was **deleted**: it scanned session workspaces including `$HOME` (outside its `--root`), which tripped recurring macOS `python3.15 → Downloads` TCC prompts. There is no active task to fold in. The steward now **owns** this concern and runs the sweep as this background sub-agent, with two hardening fixes baked in — the workspace-under-root filter and the per-run cost cap below. The sweep is a steward-owned sub-agent, not a standalone scheduled task; there is no open "subsume vs coexist" question.
</recreated-not-active>

### How the standing session spawns it

Per `mm-flow-sessions` → `references/comms.md`, the runner is a **steward sub-agent** (`placement="child"`), on a **cheap, fast model** (its job is gather → route → summarize, not deep reasoning), created with **`approval_policy=never`** and **`sandbox_mode=workspace-write`** — unattended work must never prompt-bomb a human, and the sandbox bounds its writes to the workspace (the prompt-bomb lesson).

<max-cost-cap>
**The cost backstop requires an owner-level policy (the #102 budget backstop).** The sub-agent needs a hard per-run cost cap so a runaway gather can never reach the `$1`-class DENY that killed the original sweep at session 68/102. **Known API gotcha:** this cap does **not** take via the `sys_session_create` / MCP call, and the UI-at-spawn path is **impossible** for a programmatic child the standing session spawns — nobody is in the UI at that moment. So the ONLY path that bounds a programmatically-spawned sweep is an **owner-level `cost.cost_budget` (and/or `user_daily_cost_budget`) policy** set in advance on the `local` user. **The sweep must not run without that policy in place** — treat its absence as a hard precondition failure, not a soft warning. The cap is still a backstop, not the primary control — the cost contract (one list pass, never loop `get_info`, bounded examine) is what keeps a normal pass cheap; the policy only bounds the pathological case.
</max-cost-cap>

### The one pass the sub-agent runs

One pass, in order; every step feeds off the **single** cheap live-session gather (the §"One shared live-session pass" contract above), so there is no second enumeration:

1. **Gather (cost contract).** Page `sys_session_list` **once** (cheap rows) and feed them straight to `session_map.classify` with the prior buckets + `examined_at` cursor. The classifier selects the `get_info` candidates — **new + `runner_online == true` + not-yet-examined only**, under one `max_examine` budget (hard-capped by `MAX_EXAMINE_CAP`); `get_info` only those to read `workspace` (the cheap row lacks it). Offline sessions are never `get_info`'d, and no online row is probed twice across sweeps. Judge liveness by `last_activity_at`. **Never loop `get_info` across the list** — that is the exact #102 breach that killed the original sweep at 68/102.
2. **Filter workspaces through `is_ours` (the Downloads-prompt fix).** Run **`session_map.py classify`** on the gathered rows: it applies `is_ours(workspace, DEFAULT_REPO_ROOTS)` internally, so any `$HOME` / foreign workspace lands in the `not-ours` bucket and carries no edge. The runner feeds the next step **only** the workspaces of the *ours* buckets (`mapped` + `expressly-unmapped`) — i.e. the `is_ours`-filtered set, **never** a `$HOME` path. This reuses the one existing filter; it does **not** write a second one.
3. **Run `stack_hygiene.py` OBSERVE.** Fetch the script from `main` as the old task did (`git show origin/main:scripts/stack_hygiene.py`), write the `is_ours`-filtered live workspaces to the `--sessions` JSON, and run it with **`--root` scoped to the make-magic repo roots** (`DEFAULT_REPO_ROOTS` — the checkout and the worktrees parent), so `git worktree list` never reaches `$HOME` either. OBSERVE only: no `--apply`, so it force-pushes nothing and logs the `gh stack sync --prune` it *would* run per dormant `⚠ Needs rebase` candidate.
4. **Reconcile the map + run the detect/propose actions.** The same gathered rows feed `session_map.py` reconciliation (the three sticky buckets + edges) **and** this skill's three detect/propose actions — `finish_session.propose_closures` (merged `Closes #N` ↔ open issue) and `finish_session.detect_unfiled_work` (stale/unfiled WIP). All of it is propose-mode: the runner never closes, never archives, never deletes, never force-pushes.
5. **Return a one-line summary.** The sub-agent hands the standing session a single line (e.g. `swept N live ws (M ours); K dormant restack candidates (observe); P closure proposals, Q unfiled flags`). The enumeration, the `get_info` reads, and the `stack_hygiene.py` log stay in the sub-agent's context and die with it — the firewall.

<observe-only-structural>
**OBSERVE only is structural, not a hope.** The runner's whole job is detect → route → summarize. It **never** enacts a close, an archive, a delete, or a force-push. Concretely: it never calls `finish_session.apply_finish` with `propose_mode=False` and never passes `--apply` to `stack_hygiene.py` — those are the only two in-band switches that could turn a detection into an action, and the runner sets neither. Every mutation it finds ships as a propose-mode item for the standing session to surface to the human, who alone accepts. An archive, in particular, is enacted by the human-facing `mm-finish-session` accept path, never by this sweep.
</observe-only-structural>

<double-scoping>
**Why both the filter and the `--root` scope.** The `is_ours` filter (step 2) keeps a `$HOME` workspace out of the `--sessions` set; the `--root` scope (step 3) keeps `git worktree list` from ever enumerating outside the make-magic roots. Either alone would narrow the blast radius, but together they guarantee **no filesystem read ever touches a protected folder** — which is exactly the TCC-prompt bug the deleted task had. The filter and the `--root` are the same `DEFAULT_REPO_ROOTS` from `session_map.py`, reused, not re-derived.
</double-scoping>

## Do / do not

| Do | Do not |
|---|---|
| Propose closure from a merged `Closes #N` (`propose_closures`) | Close any issue autonomously, or close on staleness |
| Route a Done card's session to `mm-finish-session` as a **propose-mode** candidate (surface for the human to accept) | Archive from the sweep, call `apply_finish(..., propose_mode=False)`, or pass `--apply` — OBSERVE only |
| Flag stale branches/sessions to the human in the roll-up | Delete a branch, or archive destructively, from the sweep |
| Run one shared live-session pass under the per-run cap + cursor | Enumerate all sessions, or run two independent sweeps |
| Run the pass in a spawned sub-agent, return one line to the standing session | Run the enumeration / `stack_hygiene.py` inline in the standing session |
| Filter live workspaces through `is_ours` + scope `--root` to the repo roots | Feed a `$HOME` / foreign workspace to any scan (the deleted task's TCC bug) |
