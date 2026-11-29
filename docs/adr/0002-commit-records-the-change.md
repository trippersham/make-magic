# 0002 — The commit records the change; the PR records the process

**Status:** Accepted · 2026-11-29

## Context

A change is often authored through a review-then-fix cycle — increasingly an
adversarial review by a different model or harness, followed by fixes and
verification. That history is real and worth keeping, and there is a pull to
narrate it in the commit message: "reviewed, found N issues, fixed them, evals
green."

But commits squash onto `main` and live there permanently, read by people who
have no idea any particular session happened. What serves that reader is *what
changed and why, in repository terms* — not the authoring session's QA
workflow. And because a PR squash-merges to its title subject (ADR 0001), a
review narrative written into a commit body never reaches `main`'s history
anyway; it is either squashed away or, worse, left as noise on the one commit.

## Decision

**The commit records the change. The PR records the process.**

- A **commit message** is a Conventional Commits subject plus a body that says
  *what changed and why, in repository terms*. Nothing about the authoring
  session: no "adversarial review", no review-to-fix-to-eval arc, no "who/what
  reviewed".
- The **PR description** (and the plan docs) carry the process — that a review
  happened, the review-fix-verify arc, and its findings. The PR page is where
  that narrative is reviewable and where it belongs; it does not persist on
  `main`, which is correct.
- Durable, change-relevant provenance stays per existing convention: an issue
  reference (`Closes #N` / `Part of #N`), co-authors, and the attribution
  footer. Those describe the change's place in the repo, not the session.

This record is the **why**. The **operative rules** live in `AGENTS.md`
(§ How a change reaches main) and the **procedure** in
`.claude/skills/mm-change/SKILL.md` (§ 4, Commit) — linked, never copied.

## Alternatives rejected

- **Narrate the review/QA cycle in the commit body.** Pollutes `main`'s
  permanent history with one session's process; the content is squashed away or
  left as noise, and it crowds out the what-changed signal a future reader
  needs. The PR is the reviewable home for it.
- **A dedicated review-metadata trailer on the commit** (e.g. `Reviewed-by:` /
  a structured block). Over-engineered for this repo's flow; the PR description
  already holds review context in prose, visibly and without ceremony.
