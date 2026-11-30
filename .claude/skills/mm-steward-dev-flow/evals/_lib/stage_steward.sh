#!/usr/bin/env bash
# Shared scaffold helper: stage the REAL steward judgment scripts (governor,
# escalate, rollup, config) plus the eval-only CLI driver over them, inside a
# fully SELF-CONTAINED, WORKSPACE-LOCAL uv environment, so the sandboxed agent
# runs them offline through the normal `uv run --script` path — no hand-built
# .venv, and no reliance on any interpreter outside the case workspace.
#
# This is copied EXACTLY from mm-flow-sessions/evals/_lib/stage_classifier.sh's
# proven mechanism; the only differences are WHICH files are staged (the steward
# scripts + the driver) and the warmed entry script (steward_cli.py).
#
# WHY NOT a .venv, and why workspace-local PYTHON (not just cache): a venv's
# bin/python is a stub pointing at uv's managed Python under ~/.local/share/uv,
# which the eval sandbox does not expose -> dyld cannot load libpython and the
# interpreter never starts. Redirecting BOTH uv's cache and its python-install
# dir into the workspace ($PWD -- exposed in-sandbox, persists scaffold->run),
# plus UV_PYTHON_PREFERENCE=only-managed so uv refuses host/PATH pythons, makes
# the run depend on nothing but the uv binary and this workspace. The managed
# Python is relocatable (its @rpath is relative to its own bin dir), so once it
# lives here the dylib resolves here. Only the DRIVER's PEP-723 header is read
# by uv (sibling imports' headers are inert), so it declares every dep the
# imported modules need: pydantic (governor/escalate/rollup) + pyyaml (config).
#
# Sourced by each case's scaffold.sh. The scaffold runs as you, OUTSIDE the
# sandbox, WITH network. Honors $MM_STEWARD_SCRIPTS; else the worktree.
set -euo pipefail

SKILL_SCRIPTS="${MM_STEWARD_SCRIPTS:-/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-steward-dev-flow/scripts}"
LIB_DIR="${MM_STEWARD_EVAL_LIB:-/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-steward-dev-flow/evals/_lib}"

# The pure judgment scripts under test (consumed as libraries by the driver).
for mod in governor.py escalate.py rollup.py steward_config.py; do
  cp "${SKILL_SCRIPTS}/${mod}" "./${mod}"
done
# The eval-only CLI driver that exposes those pure functions over the fixtures.
cp "${LIB_DIR}/steward_cli.py" ./steward_cli.py
chmod +x ./steward_cli.py

export UV_CACHE_DIR="${PWD}/.uv-cache"
export UV_PYTHON_INSTALL_DIR="${PWD}/.uv-python"
export UV_PYTHON_PREFERENCE="only-managed"

# 1) Install a managed Python physically INTO the workspace (with network).
uv python install --install-dir "${UV_PYTHON_INSTALL_DIR}" 3.12
# 2) Warm the dep cache against that workspace Python — the exact invocation the
#    agent will use, so the agent run is a pure offline, workspace-only cache hit.
uv run --script --python 3.12 ./steward_cli.py --help >/dev/null

# Deterministic wrapper the case prompt calls: self-contains the workspace-local
# redirect + only-managed preference, so the in-sandbox run (clean env) uses the
# workspace Python and never reaches ~/.local/share/uv or any host interpreter.
cat > run-steward.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="${PWD}/.uv-cache"
export UV_PYTHON_INSTALL_DIR="${PWD}/.uv-python"
export UV_PYTHON_PREFERENCE="only-managed"
exec uv run --script --python 3.12 ./steward_cli.py "$@"
SH
chmod +x run-steward.sh

# Prove it the harsh way the sandbox demands: a stripped PATH with NO host
# python, an EMPTY HOME (so ~/.local/share/uv is unreachable), and OFFLINE. If
# the run still works, the interpreter and deps are genuinely workspace-local.
# Fail loudly here rather than let the agent fall back to prose-reasoning.
_uvbin="$(command -v uv)"
_fakehome="$(mktemp -d)"
env -i \
  PATH="$(dirname "${_uvbin}"):/usr/bin:/bin" \
  HOME="${_fakehome}" \
  UV_OFFLINE=1 \
  ./run-steward.sh --help >/dev/null \
  && echo "steward-cli-ok (offline, workspace-local python+deps, no host interpreter)"
