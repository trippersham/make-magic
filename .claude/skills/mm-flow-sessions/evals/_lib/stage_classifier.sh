#!/usr/bin/env bash
# Shared scaffold helper: stage the REAL session-map classifier plus a fully
# SELF-CONTAINED, WORKSPACE-LOCAL uv environment (cache + managed Python), so
# the sandboxed agent runs it offline through the normal `uv run --script` path
# (the rae single-script convention) — no hand-built .venv, and no reliance on
# any interpreter outside the case workspace.
#
# WHY NOT a .venv, and why workspace-local PYTHON (not just cache): a venv's
# bin/python is a stub pointing at uv's managed Python under ~/.local/share/uv,
# which the eval sandbox does not expose -> dyld cannot load libpython and the
# interpreter never starts. Redirecting BOTH uv's cache and its python-install
# dir into the workspace ($PWD -- exposed in-sandbox, persists scaffold->run),
# plus UV_PYTHON_PREFERENCE=only-managed so uv refuses host/PATH pythons, makes
# the run depend on nothing but the uv binary and this workspace. The managed
# Python is relocatable (its @rpath is relative to its own bin dir), so once it
# lives here the dylib resolves here.
#
# Sourced by each case's scaffold.sh. The scaffold runs as you, OUTSIDE the
# sandbox, WITH network. Honors $MM_FLOW_SESSIONS_SCRIPTS; else the worktree.
set -euo pipefail

SKILL_SCRIPTS="${MM_FLOW_SESSIONS_SCRIPTS:-/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/scripts}"

cp "${SKILL_SCRIPTS}/session_map.py" ./session_map.py
chmod +x ./session_map.py

export UV_CACHE_DIR="${PWD}/.uv-cache"
export UV_PYTHON_INSTALL_DIR="${PWD}/.uv-python"
export UV_PYTHON_PREFERENCE="only-managed"

# 1) Install a managed Python physically INTO the workspace (with network).
uv python install --install-dir "${UV_PYTHON_INSTALL_DIR}" 3.12
# 2) Warm the dep cache against that workspace Python — the exact invocation the
#    agent will use, so the agent run is a pure offline, workspace-only cache hit.
uv run --script --python 3.12 ./session_map.py --help >/dev/null

# Deterministic wrapper the case prompt calls: self-contains the workspace-local
# redirect + only-managed preference, so the in-sandbox run (clean env) uses the
# workspace Python and never reaches ~/.local/share/uv or any host interpreter.
cat > run-classifier.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="${PWD}/.uv-cache"
export UV_PYTHON_INSTALL_DIR="${PWD}/.uv-python"
export UV_PYTHON_PREFERENCE="only-managed"
exec uv run --script --python 3.12 ./session_map.py "$@"
SH
chmod +x run-classifier.sh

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
  ./run-classifier.sh --help >/dev/null \
  && echo "classifier-ok (offline, workspace-local python+deps, no host interpreter)"
