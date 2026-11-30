"""OFFLINE test that the external timeout reaps the WHOLE JVM process group.

No Forge / no JVM: ``java`` is a tiny shell script that spawns a background
grandchild (the shape ``xvfb-run java …`` takes on Linux — the JVM is a
grandchild of the process the runner spawned) and then sleeps past the external
timeout. A plain ``proc.kill()`` on timeout kills only the direct child and
LEAKS the grandchild; the runner must kill the process group so nothing
survives the external kill-switch.
"""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest

from pipeline.sim import runner as runner_mod
from pipeline.sim.forge_runtime import ForgeInstall
from pipeline.sim.runner import ForgeError, run_matchup


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


#: Simulated worst-case subprocess-start latency: the fake ``java`` sleeps this long
#: BEFORE it spawns its grandchild and registers the pid, standing in for a busy CI
#: runner that starves a freshly-spawned process of CPU. It deterministically exceeds
#: the ~1s budget the old test raced, so this test is a standing regression guard for
#: that race (#100), not merely a value that happens not to flake on this host.
_SIMULATED_START_DELAY_S = 2
#: External-timeout budget for this test, set comfortably ABOVE both the simulated
#: start delay above and any plausible real start latency on a loaded runner. The fix
#: for #100: the kill-switch budget is DECOUPLED from — and reliably fires AFTER — the
#: window in which the grandchild must start and write its pid, so start latency can no
#: longer win the race. The fake script still sleeps far past this, so the external
#: timeout still fires and the group-kill is still exercised.
_EXTERNAL_TIMEOUT_S = 5


def test_external_timeout_kills_grandchild_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate staging under the tmp dir (never the real Forge profile / data dir).
    monkeypatch.setattr(runner_mod, 'staging_root', lambda: tmp_path / 'staging')
    # Pin the external kill-switch budget to a CI-safe margin. run_matchup computes
    # it as _JVM_LOAD_HEADROOM_S + n * timeout_s, so with n=1 and timeout_s=1 the
    # headroom carries the margin. Sized ABOVE the simulated start delay (and worst-
    # case real start latency) so the timeout fires only AFTER the grandchild has
    # registered — never racing it (the #100 fix).
    monkeypatch.setattr(runner_mod, '_JVM_LOAD_HEADROOM_S', _EXTERNAL_TIMEOUT_S - 1)

    pid_file = tmp_path / 'grandchild.pid'
    fake_java = tmp_path / 'fake_java'
    # The grandchild (`sleep 300 &`) and the direct child both outlive the external
    # timeout, so the kill-switch always fires and must reap the WHOLE process group;
    # the leading `sleep` injects the simulated slow start the external budget tolerates.
    fake_java.write_text(
        f'#!/bin/sh\nsleep {_SIMULATED_START_DELAY_S}\nsleep 300 &\necho $! > "{pid_file}"\nsleep 300\n'
    )
    fake_java.chmod(0o755)

    install = ForgeInstall(forge_dir=tmp_path, jar=tmp_path / 'forge.jar', java=fake_java)
    with pytest.raises(ForgeError, match='timeout'):
        run_matchup(install, ('A', '[Main]\n'), ('B', '[Main]\n1 X\n'), n=1, seed=1, timeout_s=1)

    # Readiness is now guaranteed by construction: the external timeout
    # (_EXTERNAL_TIMEOUT_S) fires well after the fake java registers its pid, so this
    # asserts the grandchild really started rather than racing its startup.
    assert pid_file.is_file(), 'fake java never started'
    grandchild = int(pid_file.read_text().strip())

    # The group kill is synchronous, but give the OS a moment to reap.
    deadline = time.monotonic() + 3.0
    leaked = _alive(grandchild)
    while leaked and time.monotonic() < deadline:
        time.sleep(0.05)
        leaked = _alive(grandchild)
    if leaked:  # don't leave the sleeper behind when the assertion fails
        os.kill(grandchild, signal.SIGKILL)
    assert not leaked, f'grandchild {grandchild} survived the external timeout kill'
