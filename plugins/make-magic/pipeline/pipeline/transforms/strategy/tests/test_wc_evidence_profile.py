"""Run the direct evidence contract as part of the ordinary offline gate."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL


@pytest.mark.skipif(CANONICAL, reason='Collected directly under the canonical profile')
def test_canonical_evidence_contract():
    # The author profile binds Pydantic models at import time. Isolate it
    # from reader tests, including when these run in a different order.
    env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
    env['PYTHONPATH'] = os.pathsep.join(sys.path)
    tests = Path(__file__).parent
    result = subprocess.run(
        [
            sys.executable,
            '-B',
            '-m',
            'pytest',
            '-q',
            '--tb=short',
            '-p',
            'no:cacheprovider',
            tests / 'test_wc_scoped_evidence.py',
            tests / 'test_named_damage_evidence.py',
            tests / 'test_life_action_quantity.py',
            tests / 'test_life_evidence.py',
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
