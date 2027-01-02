"""Run the graph tests that opt into the canonical author in a fresh interpreter."""

import re
from pathlib import Path

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL, direct_enabled


class _Execution:
    def __init__(self) -> None:
        self.passed: set[Path] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == 'call' and report.passed:
            self.passed.add(Path(report.fspath).resolve())


def main() -> int:
    if not CANONICAL or not direct_enabled():
        raise SystemExit('Canonical checks require the canonical author and direct builder')
    # Reuse the existing opt-in on modules, individual tests and marker aliases.
    # Legacy-only fixtures require a different schema at import time.
    root = Path(__file__).resolve().parents[1] / 'pipeline/transforms/strategy/tests'
    opt_in = re.compile(r'\bskipif\(\s*not\s+CANONICAL\b')
    files = {p for p in root.rglob('test_*.py') if opt_in.search(p.read_text(encoding='utf-8'))}
    if not files:
        raise SystemExit('No canonical graph tests found')
    execution = _Execution()
    status = pytest.main(['-q', *map(str, sorted(files))], plugins=[execution])
    if not status and (missing := files - execution.passed):
        raise SystemExit('No canonical tests executed in ' + ', '.join(p.name for p in sorted(missing)))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
