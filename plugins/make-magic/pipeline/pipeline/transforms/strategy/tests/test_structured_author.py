"""Exercise the actual CLI boundary without credentials or a network."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy.structured_author import CodexAuthor, GenerationError

SCHEMA = {
    'type': 'object',
    'properties': {'effects': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['effects'],
    'additionalProperties': False,
}


def executable(tmp_path: Path, body: str) -> str:
    path = tmp_path / 'provider'
    path.write_text(
        """#!/usr/bin/env python3
import sys, json
from pathlib import Path
args=sys.argv
assert 'read-only' in args and '--ephemeral' in args
assert not list(Path.cwd().glob('*.py'))
assert sys.stdin.read()=='one full source' and 'one full source' not in args
schema = json.loads(Path(args[args.index('--output-schema')+1]).read_bytes())
assert schema=="""
        + repr(SCHEMA)
        + """
result=Path(args[args.index('-o')+1])
"""
        + body
    )
    path.chmod(0o700)
    return str(path)


def test_requires_the_actual_schema_and_validates_output(tmp_path: Path):
    author = CodexAuthor(model='fixture', executable=executable(tmp_path, 'result.write_text(\'{"effects":[]}\')'))
    assert json.loads(author.generate('one full source', schema=SCHEMA)) == {'effects': []}
    executable(tmp_path, "result.write_text('{}')")
    with pytest.raises(GenerationError, match='schema'):
        author.generate('one full source', schema=SCHEMA)


@pytest.mark.parametrize(
    'body',
    [
        "result.write_text('{}'); sys.exit(1)",
        "print('unconstrained plaintext')",
        "result.write_text('oops')",
        "print('exec',file=sys.stderr); result.write_text(json.dumps({'effects':[]}))",
        'result.write_text(\'{"effects":[],"effects":[]}\')',
    ],
)
def test_refusal_corruption_and_tool_calls_never_downgrade(tmp_path: Path, body: str):
    author = CodexAuthor(model='fixture', executable=executable(tmp_path, body))
    with pytest.raises(GenerationError):
        author.generate('one full source', schema=SCHEMA)


def test_claude_never_accepts_a_plain_result(monkeypatch):
    import subprocess

    from pipeline.transforms.strategy.structured_author import ClaudeAuthor

    def provider(command, **kwargs):
        assert command[0:2] == ['claude', '-p']
        assert command[command.index('--tools') + 1] == ''
        assert json.loads(command[command.index('--json-schema') + 1]) == SCHEMA
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({'result': '{"effects":[]}'}))

    monkeypatch.setattr(subprocess, 'run', provider)
    with pytest.raises(GenerationError, match='structured'):
        ClaudeAuthor('fixture').generate('public source', schema=SCHEMA)


def test_missing_executable_is_a_distinct_launch_failure(tmp_path):
    author = CodexAuthor('fixture', executable=str(tmp_path / 'absent'))
    with pytest.raises(GenerationError, match='launch') as error:
        author.request('one full source', schema=SCHEMA)
    assert isinstance(error.value.__cause__, FileNotFoundError)
