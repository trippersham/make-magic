"""Exercise both CLI adapters against the ordered request frozen for each author."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import ClaudeAuthor, CodexAuthor, GenerationError, decode_document
from pipeline.transforms.strategy.tests.test_ability_author import EFFECT, REPLY, SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    EMPTY,
    HASTE,
    OBJ,
    SPELL,
    TRIGGER,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import grant
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell
from tools.whole_card_requests import freeze


class Provider:
    """Intercept only process launch. A complete Claude schema can exceed a host's single argument limit."""

    def __init__(self, backend, data):
        self.backend = backend
        self.data = data
        self.request = freeze({'Study': data})
        self.calls = 0
        self.fault = ''
        self.reply = ''

    def run(self, command, **options):
        self.calls += 1
        assert options['timeout'] == self.backend.timeout
        assert not list(Path(options['cwd']).iterdir())
        prompt = self.request.prompts['Study']
        if isinstance(self.backend, ClaudeAuthor):
            assert command == [
                'claude',
                '-p',
                '--output-format',
                'json',
                '--model',
                'offline',
                '--tools',
                '',
                '--json-schema',
                self.request.schema_text,
            ]
            assert options['input'] == prompt
            assert options['check'] and options['capture_output'] and options['text']
            if self.fault == 'exit':
                raise subprocess.CalledProcessError(1, command, output=self.reply)
            if self.fault == 'timeout':
                raise subprocess.TimeoutExpired(command, self.backend.timeout, output=self.reply.encode())
            return subprocess.CompletedProcess(command, 0, stdout=self.reply)

        schema = Path(command[command.index('--output-schema') + 1])
        out = Path(command[command.index('-o') + 1])
        assert command == [
            'codex',
            'exec',
            '--ephemeral',
            '--skip-git-repo-check',
            '--sandbox',
            'read-only',
            '--color',
            'never',
            '-m',
            'offline',
            '-c',
            'model_reasoning_effort="high"',
            '--output-schema',
            str(schema),
            '-o',
            str(out),
            '-',
        ]
        assert schema.read_bytes() == self.request.schema_text.encode()
        assert options['input'] == prompt.encode()
        assert options['stdout'] == subprocess.DEVNULL and options['stderr'] == subprocess.PIPE
        assert not options['check'] and not out.exists()
        if self.fault != 'missing':
            out.write_bytes(self.reply.encode())
        if self.fault == 'timeout':
            raise subprocess.TimeoutExpired(command, self.backend.timeout)
        log = b'tool fixture()' if self.fault == 'tool' else b''
        return subprocess.CompletedProcess(command, int(self.fault == 'exit'), stdout=self.reply.encode(), stderr=log)

    def submit(self, raw, *, fault='', envelope=False):
        """Keep duplicates and truncation intact, including inside the Claude envelope."""
        self.fault = fault
        self.reply = raw
        if isinstance(self.backend, ClaudeAuthor) and not envelope:
            self.reply = '{"type":"result","subtype":"success","is_error":false,"structured_output":' + raw + '}'
        before = self.calls
        try:
            return author.author_card(self.data, self.backend)
        finally:
            assert self.calls == before + 1


@pytest.mark.parametrize('invalid', [b'NaN', b'Infinity', b'-Infinity'])
def test_invalid_json_numbers_fail_before_card_or_cache_validation(invalid: bytes) -> None:
    with pytest.raises(GenerationError):
        decode_document(b'{"value":' + invalid + b'}')
    assert decode_document(b'{"value":0}') == {'value': 0}


def _check_delivery(cli, wire):
    for fault in ('timeout', 'exit'):
        with pytest.raises(GenerationError):
            cli.submit(wire, fault=fault)
    if isinstance(cli.backend, CodexAuthor):
        for fault in ('missing', 'tool'):
            with pytest.raises(GenerationError):
                cli.submit(wire, fault=fault)
        return

    prefix = '{"structured_output":' + wire
    for damaged in (
        '{"result":' + json.dumps(wire) + '}',
        prefix,
        prefix + ',"is_error":true}',
        prefix + ',"is_error":null}',
        prefix + ',"type":"assistant"}',
        prefix + ',"subtype":"error_max_structured_output_retries","is_error":false}',
        prefix + ',"stop_reason":"max_tokens"}',
        prefix + ',"stop_reason":"refusal"}',
        prefix + ',"stop_reason":"model_context_window_exceeded"}',
        prefix + ',"usage":NaN}',
        prefix + ',"structured_output":' + wire + '}',
    ):
        with pytest.raises(GenerationError):
            cli.submit(damaged, envelope=True)
    assert cli.submit(prefix + '}', envelope=True).model_dump(mode='json') == json.loads(wire)


def _keyword_packets(name='flying', role='subject'):
    plain: dict[str, str | None] = {'name': name, 'clause': 'Flying'}
    if CANONICAL:
        issued = spell([], grant({'keyword': name}, subject=ref('self', role)))
        observed = trigger('ability-granted', grant={'keyword': name})
        listener = dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)
    else:
        plain.update(value=None, mana=None, land_type=None)
        issued = dict(SPELL, effects=[dict(HASTE, granted_keyword=name, subject=ref('self', role))])
        observed = trigger('ability-granted', granted_keyword=name, grant_amount=None)
        listener = TRIGGER
    heard = dict(listener, triggers=[dict(observed, role=role)], effects=[effect(EFFECT)])
    return (
        dict(EMPTY, keywords=[dict(BASE, keyword=plain)]),
        dict(EMPTY, abilities=[issued]),
        dict(EMPTY, abilities=[heard]),
    )


def _check_keyword_intake(cli):
    """An end anchor can match before LF in jsonschema. The typed intake must still reject it."""
    for row in _keyword_packets('flying\n'):
        raw = json.dumps(row)
        with pytest.raises(ValidationError):
            Extraction.model_validate(row)
        with pytest.raises(ValidationError):
            Extraction.model_validate_json(raw)
        with pytest.raises((GenerationError, ValidationError)):
            cli.submit(raw)
    for role in ('subject\n', 'unknown'):
        for row in _keyword_packets(role=role)[1:]:
            with pytest.raises(GenerationError, match='schema'):
                cli.submit(json.dumps(row))
    # A valid role on damage is not a role supplied by a grant trigger.
    with pytest.raises(GenerationError, match='schema'):
        cli.submit(json.dumps(_keyword_packets(role='source')[2]))
    for row in _keyword_packets():
        assert cli.submit(json.dumps(row)).model_dump(mode='json') == row


def _check_movement(cli, action):
    """The older wire needs its flag. Only typed operands supply it on the new wire."""
    stale = dict(action)
    if CANONICAL:
        stale['moves_library'] = False
    else:
        del stale['moves_library']
    with pytest.raises(GenerationError, match='schema'):
        cli.submit(json.dumps(dict(EMPTY, abilities=[stale])))
    if CANONICAL:
        for zone, expected in [('library', True), (None, None), ('graveyard', False), ('library', True)]:
            exile = effect(event='card-exiled', subject=dict(OBJ, zone=zone, destination='exile'))
            row = dict(EMPTY, abilities=[spell([], exile)])
            assert cli.submit(json.dumps(row)).abilities[0].moves_library is expected


def _check_author(backend):
    cli = Provider(backend, author.card_input(SOURCE))
    assert (cli.request.extraction, cli.request.derivation) == ((35, 54) if CANONICAL else (34, 53))
    packet = dict(REPLY, abilities=[spell([], effect(EFFECT))]) if CANONICAL else REPLY
    action = packet['abilities'][0]
    wire = json.dumps(packet)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, 'run', cli.run)
        result = cli.submit(wire)
        assert result.model_dump(mode='json') == packet
        assert result.abilities[0].moves_library is (True if CANONICAL else None)
        _check_delivery(cli, wire)
        duplicate = wire.replace('"quantity": 2', '"quantity": 1, "quantity": 2')
        assert duplicate != wire
        # Exceed the Python 3.12 JSON decoder depth in either provider's response channel.
        with pytest.raises(GenerationError):
            cli.submit('[' * 25_000)
        for bad in ('not JSON', wire[:-1], duplicate):
            with pytest.raises(GenerationError):
                cli.submit(bad)

        # Reject the entire document even with one valid action beside the broken one.
        wrong = dict(action, effects=[dict(action['effects'][0], extra=True)])
        conflicting = dict(BASE, keyword={'name': 'haste', 'clause': 'Haste', 'value': 2})
        if not CANONICAL:
            conflicting['keyword'].update(mana=None, land_type=None)
        for bad in (
            dict(packet, extra=True),
            dict(packet, abilities=[action, wrong]),
            dict(packet, keywords=[conflicting]),
        ):
            with pytest.raises(GenerationError, match='schema'):
                cli.submit(json.dumps(bad))
        _check_movement(cli, action)
        _check_keyword_intake(cli)
        assert cli.submit(wire) == result


@pytest.mark.parametrize('canonical', [False, True])
def test_provider_transport(canonical):
    """Load each contract before any model import, even from a default-profile suite."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    env.pop('MAKE_MAGIC_AUTHOR_CONTRACT', None)
    env.pop('MAKE_MAGIC_GRAPH_BUILDER', None)
    if canonical:
        env.update(MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
    result = subprocess.run(
        [sys.executable, '-B', __file__, str(int(canonical))], env=env, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert bool(int(sys.argv[1])) == CANONICAL
    for adapter in (ClaudeAuthor, CodexAuthor):
        _check_author(adapter('offline'))
