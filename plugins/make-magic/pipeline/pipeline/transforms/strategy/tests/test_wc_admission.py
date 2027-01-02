"""Account for sealed replies using complete public sources and synthetic transport receipts."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SPELL
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, card, live_reply, packet, ref
from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, LIMIT, MANA, RESTRICTED
from tools.mechanical_capture import Capture, Response
from tools.whole_card_admission import assess

DRAW = card_input(card('Divination', 'Sorcery', 'Draw two cards.'))
NATIVE = card_input(card('Memnite', 'Artifact Creature — Construct'))
HALFLING = card_input(card('Delighted Halfling', 'Creature — Halfling Citizen', f'{{T}}: Add {{C}}.\n{ADD} {LIMIT}'))
SESSION = '01900000-0000-7000-8000-000000000001'
OK = Response('delivered', json.dumps(REPLY).encode(), 'fixture', 'high', SESSION, False, 1234, False, 0)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def report(reply, data=DRAW, sessions=()):
    seen = set(sessions)
    result = assess(data, reply, model='fixture', effort='high', seen=seen)
    assert seen == set(sessions)
    return result


def test_sealed_first_response_replays_without_session_or_provider_data(tmp_path):
    ledger = Capture(tmp_path / 'ledger', min_free_bytes=0)
    request = json.dumps(DRAW).encode()
    ledger.create([('arm', 'slot', request)], model='fixture', effort='high')
    ledger.capture('arm', 'slot', request, lambda _: OK)
    (reply,) = ledger.history('arm', 'slot')
    first = report(reply)
    assert first.status == 'admitted'
    assert first.gaps == () and first.diagnostics == ()
    assert [(edge.line, edge.result_index) for edge in first.retained] == [(1, 0)]
    summary = first.model_dump(mode='json')
    assert summary.pop('consumer_ns') > 0
    assert summary == report(reply).model_dump(mode='json', exclude={'consumer_ns'})
    assert SESSION not in json.dumps(summary)
    assert report(reply, sessions=[SESSION]).status == 'invalid-transport'


def test_no_request_and_no_delivery_are_distinct():
    assert report(None, NATIVE).status == 'native'
    assert report(None).status == 'missing'
    assert report(OK, NATIVE).status == 'invalid-transport'
    assert report(replace(OK, status='refused', raw=b'')).status == 'refused'


@pytest.mark.parametrize(
    'change',
    [
        {'model': 'other'},
        {'effort': 'low'},
        {'tool': True},
        {'tool': None},
        {'timed_out': True},
        {'exit_code': 1},
        {'tokens': None},
        {'status': 'ambiguous'},
        {'status': 'quota'},
        {'status': 'nondelivery'},
    ],
)
def test_questionable_delivery_with_bytes_never_reaches_compiler(change):
    result = report(replace(OK, **change))
    assert result.status == 'invalid-transport'
    assert result.consumer_ns is None and result.gaps is None and not result.retained


@pytest.mark.parametrize(
    ('raw', 'status', 'pointer'),
    [
        (OK.raw[:-1], 'invalid-json', None),
        (OK.raw.replace(b'"quantity":', b'"quantity": 1, "quantity":'), 'invalid-json', None),
        (
            json.dumps(dict(REPLY, abilities=[SPELL, {'privatemarker': True}])).encode(),
            'schema-invalid',
            '/abilities/1',
        ),
        (json.dumps(dict(REPLY, ignored=[1.0])).encode(), 'pydantic-invalid', '/ignored/0'),
    ],
    ids=['truncated', 'duplicate', 'schema', 'typed'],
)
def test_invalid_envelope_never_yields_an_independent_sibling(raw, status, pointer):
    result = report(replace(OK, raw=raw))
    assert result.status == status
    assert result.gaps is None and not result.retained and result.consumer_ns is None
    assert result.diagnostics[0].pointer == pointer
    assert 'privatemarker' not in result.model_dump_json()


def test_conflicting_citation_is_a_compiler_rejection_without_a_graph():
    result = report(replace(OK, raw=json.dumps(dict(REPLY, ignored=[1])).encode()))
    assert result.status == 'compiler'
    assert result.gaps is None and not result.retained
    assert result.consumer_ns is not None


@pytest.mark.parametrize(
    'declaration',
    [
        dict(REPLY, abilities=[], unsupported=[{'line': 1, 'reason': 'privatemarker'}]),
        dict(REPLY, abilities=[dict(SPELL, effects=[dict(RESULT, unavailable='privatemarker')])]),
    ],
)
def test_clean_author_omission_cannot_count_as_admission(declaration):
    result = report(replace(OK, raw=json.dumps(declaration).encode()))
    assert result.status == 'unsupported' and result.gaps == (1,)
    assert not result.retained
    assert [d.source for d in result.diagnostics] == ['author']
    assert 'privatemarker' not in result.model_dump_json()


def halfling(second=None):
    first = dict(ACTIVATE, effects=[dict(MANA, symbol='C')])
    doc = packet(first)
    if second:
        doc = packet(
            first, dict(ACTIVATE, line=2, effects=[second]), unsupported=[{'line': 2, 'reason': 'privatemarker'}]
        )
    return report(replace(OK, raw=live_reply(doc).encode()), HALFLING)


def test_omitted_line_is_a_compiler_gap_without_a_declaration():
    result = halfling()
    assert result.status == 'compiler' and result.gaps == (2,)
    assert [(d.code, d.line, d.pointer) for d in result.diagnostics] == [('uncovered-line', 2, None)]


def test_declared_and_compiler_gaps_share_one_line_without_swallowing_siblings():
    damaged = halfling(dict(RESTRICTED, after=[ref('privatemarker')]))
    assert damaged.status == 'compiler' and damaged.gaps == (2,)
    assert [(d.source, d.line, d.pointer) for d in damaged.diagnostics] == [
        ('author', 2, '/unsupported/0'),
        ('compiler', 2, '/abilities/1/effects/0'),
    ]
    assert 'privatemarker' not in damaged.model_dump_json()
    assert [e.line for e in damaged.retained] == [1, 1]
    restored = halfling(RESTRICTED)
    assert restored.status == 'unsupported' and restored.gaps == (2,)
    assert [e.line for e in restored.retained] == [1, 1, 2, 2]


def test_refusal_cannot_hide_invalid_receipt_or_session_reuse():
    refusal = replace(OK, status='refused', raw=b'')
    assert report(replace(refusal, tool=True)).status == 'invalid-transport'
    assert report(replace(refusal, timed_out=True)).status == 'invalid-transport'
    assert report(refusal, sessions=[SESSION]).status == 'invalid-transport'


def test_compiler_rejection_preserves_an_independent_declared_omission():
    raw = json.dumps(dict(REPLY, ignored=[1], unsupported=[{'line': 1, 'reason': 'privatemarker'}])).encode()
    result = report(replace(OK, raw=raw))
    assert result.status == 'compiler' and result.gaps is None and not result.retained
    assert [(d.line, d.pointer) for d in result.diagnostics if d.source == 'author'] == [(1, '/unsupported/0')]
    assert 'privatemarker' not in result.model_dump_json()
