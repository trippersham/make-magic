"""A repeated keyword cannot suppress capture failures on its maker."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    MAKE,
    SPELL,
    SPIRIT,
    card,
    live_reply,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report


@pytest.mark.parametrize('lines', [[], ['Flying']])
def test_unbound_captures_keep_their_coordinates_and_block_only_the_maker(monkeypatch, lines):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'Create two 1/1 colorless Spirit creature tokens with flying.\nDraw a card.'
    data = card_input(card('Generator', 'Sorcery', text))

    def read(captures):
        token = dict(SPIRIT, keywords=['Flying'], lines=lines, captures=captures)
        doc = packet(
            dict(SPELL, effects=[MAKE]),
            dict(SPELL, line=2, effects=[DRAW]),
            tokens=[{'definition': 'other', 'token': SPIRIT}, {'definition': 'spirit', 'token': token}],
        )
        raw = live_reply(doc).encode()
        result = report(replace(OK, raw=raw), data)
        graph = compile_card(doc, data['lines'], data, 0)
        assert live_reply(doc).encode() == raw
        assert [(d.code, d.line, d.pointer) for d in result.diagnostics] == [
            (d.code, d.line, d.pointer) for d in graph.diagnostics
        ]
        return result, graph, raw

    good, original, _ = read([])
    assert good.status == 'admitted' and [e.line for e in good.retained] == [1, 2]
    captures = [{'id': name, 'binding': ref('other')} for name in ('first', 'second')]
    bad, graph, raw = read(captures)
    assert bad.status == 'compiler' and bad.gaps == (1,) and [e.line for e in bad.retained] == [2]
    assert [(d.code, d.line, d.pointer) for d in bad.diagnostics] == [
        ('token-capture', 1, '/tokens/1/token/captures/0'),
        ('token-capture', 1, '/tokens/1/token/captures/1'),
        ('token-definition', 1, '/abilities/0/effects/0'),
    ]
    assert [d.observed for d in graph.diagnostics if d.code == 'token-capture'] == ['first', 'second']

    wire = json.loads(raw)
    wire['tokens'][1]['token']['captures'][1]['extra'] = True
    invalid = report(replace(OK, raw=json.dumps(wire).encode()), data)
    assert invalid.status == 'schema-invalid' and not invalid.retained
    restored, graph, _ = read([])
    assert restored.status == 'admitted' and restored.retained == good.retained and graph == original
