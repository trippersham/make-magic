"""A missing graph capability is not an authoring mistake to repair."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.extraction_repair import repair_prompt
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, MAKE, card, live_reply, packet, ref
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report
from pipeline.transforms.strategy.tests.test_wc_bindings import JOINT, examples
from pipeline.transforms.strategy.token_rules import Cost


@pytest.mark.parametrize('event', list(JOINT))
def test_joint_failure_is_classified_at_the_failed_boundary(monkeypatch, event):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    result = next(row for row in examples() if row['event'] == event)
    kind = 'Artifact — Equipment' if event == 'equipment-unattached' else 'Creature'
    action = dict(ACT, cost=Cost(mana='{1}').model_dump(), targets=[named('target_1')], effects=[result, DRAW])
    data = card_input(card('Study', kind, '{1}: ' + JOINT[event] + ' Draw a card.'))
    raw = live_reply(packet(action)).encode()
    response = report(replace(OK, raw=raw), data)
    (finding,) = response.diagnostics
    assert finding.pointer == '/abilities/0/effects/0'
    assert response.gaps == (1,)
    assert any(item.result_index == 1 for item in response.retained)
    record = saved(data, raw)
    if event in ('creature-fought', 'equipment-unattached'):
        assert response.status == 'unsupported' and finding.source == 'compiler'
        assert finding.code == 'joint-result-unsupported'
        with pytest.raises(ValueError, match='compiler finding'):
            repair_prompt(data, raw, record=record)
    else:
        assert response.status == 'compiler' and finding.code == 'invalid-event-producer'
        instructions = repair_prompt(data, raw, record=record)
        detail = json.JSONDecoder().raw_decode(instructions.split('BEGIN REPAIR DATA\n')[1])[0]['diagnostics'][0]
        assert detail['expected'] and event in detail['observed']


@pytest.mark.parametrize('origin', ['self', 'unit'])
def test_referenced_token_template_is_not_a_paid_entrant(monkeypatch, origin):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    copy = dict(MAKE, definition=None, rule='copy', quantity=1, subject=ref(origin))
    slots = [] if origin == 'self' else [named('unit', targeting=True)]
    action = dict(ACT, cost=Cost(mana='{1}').model_dump(), targets=slots, effects=[copy, DRAW])
    template = 'this creature' if not slots else 'target creature'
    data = card_input(card('Study', 'Creature', '{1}: Create a token that is a copy of ' + template + '. Draw a card.'))
    raw = live_reply(packet(action)).encode()
    response = report(replace(OK, raw=raw), data)
    (finding,) = response.diagnostics
    assert finding.pointer == '/abilities/0/effects/0'
    assert any(item.result_index == 1 for item in response.retained)
    assert finding.code == 'copy-template-unsupported' and response.status == 'unsupported'
    (diagnostic,) = compile_card(packet(action), data['lines'], data, 0).diagnostics
    assert origin in diagnostic.observed and 'paid' not in diagnostic.reason
    with pytest.raises(ValueError, match='compiler finding'):
        repair_prompt(data, raw, record=saved(data, raw))


def test_unknown_copy_reference_is_an_author_error(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    copy = dict(MAKE, definition=None, rule='copy', quantity=1, subject=ref('missing'))
    action = dict(ACT, cost=Cost(mana='{1}').model_dump(), targets=[], effects=[copy, DRAW])
    data = card_input(card('Study', 'Creature', '{1}: Create a token that is a copy of this creature. Draw a card.'))
    raw = live_reply(packet(action)).encode()
    response = report(replace(OK, raw=raw), data)
    assert response.status == 'compiler'
    assert response.diagnostics[0].code == 'reference-unavailable'
    assert 'missing' in repair_prompt(data, raw, record=saved(data, raw))
