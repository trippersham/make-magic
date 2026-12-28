"""A missing graph capability is not an authoring mistake to repair."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.extraction_repair import repair_prompt
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, card, live_reply, packet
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
