"""Only a resolved entry trigger can supply a paid entrant copy."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.extraction_repair import repair_prompt
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    MAKE,
    TRIGGER,
    card,
    live_reply,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report
from pipeline.transforms.strategy.tests.test_wc_entrant_copy import copyist

PRICE = {
    'id': 'fee',
    'line': 1,
    'optional': True,
    'sacrifice_guards': [],
    'cost': {'mana': '{2}{U}', 'events': [], 'loyalty': None, 'additional': None, 'crew_power': None},
}
COPY = dict(MAKE, rule='copy', definition=None, subject=ref('trigger'), result_id=None, payment='fee', quantity=1)
DISCARD = trigger('discard', fragment='t:creature', origin='hand')
OFFER = 'you may pay {2}{U}. If you do, create a token that is a copy of that card.'
TEXT = f'Whenever you discard a creature card, {OFFER}'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def delivery(incoming, *effects):
    action = dict(TRIGGER, moves_library=False, triggers=[incoming], payments=[PRICE], effects=list(effects))
    return live_reply(packet(action)).encode()


def repair_findings(data, raw):
    prompt = repair_prompt(data, raw, record=saved(data, raw))
    return json.JSONDecoder().raw_decode(prompt.split('BEGIN REPAIR DATA\n')[1])[0]['diagnostics']


@pytest.mark.parametrize(
    ('incoming', 'clause', 'effect'),
    [
        (DISCARD, TEXT.replace('a token', 'a tapped token'), dict(COPY, tapped=True)),
        (
            trigger('card-exiled', fragment='t:creature', origin='graveyard'),
            f'Whenever you exile a creature card from your graveyard, {OFFER}',
            COPY,
        ),
    ],
    ids=['discard', 'exile'],
)
def test_paid_nonentry_template_keeps_the_gap_and_independent_draw(incoming, clause, effect):
    data = card_input(card('Mirror', 'Creature', clause + ' Draw a card.'))
    raw = delivery(incoming, effect, DRAW)
    response = report(replace(OK, raw=raw), data)
    (finding,) = response.diagnostics
    assert (finding.code, finding.line, finding.pointer) == ('copy-template-unsupported', 1, '/abilities/0/effects/0')
    assert response.status == 'unsupported' and response.gaps == (1,)
    assert [edge.result_index for edge in response.retained] == [1]
    with pytest.raises(ValueError, match='compiler finding'):
        repair_prompt(data, raw, record=saved(data, raw))


def test_repair_targets_only_the_broken_sibling_of_an_unsupported_copy():
    data = card_input(card('Mirror', 'Creature', TEXT + ' Draw a card.'))
    raw = delivery(DISCARD, COPY, dict(DRAW, subject=ref('absent')))
    assert report(replace(OK, raw=raw), data).status == 'compiler'
    (issue,) = repair_findings(data, raw)
    assert (issue['code'], issue['pointer']) == ('reference-unavailable', '/abilities/0/effects/1')
    assert 'absent' in issue['observed'] and 'you' in issue['observed']


@pytest.mark.parametrize(
    ('subject', 'code'),
    [
        (ref('absent'), 'reference-unavailable'),
        (ref('trigger', 'recipient'), 'reference-role'),
        (ref('trigger', via='equipped'), 'reference-relationship'),
        (ref('you'), 'reference-kind'),
    ],
)
def test_bad_reference_still_needs_repair_before_classifying_the_template(subject, code):
    data = card_input(card('Mirror', 'Creature', TEXT))
    raw = delivery(DISCARD, dict(COPY, subject=subject))
    assert report(replace(OK, raw=raw), data).status == 'compiler'
    (issue,) = repair_findings(data, raw)
    assert (issue['code'], issue['pointer']) == (code, '/abilities/0/effects/0')
    assert issue['expected'] and issue['observed']
    restored = delivery(DISCARD, COPY)
    assert report(replace(OK, raw=restored), data).status == 'unsupported'


def test_missing_payment_link_still_reaches_repair():
    data = card_input(card('Mirror', 'Creature', TEXT))
    raw = delivery(DISCARD, dict(COPY, payment=None))
    findings = repair_findings(data, raw)
    assert {(d['code'], d['pointer']) for d in findings} == {
        ('unlinked-payment', '/abilities/0/payments'),
        ('printed-payment-scope', '/abilities/0/effects/0'),
    }


@pytest.mark.parametrize('event', ['permanent-enters-battlefield', 'creature-enters-battlefield'])
def test_paid_entrant_still_requires_a_named_result(event):
    source, doc = copyist()
    data = card_input(source)
    raw = live_reply(doc).encode()
    assert report(replace(OK, raw=raw), data).status == 'admitted'
    broken = json.loads(raw)
    broken['abilities'][0]['triggers'][0]['match']['event'] = event
    broken['abilities'][0]['effects'][0]['result_id'] = None
    findings = repair_findings(data, json.dumps(broken).encode())
    assert any(d['pointer'] == '/abilities/0/effects/0' and d['code'] == 'invalid-effect' for d in findings)
