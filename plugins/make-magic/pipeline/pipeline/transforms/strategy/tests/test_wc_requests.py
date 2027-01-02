"""A repeat is a new slot. A retry may only reuse its original receipt."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

from pipeline.transforms.strategy.card_extraction import ability_prompt
from pipeline.transforms.strategy.machine_vocab import author_contract
from tools.whole_card_requests import Protocol, freeze, prepare, schedule


def fixtures():
    return {
        name: {
            'oracle_id': 'example-' + name,
            'name': name,
            'type_line': 'Instant',
            'keywords': [],
            'otags': [],
            'lines': ['Draw a card.'],
        }
        for name in ['First', 'Second', 'Third']
    }


def settings():
    return Protocol(model='test', effort='high', timeout=720, repeats=2)


def test_unmodified_prompt_with_review_context_is_not_an_author_source():
    source = fixtures()['First']
    with pytest.raises(ValueError):
        ability_prompt({**source, 'review': 'the approved answer'})
    assert 'example-First' in ability_prompt(source)


def test_counterbalanced_repeat_slots_and_native_accounting(tmp_path):
    cards = fixtures()
    cards['Third']['lines'] = []
    config = settings()
    original = freeze(cards)
    assert original.contract == author_contract()
    requests = list(schedule(cards, original, original, config))
    assert [(arm, key) for arm, key, _ in requests] == [
        ('baseline-1', 'First'),
        ('candidate-1', 'First'),
        ('candidate-1', 'Second'),
        ('baseline-1', 'Second'),
        ('candidate-2', 'First'),
        ('baseline-2', 'First'),
        ('baseline-2', 'Second'),
        ('candidate-2', 'Second'),
    ]
    assert len({(arm, key) for arm, key, _ in requests}) == 8
    with patch('subprocess.run', side_effect=AssertionError('provider contacted during dry run')):
        report = prepare(tmp_path, cards, original, config)
        assert prepare(tmp_path, cards, original, config) == report
    assert report['native'] == ['Third'] and report['requests'] == 8 and report['calls'] == 0
    assert not list(tmp_path.glob('*.db'))
    with pytest.raises(ValueError, match='changed'):
        prepare(tmp_path, cards, original, config.model_copy(update={'effort': 'low'}))


@pytest.mark.parametrize('drift', ['crossed', 'extra', 'input', 'missing', 'duplicate', 'prompt', 'schema'])
def test_frozen_pair_refuses_changed_source_or_request(drift):
    cards = fixtures()
    baseline = freeze(cards)
    bad = deepcopy(baseline)
    if drift == 'crossed':
        bad.prompts['Second'] = bad.prompts['First']
    if drift == 'extra':
        cards['First']['answer'] = 'never include this'
    if drift == 'input':
        cards['First']['lines'].append('Another line.')
    if drift == 'missing':
        del bad.prompts['First']
    if drift == 'duplicate':
        cards['Second']['oracle_id'] = cards['First']['oracle_id']
    if drift == 'prompt':
        bad.prompts['First'] += ' additional guidance'
    if drift == 'schema':
        bad.schema_text = bad.schema_text.replace('"type":', '"x":', 1)
    with pytest.raises(ValueError):
        list(schedule(cards, bad, baseline, settings()))


def test_exactly_the_author_schema_and_prompt_cross_the_provider_boundary():
    cards = fixtures()
    packet = freeze(cards)
    _, _, wire = next(iter(schedule(cards, packet, packet, settings())))
    config, schema, prompt = wire.split(b'\0')
    assert json.loads(config)['timeout'] == 720
    assert schema == packet.schema_text.encode()
    assert prompt == ability_prompt(cards['First']).encode()
    assert b'example-Second' not in prompt


def test_compare_the_entire_prompt_with_the_independent_control():
    import hashlib

    from tools.whole_card_requests import verify_control

    data = fixtures()
    original = freeze(data)
    pins = {
        'author': original.contract,
        'extraction': original.extraction,
        'derivation': original.derivation,
        'requests': {
            k: {
                'prompt': original.hashes[k],
                'input': hashlib.sha256(json.dumps(data[k], separators=(',', ':')).encode()).hexdigest(),
            }
            for k in data
        },
    }
    verify_control(original, data, pins)
    for kind in ['prompt', 'schema', 'extraction', 'derivation']:
        changed = original.model_copy(deep=True)
        if kind == 'prompt':
            changed.prompts['Third'] = 'review material ' + changed.prompts['Third']
            changed.hashes['Third'] = hashlib.sha256(changed.prompts['Third'].encode()).hexdigest()
        elif kind == 'schema':
            changed.schema_text = '{}'
            changed.contract = hashlib.sha256(b'{}').hexdigest()
        else:
            setattr(changed, kind, 0)
        with pytest.raises(ValueError, match='control'):
            verify_control(changed, data, pins)


def test_reconcile_accounts_for_native_sources_outside_the_capture(tmp_path):
    from tools.mechanical_capture import Capture
    from tools.whole_card_requests import Author, Cohorts
    from tools.whole_card_trials import reconcile

    cards = fixtures()
    cards['Third']['lines'] = []
    config, bundle = settings(), freeze(cards)
    author = Author(contract=bundle.contract, extraction=bundle.extraction, derivation=bundle.derivation)
    plan = Cohorts(
        version='paired-v2', baseline=author, candidate=author, gold=list(cards), pressure=['First'], held={}
    )
    prepare(tmp_path, cards, bundle, config)
    requests = list(schedule(cards, bundle, bundle, config))
    Capture(tmp_path / 'capture.db').create(requests, model=config.model, effort=config.effort)
    ledger = {arm: {} for arm, _, _ in requests}
    report = reconcile(tmp_path, plan, ledger, 'gold')
    assert report['native'] == ['Third']
    assert report['remaining'] == len(requests) and report['delivered'] == 0
    assert {(r['arm'], r['key']) for r in report['rows']} == {(a, k) for a, k, _ in requests}
    pressure = reconcile(tmp_path, plan, ledger, 'pressure')
    assert pressure['remaining'] == 4 and not pressure['native']
