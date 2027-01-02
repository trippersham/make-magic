"""Offline replay of first deliveries on the installed author, including the v29 control."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, MAKE, card, live_reply, packet, ref
from pipeline.transforms.strategy.tests.test_wc_admission import DRAW as SOURCE
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report
from pipeline.transforms.strategy.token_rules import Cost
from tools import whole_card_dispatch as dispatch
from tools.mechanical_capture import Capture, CaptureError
from tools.whole_card_admission_slots import read_slots
from tools.whole_card_requests import Protocol, freeze, schedule

CONFIG = Protocol(model='fixture', effort='high', timeout=720, repeats=2)


def test_control_policy_does_not_reclassify_compiler_findings_as_capability_gaps(monkeypatch):
    """Apply both policies to the same real diagnostic, without synthesizing a compiler result."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    copy = dict(MAKE, definition=None, rule='copy', quantity=1, subject=ref('self'))
    action = dict(ACT, cost=Cost(mana='{1}').model_dump(), effects=[copy, DRAW])
    source = card_input(card('Study', 'Creature', '{1}: Create a token that is a copy of this creature. Draw a card.'))
    reply = replace(OK, raw=live_reply(packet(action)).encode())
    current = report(reply, source)
    assert current.status == 'unsupported'
    assert [(d.source, d.code) for d in current.diagnostics] == [('compiler', 'copy-template-unsupported')]
    assert any(edge.result_index == 1 for edge in current.retained)

    with monkeypatch.context() as control:
        control.setattr(machine_vocab, 'EXTRACTION_VERSION', 29)
        control.setattr(machine_vocab, 'DERIVATION_VERSION', 46)
        original = report(reply, source)
        assert original.status == 'compiler'
        assert (original.diagnostics, original.retained) == (current.diagnostics, current.retained)
    assert report(reply, source).status == 'unsupported'


def _ledger(root, count, monkeypatch):
    """Keep the large prompt bundle in memory. Seal every complete wire through Capture."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    cards = {f'{i:04d}': dict(SOURCE, oracle_id=f'fixture-{i}') for i in range(count)}
    bundle = freeze(cards)
    monkeypatch.setattr(dispatch, 'verified_plan', lambda *_: (bundle, bundle))
    ledger = Capture(root / 'capture.db', min_free_bytes=0)
    ledger.create(schedule(cards, bundle, bundle, CONFIG), model=CONFIG.model, effort=CONFIG.effort)

    def send(name, key, reply):
        wire = next(raw for a, k, raw in schedule(cards, bundle, bundle, CONFIG) if (a, k) == (name, key))
        ledger.capture(name, key, wire, lambda _: reply)

    return cards, send


def test_first_delivery_belongs_to_one_slot_even_when_request_bytes_repeat(tmp_path, monkeypatch):
    cards, send = _ledger(tmp_path, 80, monkeypatch)
    send('baseline-1', '0000', OK)
    send('candidate-2', '0000', replace(OK, raw=b'{', session=OK.session[:-1] + '2'))
    send('candidate-1', '0001', replace(OK, status='refused', raw=b'', session=OK.session[:-1] + '3'))
    send('baseline-2', '0002', OK)
    send('candidate-2', '0003', replace(OK, session=OK.session[:-1] + '4'))
    before = (tmp_path / 'capture.db').read_bytes()
    old = read_slots(tmp_path, cards, CONFIG, arm='baseline')
    new = read_slots(tmp_path, cards, CONFIG, arm='candidate')
    for arm, slots in [('baseline', old), ('candidate', new)]:
        assert len(slots) == 160
        assert slots.keys() == {(f'{arm}-{i}', key) for key in cards for i in (1, 2)}
        assert sum(slot.admission.status == 'missing' for slot in slots.values()) == (158 if arm == 'baseline' else 157)
    admitted = new['candidate-2', '0003']
    assert admitted.admission.status == 'admitted'
    assert admitted.delivery is not None and admitted.delivery.raw == OK.raw
    assert admitted.history == (admitted.delivery,)
    assert admitted.delivery.session not in repr(admitted)
    for key in [('baseline-1', '0000'), ('baseline-2', '0002')]:
        assert old[key].admission.status == 'invalid-transport'
        assert old[key].delivery is None and old[key].history == (OK,)
    assert old['baseline-2', '0000'].history == ()
    assert old['baseline-2', '0000'].delivery is None
    assert new['candidate-1', '0001'].admission.status == 'refused'
    assert new['candidate-1', '0001'].delivery is None
    broken = new['candidate-2', '0000']
    assert broken.admission.status == 'invalid-json'
    assert broken.delivery is not None and broken.delivery.raw == b'{'
    assert before == (tmp_path / 'capture.db').read_bytes()


@pytest.mark.parametrize(
    ('change', 'failure'),
    [
        ("DELETE FROM inputs WHERE arm='candidate-2' AND key='0001'", 'manifest'),
        ("UPDATE attempts SET arm='baseline-2'", 'Damaged receipt'),
        ("UPDATE attempts SET arm='candidate-1'", 'Damaged receipt'),
        ("UPDATE attempts SET key='0001'", 'Damaged receipt'),
    ],
)
def test_missing_or_crossed_identity_blocks_the_entire_ledger(tmp_path, monkeypatch, change, failure):
    cards, send = _ledger(tmp_path, 2, monkeypatch)
    send('baseline-1', '0000', OK)
    with closing(sqlite3.connect(tmp_path / 'capture.db')) as db, db:
        db.execute(change)
        # Preserve counts so a receipt moved between equal requests must still fail its seal.
        db.execute(
            'UPDATE inputs SET count=EXISTS(SELECT 1 FROM attempts a WHERE a.arm=inputs.arm AND a.key=inputs.key)'
        )
    with pytest.raises(CaptureError, match=failure):
        read_slots(tmp_path, cards, CONFIG, arm='candidate')


def test_failed_attempt_still_reserves_a_session_across_arms(tmp_path, monkeypatch):
    cards, send = _ledger(tmp_path, 1, monkeypatch)
    quota = replace(OK, status='quota', raw=b'')
    send('baseline-1', '0000', quota)
    Capture(tmp_path / 'capture.db').resume()
    retry = replace(OK, session=OK.session[:-1] + '2')
    send('baseline-1', '0000', retry)
    send('candidate-2', '0000', OK)
    with pytest.raises(CaptureError, match='Invalid delivery'):
        send('candidate-1', '0000', replace(OK, session=''))
    old = read_slots(tmp_path, cards, CONFIG, arm='baseline')
    new = read_slots(tmp_path, cards, CONFIG, arm='candidate')
    assert old['baseline-1', '0000'].history == (quota, retry)
    for slot in (old['baseline-1', '0000'], new['candidate-2', '0000'], new['candidate-1', '0000']):
        assert slot.admission.status == 'invalid-transport'
        assert slot.delivery is None and slot.admission.consumer_ns is None


def test_control_can_read_a_sealed_delivery_without_the_candidate_diagnostics_table(tmp_path, monkeypatch):
    """Load the reader with the control's module surface. Exercise the same wire and compiler path."""
    from runpy import run_path

    from pipeline.transforms.strategy import compiler_diagnostics
    from tools import whole_card_admission

    cards, send = _ledger(tmp_path, 1, monkeypatch)
    send('baseline-1', '0000', OK)
    monkeypatch.setattr(machine_vocab, 'EXTRACTION_VERSION', 29)
    monkeypatch.setattr(machine_vocab, 'DERIVATION_VERSION', 46)
    monkeypatch.delattr(compiler_diagnostics, 'GRAPH_LIMITATIONS')
    reader = run_path(whole_card_admission.__file__)
    (reply,) = Capture(tmp_path / 'capture.db').history('baseline-1', '0000')
    result = reader['assess'](cards['0000'], reply, model=CONFIG.model, effort=CONFIG.effort, seen=set())
    assert result.status == 'admitted' and result.gaps == ()
    assert [(edge.line, edge.result_index) for edge in result.retained] == [(1, 0)]


def test_standalone_plan_keeps_native_slots_separate_and_rejects_source_drift(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.tests.test_wc_admission import NATIVE
    from tools.whole_card_requests import prepare

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    cards = {'a': SOURCE, 'b': NATIVE}
    bundle = freeze(cards)
    prepare(tmp_path, cards, bundle, CONFIG)
    ledger = Capture(tmp_path / 'capture.db', min_free_bytes=0)
    ledger.create(schedule(cards, bundle, bundle, CONFIG), model=CONFIG.model, effort=CONFIG.effort)
    slots = read_slots(tmp_path, cards, CONFIG, arm='baseline')
    assert {key: row.admission.status for key, row in slots.items()} == {
        ('baseline-1', 'a'): 'missing',
        ('baseline-2', 'a'): 'missing',
        ('baseline-1', 'b'): 'native',
        ('baseline-2', 'b'): 'native',
    }
    assert all(not slot.history and slot.delivery is None for slot in slots.values())
    with pytest.raises(ValueError, match='changed author sources'):
        read_slots(tmp_path, {'a': NATIVE, 'b': SOURCE}, CONFIG, arm='baseline')
