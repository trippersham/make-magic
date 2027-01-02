"""Exercise one direct declaration through admission, storage, compilation and repair review."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import direct_graph, machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import card_input, materialize_card_edges
from pipeline.transforms.strategy.extraction_repair import propose_repair, repair_prompt
from pipeline.transforms.strategy.structured_author import GenerationError
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    card,
    live_reply,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_extraction_repair import DATA, FAILED, saved
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard

SOURCE = card('Study', 'Sorcery', 'Draw a card. You gain 1 life. Draw a card.')
DATA_SOURCE = card_input(SOURCE)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


class Replies:
    """A warm read or a retry must not consume a second delivery."""

    def __init__(self, *replies):
        self.replies = iter(replies)

    def generate(self, prompt, *, schema):
        return next(self.replies)


def read(store, *replies, force=False):
    return materialize_card_edges(
        [SOURCE], backend=Replies(*replies), model_id='offline', store_dir=store, force=force
    )[SOURCE['oracle_id']]


def study(subject, *, guards=()):
    first = dict(DRAW, subject=subject, result_id='first', guards=list(guards))
    gain = dict(RESULT, event='lifegain', quantity=1, subject=ref('first'))
    return live_reply(packet(dict(SPELL, effects=[first, gain, dict(DRAW, result_id='last')])))


@pytest.mark.parametrize('changes', [{'replayed_branches': True}, {'source_name': None}])
def test_repair_cannot_use_a_record_that_direct_evidence_rejects(changes):
    record = saved()
    assert FAILED in repair_prompt(DATA, FAILED, record=record).encode()
    unusable = record.model_copy(update=changes)
    with pytest.raises(ValueError):
        unusable.direct_evidence()
    with pytest.raises(ValueError):
        repair_prompt(DATA, FAILED, record=unusable)


def test_moving_an_omission_to_a_payment_preserves_the_new_location():
    missing = dict(RESULT, unavailable='Unknown result')
    invalid = dict(DRAW, subject=ref('absent'))

    def reply(effect):
        return live_reply(packet(dict(SPELL, effects=[invalid, DRAW, effect])))

    original = reply(missing).encode()
    record = saved(DATA_SOURCE, original)
    unchanged = propose_repair(DATA_SOURCE, original, Replies(reply(missing)), record=record)
    assert not unchanged.new_author_omissions
    changed = reply(dict(missing, payment='fee'))
    proposal = propose_repair(DATA_SOURCE, original, Replies(changed), record=record)
    assert proposal.before.gaps == proposal.after.gaps == {1}
    assert not proposal.lost_abilities
    (issue,) = proposal.new_author_omissions
    assert (issue.source, issue.line, issue.pointer) == ('author', 1, '/abilities/0/effects/2')
    assert issue.reason == 'Unknown result'


@pytest.mark.parametrize(
    ('subject', 'code', 'observed'),
    [
        (ref('last'), 'reference-unavailable', 'last'),
        (ref('first'), 'reference-unavailable', 'first'),
        (ref('you', 'recipient'), 'reference-role', 'recipient'),
        (ref('self'), 'reference-kind', 'object'),
    ],
)
def test_failed_supplier_is_local_on_cold_and_warm_reads(tmp_path, subject, code, observed):
    bad = study(subject)
    cold = read(tmp_path, bad)
    for record in (cold, read(tmp_path)):
        assert isinstance(record.packet, Extraction)
        report = direct_graph.compile_card(record.packet, record.lines, DATA_SOURCE, 0)
        assert report.gaps == {1}
        assert [(a.result_index, a.output.event if a.output else None) for a in report.abilities] == [
            (2, 'draw-a-card')
        ]
        root, dependent = report.diagnostics
        assert (root.code, root.pointer) == (code, '/abilities/0/effects/0')
        assert observed in root.observed
        assert (dependent.code, dependent.pointer) == ('reference-unavailable', '/abilities/0/effects/1')
        assert 'first' in dependent.observed
        for issue in report.diagnostics:
            assert issue.source == 'compiler' and issue.line == 1 and issue.reason and issue.expected
    restored = read(tmp_path, study(ref('you')), force=True)
    edges, gaps = restored.direct_evidence()
    assert not gaps
    assert [(a.result_index, a.output.event if a.output else None) for a in edges] == [
        (0, 'draw-a-card'),
        (1, 'lifegain'),
        (2, 'draw-a-card'),
    ]
    assert edges[1].from_results == (edges[0].branch,)
    with pytest.raises(ValueError, match='replace'):
        read(tmp_path, bad, force=True)
    assert read(tmp_path) == restored


@pytest.mark.parametrize(
    'condition',
    ['true || event.invented', 'false && event.token == 1', 'true || event.selected_object == event.object'],
)
def test_unreachable_invalid_cel_never_becomes_live(tmp_path, condition):
    valid = study(ref('you'), guards=[authored_guard('!event.token')])
    document = json.loads(valid)
    document['abilities'][0]['effects'][0]['guards'][0]['condition'] = condition
    bad = json.dumps(document)
    path = machine_vocab.card_record_path(tmp_path, SOURCE['oracle_id'])
    with pytest.raises(ValidationError):
        read(tmp_path, bad)
    assert not path.exists()
    original = read(tmp_path, valid)
    before = path.read_bytes()
    with pytest.raises(ValidationError):
        read(tmp_path, bad, force=True)
    assert path.read_bytes() == before and read(tmp_path) == original
    edges, gaps = original.direct_evidence()
    assert not gaps
    assert edges[0].output
    (guard,) = edges[0].output.guards
    assert guard.check({'token': False}, {}) is True
    assert guard.check({}, {}) is None
    assert guard.check({'token': True}, {}) is False


def test_changed_contract_blocks_warm_reads_and_failed_refresh_preserves_bytes(tmp_path, monkeypatch):
    valid = study(ref('you'))
    original = read(tmp_path, valid)
    path = machine_vocab.card_record_path(tmp_path, SOURCE['oracle_id'])
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(machine_vocab, 'author_contract', lambda: 'different-contract')
        with pytest.raises(machine_vocab.IncompatibleRecord):
            read(tmp_path)
        # An incompatible contract requires an isolated store even on force.
        # Supply no reply, so dispatching before this check would also fail.
        with pytest.raises(machine_vocab.IncompatibleRecord):
            read(tmp_path, force=True)
        assert path.read_bytes() == before
    with pytest.raises(GenerationError):
        read(tmp_path, valid[:-1], force=True)
    assert path.read_bytes() == before
    assert read(tmp_path) == original


def test_forged_source_clause_withholds_the_action_and_keeps_its_citation(tmp_path):
    valid = study(ref('you'))
    doc = json.loads(valid)
    doc['abilities'][0]['source_clause'] = 'Invented text.'
    rejected = read(tmp_path, json.dumps(doc))
    assert rejected.direct_evidence() == ([], {1})
    prompt = repair_prompt(DATA_SOURCE, json.dumps(doc).encode(), record=rejected)
    body = json.loads(prompt.split('\nBEGIN REPAIR DATA\n')[1].removesuffix('\nEND REPAIR DATA'))
    (issue,) = body['diagnostics']
    assert (issue['code'], issue['line'], issue['pointer']) == ('quoted-ability', 1, '/abilities/0')
    assert (
        issue['source'] == 'compiler' and 'source_clause' in issue['expected'] and 'present=False' in issue['observed']
    )
    assert not read(tmp_path, valid, force=True).direct_evidence()[1]


def test_crossed_mode_rejects_only_the_dependent_result():
    lines = ['Choose one —', '• Draw a card.', '• You gain 1 life.']
    source = card_input(card('Choice', 'Sorcery', '\n'.join(lines)))
    modes = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'draw', 'line': 2, 'cost': None}, {'id': 'gain', 'line': 3, 'cost': None}],
    }

    def report(player):
        draw = dict(DRAW, mode='draw', line=2, result_id='first')
        gain = dict(RESULT, event='lifegain', quantity=1, mode='gain', line=3, subject=ref(player))
        doc = packet(dict(SPELL, choices=modes, effects=[draw, gain]))
        return direct_graph.compile_card(doc, lines, source, 0)

    healthy = report('you')
    assert not healthy.gaps and [a.mode for a in healthy.abilities] == ['draw', 'gain']
    crossed = report('first')
    assert crossed.gaps == {3} and [a.mode for a in crossed.abilities] == ['draw']
    (issue,) = crossed.diagnostics
    assert (issue.code, issue.line, issue.pointer) == ('reference-scope', 3, '/abilities/0/effects/1')
    assert 'draw' in issue.observed and 'gain' in issue.observed and issue.expected
    assert report('you') == healthy


def test_resolution_guard_cannot_borrow_printed_or_other_object_evidence(tmp_path):
    guard = authored_guard('candidate.resolution.mana_value <= 2')
    record = read(tmp_path, study(ref('you'), guards=[guard]))
    edges, gaps = record.direct_evidence()
    assert not gaps
    assert edges[0].output
    (condition,) = edges[0].output.guards
    facts = {'object': 'chosen'}
    printed = {'chosen': {'cmc': 1}}
    assert condition.check(facts, printed, {'chosen': {'cmc': 2}}) is True
    assert condition.check(facts, printed, {'chosen': {'cmc': 3}}) is False
    assert condition.check(facts, printed, {'other': {'cmc': 2}}) is None
    assert condition.check(facts, printed) is None
    assert condition.check(facts, printed, {'chosen': {'cmc': 2}}) is True


def test_capture_audit_distinguishes_equivalent_json_before_repair(tmp_path):
    import sqlite3
    from contextlib import closing

    from pipeline.transforms.strategy.card_extraction import ability_prompt
    from pipeline.transforms.strategy.tests.test_extraction_repair import CLEAN
    from tools.codex_receipt import ready
    from tools.mechanical_capture import Capture, CaptureError, Response

    session = '01900000-0000-7000-8000-000000000001'
    reply = Response('delivered', FAILED, 'offline', 'high', session, False, 100, False, 0)
    wire = json.dumps(Extraction.model_json_schema()).encode() + b'\0' + ability_prompt(DATA).encode()
    request = ('candidate', DATA['oracle_id'], wire)
    ledger = Capture(tmp_path / 'ledger', min_free_bytes=0)
    ledger.create([request], model='offline', effort='high')
    ledger.capture(*request, lambda _: reply)
    verified = ledger.audit([request])[request[:2]]
    assert ready(verified, model='offline', effort='high', seen=set())
    proposal = propose_repair(DATA, verified.raw, Replies(CLEAN.decode()), record=saved())
    assert proposal.before.gaps == {1, 2} and not proposal.after.gaps
    assert ledger.audit([request])[request[:2]].raw == FAILED
    altered = FAILED.rstrip()
    assert altered != FAILED and Extraction.model_validate_json(altered) == proposal.original_packet
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute('UPDATE attempts SET raw = ?', (altered,))
    with pytest.raises(CaptureError, match='Damaged receipt'):
        ledger.audit([request])
