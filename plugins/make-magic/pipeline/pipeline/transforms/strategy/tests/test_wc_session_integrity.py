"""Exercise campaign-wide session ownership through sealed offline deliveries."""

import pytest

from pipeline.transforms.strategy import direct_graph
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
from pipeline.transforms.strategy.tests.test_extraction_repair import CLEAN, DATA, FAILED
from pipeline.transforms.strategy.tests.test_wc_capture import HEADER, log
from tools import whole_card_dispatch as dispatch
from tools.mechanical_capture import Capture, CaptureError
from tools.whole_card_repair import propose
from tools.whole_card_requests import Protocol, freeze, prepare

if CANONICAL:
    from pipeline.transforms.strategy.tests.test_ability_author import EFFECT
    from pipeline.transforms.strategy.tests.test_extraction_repair import wire
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

    def draw(line, name=None):
        return dict(spell([], effect(EFFECT, line=line, result_id=name)), line=line)

    FAILED = wire(draw(1, 'seen'), draw(2, 'seen'), draw(3))
    CLEAN = wire(draw(1), draw(2), draw(3))

CARDS = {'a': DATA}
CONFIG = Protocol(model='fixture', effort='high', timeout=90, repeats=2)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    monkeypatch.setattr(dispatch, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    base = freeze(CARDS)
    prepare(tmp_path, CARDS, base, CONFIG)
    replies = []

    def request(self, prompt, *, schema):
        assert replies, 'unexpected dispatch or retry'
        session, raw = replies.pop(0)
        trace = HEADER + prompt + '\nERROR: usage limit reached' if raw is None else log(prompt, body=raw)
        return Delivery(raw or b'', trace.replace('000000000001', f'{session:012d}', 1), int(raw is None))

    monkeypatch.setattr(CodexAuthor, 'request', request)

    def run(*events):
        replies.extend(events)
        return dispatch.execute(tmp_path, CARDS, base, CONFIG)

    return run, replies


def rows(work):
    return {
        row['arm']: (row['status'], row['attempts'])
        for arm in ('baseline', 'candidate')
        for row in dispatch.report(work, CARDS, CONFIG, arm=arm)['rows']
    }


def forbid_compile(*args, **kwargs):
    pytest.fail('colliding evidence reached the compiler')


def test_shared_session_invalidates_both_arms_before_grading(tmp_path, campaign, monkeypatch):
    run, replies = campaign
    replies.extend([(1, CLEAN), (1, CLEAN)])
    for _ in range(2):
        with pytest.raises(CaptureError):
            run()
    assert not replies
    monkeypatch.setattr(direct_graph, 'compile_card', forbid_compile)
    assert rows(tmp_path) == {
        'baseline-1': ('invalid-transport', 1),
        'baseline-2': ('missing', 0),
        'candidate-1': ('invalid-transport', 1),
        'candidate-2': ('missing', 0),
    }


def test_failed_attempt_taints_its_slot_even_after_a_fresh_delivery(tmp_path, campaign):
    run, _ = campaign
    with pytest.raises(CaptureError):
        run((1, None))
    Capture(tmp_path / 'capture.db').resume()
    with pytest.raises(CaptureError):
        run((2, CLEAN), (3, CLEAN), (1, CLEAN))
    with pytest.raises(CaptureError):
        run()
    assert rows(tmp_path) == {
        'baseline-1': ('invalid-transport', 2),
        'baseline-2': ('missing', 0),
        'candidate-1': ('admitted', 1),
        'candidate-2': ('invalid-transport', 1),
    }


@pytest.mark.parametrize('probe_first', [True, False])
def test_probe_and_first_delivery_cannot_share_a_session(tmp_path, campaign, monkeypatch, probe_first):
    run, replies = campaign
    replies.append((1, CLEAN))
    if probe_first:
        assert dispatch.probe(tmp_path, DATA, CONFIG)['retained']
    else:
        run((2, CLEAN), (3, CLEAN), (4, CLEAN))
    replies.append((1, CLEAN))
    with monkeypatch.context() as guard:
        guard.setattr(direct_graph, 'compile_card', forbid_compile)
        for _ in range(2):
            with pytest.raises(CaptureError):
                if probe_first:
                    run()
                else:
                    dispatch.probe(tmp_path, DATA, CONFIG)
        with pytest.raises(CaptureError):
            dispatch.audit_probe(tmp_path, DATA, CONFIG)
    assert not replies
    assert rows(tmp_path)['baseline-1'] == ('invalid-transport', 1)


def repair(work, repeat):
    return propose(work, CARDS, CONFIG, arm=f'candidate-{repeat}', key='a')


def test_two_repair_slots_reject_shared_session_on_delivery_and_replay(tmp_path, campaign):
    run, replies = campaign
    run((1, CLEAN), (2, FAILED), (3, FAILED), (4, CLEAN))
    replies.extend([(5, CLEAN), (5, CLEAN)])
    assert not repair(tmp_path, 1).after.gaps
    for repeat in (2, 2, 1):
        with pytest.raises(CaptureError):
            repair(tmp_path, repeat)
    assert not replies
    assert len(list((tmp_path / 'repairs').glob('*/capture.db'))) == 2
    assert rows(tmp_path)['candidate-1'] == ('compiler', 1)


@pytest.mark.parametrize('collision', [1, 2, 3, 4, 7])
def test_repair_checks_probe_failed_attempts_and_both_arms(tmp_path, campaign, collision):
    run, replies = campaign
    replies.append((1, CLEAN))
    dispatch.probe(tmp_path, DATA, CONFIG)
    with pytest.raises(CaptureError):
        run((2, None))
    Capture(tmp_path / 'capture.db').resume()
    run((3, CLEAN), (4, FAILED), (5, FAILED), (6, CLEAN))
    # A failed proposal still reserves its session.
    if collision == 7:
        replies.append((7, None))
        with pytest.raises(CaptureError):
            repair(tmp_path, 2)
    replies.append((collision, CLEAN))
    for _ in range(2):
        with pytest.raises(CaptureError):
            repair(tmp_path, 1)
    assert not replies
    dispositions = rows(tmp_path)
    assert dispositions['baseline-1'] == ('invalid-transport' if collision in (2, 3) else 'admitted', 2)
    assert dispositions['candidate-1'] == ('invalid-transport' if collision == 4 else 'compiler', 1)
    assert dispositions['candidate-2'] == ('compiler', 1)
    assert dispositions['baseline-2'] == ('admitted', 1)


def test_unrelated_repair_replays_after_another_proposal_reuses_its_own_first_session(tmp_path, campaign):
    run, replies = campaign
    run((1, CLEAN), (2, FAILED), (3, FAILED), (4, CLEAN))
    replies.extend([(5, CLEAN), (3, CLEAN)])
    assert repair(tmp_path, 1).raw == CLEAN
    with pytest.raises(CaptureError):
        repair(tmp_path, 2)
    assert repair(tmp_path, 1).raw == CLEAN
    assert not replies


def test_failed_probe_session_remains_reserved_after_probe_resume(tmp_path, campaign):
    run, replies = campaign
    replies.extend([(1, None), (2, CLEAN)])
    with pytest.raises(CaptureError):
        dispatch.probe(tmp_path, DATA, CONFIG)
    Capture(tmp_path / 'provider' / 'capture.db').resume()
    assert dispatch.probe(tmp_path, DATA, CONFIG)['retained']
    with pytest.raises(CaptureError):
        run((1, CLEAN))
    assert rows(tmp_path)['baseline-1'] == ('invalid-transport', 1)
    with pytest.raises(CaptureError):
        dispatch.audit_probe(tmp_path, DATA, CONFIG)


def test_same_arm_collision_preserves_an_independent_delivery(tmp_path, campaign):
    run, _ = campaign
    with pytest.raises(CaptureError):
        run((1, CLEAN), (2, CLEAN), (2, CLEAN))
    assert rows(tmp_path) == {
        'baseline-1': ('admitted', 1),
        'baseline-2': ('missing', 0),
        'candidate-1': ('invalid-transport', 1),
        'candidate-2': ('invalid-transport', 1),
    }


def test_existing_collision_blocks_new_repair_dispatch(tmp_path, campaign):
    run, replies = campaign
    replies.append((1, CLEAN))
    dispatch.probe(tmp_path, DATA, CONFIG)
    run((2, CLEAN), (3, FAILED), (4, FAILED), (5, CLEAN))
    replies.append((1, CLEAN))
    with pytest.raises(CaptureError):
        repair(tmp_path, 1)
    with pytest.raises(CaptureError):
        repair(tmp_path, 2)
    assert len(list((tmp_path / 'repairs').iterdir())) == 1


def test_missing_repair_cannot_release_a_session_or_reopen_a_claim(tmp_path, campaign):
    run, replies = campaign
    run((1, CLEAN), (2, FAILED), (3, FAILED), (4, CLEAN))
    replies.extend([(5, CLEAN), (5, CLEAN)])
    assert repair(tmp_path, 1).raw == CLEAN
    (first,) = (tmp_path / 'repairs').iterdir()
    with pytest.raises(CaptureError):
        repair(tmp_path, 2)
    first.rename(tmp_path / 'lost')
    for repeat in (2, 1):
        with pytest.raises(CaptureError):
            repair(tmp_path, repeat)
    assert not replies


def test_pending_claim_withholds_admission_without_hiding_the_roster(tmp_path, campaign, monkeypatch):
    from tools.whole_card_admission_slots import read_slots

    run, replies = campaign
    request = CodexAuthor.request

    def interrupt(self, prompt, *, schema):
        if not replies:
            raise KeyboardInterrupt
        return request(self, prompt, schema=schema)

    monkeypatch.setattr(CodexAuthor, 'request', interrupt)
    with pytest.raises(KeyboardInterrupt):
        run((1, CLEAN))
    before = (tmp_path / 'capture.db').read_bytes()
    assert rows(tmp_path) == {
        'baseline-1': ('unverified-session', 1),
        'candidate-1': ('interrupted', 1),
        'candidate-2': ('missing', 0),
        'baseline-2': ('missing', 0),
    }
    sealed = read_slots(tmp_path, CARDS, CONFIG, arm='baseline')['baseline-1', 'a']
    assert sealed.history[0].raw == CLEAN and sealed.delivery is None
    with pytest.raises(CaptureError, match='pending'):
        run()
    assert (tmp_path / 'capture.db').read_bytes() == before
