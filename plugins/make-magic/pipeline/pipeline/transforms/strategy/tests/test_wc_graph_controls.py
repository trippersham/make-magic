"""Disjoint tests of one mechanical requirement must each be demonstrated."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_wc_judgment import fixture
from tools.whole_card_judgment import Calibration, Exercise, Obligation, Probe, score


@pytest.mark.parametrize(('expected', 'damage'), [(True, None), (False, None), (1, True), (True, 0), ('you', 1)])
def test_calibration_requires_a_concrete_comparable_counterexample(expected, damage):
    trial = Calibration(expected=expected, original=expected, changed=damage, restored=expected)
    assert not trial.matches(expected)


def _book():
    """A Desert entering under the right controller needs both type and controller controls."""
    _, book, index, receipts, packet = fixture()
    book.audit['q1'] = Obligation(source='one', test='Observe a Desert entering under your control.')
    packet['findings'] = {'q1': {'status': 'supported', 'detail': 'Reviewed the land and its controller.'}}
    packet['evidence']['q1'] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'review/q1'}
    runs = {}
    for aspect, positive, negative in [('type', 'desert', 'forest'), ('controller', 'mine', 'theirs')]:
        for base, key, value in [('p', positive, True), ('n', negative, False)]:
            probe = Probe(
                id=key,
                source='one',
                questions=['q1'],
                expect='compatible' if value else 'incompatible',
                witness=key,
                aspect=aspect,
                test='Exercise ' + aspect,
                control=None if value else positive,
                calibration=Calibration(expected=value, original=value, changed=not value, restored=value),
            )
            book.checks.append(probe)
            packet['observations']['observations'].append(
                dict(packet['observations']['observations'][base == 'n'], id=key, proof=key)
            )
            packet['evidence'][key] = dict(packet['evidence'][base], location='probe/' + key)
            runs[key] = Exercise(
                source='one', receipt=receipts['one'], witness=key, location='probe/' + key, observed=value
            )
    del book.checks[:2]
    del packet['observations']['observations'][:2]
    for base in ('p', 'n'):
        del packet['evidence'][base]
    return book, index, receipts, packet, runs


def test_each_named_aspect_requires_both_observations():
    book, index, receipts, packet, runs = _book()
    book.verify(index)

    def result():
        return score(book, 'graph', ['one'], receipts, packet, exercises=runs)

    assert result()['complete'] == ['one']
    for name in tuple(runs):
        old = runs.pop(name)
        assert result()['audit']['unverified'] == ['q1']
        assert not result()['complete']
        runs[name] = old
    assert result()['complete'] == ['one']


def test_an_unpaired_second_assertion_cannot_be_covered_by_a_working_first_one():
    book, index, *_ = _book()
    book.checks.pop()
    assert 'q1' not in book.controls()
    book.verify(index)


def test_an_exclusion_cannot_borrow_another_aspects_positive():
    book, index, *_ = _book()
    book.checks[-1].control = 'desert'
    with pytest.raises(ValueError, match='positive control'):
        book.verify(index)


def test_repeated_aspects_and_blank_labels_are_rejected():
    book, index, *_ = _book()
    book.checks[-2].aspect = 'type'
    with pytest.raises(ValueError, match='repeated'):
        book.verify(index)
    with pytest.raises(ValidationError):
        Probe.model_validate({**book.checks[-2].model_dump(), 'aspect': ' '})


@pytest.mark.parametrize(
    ('actual', 'outcome'),
    [
        ([True, False, None, True], 'pass'),
        ([True, True, None, True], 'wrong'),
        ([False, False, None, False], 'wrong'),
        ([None, False, None, None], 'unknown'),
        ([None, True, None, None], 'wrong'),
        ([True, None, None, True], 'unknown'),
        ([True, False, False, True], 'wrong'),
        ([1, False, None, 1], 'type'),
        ([True, False, None, False], 'unstable'),
        ([True, False], 'setup'),
    ],
)
def test_graph_decision_and_test_coverage_are_distinct(actual, outcome):
    from tools.whole_card_judgment import check_contrast

    # Own Desert, opposing Desert, unknown controller and original again.
    assert check_contrast([True, False, None, True], actual) == outcome


def test_bad_controls_never_prove_the_right_behavior():
    from tools.whole_card_judgment import check_contrast

    with pytest.raises(ValueError):
        check_contrast([True, True, True], [True, True, True])
    with pytest.raises(ValueError):
        check_contrast([True, False, False], [True, False, False])
    assert check_contrast([2, 1, 2], [2, 1, 2]) == 'pass'
    assert check_contrast([2, 1, 2], [2, 2, 2]) == 'wrong'


@pytest.mark.skipif(not CANONICAL, reason='Uses the canonical direct author')
def test_same_land_type_cannot_mask_a_changed_controller():
    """Run independent changes against the same real land listener and sibling permission."""
    import json

    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_wc_land import PLAY, deck, hazezon
    from tools.whole_card_judgment import check_contrast

    source, doc = hazezon()

    def observe(**changes):
        payload = doc.model_dump(by_alias=True, mode='json')
        payload['abilities'][1]['triggers'][0]['match'].update(changes)
        g = deck((source, type(doc).model_validate_json(json.dumps(payload))))
        assert not g.gaps
        assert len(g.discover_regulations(PLAY)) == 1
        (maker,) = g.select(Selector(0, 'token-created'))
        trigger = maker.trigger
        assert trigger is not None

        def response(actor, land='Land — Desert'):
            obs = Observation(
                'land-enters-battlefield',
                {'object': 'land', 'actor': actor, 'object_controller': actor},
                {'land': {'type_line': land}},
            )
            return obs.check(trigger, holder=maker.object_id)

        return [response('you'), response('opponent'), response(None), response('you')], response(
            'you', 'Basic Land — Forest'
        )

    wanted = [True, False, None, True]
    before, forest = observe()
    assert check_contrast(wanted, before) == 'pass' and forest is False
    switched, _ = observe(actor='opponent')
    assert check_contrast(wanted, switched) == 'wrong' and switched == [False, True, None, False]
    all_lands, forest = observe(fragment='')
    assert check_contrast(wanted, all_lands) == 'pass' and forest is True
    restored, forest = observe()
    assert check_contrast(wanted, restored) == 'pass' and forest is False


@pytest.mark.parametrize(
    ('candidate', 'lost'),
    [
        ([True, True, False, True], ()),
        ([True, False, False, True], ()),
        ([False, True, False, False], (0,)),
        ([None, True, False, None], (0,)),
        ([True, False, None, True], (2,)),
        ([False, False, None, False], (0, 2)),
    ],
)
def test_an_already_failing_contrast_retains_every_matching_answer(candidate, lost):
    """A repaired exclusion cannot offset a lost positive or boundary decision."""
    from tools.whole_card_judgment import lost_answers

    expected = [True, False, False, True]
    original = [True, True, False, True]
    assert lost_answers(expected, original, candidate) == lost


def test_a_recorded_unknown_is_distinct_from_a_denial():
    from tools.whole_card_judgment import lost_answers

    expected = [2, 1, None, 2]
    assert lost_answers(expected, expected, [2, 1, 0, 2]) == (2,)
    assert lost_answers(expected, [2, 2, None, 2], expected) == ()
    for invalid in ([2, 1, 2], [2, True, None, 2], [2, 1, None, 1]):
        with pytest.raises(ValueError):
            lost_answers(expected, expected, invalid)


def test_unknown_cannot_be_the_contrast_for_a_positive():
    from tools.whole_card_judgment import check_contrast

    with pytest.raises(ValueError, match='different proposals'):
        check_contrast([True, None, True], [True, None, True])


@pytest.mark.parametrize(('key', 'column'), [('forest', 'failed_exclusions'), ('desert', 'missed')])
def test_a_contradictory_exercise_is_not_a_missing_exercise(key, column):
    book, index, receipts, packet, runs = _book()
    book.verify(index)
    run = runs[key]
    run.observed = not run.observed
    wrong = score(book, 'graph', ['one'], receipts, packet, exercises=runs)
    assert wrong[column] == [key]
    assert wrong['contradicted_probes'] == [key]
    assert key not in wrong['blocked'] and not wrong['complete']
    if key == 'desert':
        assert 'forest' in wrong['withheld_exclusions']
    else:
        assert 'forest' in wrong['false_positives']
    run.observed = None
    missing = score(book, 'graph', ['one'], receipts, packet, exercises=runs)
    assert key in missing['unverified_probes'] and not missing[column]


def test_a_boolean_measurement_has_the_polarity_of_its_question():
    book, index, receipts, packet, runs = _book()
    book.checks[-1].calibration = Calibration(expected=True, original=True, changed=False, restored=True)
    runs['theirs'].observed = True
    with pytest.raises(ValueError, match='polarity'):
        book.verify(index)
    with pytest.raises(ValueError, match='polarity'):
        score(book, 'graph', ['one'], receipts, packet, exercises=runs)
