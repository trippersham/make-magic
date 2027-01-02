"""A successful optional move changes which occurrences the player can choose."""

from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import provision_windows as windows
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, OBJ, RESULT, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_windows import pregame_doc
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

OFFER = 'you may begin the game with this artifact on the battlefield'
FACTS = windows.PregameFacts(0, 'first', 'a', ('first', 'second', 'third'), 'b', True, False)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def setup_action() -> dict:
    rule = dict(pregame_doc(), entry=ref('arrive', 'action'), consequence=ref('remove', 'action'))
    hand = named(
        'other_card',
        eligible=dict(OBJ, zone='hand', controller='you', destination='exile', token=False),
        count={'kind': 'if-possible', 'amount': 1},
    )
    enter = dict(
        RESULT,
        event='artifact-enters',
        subject=ref('self'),
        result_id='arrive',
        tapped=None,
        optional=True,
        conditions=[OFFER],
    )
    exile = dict(
        RESULT,
        event='card-exiled',
        subject=ref('other_card'),
        result_id='remove',
        optional=False,
        after=[ref('arrive', 'action')],
        conditions=['If you do'],
    )
    return dict(
        ACTION, kind='static', modifies=None, targets=[hand], effects=[enter, exile, dict(RESULT, provision=rule)]
    )


def compile_setup(action, quantity='a card'):
    text = f'{pregame_doc()["clause"]}, {OFFER}. If you do, exile {quantity} from your hand.'
    return deck((card('Gate', 'Artifact', text), packet(action)), (card('Parcel', 'Artifact'), packet()))


def test_pregame_entry_and_success_dependent_exile_are_separate():
    graph = compile_setup(setup_action())
    assert not graph.gaps, graph.gaps
    (entry,) = graph.select(Selector(0, 'artifact-enters', optional=True))
    (exile,) = graph.select(Selector(0, 'card-exiled', optional=False, origin='hand'))
    assert entry.optional_choice and not entry.after and not entry.payment_choice
    assert not exile.payment_choice and not exile.targets
    assert graph.dependency_roles(exile) == {'after': (entry,)}
    (bound,) = graph.provisions
    assert windows.query(graph, bound, pregame=FACTS).possible is True


def test_pregame_assignment_uses_only_the_remaining_hand():
    graph = compile_setup(setup_action())
    (bound,) = graph.provisions

    (arrival,) = graph.select(Selector(0, 'artifact-enters'))

    def check(selection, expected, **changes):
        facts = replace(FACTS, selected=selection, **{'entered': arrival, **changes})
        result = windows.query(graph, bound, pregame=facts)
        assert result.possible is True
        assert result.selection_possible is expected

    check(('third',), True)
    check(('first',), False)
    check(('unrelated',), False)
    check(('second', 'third'), False)
    check((), False)
    check(None, None)
    check(('second',), None, entered=None)
    check(('second',), False, entered=replace(arrival))
    check((), True, opening_hand=('first',))
    check(('first',), False, opening_hand=('first',))
    check((), None, opening_hand=('first',), hand_complete=False)
    check(('first',), False, hand_complete=False)
    check(('second',), True, hand_complete=False)
    check((), False, hand_complete=False)
    check(('unseen',), None, hand_complete=False)


@pytest.mark.parametrize(
    'change',
    [
        {'count': {'kind': 'up-to', 'amount': 1}},
        {'group_by': 'owner'},
        {'eligible': dict(OBJ, zone='hand', destination='exile', controller='opponent', token=False)},
        {'eligible': dict(OBJ, zone='graveyard', destination='exile', controller='you', token=False)},
        {'eligible': dict(OBJ, zone='hand', destination='library', controller='you', token=False)},
    ],
)
def test_pregame_cannot_substitute_an_unrelated_selection(change):
    action = setup_action()
    action['targets'][0].update(change)
    graph = compile_setup(action)
    assert graph.gaps and not graph.provisions
    assert graph.select(Selector(0, 'artifact-enters', optional=True))


def test_pregame_count_comes_from_the_named_instruction():
    action = setup_action()
    action['targets'][0]['count']['amount'] = 2
    graph = compile_setup(action, 'two cards')
    (bound,) = graph.provisions
    (arrival,) = graph.select(Selector(0, 'artifact-enters'))
    facts = replace(FACTS, entered=arrival, selected=('second',))
    assert windows.query(graph, bound, pregame=facts).selection_possible is False
    both = replace(facts, selected=('second', 'third'))
    assert windows.query(graph, bound, pregame=both).selection_possible is True
    short = replace(facts, opening_hand=('first', 'second'))
    assert windows.query(graph, bound, pregame=short).selection_possible is True
    partial = replace(short, hand_complete=False)
    assert windows.query(graph, bound, pregame=partial).selection_possible is None


def test_pregame_missing_rule_cannot_exempt_an_unlinked_offer():
    action = setup_action()
    action['effects'].pop()
    graph = compile_setup(action)
    assert graph.gaps and not graph.select(Selector(0, 'card-exiled'))
    assert graph.select(Selector(0, 'artifact-enters', optional=True))


def test_pregame_static_selection_contract_is_nonempty_and_never_targets():
    action = setup_action()
    schema = Draft202012Validator(ac.Extraction.model_json_schema())
    doc = packet(action)
    assert schema.is_valid(doc.model_dump(mode='json'))
    assert isinstance(doc.abilities[0], ac.StaticAbility)
    assert isinstance(doc.abilities[0], ac.Selecting)
    for targets in ([], [*action['targets'], named('extra', targeting=True)]):
        raw = doc.model_dump(mode='json')
        raw['abilities'][0]['targets'] = targets
        assert not schema.is_valid(raw)
        with pytest.raises(ValidationError):
            ac.Extraction.model_validate(raw)
