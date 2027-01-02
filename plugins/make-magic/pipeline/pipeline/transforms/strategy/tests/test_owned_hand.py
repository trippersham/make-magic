"""An opening hand supplies ownership only for the cards left after this entry."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_windows as windows
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_pregame_selection import FACTS, compile_setup, setup_action

OWNER = 'event.object_owner == event.actor'
GUARD = {'fragment': '', 'slot': 'object', 'snapshot': 'resolution', 'condition': OWNER}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def owned(condition=OWNER, *, exclude=False):
    action = setup_action()
    slot = action['targets'][0]
    slot['distinct_from'] = ['self'] if exclude else []
    slot['eligible'].update(controller='either', snapshot='resolution', guards=[dict(GUARD, condition=condition)])
    return action


@pytest.mark.parametrize('exclude', [True, False])
@pytest.mark.parametrize(
    'condition', [OWNER, 'event.actor == event.object_owner', '!(event.object_owner != event.actor)']
)
def test_owned_selection_keeps_the_guard_and_the_actual_remaining_hand(condition, exclude):
    action = owned(condition, exclude=exclude)
    graph = compile_setup(action)
    assert not graph.gaps
    (bound,) = graph.provisions
    (arrival,) = graph.select(Selector(0, 'artifact-enters'))
    (exile,) = graph.select(Selector(0, 'card-exiled', origin='hand'))
    assert graph.dependency_roles(exile) == {'after': (arrival,)}
    assert bound.declaration.model_dump()['targets'] == action['targets']
    assert exile.output and exile.output.actor == 'either' and exile.output.guards[0].condition == condition

    def check(want, selected=('second',), **changes):
        facts = replace(FACTS, selected=selected, **{'entered': arrival, **changes})
        assert windows.query(graph, bound, pregame=facts).selection_possible is want

    check(True)
    check(False, ('first',))
    check(False, ('other',))
    check(None, ('other',), hand_complete=False)
    check(True, hand_complete=False)
    check(False, ())
    check(False, ('second', 'third'))
    check(True, (), opening_hand=('first',))
    check(None, (), opening_hand=('first',), hand_complete=False)
    check(False, starting_player='a')
    check(None, player=None)
    check(None, entered=None)
    check(False, entered=replace(arrival))
    # A hand occurrence can have the same spelling as the printed position.
    check(True, ('0',), opening_hand=('first', '0'))


def test_hand_membership_requires_owner_evidence_even_when_controller_matches():
    graph = compile_setup(owned())
    (exile,) = graph.select(Selector(0, 'card-exiled'))

    def eligible(owner, controller):
        member = Member('second', 'object', owner=owner, controller=controller, zone='hand', token=False)
        return graph.participants(
            exile, {'other_card': (member,)}, actor='a', pools={'other_card': CandidatePool((member,), True)}
        ).possible

    assert eligible('a', None) is True
    assert eligible('a', 'b') is True
    assert eligible('b', 'a') is False
    assert eligible(None, 'a') is None


@pytest.mark.parametrize(
    'change',
    [
        {'guards': []},
        {'guards': [GUARD, GUARD]},
        {'guards': [dict(GUARD, condition='event.object_controller == event.actor')]},
        {'guards': [dict(GUARD, condition='event.object_owner != event.actor')]},
        {'guards': [dict(GUARD, condition=f'{OWNER} && event.token')]},
        {'guards': [dict(GUARD, condition=f'{OWNER} || event.token')]},
        {'guards': [dict(GUARD, slot='source')]},
        {'guards': [dict(GUARD, fragment='t:land')]},
        {'guards': [dict(GUARD, snapshot='objects')]},
        {'snapshot': 'objects'},
        {'controller': 'opponent'},
        {'controller': 'you'},
        {'zone': 'library'},
        {'destination': 'graveyard'},
        {'token': True},
        {'fragment': 't:land'},
    ],
)
def test_owned_hand_cannot_discard_an_additional_or_different_constraint(change):
    action = owned()
    action['targets'][0]['eligible'].update(change)
    graph = compile_setup(action)
    assert graph.gaps and not graph.provisions


@pytest.mark.parametrize(
    'change',
    [
        {'distinct_from': ['self', 'self']},
        {'group_by': 'owner'},
        {'mode': 'other'},
        {'count': {'kind': 'up-to', 'amount': 1}},
    ],
)
def test_owned_hand_cannot_borrow_a_different_selection_scope(change):
    action = owned()
    action['targets'][0].update(change)
    graph = compile_setup(action)
    assert graph.gaps and not graph.provisions
