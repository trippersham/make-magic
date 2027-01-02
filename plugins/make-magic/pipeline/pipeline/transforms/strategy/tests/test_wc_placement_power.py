"""Power is read from the resolving holder, independently of the selected recipient."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.tests.test_wc_resolution_checks import TRIGGERED

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct bound values')
PLACEMENT = 'counter-placed'
BODY = card('Llanowar Elves', 'Creature — Elf Druid')
POWER = {'from': ref('self'), 'property': 'power'}


def build(*, combat, power=POWER):
    if combat:
        name = 'Maester Seymour'
        text = (
            'At the beginning of combat on your turn, put a number of +1/+1 counters equal to '
            "Maester Seymour's power on another target creature you control."
        )
        condition = {'step': 'beginning-of-combat', 'player': 'you'}
        requires = []
    else:
        name = 'Szarel, Genesis Shepherd'
        text = (
            'Whenever you sacrifice another nontoken permanent during your turn, put a number of '
            "+1/+1 counters equal to Szarel's power on up to one other target creature."
        )
        condition = trigger('permanent-sacrificed', subject='other', origin='battlefield', token=False)
        requires = [{'kind': 'own-turn', 'clause': 'during your turn', 'condition': 'event.own_turn'}]
    eligible = dict(OBJ, zone='battlefield', fragment='t:creature', controller='you' if combat else 'either')
    slot = named(eligible=eligible, targeting=True, count={'kind': 'exact' if combat else 'up-to', 'amount': 1})
    result = effect(event=PLACEMENT, subject=ref('chosen'), counter_kind='+1/+1', quantity=power, placer=None)
    action = dict(
        TRIGGERED,
        triggers=[condition],
        participants=[dict(slot, distinct_from=['self'])],
        effects=[result],
        requires=requires,
    )
    return deck((card(name, 'Legendary Creature', text), packet(action)), (BODY, packet()))


@pytest.mark.parametrize('combat', [True, False])
def test_placement_reads_the_resolution_power_of_this_holder(combat):
    graph = build(combat=combat)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, PLACEMENT))
    member = Member('elf', 'object', 1, controller='you', zone='battlefield')
    selection = ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'you')
    assert graph.participants(edge, selection.assignments, actor=selection.actor).possible
    key = edge.object_id
    facts = {'object': 'elf', 'actor': 'you', 'counter_kind': '+1/+1', 'origin': 'battlefield'}
    pending = Observation(
        PLACEMENT,
        facts,
        {key: {'power': 2}, 'elf': BODY},
        {key: {'power': 5}, 'elf': dict(BODY, power=1)},
        participants=selection,
    )
    valid, bound = graph.bind_pending(edge, pending)
    assert valid is True and bound.facts['amount'] == 5
    assert graph.bind_pending(edge, replace(pending, participants=None))[0] is None
    for claim in (1, 2, 4, 6):
        assert graph.bind_pending(edge, replace(pending, facts=dict(facts, amount=claim)))[0] is False
    assert graph.bind_pending(edge, replace(pending, facts=dict(facts, object=key)))[0] is False
    for power, expected in [(None, None), (False, None), ('2', None), (0, False), (-1, False)]:
        state = {'elf': BODY, 'other': {'power': 5}}
        if power is not None:
            state[key] = {'power': power}
        witness = replace(pending, resolution=state, facts=dict(facts, amount=5))
        assert graph.bind_pending(edge, witness)[0] is expected


def test_recipient_cannot_be_substituted_for_holder():
    graph = build(combat=True, power=dict(POWER, **{'from': ref('chosen')}))
    assert graph.gaps and not graph.select(Selector(0, PLACEMENT))
