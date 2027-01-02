"""A trigger can identify one recipient without selecting every result of the ability."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    BASE,
    HASTE,
    RESULT,
    TRIGGER,
    archived_packet,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ENTRY = 'permanent-enters-battlefield'
CREATURE = 'creature-enters-battlefield'
COUNTER = 'counter-placed'
GRANT = 'ability-granted'
ALLY = card('Sokka, Tenacious Tactician', 'Legendary Creature — Human Warrior Ally')
NONALLY = card('Aftermath Analyst', 'Creature — Elf Detective')
PUT = dict(RESULT, event=COUNTER, subject=ref('trigger'), optional=False, counter_kind='+1/+1', quantity=1, placer=None)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def check(graph, edge, proposal, expected):
    valid, bound = graph.bind_pending(edge, proposal)
    outcome = graph.replace_pending(edge, proposal, ())
    assert (valid, outcome.permitted, outcome.status) == (
        expected,
        expected,
        {True: 'unchanged', False: 'rejected', None: 'unknown'}[expected],
    ), (proposal.facts, proposal.trigger and proposal.trigger.facts)
    if expected:
        assert outcome.observed and outcome.observed.trigger is proposal.trigger
        assert bound.facts['object'] == outcome.observed.facts['object'] == proposal.facts['object']
    else:
        assert outcome.observed is None


@pytest.fixture
def protestors():
    source = card(
        'Wartime Protestors',
        'Creature — Human Rebel Ally',
        'Haste\nWhenever another Ally you control enters, put a +1/+1 counter on that creature '
        'and it gains haste until end of turn.',
    )
    haste = dict(BASE, keyword=KeywordUse(name='haste', clause='Haste').model_dump())
    grant = dict(HASTE, subject=ref('trigger'), conditions=['until end of turn'], optional=False)
    other = trigger(ENTRY, subject='other', fragment='t:ally')
    action = dict(TRIGGER, line=2, triggers=[other], effects=[PUT, grant])
    graph = deck((source, archived_packet(action, keywords=[haste])))
    assert not graph.gaps
    return graph


@pytest.mark.parametrize('event', [COUNTER, GRANT])
def test_both_protestors_results_require_the_same_qualifying_entrant(protestors, event):
    graph = protestors
    (edge,) = graph.select(Selector(0, event, line=2))
    objects = {'a': ALLY, 'b': ALLY, '0': graph.cards[0]}
    facts = {'object': 'a', 'actor': 'you', 'object_controller': 'you'}
    entry = Observation(ENTRY, facts, objects, action=edge.source_id)
    detail = {'quantity': 1, 'counter_kind': '+1/+1'} if event == COUNTER else {'granted_keyword': 'haste'}
    offer = Observation(event, dict(facts, origin='battlefield', source='0', **detail), objects, trigger=entry)
    for incoming, recipient, expected in [
        (entry, 'a', True),
        (entry, 'b', False),
        (entry, None, None),
        (entry, 'player', None),
        (replace(entry, facts=dict(facts, object='player')), 'a', None),
        (replace(entry, facts=dict(facts, object=None)), 'a', None),
        (replace(entry, facts=dict(facts, object='0')), '0', False),
        (replace(entry, facts=dict(facts, actor='opponent', object_controller='opponent')), 'a', False),
        (replace(entry, facts=dict(facts, object_controller='opponent')), 'a', False),
        (replace(entry, facts=dict(facts, actor=None)), 'a', None),
        (replace(entry, objects={'a': NONALLY, 'b': ALLY}), 'a', False),
        (replace(entry, event='permanent-dies'), 'a', False),
        (replace(entry, action=edge.source_id._replace(position=1)), 'a', False),
        (replace(entry, objects={}), 'a', None),
        (replace(entry, objects={}), 'b', False),
        (None, 'a', None),
        (replace(entry, event=CREATURE, facts=dict(facts, object='b', token=True)), 'b', True),
        (entry, 'a', True),
    ]:
        check(graph, edge, replace(offer, facts=dict(offer.facts, object=recipient), trigger=incoming), expected)
    wrong = {'quantity': 2} if event == COUNTER else {'source': 'b'}
    check(graph, edge, replace(offer, facts=offer.facts | wrong), False)


def test_ranger_uses_the_entrant_and_itself_for_separate_placements():
    source = card(
        'Juniper Order Ranger',
        'Creature — Human Knight Ranger',
        'Whenever another creature you control enters, put a +1/+1 counter on that creature '
        'and a +1/+1 counter on this creature.',
    )
    effects = [dict(PUT, subject=ref('trigger', 'subject')), dict(PUT, subject=ref('self'))]
    action = dict(TRIGGER, triggers=[trigger(CREATURE, subject='other')], effects=effects)
    ghoul = card('Diregraf Ghoul', 'Creature — Zombie', 'This creature enters tapped.')
    enter = dict(RESULT, event=CREATURE, subject=ref('self'), optional=False, tapped=True)
    tapped = dict(ACTION, kind='static', modifies=None, effects=[enter])
    graph = deck((source, archived_packet(action)), (ghoul, archived_packet(tapped)))
    assert not graph.gaps
    entrant, ranger = graph.select(Selector(0, COUNTER))
    assert entrant.source_id == ranger.source_id
    (arrival,) = graph.select(Selector(1, CREATURE))
    objects = {'0': source, '1': ghoul, 'b': ghoul}
    entry = Observation(CREATURE, {'object': '1', 'actor': 'you'}, objects)
    receipt = graph.replace_pending(arrival, entry, ()).observed
    assert receipt and receipt.completed and receipt.action == arrival.source_id
    for recipient in ('1', '0', 'b', '1'):
        offer = Observation(COUNTER, {'object': recipient, 'actor': 'you'}, objects, trigger=receipt)
        check(graph, ranger, offer, recipient == '0')
        check(graph, entrant, offer, recipient == '1')


def test_aether_flash_hits_the_entrant_and_keeps_a_separate_dealer():
    source = card('Aether Flash', 'Enchantment', 'Whenever a creature enters, this enchantment deals 2 damage to it.')
    hit = dict(RESULT, event='damage-dealt', recipient=ref('trigger'), source=ref('self'), amount=2, optional=False)
    action = dict(TRIGGER, triggers=[trigger(CREATURE, actor='either')], effects=[hit])
    graph = deck((source, archived_packet(action)))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    objects = {'0': source, 'a': ALLY, 'b': ALLY}
    entry = Observation(CREATURE, {'object': 'a', 'actor': 'you'}, objects, action=edge.source_id)
    facts = {
        'actor': 'you',
        'dealer_controller': 'you',
        'victim_type': 'creature',
        'object_controller': 'you',
        'amount': 2,
        'combat': False,
        'origin': 'battlefield',
    }
    for recipient, dealer, expected in [('a', '0', True), ('b', '0', False), ('a', 'b', False), ('a', '0', True)]:
        offer = Observation('damage-dealt', dict(facts, object=recipient, dealer=dealer), objects, trigger=entry)
        check(graph, edge, offer, expected)
