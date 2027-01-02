"""A self-copy has an independent holder and can use an identified last face."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, SPIRIT, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical self-copy relationship')
LAND = 'land-enters-battlefield'
CREATE = 'token-created'


@pytest.fixture
def swarm():
    clause = "If you control six or more lands, create a token that's a copy of this creature instead."
    text = 'Whenever a land you control enters, create a 1/1 green Insect creature token. ' + clause
    source = card('Scute Swarm', 'Creature — Insect', text)
    insect = dict(SPIRIT, type_line='Creature — Insect', colors=['G'])
    ordinary = effect(
        MAKE,
        subject=dict(OBJ, token=True, controller='you'),
        definition='insect',
        result_id='insect',
        quantity=1,
        optional=False,
    )
    copied = dict(ordinary, definition=None, rule='copy', result_id='child')
    link = effect(event='creature-copied', original=ref('self'), copy=ref('child'))
    guard = {'condition': 'event.lands_controlled >= 6', 'fragment': '', 'slot': 'object', 'snapshot': 'resolution'}
    change = effect(
        guards=[guard],
        replace={
            'kind': 'local',
            'pending': ref('insect', 'action'),
            'displaced': 'result',
            'outcome': 'child',
            'optional': False,
            'clause': clause,
        },
    )
    action = dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        participants=[],
        triggers=[trigger(LAND, fragment='t:land')],
        effects=[ordinary, copied, link, change],
    )
    doc = packet(action, tokens=[{'definition': 'insect', 'token': insect}])
    graph = deck((source, doc), (card('Forest', 'Basic Land — Forest'), packet()))
    (copy,) = [t for t in graph.tokens if t.original == 0]
    (maker,) = [e for e in graph.abilities if e.key == copy.maker]
    return graph, maker


def test_copy_listens_on_its_own_holder_without_expanding_an_unbounded_family(swarm):
    from pipeline.transforms.strategy.token_derivation import copy_listeners

    graph, maker = swarm
    land = Observation(LAND, {'object': '1', 'actor': 'you'}, {'1': graph.cards[1]})
    for token in graph.tokens:
        edge = next(e for e in graph.abilities if e.key == token.maker)
        facts = {
            'object': 'child',
            'actor': 'you',
            'source': '0',
            'token': True,
            'lands_controlled': 6 if token.original == 0 else 5,
        }
        objects = {'child': graph.cards[0] if token.original == 0 else token.subject()}
        receipt = graph.replace_pending(edge, Observation(CREATE, facts, objects, trigger=land), ()).observed
        assert receipt
        view = copy_listeners(graph, token.maker, receipt)
        gate = Selector(0, CREATE, holder=token.maker, trigger=LAND)
        path = observe(view, Selector(1, LAND), gate, participant=1)
        path.verify()
        assert bool(path.witnesses) is (token.maker == maker.key)
        assert len(graph.select(Selector(0, CREATE))) == 2
        if token.maker == maker.key:
            missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not maker))
            assert not copy_listeners(missing, maker.key, receipt).select(gate)
            assert not copy_listeners(graph, maker.key).select(gate)
            for bad in (
                replace(receipt, producer_key=None),
                replace(receipt, objects={}),
                replace(receipt, completed=False),
                replace(receipt, trigger=None),
                replace(receipt, trigger=replace(land, facts=land.facts | {'actor': 'opponent'})),
                replace(receipt, resolution={'0': graph.cards[1]}),
            ):
                assert not copy_listeners(graph, maker.key, bad).select(gate)


def test_departed_self_copy_uses_only_the_same_templates_last_face(swarm):
    from pipeline.transforms.strategy.entrant_copy import CopyObservation, Resolution
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.token_derivation import copy_listeners

    graph, maker = swarm
    land = Observation(LAND, {'object': '1', 'actor': 'you'}, {'1': graph.cards[1], '0': graph.cards[0]})
    druid = {
        'name': 'Devoted Druid',
        'type_line': 'Creature — Elf Druid',
        'power': '0',
        'toughness': '2',
        'oracle_text': '{T}: Add {G}.\nPut a -1/-1 counter on this creature: Untap this creature.',
        'mana_cost': '{1}{G}',
        'keywords': [],
    }
    source = Member('0', 'object', 0, zone='battlefield', resolution=graph.cards[0])
    template = replace(source, resolution=druid)
    use = Resolution(maker, land, source, None, None, None, template, 'child', True)
    facts = {'object': 'child', 'actor': 'you', 'source': '0', 'lands_controlled': 6, 'token': True}
    pending = CopyObservation(CREATE, facts, {'child': druid, '0': druid}, resolution={}, trigger=land, use=use)
    assert graph.bind_pending(maker, pending)[0] is True
    receipt = graph.replace_pending(maker, pending, ()).observed
    assert receipt
    assert not copy_listeners(graph, maker.key, receipt).select(Selector(0, CREATE, holder=maker.key))
    assert graph.bind_pending(maker, replace(pending, objects={'child': graph.cards[0], '0': druid}))[0] is False
    crossed = replace(use, template=replace(template, identity='other'))
    assert graph.bind_pending(maker, replace(pending, use=crossed))[0] is False
    assert graph.bind_pending(maker, replace(pending, use=replace(use, template=None)))[0] is None

    for change in ({'oracle_text': graph.cards[0]['oracle_text']}, {'mana_cost': '{8}'}, {'keywords': ['Landfall']}):
        wrong = replace(pending, objects={'0': druid, 'child': druid | change})
        assert graph.bind_pending(maker, wrong)[0] is False
        assert graph.replace_pending(maker, wrong, ()).observed is None
    partial = replace(template, resolution={'type_line': druid['type_line']})
    unknown = replace(pending, use=replace(use, template=partial), objects={'child': druid})
    assert graph.bind_pending(maker, unknown)[0] is None
