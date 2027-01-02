"""Use only the declared targets at announcement and the bound event at resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import regulations
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import ENTRY, authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell
from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import force

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct graph')


def test_cast_checks_the_offered_targets_and_priority_independently_of_price():
    slot = named('chosen', targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:creature'))
    result = effect(event='became-tapped', subject=ref('chosen'))
    graph = deck(
        (card('Frost', 'Instant', 'Tap target creature.', mana_cost='{U}') | {'cmc': 1}, packet(spell([slot], result))),
        (card('Bear', 'Creature'), packet()),
        (card('Insight', 'Instant', 'Draw a card.'), packet(spell([], effect(DRAW)))),
    )
    (draw,) = graph.select(Selector(2, 'draw-a-card'))
    (edge,) = graph.select(Selector(0, 'became-tapped'))
    action = regulations.Cast(
        kind='cast', subject='0', actor='A', origin='hand', origin_player='A', mana_value=1, permanent_spell=False
    )
    bear = Member('bear', 'object', 1, 'A', 'A', 'battlefield', False)

    def cost(group, seat='A', issuer=edge):
        proof = ParticipantEvidence(issuer, {} if group is None else {'chosen': group}, {}, seat)
        proposal = Observation(
            'spell-cast',
            {'object': '0', 'actor': 'you', 'caster': 'A', 'origin': 'hand', 'cast_id': 'cast'},
            {},
            participants=proof,
        )
        return assess(graph, action, (), proposal, ('U',), timing=True)

    assert cost((bear,)).permitted is True
    assert cost(()).paid is True
    assert cost(()).permitted is False
    assert cost(None).permitted is None
    for issuer in (draw, replace(draw, position=0)):
        foreign = cost(None, issuer=issuer)
        assert foreign.paid is True and foreign.route is False
    assert cost((replace(bear, zone='graveyard'),)).permitted is False
    assert cost((bear,), seat='B').permitted is False
    assert cost((bear,)).permitted is True


def test_ordinary_hand_permission_requires_priority():
    graph = deck((card('Shock', 'Instant', mana_cost='{R}') | {'cmc': 1}, packet()))
    for priority in (True, False, None, True):
        cast = regulations.Cast(
            kind='cast',
            subject='0',
            actor='A',
            origin='hand',
            origin_player='A',
            mana_value=1,
            permanent_spell=False,
            priority=priority,
        )
        assert regulations.resolve(graph, cast, (), ordinary=True, timing=True, subject_position=0) is priority


def test_activation_uses_its_own_stack_selection():
    graph = deck((SOURCE, packet(responding(DIRECTED))))
    ((edge, port),) = [(e, p) for e, p in graph.secondary if p.event == 'ability-activated']
    target = Member('bolt', 'spell', controller='B', zone='stack')

    def proposed(group, **changes):
        proof = ParticipantEvidence(edge, {} if group is None else {'selected': group}, {}, 'you')
        facts = {'object': '0', 'source': '0', 'actor': 'you', 'activation_id': 'acting', 'origin': 'battlefield'}
        obs = Observation(port.event, facts | changes, {'0': graph.cards[0]}, action=edge.source_id, participants=proof)
        return obs.check(port, holder='0', producer=True)

    assert proposed((target,)) is True
    assert proposed(()) is False
    assert proposed(None) is None
    assert proposed((target,), target_count=2) is False
    assert proposed((target,), target_count=1) is True
    assert proposed((target,), origin='graveyard') is False
    assert proposed((target,), origin=None) is None
    assert proposed((target,)) is True


def test_alternative_card_price_uses_the_supplied_caster():
    graph = deck(force())
    (fee,) = graph.payment_components

    def price(owner):
        facts = {
            'object': 'card',
            'actor': 'you',
            'source': '0',
            'amount': 1,
            'token': False,
            'origin': 'hand',
            'caster': 'A',
            'cast_id': 'cast',
            'object_owner': owner,
        }
        obs = Observation(
            'card-exiled',
            facts,
            {'card': {'colors': ['U', 'W'], 'type_line': 'Instant'}},
            action=fee.source_id,
            producer_key=fee.key,
        )
        return graph.replace_pending(fee, obs, ()).permitted

    assert [price(owner) for owner in ('A', 'B', None, 'you', 'opponent', 'A')] == [
        True,
        False,
        None,
        True,
        False,
        True,
    ]


def test_entry_result_rechecks_supplied_cause_on_the_same_holder():
    incoming = trigger(ENTRY, subject='other', guards=[authored_guard('event.source_ability != action.source_ability')])
    choice = named('chosen', targeting=False, eligible=dict(OBJ, zone='hand', controller='you'))
    place = effect(event=ENTRY, subject=ref('chosen'), tapped=None)
    action = dict(
        ACTION,
        kind='triggered',
        participants=[choice],
        created_by=None,
        missing_trigger=None,
        triggers=[incoming],
        effects=[place],
    )
    source = card(
        'Issuer',
        'Creature',
        "Whenever another permanent you control enters, if it wasn't put onto the battlefield with this ability, "
        'put a permanent card from your hand onto the battlefield.',
    )
    graph = deck((source, packet(action)), (card('Bear', 'Creature'), packet()))
    (edge,) = graph.select(Selector(0, ENTRY))
    assert edge.trigger
    other = next(a for a, p in graph.native if a.position == 1 and p.event == ENTRY)
    cards = {'1': graph.cards[1], '2': graph.cards[1]}
    for cause, expected in ((other.source_id, True), (edge.source_id, False), (None, None), (other.source_id, True)):
        entry = Observation(ENTRY, {'object': '1', 'actor': 'you'}, cards, cause=cause, action=edge.source_id)
        proposal = Observation(
            ENTRY,
            {
                'object': '2',
                'actor': 'you',
                'origin': 'hand',
                'destination': 'battlefield',
                'token': False,
                'object_owner': 'you',
            },
            cards,
            trigger=entry,
            action=edge.source_id,
        )
        assert entry.check(edge.trigger, holder='0') is expected
        assert graph.replace_pending(edge, proposal, ()).permitted is expected
