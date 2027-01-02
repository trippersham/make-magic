"""A proposed return must agree with the selected cards and the printed entry state."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, sacrifice

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
RETURN = 'recursion-from-graveyard'


@pytest.fixture
def proposal():
    source = card(
        'Victimize',
        'Sorcery',
        'Choose two target creature cards in your graveyard. Sacrifice a creature. '
        'If you do, return the chosen cards to the battlefield tapped.',
        mana_cost='{2}{B}',
    )
    target = dict(
        OBJ,
        fragment='t:creature',
        controller='either',
        zone='graveyard',
        token=False,
        guards=[authored_guard('event.object_owner == event.actor')],
    )
    chosen = named(targeting=True, eligible=target, count={'kind': 'exact', 'amount': 2})
    result = effect(
        event=RETURN,
        subject=ref('chosen'),
        destination='battlefield',
        entry_controller='you',
        tapped=True,
        optional=False,
        conditions=['If you do'],
        payment='sacrifice',
    )
    price = {'id': 'sacrifice', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[sacrifice()])}
    action = dict(spell([chosen], result), payments=[price])
    graph = deck((source, accept(action)), (card('Grizzly Bears', 'Creature — Bear'), packet()))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, RETURN))
    # Different occurrences can share every printed characteristic.
    pair = tuple(Member(i, 'object', 1, owner='Ada', zone='graveyard', token=False) for i in ('a', 'b'))
    proof = ParticipantEvidence(edge, {'chosen': pair}, {}, 'Ada')
    facts = {
        'actor': 'you',
        'object': 'a',
        'object_owner': 'you',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
    }
    cards: dict[str, dict] = dict.fromkeys(('a', 'b', 'other'), graph.cards[1])
    return graph, edge, Observation(RETURN, facts, cards, resolution=cards, participants=proof)


def test_missing_graveyard_identity_does_not_match_an_absent_stack_identity(proposal):
    graph, edge, move = proposal
    a, b = move.participants.assignments['chosen']
    for identity, expected in [('b', True), (edge.object_id, False), (None, None), ('b', True)]:
        pair = {'chosen': (a, replace(b, identity=identity))}
        assert graph.participants(edge, pair, actor='Ada').possible is expected


def test_only_the_proposed_member_needs_to_remain_eligible(proposal):
    graph, edge, move = proposal
    proof = move.participants
    a, b = proof.assignments['chosen']

    def check(obj, expected, **changes):
        pending = replace(move, facts=dict(move.facts, object=obj), **changes)
        assert graph.bind_pending(edge, pending)[0] is expected
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)

    check('a', True)
    check('b', True)
    check('other', False)
    check('a', False, participants=replace(proof, edge=replace(edge)))
    check('a', False, participants=replace(proof, assignments={'chosen': (a, a)}))
    check('a', None, participants=replace(proof, assignments={}))
    check('a', None, participants=replace(proof, assignments={'chosen': (a, replace(b, owner=None))}))
    check('other', None, participants=replace(proof, assignments={'chosen': (a, replace(b, identity=None))}))
    check('a', False, participants=replace(proof, assignments={'chosen': (a, replace(b, owner='Ben'))}))
    check('a', True, participants=None)
    changed = dict(move.resolution, a={'type_line': 'Land'})
    check('a', False, resolution=changed)
    check('b', True, resolution=changed)
    check('a', None, resolution=None)
    check('a', True)


def test_return_cannot_override_printed_tapped_state(proposal):
    graph, edge, move = proposal
    for facts, expected in [({'tapped': True}, True), ({'tapped': False}, False), ({'tapped': 1}, None), ({}, True)]:
        pending = replace(move, facts=move.facts | facts)
        assert graph.bind_pending(edge, pending)[0] is expected
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is expected
        if expected:
            assert outcome.observed and outcome.observed.facts['tapped'] is True
        else:
            assert outcome.observed is None
    assert 'tapped' not in move.facts


def test_resolution_price_needs_one_surviving_target_from_the_original_pair(proposal):
    from pipeline.transforms.strategy.replacement_rules import payment_permission

    graph, edge, move = proposal
    creature = graph.cards[1]
    land = {'type_line': 'Land'}

    def available(a, b):
        current = replace(move, resolution={'a': a, 'b': b})
        return payment_permission(graph, edge, current, (), ())[0]

    assert available(creature, land) is True
    assert available(land, creature) is True
    assert available(land, land) is False
    assert available(land, {}) is None
    assert available({}, creature) is True
    assert available(creature, creature) is True
