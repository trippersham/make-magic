"""Explicit resolution choices and the controllers of linked delayed sacrifices."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_aura_links import build, cleanup, entry
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical result bindings')
RETURN = 'recursion-from-graveyard'
SAC = 'permanent-sacrificed'


def test_resolution_election_belongs_to_the_selected_instruction():
    text = 'You may return target creature card from a graveyard to the battlefield.'
    source = card('Recall', 'Sorcery', text)
    target = named(targeting=True, eligible=dict(OBJ, zone='graveyard', fragment='t:creature', token=False))
    move = effect(
        event=RETURN,
        subject=ref('chosen'),
        destination='battlefield',
        tapped=None,
        entry_controller='you',
        optional=True,
        conditions=[text[:-1]],
    )
    graph = deck((source, packet(spell([target], move))), (card('Cub', 'Creature'), packet()))
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, RETURN))
    body = Member('cub', 'object', 1, owner='you', zone='graveyard', token=False)
    proof = ParticipantEvidence(edge, {'chosen': (body,)}, {}, 'you')
    rows = {'cub': graph.cards[1], 'other': graph.cards[1]}
    facts = {
        'actor': 'you',
        'object': 'cub',
        'object_owner': 'you',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
    }
    for identity, decision, who, permitted in [
        ('cast-a', 'accept', 'cub', True),
        ('cast-a', 'decline', 'cub', False),
        ('cast-a', None, 'cub', None),
        (None, 'accept', 'cub', None),
        ('cast-b', 'accept', 'other', False),
        ('cast-b', 'accept', 'cub', True),
    ]:
        claim = dict(facts, choice=decision, stack_identity=identity, object=who)
        pending = Observation(RETURN, claim, rows, rows, participants=proof, producer_key=edge.key)
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is permitted
        assert (outcome.observed is not None) is (permitted is True)
        assert graph.participants(edge, proof.assignments, actor='you', stack_identity=identity).possible is True


@pytest.mark.parametrize('starts_as_aura', [True, False])
def test_delayed_sacrifice_controller_is_independent_of_the_sacrificing_player(starts_as_aura):
    graph = build(*entry(starts_as_aura))
    (move,) = graph.select(Selector(0, RETURN))
    (delay,) = graph.select(Selector(0, SAC))
    rows = {'0': graph.cards[0], 'body': {'type_line': 'Creature'}}
    incoming = Observation('permanent-enters-battlefield', {'object': '0', 'actor': 'you', 'origin': 'stack'}, rows)
    facts = {
        'actor': 'you',
        'object': 'body',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
        'attached_to': 'body',
        'object_owner': 'you',
    }
    returned = graph.replace_pending(move, Observation(RETURN, facts, rows, rows, trigger=incoming), ())
    assert returned.observed
    left = Observation(
        'permanent-leaves-battlefield',
        {'object': '0', 'actor': 'opponent', 'origin': 'battlefield'},
        rows,
        trigger=returned.observed,
    )
    current = {'actor': 'opponent', 'object': 'body', 'origin': 'battlefield', 'object_controller': 'opponent'}
    for controller, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        pending = Observation(SAC, dict(current, source_controller=controller), rows, rows, trigger=left)
        assert graph.bind_pending(delay, pending)[0] is expected
        assert graph.bind_pending(delay, replace(pending, trigger=replace(left, trigger=None)))[0] is None
        assert graph.bind_pending(delay, replace(pending, facts=dict(pending.facts, actor='you')))[0] is False

    # A source changing hands does not transfer control of a resolving ability.
    # Named controllers need their own evidence even with a known relative side.
    for seat in ('A', 'B'):
        proposal = Observation(RETURN, dict(facts, source_controller=seat), rows, rows, trigger=incoming)
        receipt = graph.replace_pending(move, proposal, ()).observed
        assert receipt
        pending = Observation(
            SAC, dict(current, source_controller='A'), rows, rows, trigger=replace(left, trigger=receipt)
        )
        assert graph.bind_pending(delay, pending)[0] is (seat == 'A')
        foreign = replace(receipt, producer_key=delay.key)
        assert graph.bind_pending(delay, replace(pending, trigger=replace(left, trigger=foreign)))[0] is False


def test_cleanup_binding_retains_cast_identity_and_controller():
    graph = build(*cleanup())
    (delay,) = graph.select(Selector(0, SAC))
    rows = {'0': graph.cards[0]}
    receipt = CastPaymentTotal('spell-a', '0', 'A', 3)
    facts = {
        'object': '0',
        'actor': 'opponent',
        'object_controller': 'opponent',
        'origin': 'battlefield',
        'cast_id': 'spell-a',
    }
    for controller, expected in [('A', True), ('B', False), (None, None), ('A', True)]:
        pending = Observation(SAC, dict(facts, source_controller=controller), rows, rows, cast_payment=receipt)
        assert graph.bind_pending(delay, pending)[0] is expected
        assert graph.bind_pending(delay, replace(pending, cast_payment=replace(receipt, cast_id='other')))[0] is False
        assert graph.bind_pending(delay, replace(pending, cast_payment=replace(receipt, spell='other')))[0] is False
        assert graph.bind_pending(delay, replace(pending, cast_payment=None))[0] is None
    for seat in ('A', 'B'):
        claim = Observation(
            SAC, dict(facts, source_controller='B'), rows, rows, cast_payment=replace(receipt, caster=seat)
        )
        assert graph.bind_pending(delay, claim)[0] is (seat == 'B')
