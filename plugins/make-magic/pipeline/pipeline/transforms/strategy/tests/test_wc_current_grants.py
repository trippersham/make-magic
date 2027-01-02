"""A grant's current recipient and a prior placement require independent evidence."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import CLAUSE
from pipeline.transforms.strategy.tests.test_wc_inherited_recipient import POSITIVE, PRESENT, declarations, graph_for
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_token_grant_payments import issuer, maker


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.skipif(CANONICAL, reason='Historical declaration fixtures')
@pytest.mark.parametrize('condition', [None, PRESENT, POSITIVE])
def test_current_counter_cannot_be_replaced_by_a_placement(condition):
    graph = graph_for(declarations(condition, clause=CLAUSE))
    (loan,) = graph.traverse().inherited_activations
    from pipeline.transforms.strategy.card_rules import RequiredEvent

    (need,) = graph.requires(loan.grant)
    assert isinstance(need, RequiredEvent)
    previous = Observation('counter-placed', {'object': '3', 'counter_kind': '+1/+1', 'placer': 'opponent'}, {})
    assert need.compatible(previous, holder='3') is True

    def applies(**current):
        facts = dict(actor='you', object='3', origin='battlefield', **current)
        return graph.bind_pending(loan.grant, Observation('ability-granted', facts, {'3': graph.cards[3]}))[0]

    assert applies(counter_kind='+1/+1', counter_count=2, has_counter=True) is True
    assert applies(counter_kind='+1/+1', counter_count=0, has_counter=False) is False
    assert applies(counter_kind='+1/+1', counter_count=0, has_counter=True) is False
    assert applies(counter_kind='charge', counter_count=1, has_counter=True) is False
    assert applies() is None
    assert applies(counter_kind='+1/+1') is None
    assert applies(counter_kind='+1/+1', counter_count=1, has_counter=True) is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_continuous_token_grant_checks_the_grantor_controller():
    graph = deck(issuer('Druid', 'G'), maker('gold'))
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (token,) = graph.tokens
    for issuer_side, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        facts = {
            'actor': 'you',
            'object': 'gold',
            'origin': 'battlefield',
            'token': True,
            'source_controller': issuer_side,
            'object_controller': 'you',
        }
        check = Observation('ability-granted', facts, {'gold': token.subject()})
        assert graph.bind_pending(grant, check)[0] is expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_placer_is_the_acting_player_even_on_an_opposing_target():
    slot = named(targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield', controller='either'))
    mark = effect(event='counter-placed', subject=ref('chosen'), counter_kind='+1/+1', quantity=1, placer=None)
    graph = deck(
        (card('Battlegrowth', 'Instant', 'Put a +1/+1 counter on target creature.'), packet(spell([slot], mark))),
        (card('Bear', 'Creature'), packet()),
    )
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    victim = Member('1', 'object', 1, controller='opponent', zone='battlefield', token=False)
    choice = ParticipantEvidence(edge, {'chosen': (victim,)}, {}, 'you')
    for placer, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        facts = {
            'actor': 'opponent',
            'object': '1',
            'origin': 'battlefield',
            'object_controller': 'opponent',
            'placer': placer,
        }
        check = Observation('counter-placed', facts, {'1': graph.cards[1]}, participants=choice)
        assert graph.replace_pending(edge, check, []).permitted is expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_explicit_typeless_payment_face_is_distinct_from_missing_type():
    graph = deck(issuer('Druid', 'G'), maker('gold'))
    (tap,) = [p for p in graph.payment_components if p.granted_by]
    facts = {
        'actor': 'you',
        'object': tap.object_id,
        'origin': 'battlefield',
        'token': True,
        'tapped': False,
        'entered_this_turn': True,
    }
    for line, expected in [('', True), ('Creature', False), (None, None), ('unknown', None), ('', True)]:
        row = {'type_line': line, 'keywords': []}
        price = Observation('became-tapped', facts, {tap.object_id: row})
        assert graph.bind_pending(tap, price)[0] is expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_nonmana_tap_checks_explicit_priority():
    from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE

    draw = effect(event='draw-a-card', subject=ref('you'), quantity=1)
    scroll = card('Scroll', 'Artifact', '{T}: Draw a card.')
    graph = deck((scroll, packet(dict(ACTIVATE, participants=[], effects=[draw]))))
    (tap,) = graph.payment_components
    assert tap.is_mana_ability is False
    for priority, expected in [(True, True), (False, False), (None, None), (True, True)]:
        facts = {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'tapped': False, 'priority': priority}
        assert graph.bind_pending(tap, Observation('became-tapped', facts, {'0': scroll}))[0] is expected
