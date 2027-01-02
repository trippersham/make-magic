"""A turn restriction belongs to the action, independently of main phase and stack."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts, TurnUses
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, TOKEN, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_evidence import RETURN, TROLL
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate, sacrifice

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical action restrictions')

OWN = {'kind': 'own-turn', 'clause': 'Activate only during your turn.', 'condition': 'event.own_turn'}


def troll(*rules):
    """Feasting Troll King can return during its controller's end step."""
    cost = dict(BASE, events=[sacrifice(quantity=3, fragment='t:food')])
    action = activate(cost, effect(RETURN))
    return deck((TROLL, accept(dict(action, conditions=[OWN['clause']], requires=list(rules)))))


def test_turn_applies_to_sacrifice_and_return_even_outside_a_main_phase():
    graph = troll(OWN)
    assert not graph.gaps
    assert {e.output.event for e in graph.abilities if e.output} == {'permanent-sacrificed', 'recursion-from-graveyard'}
    for edge in graph.abilities:
        use = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', 'A', False, False)
        assert graph.check_restrictions(edge, use).possible is True
        for field in ('controller', 'turn_player', 'priority', 'holder'):
            assert graph.check_restrictions(edge, replace(use, **{field: 'B'})).possible is False
            assert graph.check_restrictions(edge, replace(use, **{field: None})).possible is None
        assert graph.check_restrictions(edge, replace(use, turn_player='either')).possible is None
        for side in ('player', 'opponent'):
            unknown = replace(use, controller=side, turn_player=side, priority=side)
            assert graph.check_restrictions(edge, unknown).possible is None
        assert graph.check_restrictions(edge, replace(use, turn_player='B', priority=None)).possible is False
        assert graph.check_restrictions(edge, replace(use, main_phase=None, empty_stack=None)).possible is True


def test_a_citation_alone_or_a_different_window_cannot_license_the_price():
    for rules in (
        (dict(OWN, clause='An unrelated sentence.'),),
        (dict(OWN, condition='event.opponent_turn'),),
        (dict(OWN, condition='event.own_turn || event.priority'),),
        (dict(OWN, condition='event.own_main_phase'),),
        (dict(OWN, condition='event.own_turn || true'),),
        (dict(OWN, condition='!event.own_turn'),),
        (OWN, OWN),
    ):
        graph = troll(*rules)
        assert graph.gaps and not graph.abilities


def test_an_activation_window_cannot_double_as_a_per_turn_limit():
    cap = {'kind': 'activation-limit', 'clause': OWN['clause'], 'maximum': 1, 'reset': 'turn'}
    graph = troll(OWN, cap)
    assert graph.gaps and not graph.abilities and not graph.regulations


def test_the_caster_and_the_active_opponent_are_separate_evidence():
    source = card(
        'Brineborn Cutthroat',
        'Creature — Merfolk Pirate',
        "Whenever you cast a spell during an opponent's turn, put a +1/+1 counter on this creature.",
    )
    rule = {'kind': 'opponent-turn', 'clause': "during an opponent's turn", 'condition': 'event.opponent_turn'}
    counter = effect(event='counter-placed', subject=ref('self'), counter_kind='+1/+1', quantity=1, placer=None)
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger('spell-cast')],
        requires=[rule],
        effects=[counter],
    )
    graph = deck((source, accept(action)))
    (edge,) = graph.abilities
    assert edge.trigger
    for actor, expected in [('you', True), ('opponent', False), (None, None)]:
        cast = Observation('spell-cast', {'object': 'spell', 'actor': actor}, {})
        assert cast.check(edge.trigger, holder=edge.object_id) is expected
    for player, opponents, expected in [
        ('B', ('B',), True),
        ('C', ('B',), False),
        ('A', None, False),
        ('B', None, None),
        (None, ('B',), None),
    ]:
        use = RestrictionFacts(edge.source_id, edge.object_id, 'A', player, main_phase=False, opponents=opponents)
        result = graph.check_restrictions(edge, use)
        assert result.possible is result.at_trigger is expected


@pytest.mark.parametrize('on_trigger', [False, True])
def test_once_each_turn_requires_the_same_departure_listener_and_turn(on_trigger):
    source = card(
        'Suki, Courageous Rescuer',
        'Legendary Creature — Human Warrior Ally',
        'Whenever another permanent you control leaves the battlefield during your turn, '
        'create a 1/1 white Ally creature token. This ability triggers only once each turn.',
    )
    cap = {
        'kind': 'trigger-limit',
        'clause': 'This ability triggers only once each turn.',
        'condition': 'event.prior_triggers == 0',
    }
    token = {'definition': 'ally', 'token': dict(SPIRIT, type_line='Token Creature — Ally', colors=['W'])}
    make = effect(MAKE, quantity=1, definition='ally', subject=dict(TOKEN, controller='you'))
    departure = trigger('permanent-leaves-battlefield', subject='other', origin='battlefield')
    own = dict(OWN, clause='during your turn')

    def build(*rules):
        action = dict(
            ACTION,
            kind='triggered',
            participants=[],
            created_by=None,
            missing_trigger=None,
            triggers=[departure],
            requires=list(rules),
            effects=[make],
        )
        return deck((source, packet(action, tokens=[token])))

    for bad in ([cap, cap], [own, dict(cap, condition='event.own_turn')]):
        assert not build(*bad).abilities
    if on_trigger:
        departure['match']['guards'] = [
            {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.own_turn'}
        ]
        graph = build(cap)
    else:
        graph = build(cap, own)
    (edge,) = graph.abilities
    use = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', turn='t')
    first = TurnUses(edge.source_id, 't', 0)
    for uses, expected in [
        (first, True),
        (replace(first, count=1), False),
        (None, None),
        (replace(first, turn='other'), False),
        (replace(first, source=edge.source_id._replace(line=2)), False),
        (replace(first, count=None), None),
    ]:
        result = graph.check_restrictions(edge, replace(use, uses=uses))
        assert result.possible is result.at_trigger is expected
    assert graph.check_restrictions(edge, replace(use, turn_player='B')).at_trigger is False
    assert graph.check_restrictions(edge, replace(use, uses=first, turn_player=None)).at_trigger is None
    with pytest.raises(ValueError, match='nonnegative'):
        graph.check_restrictions(edge, replace(use, uses=replace(first, count=True)))


def test_both_benefits_follow_the_equipment_controller_even_on_an_opposing_creature():
    source = card(
        'Hook Swords',
        'Artifact — Equipment',
        'During your turn, equipped creature gets +1/+1 and has first strike.',
    )
    subject = ref('self', via='equipped')
    stats = effect(event='power-toughness-changed', subject=subject, delta={'power': 1, 'toughness': 1, 'per': None})
    grant = effect(
        event='ability-granted', subject=subject, grant={'keyword': 'first-strike'}, until='while-source-applies'
    )
    action = dict(ACTION, kind='static', requires=[dict(OWN, clause='During your turn')], effects=[stats, grant])
    graph = deck((source, accept(action)))
    assert len(graph.abilities) == 2
    for edge in graph.abilities:
        assert edge.output
        facts = {
            'object': 'bearer',
            'source': edge.object_id,
            'actor': 'opponent',
            'object_controller': 'B',
            'origin': 'battlefield',
            'granted_keyword': 'first-strike',
        }
        for target, expected in [('bearer', True), ('other', False), (None, None)]:
            event = Observation(edge.output.event, dict(facts, attached_to=target), {'bearer': TROLL})
            assert event.check(edge.output, holder=edge.object_id, producer=True) is expected
        use = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', source_remained=True)
        assert graph.check_restrictions(edge, use).possible is True
        assert graph.check_restrictions(edge, replace(use, turn_player='B')).possible is False
        assert graph.check_restrictions(edge, replace(use, source_remained=...)).possible is None
        assert graph.check_restrictions(edge, replace(use, source_remained=False)).possible is False


def test_turn_guard_uses_listener_controller_even_when_an_opponent_casts():
    source = card(
        'Hermit of the Natterknolls',
        'Creature — Human Werewolf',
        'Whenever an opponent casts a spell during your turn, draw a card.',
    )
    window = {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.own_turn == true'}
    cast = trigger('spell-cast', actor='opponent', guards=[window])
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[cast],
        created_by=None,
        missing_trigger=None,
        effects=[effect(event='draw-a-card', quantity=1, subject=ref('you'))],
    )
    graph = deck((source, packet(action)))
    assert not graph.gaps
    (edge,) = graph.abilities
    assert edge.trigger and edge.trigger.actor == 'opponent' and not edge.trigger.guards
    for player, expected in [('A', True), ('B', False), (None, None)]:
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', player)
        assert graph.check_restrictions(edge, facts).at_trigger is expected


def test_turn_on_one_result_never_restricts_the_creation():
    clause = "If it's your turn"
    source = card(
        'Fated Infatuation',
        'Instant',
        "Create a token that's a copy of target creature you control. If it's your turn, scry 2.",
    )
    from pipeline.transforms.strategy.tests.test_wc_target_copy import copy_action

    instruction: dict = dict(copy_action(), kind='spell', additional=None)
    instruction['effects'].append(
        effect(event='scry', subject=ref('you'), quantity=2, optional=False, requires=[dict(OWN, clause=clause)])
    )
    graph = deck((source, packet(instruction)))
    assert not graph.gaps
    (scry,) = [edge for edge in graph.abilities if edge.output and edge.output.event == 'scry']
    assert all(not e.restrictions for e in graph.abilities if e is not scry)
    use = RestrictionFacts(scry.source_id, scry.object_id, 'A', 'A', 'A', False, False)
    assert graph.check_restrictions(scry, use).possible is True
    assert graph.check_restrictions(scry, replace(use, turn_player='B')).possible is False
    assert graph.check_restrictions(scry, replace(use, turn_player=None)).possible is None
