"""The Ring's benefits follow the chosen permanent, independently of other spell results."""

from dataclasses import replace
from typing import Any

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell


@pytest.fixture(scope='module')
def graph():
    birthday = card('Birthday Escape', 'Sorcery', 'Draw a card. The Ring tempts you.')
    claim = card('Claim the Precious', 'Sorcery', 'Destroy target creature. The Ring tempts you.')
    you = {'kind': 'player', 'player': 'you', 'guards': []}
    tempt = effect(event='ring-tempts', subject=you, optional=False)
    draw = effect(DRAW, subject=you, optional=False)
    destroy = effect(event='permanent-destroyed', subject=ref('victim'), optional=False)

    def document(slots, result):
        action = spell(slots, result) if CANONICAL else dict(SPELL, targets=slots, moves_library=False)
        return packet(dict(action, effects=[result, tempt]))

    orc = card('Uruk-hai Berserker', 'Creature — Orc Berserker', 'When this creature enters, the Ring tempts you.')
    action = (
        dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None) if CANONICAL else TRIGGER
    )
    enters = trigger('creature-enters-battlefield', subject='self')
    graph = deck(
        (birthday, document([], draw)),
        (claim, document([named('victim', targeting=True)], destroy)),
        (birthday, document([], draw)),
        (card('Grizzly Bears', 'Creature — Bear', power='2', toughness='2'), packet()),
        (card('Hill Giant', 'Creature — Giant', power='3', toughness='3'), packet()),
        (orc, packet(dict(action, triggers=[enters], effects=[tempt]))),
    )
    assert not graph.gaps
    return graph


def bear(graph):
    return Member('bear', 'object', 3, controller='A', zone='battlefield', resolution=graph.cards[3])


def offer(**changes):
    return Observation('ring-tempts', {'actor': 'you', 'object': 'A', 'source_controller': 'A'} | changes, {})


def obtain(graph, *, level: int | None = 1, designated: bool | None = True, **changes):
    (source,) = graph.select(Selector(0, 'ring-tempts'))
    return graph.ring_bearer(source, offer(**changes), bear(graph), level=level, designated=designated)


def test_temptation_and_its_own_choice_survive_independently(graph):
    (edge,) = graph.select(Selector(0, 'ring-tempts'))
    (selection,) = graph.select(Selector(0, 'ring-bearer-chosen'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    creature = bear(graph)
    result = obtain(graph)
    assert result.source is edge and result.choice is selection
    assert result.tempted is result.chosen is result.legendary(creature) is True
    change: dict[str, Any]
    for change in ({'source': '2'}, {'actor': 'opponent'}, {'object': 'B'}, {'object': 'opponent'}):
        assert obtain(graph, **change).tempted is False
    assert obtain(graph, source_controller=None).tempted is None
    foreign = ParticipantEvidence(replace(edge), {}, {}, 'A')
    wrong_use = replace(offer(), participants=foreign)
    assert graph.ring_bearer(edge, wrong_use, creature, level=1, designated=True).tempted is False
    wrong = replace(offer(), producer_key=draw.key)
    assert graph.ring_bearer(edge, wrong, creature, level=2, designated=True).tempted is False
    assert obtain(replace(graph, _withheld=frozenset({edge.key}))).legendary(creature) is None
    assert obtain(graph).tempted is True
    with pytest.raises(ValueError):
        graph.ring_bearer(draw, offer(), creature, level=2, designated=True)
    with pytest.raises(ValueError):
        graph.ring_bearer(replace(edge), offer(), creature, level=2, designated=True)
    for candidate, expected in (
        (creature, True),
        (replace(creature, controller='B'), False),
        (replace(creature, controller=None), None),
        (replace(creature, identity='A'), False),
        (replace(creature, identity='you'), False),
        (replace(creature, resolution=dict(graph.cards[3], controller='B')), False),
        (replace(creature, zone='graveyard'), False),
        (replace(creature, resolution={'type_line': 'Land'}), False),
        (replace(creature, resolution=None), None),
        (None, None),
        (creature, True),
    ):
        result = graph.ring_bearer(edge, offer(), candidate, level=1, designated=True)
        assert result.tempted is True
        assert result.chosen is result.legendary(creature) is expected
    partial = replace(graph, abilities=tuple(a for a in graph.abilities if a is not selection))
    assert obtain(partial).legendary(creature) is None
    assert obtain(partial).tempted is True
    assert partial.bind_pending(draw, replace(offer(), event='draw-a-card'))[0] is True
    assert obtain(graph).legendary(creature) is True


def test_claim_needs_its_original_target_but_chooses_a_separate_bearer(graph):
    (source,) = graph.select(Selector(1, 'ring-tempts'))
    (sibling,) = graph.select(Selector(0, 'ring-tempts'))
    victim = Member('victim', 'object', 4, controller='B', zone='battlefield')
    proof = ParticipantEvidence(source, {'victim': (victim,)}, {}, 'A')
    proposal = offer(stack_identity='claim', cast_id='claim', caster='A')
    for current, evidence, expected in (
        (graph.cards[4], proof, True),
        ({'type_line': 'Land'}, proof, False),
        (graph.cards[4], replace(proof, edge=sibling), False),
        ({}, proof, None),
        (graph.cards[4], None, None),
        (graph.cards[4], proof, True),
    ):
        request = replace(
            proposal, objects={'victim': graph.cards[4]}, resolution={'victim': current}, participants=evidence
        )
        result = graph.ring_bearer(source, request, bear(graph), level=1, designated=True)
        assert result.tempted is result.legendary(bear(graph)) is expected
        assert result.legendary(victim) is False


def test_temptation_trigger_belongs_to_the_entering_berserker(graph):
    (source,) = graph.select(Selector(5, 'ring-tempts'))
    entry = Observation(
        'creature-enters-battlefield',
        {'actor': 'you', 'object': '5', 'object_controller': 'A', 'origin': 'stack'},
        {'5': graph.cards[5]},
        completed=True,
    )
    for trigger_event, expected in (
        (entry, True),
        (replace(entry, facts=dict(entry.facts, object='3')), False),
        (replace(entry, facts=dict(entry.facts, object_controller='C')), False),
        (replace(entry, completed=False), False),
        (None, None),
        (entry, True),
    ):
        route = graph.ring_bearer(
            source, replace(offer(), trigger=trigger_event), bear(graph), level=2, designated=True
        )
        assert route.trigger(combat(graph)).triggered is expected


def test_designation_control_and_power_are_current_evidence(graph):
    creature = bear(graph)
    guard = Member('giant', 'object', 4, controller='B', zone='battlefield', resolution=graph.cards[4])
    ring = obtain(graph)
    for change, expected in (
        ({}, True),
        ({'identity': 'copy'}, False),
        ({'controller': 'B'}, False),
        ({'zone': 'exile'}, False),
        ({'controller': None}, None),
        ({}, True),
    ):
        current = replace(creature, **change)
        assert ring.legendary(current) is ring.prohibits_block(current, guard) is expected
    for status in (True, False, None, True):
        assert obtain(graph, designated=status).legendary(creature) is status
    for level, expected in [(1, True), (0, False), (None, None), (4, True)]:
        assert obtain(graph, level=level).legendary(creature) is expected
    for power, expected in [('3', True), (2, False), (-1, False), ('*', None), (None, None), (3, True)]:
        blocker = replace(guard, resolution=dict(graph.cards[4], power=power))
        assert ring.prohibits_block(creature, blocker) is expected
    large = replace(creature, resolution=dict(graph.cards[3], power=str(2**53)))
    larger = replace(guard, resolution=dict(graph.cards[4], power=str(2**53 + 1)))
    assert ring.prohibits_block(large, larger) is True
    assert ring.prohibits_block(creature, replace(guard, resolution=dict(graph.cards[4], zone='hand'))) is False
    assert ring.prohibits_block(replace(creature, resolution=None), guard) is None
    assert ring.prohibits_block(creature, replace(guard, resolution={'type_line': 'Land', 'power': 5})) is False


def combat(graph, event='creature-attacks', **changes):
    facts = {
        'actor': 'you',
        'object': 'bear',
        'object_controller': 'A',
        'occurrence': 'combat',
        'attacking': True,
        'declared': True,
        'attack_target': 'B',
        'attack_target_kind': 'player',
    }
    return Observation(event, facts | changes, {'bear': graph.cards[3], 'giant': graph.cards[4]}, completed=True)


def test_attack_draw_then_discard_are_distinct_from_the_original_spell_draw(graph):
    attack = combat(graph)
    ring = obtain(graph, level=2)
    result = ring.trigger(attack)
    assert result.triggered is True
    assert result.ring is ring
    draw, discard = result.effects
    assert (draw.event, draw.facts['object'], draw.facts['amount']) == ('draw-a-card', 'A', 1)
    assert (discard.event, discard.facts['origin_player'], discard.facts['amount']) == ('discard', 'A', 1)
    assert discard.facts['origin'] == 'hand' and 'object' not in discard.facts
    assert all(e.trigger is attack and not e.completed for e in result.effects)
    for incoming, expected in [
        (combat(graph, 'creature-enters-battlefield'), False),
        (combat(graph, declared=False), False),
        (combat(graph, declared=None), None),
        (combat(graph, object='giant'), False),
        (combat(graph, object_controller='C'), False),
        (combat(graph, object_controller=None), None),
        (replace(attack, completed=False), False),
    ]:
        outcome = ring.trigger(incoming)
        assert outcome.triggered is expected and not outcome.effects
    for level, expected in [(1, False), (None, None), (2, True), (6, True)]:
        assert obtain(graph, level=level).trigger(attack).triggered is expected
    assert obtain(graph, level=2, designated=False).trigger(attack).triggered is False
    for target, expected in [('B', True), ('A', False), ('B', True)]:
        outcome = ring.trigger(combat(graph, object_controller='you', attack_target=target))
        assert outcome.triggered is expected and bool(outcome.effects) is expected
    assert ring.trigger(attack).effects == result.effects


def test_block_is_per_creature_and_schedules_only_its_own_sacrifice(graph):
    def blocked(**changes):
        facts = {'other': 'giant', 'second_controller': 'B', 'blocking': True}
        return combat(graph, 'creature-becomes-blocked', **(facts | changes))

    ring = obtain(graph, level=3)
    assert obtain(graph, level=2).trigger(blocked()).triggered is False
    assert ring.trigger(combat(graph)).step is None
    for change, expected in [
        ({'blocking': False}, False),
        ({'other': 'bear'}, False),
        ({'second': 'giant', 'other': 'bear'}, False),
        ({'other': None}, None),
        ({'second_controller': 'you'}, False),
        ({'second_controller': 'A'}, False),
        ({'second_controller': None}, None),
        ({'occurrence': None}, None),
        ({}, True),
    ]:
        assert ring.trigger(blocked(**change)).triggered is expected
    other = blocked(second='giant', second_controller='C')
    (separate,) = ring.trigger(other).effects
    assert separate.facts['object_controller'] == 'C'
    result = ring.trigger(blocked())
    (sacrifice,) = result.effects
    assert result.step == 'end-of-combat'
    assert sacrifice.event == 'permanent-sacrificed' and not sacrifice.completed
    assert sacrifice.facts['object'] == 'giant' and sacrifice.facts['object_controller'] == 'B'
    assert sacrifice.facts['occurrence'] == 'combat'


def test_one_hit_affects_each_opponent_even_when_damage_is_not_three(graph):
    def hit(**changes):
        facts = {
            'object': 'B',
            'actor': 'opponent',
            'dealer': 'bear',
            'dealer_controller': 'A',
            'amount': 2,
            'combat': True,
            'victim_type': 'player',
        }
        return combat(graph, 'combat-damage-dealt', **(facts | changes))

    ring = obtain(graph, level=4)
    assert obtain(graph, level=3).trigger(hit()).triggered is False
    assert ring.trigger(replace(hit(), event='damage-dealt')).triggered is False
    assert ring.trigger(replace(hit(), pending_damage=True)).triggered is False
    for change, expected in [
        ({'dealer': 'giant'}, False),
        ({'dealer_controller': 'B'}, False),
        ({'dealer_controller_id': 'C'}, False),
        ({'combat': False}, False),
        ({'victim_type': 'planeswalker'}, False),
        ({'amount': 0}, False),
        ({'dealer': None}, None),
        ({'victim_type': None}, None),
        ({}, True),
    ]:
        assert ring.trigger(hit(**change)).triggered is expected
    assert ring.trigger(hit()).effects is None
    result = ring.trigger(hit(), opponents=('B', 'C'))
    assert [(e.event, e.facts['object'], e.facts['amount']) for e in result.effects] == [
        ('life-loss-drain', 'B', 3),
        ('life-loss-drain', 'C', 3),
    ]
    with pytest.raises(ValueError):
        ring.trigger(hit(), opponents=('B', 'A'))


def test_temptation_needs_a_lore_placement_consistent_with_the_crossing(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    saga = card(
        'There and Back Again',
        'Enchantment — Saga',
        "I — Up to one target creature can't block for as long as you control this Saga. The Ring tempts you.",
    )
    action = (
        dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None) if CANONICAL else TRIGGER
    )
    tempt = effect(event='ring-tempts', subject={'kind': 'player', 'player': 'you', 'guards': []}, optional=False)
    chapter = dict(action, triggers=[trigger('counter-placed', subject='self')], effects=[tempt])
    graph = deck((saga, packet(chapter)))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'ring-tempts'))
    crossing = RestrictionFacts(edge.source_id, edge.object_id, 'A', lore_before=0, lore_after=1)
    for amount, expected in [(1, True), (0, False), (2, False), (None, None), (1, True)]:
        facts = {'actor': 'you', 'object': '0', 'object_controller': 'A', 'counter_kind': 'lore', 'amount': amount}
        placement = Observation('counter-placed', facts, {'0': saga}, completed=True)
        request = replace(offer(), trigger=placement)
        result = graph.ring_bearer(edge, request, None, level=1, designated=True, restrictions=crossing)
        assert result.tempted is expected
