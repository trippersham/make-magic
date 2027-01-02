"""Check that a trigger and its target refer to the right participants."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    graph,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card

ATTACK = 'Whenever a Knight you control attacks an opponent, goad target creature that player controls.'
SOURCE = {'slot': 'source', 'fragment': 't:creature', 'snapshot': 'objects', 'condition': None}


def _goad(controller, event='creature-attacks', actor='you'):
    attack = trigger(event, fragment='t:knight', actor=actor)
    slot = dict(CREATURE, controller=controller)
    effect = dict(RESULT, event='creature-goaded', subject=ref('body'))
    return packet(dict(TRIGGER, triggers=[attack], targets=[slot], effects=[effect]))


def test_target_and_result_require_the_attacked_players_creature():
    doc = _goad(ref('trigger', 'destination'))
    record = compile_abilities(doc, [ATTACK], source_name='Provoker')
    assert not record.diagnostics
    selection, result = record.compile().branches
    assert result.from_results == (selection.branch,)
    assert selection.trigger and selection.trigger == result.trigger
    assert selection.output and selection.output.actor == 'you'
    assert result.output and result.output.actor == 'opponent'
    cards = {'attacker': {'type_line': 'Creature — Knight'}, 'chosen': {'type_line': 'Creature'}}
    facts = {'object': 'attacker', 'actor': 'you', 'defending_player': 'opponent'}
    for kind, destination, expected in [
        ('player', 'opponent', True),
        ('player', 'you', False),
        (None, 'opponent', None),
        ('planeswalker', 'walker', False),
        ('battle', 'battle', False),
        (None, None, None),
    ]:
        attack = Observation('creature-attacks', dict(facts, attack_target=destination, attack_target_kind=kind), cards)
        assert attack.check(selection.trigger, holder='source') is expected
    for output in (selection.output, result.output):
        facts = {'object': 'chosen', 'actor': output.actor, 'object_controller': 'opponent', 'origin': 'battlefield'}
        event = Observation(output.event, facts, cards)
        assert event.check(output, holder='source', producer=True) is None
        facts['attack_target'] = 'you'
        assert event.check(output, holder='source', producer=True) is False
        facts['attack_target'] = 'opponent'
        assert event.check(output, holder='source', producer=True) is True
        facts['object_controller'] = 'you'
        assert event.check(output, holder='source', producer=True) is False

    knight = card('Knight', 'Creature — Knight'), packet()
    deck = graph(knight, (card('Provoker', 'Enchantment', ATTACK), doc))
    assert not deck.paths
    assert any(p.event == 'creature-attacks' and p.source.position == 0 for p in deck.unresolved)


@pytest.mark.parametrize(
    'controller,event,actor',
    [
        (ref('trigger', 'subject'), 'creature-attacks', 'you'),
        (ref('trigger', 'destination', 'owner'), 'creature-attacks', 'you'),
        (ref('other', 'destination'), 'creature-attacks', 'you'),
        (ref('trigger', 'destination'), 'creature-becomes-blocked', 'you'),
        (ref('trigger', 'destination'), 'creature-attacks', 'either'),
    ],
)
def test_unverified_player_cannot_supply_a_controller(controller, event, actor):
    doc = _goad(controller, event, actor)
    record = compile_abilities(doc, [ATTACK], source_name='Provoker')
    assert record.diagnostics and not record.compile().branches


def test_combat_trigger_preserves_an_unverified_condition_without_inventing_a_guard():
    condition = 'if that creature had to attack this combat'
    line = f'Whenever a creature deals combat damage to an opponent, {condition}, draw a card.'
    hit = trigger('combat-damage-dealt', subject='player', actor='opponent', guards=[SOURCE])
    action = dict(TRIGGER, triggers=[dict(hit, role='recipient')], conditions=[condition], effects=[DRAW])
    record = compile_abilities(packet(action), [line], source_name='Observer')
    assert not record.diagnostics
    (branch,) = record.compile().branches
    assert branch.conditions == [condition]
    assert branch.trigger and branch.trigger.subject == 'player'
    (dealer,) = branch.trigger.guards
    assert dealer.slot == 'dealer' and dealer.fragment == 't:creature'
    assert dealer.condition is None and not dealer.any_of
    event = Observation(
        'combat-damage-dealt', {'actor': 'opponent', 'source': 'body'}, {'body': {'type_line': 'Creature'}}
    )
    assert event.check(branch.trigger, holder='observer') is None


def test_damage_listener_checks_the_dealer_instead_of_the_spell_that_caused_damage():
    line = 'Whenever a Knight you control deals damage to you, draw a card.'
    guard = dict(SOURCE, fragment='t:knight', condition='event.dealer_controller == "you"')
    hit = trigger('damage-dealt', subject='player', amount=None, guards=[guard])
    action = dict(TRIGGER, triggers=[dict(hit, role='recipient')], effects=[DRAW])
    listener = card('Observer', 'Enchantment', line), packet(action)
    source = card('Command', 'Instant', 'Target creature deals 1 damage to you.')
    damage = dict(RESULT, event='damage-dealt', source=ref('body'), recipient=ref('you'), amount=1)
    spell = source, packet(dict(SPELL, targets=[CREATURE], effects=[damage]))
    knight = card('First', 'Creature — Knight'), packet()
    other = card('Second', 'Creature — Soldier'), packet()

    def dealers(*bodies):
        deck = graph(spell, *bodies, listener)
        assert not deck.incomplete
        return {(p.linked.card, p.linked.controller) for p in deck.paths if p.linked and p.target.card == 'Observer'}

    assert dealers(other, knight) == {('First', 'you')}
    assert not dealers(other)
    assert dealers(knight, other) == {('First', 'you')}


@pytest.mark.parametrize('event,role', [('combat-damage-dealt', 'source'), ('creature-becomes-blocked', 'blocker')])
def test_secondary_role_does_not_substitute_for_the_primary_participant(event, role):
    hit = dict(trigger(event, subject='self'), role=role)
    doc = packet(dict(TRIGGER, triggers=[hit], effects=[DRAW]))
    record = compile_abilities(doc, ['Whenever this creature blocks, draw a card.'], source_name='Observer')
    assert record.diagnostics and not record.compile().branches


def test_incoming_damage_recipient_can_supply_the_same_player_only():
    hit = dict(trigger('damage-dealt', subject='player', actor='opponent', amount=None), role='recipient')
    line = 'Whenever an opponent is dealt damage, that player draws a card.'

    def compile_role(role):
        effect = dict(DRAW, subject=ref('trigger', role))
        doc = packet(dict(TRIGGER, triggers=[hit], effects=[effect]))
        return compile_abilities(doc, [line], source_name='Observer')

    record = compile_role('recipient')
    assert not record.diagnostics
    (branch,) = record.compile().branches
    assert branch.relation == 'same'
    assert branch.output and branch.output.subject == 'player' and branch.output.actor == 'opponent'
    for role in ('source', None):
        wrong = compile_role(role)
        assert wrong.diagnostics and not wrong.compile().branches
