"""Hero of Bladehold creates two attackers with one creator and independent destinations."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    MAKE,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_combat_entry import attack
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_battle_cry import STATE, choice, edges, propose
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect


@pytest.fixture
def formation(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card(
        'Hero of Bladehold',
        'Creature — Human Knight',
        'Battle cry (Whenever this creature attacks, each other attacking creature gets +1/+0 until end of turn.)\n'
        'Whenever this creature attacks, create two 1/1 white Soldier creature tokens that are tapped and attacking.',
    )
    subject = dict(TOKEN, fragment='t:creature', controller='you', zone='battlefield', guards=[guard('objects', STATE)])
    make = effect(MAKE, quantity=2, result_id=None, definition='soldier', subject=subject, tapped=True, optional=False)
    action = dict(TRIGGER, line=2, triggers=[trigger('creature-attacks', subject='self')], effects=[make])
    keyword: dict[str, str | None] = {'name': 'battle-cry', 'clause': 'Battle cry'}
    if CANONICAL:
        action.pop('moves_library')
        action['participants'] = action.pop('targets')
    else:
        keyword.update(value=None, mana=None, land_type=None)
    soldier = dict(SPIRIT, type_line='Creature — Soldier', colors=['W'])
    graph = deck(
        (
            source,
            packet(
                action, tokens=[{'definition': 'soldier', 'token': soldier}], keywords=[dict(BASE, keyword=keyword)]
            ),
        )
    )
    _, maker = edges(graph)
    first = choice('s', 'siege', 'battle', controller='Ada')
    second = choice('t', 'walker', 'planeswalker', controller='Ada')

    def pair(owner=None, **facts):
        other = replace(second, owner=owner, facts=dict(second.facts) | facts)
        return propose(graph, maker, attack(object_controller='Ada'), first, other)

    return pair


def test_creator_owns_each_attacking_token(formation):
    made = formation()
    assert made.valid and made.controller == 'Ada'
    assert [e.facts['object'] for e in made.entries] == ['s', 't']
    assert [(e.facts.get('object_owner'), e.facts['object_controller']) for e in made.entries] == [('you', 'you')] * 2
    assert not formation(attack_target='siege').entries


@pytest.mark.parametrize(('seat', 'valid'), [('Ada', True), ('Di', False), (None, None)])
def test_each_explicit_attacking_seat_must_match(formation, seat, valid):
    proof = formation(attacking_player=seat)
    assert proof.triggered is True
    assert proof.valid is valid
    assert len(proof.entries) == (2 if valid else 0)


def test_conflicting_ownership_cannot_receive_a_creator_receipt(formation):
    assert formation(owner='Ada', object_owner='you').valid is True
    for conflict in ({'owner': 'Di'}, {'object_owner': 'Di'}):
        rejected = formation(**conflict)
        assert rejected.valid is False and not rejected.entries
