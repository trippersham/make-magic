from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import chandra, foundry


@pytest.fixture
def board(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    clue = card('Clue', 'Artifact — Clue', '{2}, Sacrifice this artifact: Draw a card.')
    action = dict(ACT, cost=price(mana='{2}', sacrifice_self=True).model_dump(), moves_library=True, effects=[DRAW])
    graph = deck((clue, declaration(action)), chandra(), foundry())
    assert not graph.gaps
    return graph


def test_priority_belongs_to_an_activation_window(board):
    edges = [e for e in board.abilities if e.position == 0 and e.kind == 'activated']
    assert {e.output.event for e in edges if e.output} == {'permanent-sacrificed', 'draw-a-card'}
    for edge in edges:
        assert edge.output
        ordinary = RestrictionFacts(edge.source_id, edge.object_id)
        assert board.check_restrictions(edge, ordinary).possible is True
        use = replace(ordinary, controller='A', turn_player='B', main_phase=False, empty_stack=False)
        for priority, expected in [('A', True), ('B', False), (None, None), ('either', None), ('A', True)]:
            assert board.check_restrictions(edge, replace(use, priority=priority)).possible is expected
        assert board.check_restrictions(edge, replace(use, holder='1')).possible is False
        assert board.check_restrictions(edge, replace(use, controller=None, priority='A')).possible is None
    mana = next(e for e in board.abilities if e.position == 2 and e.is_mana_ability and e.kind == 'activated')
    assert board.check_restrictions(mana, RestrictionFacts(mana.source_id, '2', 'A', 'B', 'B', False, False)).possible


@pytest.mark.skipif(not CANONICAL, reason='Signed action values require the canonical author')
def test_signed_effect_expires_independently_of_its_price():
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_wc_quantity_binding import CHANGE, PRICE, activation, upgrade

    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    graph = deck((source, packet(upgrade(activation()))))
    assert not graph.gaps
    (fee,) = graph.payment_components
    change = next(e for e in graph.abilities if e.output and e.output.event == 'power-toughness-changed')
    use = RestrictionFacts(change.source_id, '0', 'A', 'A', 'A', True, True)
    assert graph.check_restrictions(change, replace(use, cleanup_reached=False)).possible is True
    assert graph.check_restrictions(change, replace(use, cleanup_reached=True)).possible is False
    assert graph.check_restrictions(fee, replace(use, cleanup_reached=True)).possible is True
    assert graph.check_restrictions(change, replace(use, cleanup_reached=None)).possible is None


@pytest.mark.skipif(not CANONICAL, reason='Uses a canonical redirect selection')
def test_flexible_payment_does_not_mask_an_independent_priority_check():
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding

    graph = deck((SOURCE, packet(responding(DIRECTED))))
    (redirect,) = [e for e in graph.abilities if e.kind == 'activated']
    assert redirect.cost and redirect.cost.mana == '{U/P}'
    use = RestrictionFacts(redirect.source_id, '0', 'A', 'B', 'A', False, False)
    assert graph.check_restrictions(redirect, use).possible is True
    assert graph.check_restrictions(redirect, replace(use, priority='B')).possible is False
    assert graph.check_restrictions(redirect, replace(use, priority=None)).possible is None


def test_channel_grant_expires_without_expiring_creation_or_discard(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import HASTE, MAKE, SPIRIT, packet

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card(
        'Sokenzan, Crucible of Defiance',
        'Land',
        'Channel — {3}{R}, Discard this card: Create two Spirits. They gain haste until end of turn.',
    )
    action = dict(ACT, cost=price(mana='{3}{R}', discard=1).model_dump(), effects=[MAKE, HASTE])
    doc = declaration(action)
    tokens = packet(tokens=[{'definition': 'spirit', 'token': SPIRIT}]).tokens
    graph = deck((source, doc.model_copy(update={'tokens': tokens})))
    edges = [e for e in graph.abilities if e.kind == 'activated']
    assert {e.output.event for e in edges if e.output} == {'discard', 'token-created', 'ability-granted'}
    for edge in edges:
        assert edge.output
        use = RestrictionFacts(edge.source_id, '0', 'A', 'B', 'A', False, False, cleanup_reached=True)
        assert graph.check_restrictions(edge, use).possible is (edge.output.event != 'ability-granted')
        assert graph.check_restrictions(edge, replace(use, priority='B')).possible is False


@pytest.mark.skipif(not CANONICAL, reason='Canonical keyword declarations')
@pytest.mark.parametrize(
    ('name', 'clause'),
    [
        ('Swiftfoot Boots', 'Equip {1}'),
        ('Lightning Greaves', 'Equip {0}'),
        ('Blackblade Reforged', 'Equip legendary creature {3}'),
    ],
)
def test_equip_activation_uses_the_sorcery_window(name, clause):
    """A supported Equip ability has this restriction even without a reminder (CR 702.6)."""
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, packet

    source = card(name, 'Artifact — Equipment', clause)
    doc = packet(keywords=[dict(BASE, keyword={'name': 'equip', 'clause': clause})])
    graph = deck((source, doc))
    assert not graph.gaps
    (edge,) = graph.abilities
    assert edge.keyword_rule == 'equip' and edge.output and edge.output.event == 'permanent-attached'
    own = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', 'A', True, True)
    for key, bad in [('turn_player', 'B'), ('priority', 'B'), ('main_phase', False), ('empty_stack', False)]:
        for value, wanted in [(bad, False), (None, None), (getattr(own, key), True)]:
            use = replace(own, **{key: value})
            assert graph.check_restrictions(edge, use).possible is wanted
