"""Counter stock and attack mana belong to the particular producing ability."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.cel_predicates import conjunction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_evidence import bind_activation
from pipeline.transforms.strategy.replacement_rules import ManaPacket, retain_mana
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, BASE, DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import chandra

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses canonical direct card declarations')


def test_loyalty_activation_checks_stock_on_the_paid_holder():
    walker = card('Personal Decoy', 'Planeswalker — Duck', '\u22124: Draw a card.')
    second = declaration(dict(ACT, moves_library=True, cost=price(loyalty=-4).model_dump(), effects=[DRAW]))
    board = deck(chandra(), (walker, second))
    assert not board.gaps
    assert len([p for _, p in board.secondary if p.event == 'ability-activated']) == 4
    for edge, port in board.secondary:
        if port.event != 'ability-activated':
            continue
        holder = edge.object_id
        facts = {'actor': 'you', 'object': holder, 'source': holder, 'origin': 'battlefield', 'counter_kind': 'loyalty'}

        def check(count, *, p=port, h=holder, evidence=facts, ref=edge, **extra):
            obs = Observation(
                'ability-activated', {**evidence, 'counter_count': count, **extra}, {h: board.cards[int(h)]}
            )
            return conjunction((obs.check(p, holder=h, producer=True), bind_activation(board, [(ref, obs)])[0]))

        if edge.position == 0 and edge.line != 3:
            assert check(None) is True
            continue
        needed = 7 if edge.position == 0 else 4
        assert check(needed) is True
        assert check(needed - 1) is False
        assert check(None) is None
        assert check(needed, actor='opponent') is False
        assert check(needed, object='other') is False
        assert check(needed, source='other') is False
        assert check(needed, counter_kind='charge') is False
        assert check(needed + 1) is True
        offered = Observation(
            'ability-activated', {**facts, 'counter_count': needed}, {holder: board.cards[int(holder)]}
        )
        absent = replace(edge, cost=None)
        stripped = replace(board, abilities=tuple(absent if a is edge else a for a in board.abilities))
        assert bind_activation(stripped, [(absent, offered)])[0] is None
        assert offered.check(port, holder=holder, producer=True) is True
        assert bind_activation(board, [(edge, offered)])[0] is True


def test_firebending_does_not_protect_another_production_or_a_later_combat():
    def source(name, amount):
        keyword = dict(BASE, keyword={'name': 'firebending', 'value': amount})
        return card(name, 'Creature', f'Firebending {amount}'), packet(keywords=[keyword])

    board = deck(source('Ozai, the Phoenix King', 4), source('Fire Sages', 1))
    assert not board.gaps
    first, second = board.abilities
    for edge, foreign, count in [(first, second, 4), (second, first, 1)]:
        packet_ = ManaPacket(str(edge.key), 'you', ('R',) * count, 'unspent-mana-loss')
        assert retain_mana(edge, packet_, during_combat=True) == replace(packet_, operation='retained')
        assert retain_mana(edge, packet_, during_combat=False) is None
        assert retain_mana(edge, packet_) is None
        assert retain_mana(foreign, packet_, during_combat=True) is None
        assert retain_mana(replace(edge, conditions=()), packet_, during_combat=True) is None
        assert retain_mana(replace(edge, trigger=None), packet_, during_combat=True) is None
        for other in (
            replace(packet_, actor='opponent'),
            replace(packet_, operation='spend'),
            replace(packet_, units=('C',)),
            replace(packet_, units=('R',) * (count + 1)),
        ):
            assert retain_mana(edge, other, during_combat=True) is None
        assert retain_mana(edge, replace(packet_, units=('R',)), during_combat=True)
