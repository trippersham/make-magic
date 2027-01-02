"""Fabricate keeps one amount per entry choice, even on a holder with several grants."""

import os
import subprocess
import sys
from typing import Any

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, HASTE, OBJ, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import STATIC as LEGACY_STATIC
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import grant
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC


def issuer(name: str, amount: int) -> tuple[dict[str, Any], Extraction]:
    holder = dict(OBJ, zone='battlefield', controller='you', token=False, fragment='t:creature')
    if CANONICAL:
        result = grant({'keyword': 'fabricate', 'amount': amount}, subject=holder)
    else:
        result = dict(
            HASTE, granted_keyword='fabricate', grant_amount=amount, subject=holder, until='while-source-applies'
        )
    source = card(name, 'Artifact', f'Nontoken creatures you control have fabricate {amount}.')
    return source, packet(dict(STATIC if CANONICAL else LEGACY_STATIC, effects=[result]))


def test_granted_servo_can_pay_the_recipients_own_activation() -> None:
    from pipeline.transforms.strategy.ability_migration import cost_declaration
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, archived_packet, watcher
    from pipeline.transforms.strategy.token_rules import Cost

    cost = cost_declaration(Cost(sacrifice='t:artifact', sacrifice_count=1).model_dump())
    recipient = card('Recipient', 'Creature', 'Sacrifice an artifact: Draw a card.')
    paid = archived_packet(dict(ACT, moves_library=True, cost=cost, effects=[DRAW]))
    guide, grant_doc = issuer('Guide', 1)
    guide['type_line'] = 'Enchantment'
    tap = cost_declaration(Cost(tap=True).model_dump())
    extra = archived_packet(dict(ACT, moves_library=True, cost=tap, effects=[DRAW]))
    second = packet(*extra.abilities, grant_doc.abilities[0].model_copy(update={'line': 2}))
    shifted = dict(guide, oracle_text='{T}: Draw a card.\n' + guide['oracle_text'])
    for giver in ((shifted, second), (guide, grant_doc)):
        graph = deck((recipient, paid), giver, watcher('permanent-sacrificed'))
        assert not graph.gaps
        (grant_edge,) = graph.select(Selector(1, 'ability-granted'))
        (path,) = [p for p in graph.traverse().paths if p.event == 'permanent-sacrificed']
        assert path.source.position == 0 and path.source.payment_component == 1
        assert path.subject == 'Artifact Creature — Servo'
        assert path.support and path.support.granted_by == grant_edge.key


def test_fabricate_quantities() -> None:
    """Each issuer supplies its own alternatives. Removing one leaves the other and the printed pair."""
    keyword: dict[str, Any] = {'name': 'fabricate', 'value': 3}
    if not CANONICAL:
        keyword.update(clause=None, mana=None, land_type=None)
    maker = card('Maker', 'Creature', 'Fabricate 3'), packet(keywords=[dict(BASE, keyword=keyword)])
    rock = card('Rock', 'Artifact'), packet()
    for amounts in ((2, 1), (2,), (2, 1)):
        graph = deck(maker, rock, *(issuer(f'Guide {n}', n) for n in amounts))
        assert not graph.gaps
        walk = graph.traverse()
        entries = [p for p in walk.paths if p.target.mode in ('counters', 'tokens')]
        assert len(entries) == 2 * (1 + len(amounts))
        assert all(p.subject == 'Maker' and p.target.position == 0 for p in entries)
        assert len(walk.tokens) == 1 + len(amounts)
        for position, number in enumerate((3, *amounts)):
            giver = None
            if position:
                (source,) = graph.select(Selector(position + 1, 'ability-granted', actor='you', subject='deck'))
                assert source.output and source.output.token is False and source.output.grant_amount == number
                giver = source.key
            (placement,) = [p.target for p in entries if p.target.granted_by == giver and p.target.mode == 'counters']
            (creation,) = [p.target for p in entries if p.target.granted_by == giver and p.target.mode == 'tokens']
            assert placement.source_id == creation.source_id
            assert placement.trigger == creation.trigger
            assert placement.trigger and placement.trigger.subject == 'self'
            assert placement.output and placement.output.event == 'counter-placed'
            assert placement.output.subject == 'self' and placement.counter_kind == '+1/+1'
            assert creation.output and creation.output.event == 'token-created'
            (servo,) = [token for token in walk.tokens if token.maker == creation.key]
            assert servo.type_line == 'Artifact Creature — Servo'
            assert servo.quantity == creation.quantity == number
            # The d53 rollback leaves granted counter quantities unspecified.
            assert placement.quantity == (number if CANONICAL or giver is None else None)

    if not CANONICAL:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    assert CANONICAL
    test_fabricate_quantities()
