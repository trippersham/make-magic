"""Upgrade only archived prices with a unique owner. Keep old movement evidence for audit."""

from copy import deepcopy

import pytest

from pipeline.transforms.strategy import ability_migration as m
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, EMPTY, SPELL, SPIRIT, ref
from pipeline.transforms.strategy.tests.test_direct_siblings import MANA, MISSING, TAP
from pipeline.transforms.strategy.tests.test_wc_payment_contract import BASE, OTHER, PAIR, SECOND, sacrifice

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Offline replay uses the canonical author')


def upgrade(raw):
    original = deepcopy(raw)
    wire, evidence = m.migrate_evidence(m.migrate_operations(m.migrate_requirements(raw)))
    assert original == raw
    assert m.migrate_evidence(wire) == (wire, ())
    return wire, evidence


@pytest.mark.parametrize('nested', [True, False])
@pytest.mark.parametrize(('additional', 'expected'), [([], False), ([DRAW], True), ([MISSING], None)])
def test_compare_library_receipts(nested, additional, expected):
    action = dict(ACT, cost=m.cost_declaration(TAP.model_dump()), effects=[MANA, *additional])
    raw = dict(EMPTY, abilities=[action])
    path = '/abilities/0/moves_library'
    if nested:
        raw = dict(
            EMPTY,
            tokens=[
                {
                    'definition': 'scout',
                    'token': dict(SPIRIT, lines=['{T}: Add one mana of any color.'], abilities=[action]),
                }
            ],
        )
        path = '/tokens/0/token' + path
    for value in (False, True, False):
        action['moves_library'] = value
        if expected is not None and expected is not value:
            with pytest.raises(ValueError, match=path):
                upgrade(raw)
        else:
            _, audit = upgrade(raw)
            assert audit == ((path, value, expected),)


@pytest.mark.parametrize('price', ['activation', 'additional', 'offer'])
def test_price_owner(price):
    holder = {'event': 'permanent-sacrificed', 'subject': ref('self')}
    events = [holder, sacrifice(quantity=2, fragment=PAIR)]
    guards = [OTHER, SECOND]
    fee = {'cost': dict(BASE, events=events), 'sacrifice_guards': guards}
    paid = price == 'offer'
    if price == 'activation':
        action = dict(ACT, **fee, moves_library=True, effects=[DRAW])
    else:
        fee.update(id='offer', line=1, optional=paid)
        action = dict(
            SPELL,
            additional=None if paid else fee,
            payments=[fee] if paid else [],
            effects=[dict(DRAW, payment='offer' if paid else None)],
        )
    raw = dict(EMPTY, abilities=[action])
    wire, _ = upgrade(raw)
    ability = wire['abilities'][0]
    paid_at = ability if price == 'activation' else (ability['payments'][0] if paid else ability['additional'])
    assert 'sacrifice_guards' not in paid_at
    first, second = paid_at['cost']['events']
    assert first == holder
    assert second['subject']['guards'] == guards
    assert second['quantity'] == 2
    for invalid in ([holder], [sacrifice(), sacrifice()], [sacrifice(OTHER)]):
        events[:] = invalid
        with pytest.raises(ValueError, match='sacrifice'):
            upgrade(raw)
    events[:] = [holder, sacrifice(quantity=2, fragment=PAIR)]
    assert upgrade(raw)[0] == wire
