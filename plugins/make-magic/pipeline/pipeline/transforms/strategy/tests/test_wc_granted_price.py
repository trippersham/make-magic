"""Only an admitted keyword grant supplies its route's price."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.extraction_repair import repair_prompt
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_provision_foundry import rule_data
from pipeline.transforms.strategy.tests.test_provision_prices import price as base_price
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, STATIC, effect, grant
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical action terms')

BASE = 'The blitz cost is equal to its mana cost.'
REDUCTION = (
    "Blitz costs you pay cost {1} less for each time you've cast your commander from the command zone this game."
)
HENZIE = card(
    'Henzie "Toolbox" Torre',
    'Legendary Creature — Devil Rogue',
    f'Each creature spell you cast with mana value 4 or greater has blitz. {BASE}\n{REDUCTION}',
)
MYREL = dict(card('Myrel, Shield of Argive', 'Legendary Creature — Human Soldier', mana_cost='{3}{W}'), cmc=4)


def henzie(*, line=None, name='blitz_grant', role=None):
    spell = {'kind': 'spell', 'fragment': 't:creature mv>=4', 'guards': [], 'controller': 'you', 'zone': 'stack'}
    issued = grant(
        {'keyword': 'blitz'}, subject=spell, line=line, result_id=name, until=None, optional=False, conditions=[BASE]
    )
    price = {'kind': 'granted-keyword-price', 'clause': BASE, 'grant': ref(name, role), 'basis': 'spell-mana-cost'}
    count = {'kind': 'commander-casts', 'player': 'you', 'origin': 'command', 'period': 'game'}
    discount = {'kind': 'generic-price-reduction', 'clause': REDUCTION, 'per': count}
    return (
        dict(STATIC, effects=[issued, effect(regulate={'operation': 'cast', 'disposition': price})]),
        dict(STATIC, line=2, effects=[effect(regulate={'operation': 'cast', 'disposition': discount})]),
    )


@pytest.mark.parametrize('name', ['blitz_grant', 'renamed'])
def test_henzie_grant_is_a_dependency_only_of_its_price(name):
    graph = deck((HENZIE, packet(*henzie(name=name))))
    assert not graph.gaps
    price, discount = graph.provisions
    (supplier,) = [e for e in graph.abilities if e.output and e.output.event == 'ability-granted']
    assert graph.dependency_roles(price.edge) == {'grant': (supplier,)}
    assert graph.dependencies(price.edge) == (supplier,)
    assert graph.dependencies(discount.edge) == ()
    assert graph.discover_regulations(source=supplier)[0].edge is price.edge
    action = prices.PriceAction(
        price.edge.source_id, 'myrel', 'p0', 'p0', 'granted-blitz', card=MYREL, dependencies=True
    )
    quote = prices.quote(price, action)
    assert quote.possible is True and quote.cost and quote.cost.mana == '{3}{W}'
    assert prices.quote(price, replace(action, controller='p1')).possible is False
    assert prices.quote(price, replace(action, dependencies=None)).possible is None


def test_rejected_grant_keeps_the_independent_native_discount():
    graph = deck((HENZIE, packet(*henzie(line=2))))
    assert graph.gaps and not any(e.output and e.output.event == 'ability-granted' for e in graph.abilities)
    assert not any(e.declaration and e.declaration.line == 1 for e in graph.abilities)
    (discount,) = graph.provisions
    assert isinstance(discount.rule, prices.GenericPriceReduction)
    assert [r.edge for r in graph.discover_regulations(cast(origin='hand'))] == [discount.edge]

    action = prices.PriceAction(
        discount.edge.source_id, 'native', 'p0', 'p0', 'native-blitz', base_price=base_price(mana='{3}{W}')
    )
    quote = prices.quote(discount, action, count=prices.PriceCountSnapshot('p0', 1, discount.rule.per))
    assert quote.possible is True and quote.cost and quote.cost.mana == '{2}{W}'
    assert prices.quote(discount, action).possible is None


def test_removed_grant_cannot_be_replaced_by_a_sibling_or_another_route():
    graph = deck((HENZIE, packet(*henzie())))
    price, discount = graph.provisions
    (supplier,) = [e for e in graph.abilities if e.output and e.output.event == 'ability-granted']
    remaining = tuple(e for e in graph.abilities if e is not supplier)
    assert supplier.declaration and supplier.output
    for substitutes in (
        (),
        (replace(supplier),),
        (replace(supplier, declaration=supplier.declaration.model_copy()),),
        (replace(supplier, position=1),),
        (replace(supplier, holder=(0, 1, 'other')),),
        (replace(supplier, line=2),),
        (replace(supplier, mode='other'),),
        (replace(supplier, output=supplier.output.model_copy(update={'granted_keyword': 'haste'})),),
        (replace(supplier, route_index=1),),
        (replace(supplier, action_id=(0, 9)),),
        (replace(supplier, payment_id=(0, 9)),),
        (supplier, supplier),
    ):
        view = replace(graph, abilities=remaining + substitutes)
        assert view.dependencies(price.edge) == (None,)
        assert view.provisions == (discount,)
        assert not view.discover_regulations(source=price.edge)
    withheld = replace(graph, _withheld=frozenset({supplier.key}))
    assert withheld.provisions == (discount,)
    restored = replace(graph, abilities=(*remaining, supplier))
    assert restored.dependencies(price.edge) == (supplier,)
    assert restored.provisions == (price, discount)


def test_same_declaration_on_two_holders_cannot_supply_a_missing_grant():
    pair = HENZIE, packet(*henzie())
    graph = deck(pair, pair)
    first, second = [item for item in graph.provisions if isinstance(item.rule, prices.GrantedKeywordPrice)]
    (left,) = graph.dependencies(first.edge)
    (right,) = graph.dependencies(second.edge)
    assert left and right and left.position == 0 and right.position == 1
    view = replace(graph, abilities=tuple(e for e in graph.abilities if e is not left))
    assert view.dependencies(first.edge) == (None,)
    assert view.dependencies(second.edge) == (right,)
    assert first not in view.provisions and second in view.provisions


def check_repair(source, abilities, code, operand, value):
    data = card_input(source)
    raw = json.dumps(dict(EMPTY, abilities=abilities)).encode()
    prompt = repair_prompt(data, raw, record=saved(data, raw))
    payload = json.loads(prompt.split('BEGIN REPAIR DATA\n')[1].split('\nEND REPAIR DATA')[0])
    (issue,) = [item for item in payload['diagnostics'] if item['code'] == code]
    assert issue['pointer'] == '/abilities/0/effects/1/' + operand.replace('.', '/')
    node = payload['previous']
    for step in issue['pointer'].split('/')[1:]:
        node = node[int(step) if isinstance(node, list) else step]
    assert node == value
    assert operand in issue['expected'] and operand.rsplit('.', 1)[0] in issue['observed']
    assert 'provision.' not in issue['expected'] + issue['observed']


def test_repair_names_the_granted_price_reference():
    check_repair(
        HENZIE, henzie(role='subject'), 'granted-price-reference', 'regulate.disposition.grant.role', 'subject'
    )


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('controller', 'opponent'),
        ('zone', 'hand'),
        ('guards', [{'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.caster == "you"'}]),
    ],
)
def test_repair_names_the_paid_spell_operand(field, value):
    rule = rule_data()
    rule['clause'] = (
        'When you spend this mana to cast an instant or sorcery spell with mana value 3 or less, '
        "you may exile that spell instead of putting it into its owner's graveyard as it resolves."
    )
    source = card("Forger's Foundry", 'Artifact', '{T}: Add {U}. ' + rule['clause'])
    rule['spell'][field] = value
    mana = effect(
        event='mana-produced', subject=ref('self'), result_id='blue', symbol='U', spell_filter=None, quantity=1
    )
    move = effect(replace=rule, requires=[{'succeeded': 'blue'}])
    owner = dict(ACTIVATE, participants=[], id='foundry_mana', effects=[mana, move])
    check_repair(source, [owner], 'paid-spell-snapshot', f'replace.spell.{field}', value)
