"""A standing discount counts the proposed spell once, independently of its starting price."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.ability_contract import Cost
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.regulations import Activate
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical casting prices')
CLAUSE = 'Blue spells you cast cost {1} less to cast.'
SAPPHIRE = card('Sapphire Medallion', 'Artifact', CLAUSE)
BLUE = {'kind': 'spell', 'controller': 'you', 'zone': 'stack', 'fragment': 'c:u', 'guards': []}


def discount_packet(clause=CLAUSE, **changes):
    discount = {'kind': 'generic-price-reduction', 'clause': clause, 'per': BLUE | changes}
    rule = effect(regulate={'operation': 'cast', 'disposition': discount})
    return packet(dict(STATIC, effects=[rule]))


def test_sapphire_medallion_applies_once_to_the_selected_spell_price():
    graph = deck((SAPPHIRE, discount_packet()))
    assert not graph.gaps
    (route,) = graph.discover_regulations(cast(origin='hand', subject='mulldrifter', mana_value=5))
    assert isinstance(route, ProvisionRegulation)
    assert not graph.discover_regulations(Activate(kind='activate', actor='a', subject='obj', mana_ability=False))
    facts = RestrictionFacts(route.edge.source_id, route.edge.object_id, zone_at_resolution='battlefield')
    assert graph.check_restrictions(route.edge, facts).possible is True
    assert graph.check_restrictions(route.edge, replace(facts, zone_at_resolution='graveyard')).possible is False

    spell = card('Mulldrifter', 'Creature — Elemental', colors=['U'], mana_cost='{4}{U}')
    action = prices.PriceAction(
        route.edge.source_id, 'mulldrifter', 'a', 'a', 'mana', card=spell, base_price=Cost.mana_price('{4}{U}')
    )
    for side in ('opponent', 'player'):
        assert prices.quote(route.bound, replace(action, actor=side, controller=side)).possible is None
    quote = prices.quote(route.bound, action)
    assert quote.possible is True and quote.cost == Cost.mana_price('{3}{U}')
    evoke = replace(action, route='other-alternative', base_price=Cost.mana_price('{2}{U}'))
    assert prices.quote(route.bound, evoke).cost == Cost.mana_price('{1}{U}')
    assert spell['mana_cost'] == '{4}{U}'
    counter = replace(action, identity='counterspell', card={'colors': ['U']}, base_price=Cost.mana_price('{U}{U}'))
    assert prices.quote(route.bound, counter).cost == Cost.mana_price('{U}{U}')
    for mismatch in (
        replace(action, actor='b'),
        replace(action, route='activation'),
        replace(action, card={'colors': [], 'color_identity': ['U']}),
        replace(action, card={'colors': ['R']}),
    ):
        assert prices.quote(route.bound, mismatch).possible is False
    for incomplete in (
        replace(action, identity=None),
        replace(action, actor=None),
        replace(action, controller='either'),
        replace(action, card=None),
        replace(action, card={'color_identity': ['U']}),
        replace(action, card={'colors': ['U', '?']}),
        replace(action, base_price=None),
    ):
        assert prices.quote(route.bound, incomplete).possible is None


def test_goblin_electromancer_checks_the_proposed_spell_type():
    clause = 'Instant and sorcery spells you cast cost {1} less to cast.'
    source = card('Goblin Electromancer', 'Creature — Goblin Wizard', clause)
    graph = deck((source, discount_packet(clause, fragment='(t:instant or t:sorcery)')))
    assert not graph.gaps
    (bound,) = graph.provisions
    for name, kind, expected in (
        ('Thirst for Knowledge', 'Instant', True),
        ('Divination', 'Sorcery', True),
        ('Cloudkin Seer', 'Creature — Elemental Wizard', False),
    ):
        spell = card(name, kind, mana_cost='{2}{U}')
        action = prices.PriceAction(
            bound.edge.source_id, name, 'a', 'a', 'mana', card=spell, base_price=Cost.mana_price('{2}{U}')
        )
        quote = prices.quote(bound, action)
        assert quote.possible is expected
        assert quote.cost == (Cost.mana_price('{1}{U}') if expected else None)
        assert prices.quote(bound, replace(action, card={'colors': ['U']})).possible is None


def test_discount_requires_own_spell_and_an_executable_selector():
    with pytest.raises(ValidationError):
        discount_packet(controller='opponent')
    guard = {'slot': 'object', 'fragment': 't:instant', 'condition': None, 'snapshot': 'objects'}
    for declaration in (
        discount_packet(zone='hand'),
        discount_packet(fragment='not-a-filter'),
        discount_packet(guards=[guard]),
    ):
        graph = deck((SAPPHIRE, declaration))
        assert graph.gaps and not graph.provisions
