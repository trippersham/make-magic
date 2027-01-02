"""At cost determination, count the specified objects for the proposed spell only."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.ability_contract import Cost
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical casting prices')

CREATURES = dict(OBJ, zone='battlefield', fragment='t:creature', controller='either')
EACH = 'This spell costs {1} less to cast for each creature on the battlefield.'
BOLT = 'This spell costs {3} less to cast if you control a creature with power 4 or greater.'
POWER = dict(CREATURES, controller='you', fragment='t:creature pow>=4')
LESSONS = (
    'Noncreature spells you cast cost {1} less to cast as long as '
    'there are three or more Lesson cards in your graveyard.'
)
OWNER = {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.object_owner == event.actor'}
GRAVE = dict(OBJ, zone='graveyard', fragment='t:lesson', controller='either', token=False, guards=[OWNER])
NONCREATURE = {'kind': 'spell', 'fragment': '-t:creature', 'controller': 'you', 'zone': 'stack', 'guards': []}
ANGEL = Member(
    'angel', 'object', controller='a', zone='battlefield', resolution={'type_line': 'Creature — Angel', 'power': '4'}
)


def threshold(eligible: dict, minimum: int, amount: int, spell: str | dict = 'self') -> dict:
    return {
        'kind': 'threshold',
        'eligible': eligible,
        'condition': f'count >= {minimum}',
        'amount': amount,
        'spell': spell,
    }


def declaration(clause, per):
    discount = {'kind': 'generic-price-reduction', 'clause': clause, 'per': per}
    rule = effect(regulate={'operation': 'cast', 'disposition': discount})
    return packet(dict(STATIC, effects=[rule]))


def proposal(source, per, spell=None):
    graph = deck((source, declaration(source['oracle_text'], per)))
    assert not graph.gaps
    identity = 'other' if spell else '0'
    (route,) = graph.discover_regulations(cast(origin='hand', subject=identity, permanent_spell=False))
    assert isinstance(route, ProvisionRegulation)
    face = spell or source
    action = prices.PriceAction(
        route.edge.source_id, identity, 'a', 'a', 'mana', card=face, base_price=Cost.mana_price(face['mana_cost'])
    )
    facts = RestrictionFacts(route.edge.source_id, route.edge.object_id, zone_at_resolution='stack')
    assert graph.check_restrictions(route.edge, facts).possible is (spell is None)
    battlefield = replace(facts, zone_at_resolution='battlefield')
    assert graph.check_restrictions(route.edge, battlefield).possible is (spell is not None)
    return graph, route.bound, action


def test_vanquish_the_horde_counts_all_creatures_only_for_this_spell():
    source = card('Vanquish the Horde', 'Sorcery', EACH, mana_cost='{6}{W}{W}')
    graph, bound, action = proposal(source, CREATURES)
    assert not graph.discover_regulations(cast(origin='hand', subject='1'))
    enemy = replace(ANGEL, identity='token', token=True, controller='b')
    rock = replace(ANGEL, identity='sol', resolution={'type_line': 'Artifact'})
    pool = CandidatePool((ANGEL, enemy, rock, replace(enemy, identity='dead', zone='graveyard')), complete=True)
    quote = prices.quote(bound, action, graph=graph, pool=pool)
    assert quote.possible is True and quote.cost == Cost.mana_price('{4}{W}{W}')
    empty = prices.quote(bound, action, graph=graph, pool=CandidatePool((), complete=True))
    assert empty.possible is True and empty.cost == action.base_price
    assert prices.quote(bound, action).possible is None
    for unknown in (
        replace(pool, complete=False),
        CandidatePool((replace(ANGEL, resolution=None),), True),
        CandidatePool((ANGEL, replace(enemy, resolution=None)), True),
    ):
        quote = prices.quote(bound, action, graph=graph, pool=unknown)
        assert quote.possible is None and quote.cost is None
    with pytest.raises(ValueError, match='repeat'):
        prices.quote(bound, action, graph=graph, pool=CandidatePool((ANGEL, ANGEL), True))
    with pytest.raises(ValueError, match='graph'):
        other = deck((source, declaration(EACH, CREATURES)))
        prices.quote(bound, action, graph=other, pool=pool)
    for wrong in (
        replace(action, identity='1'),
        replace(action, actor='b'),
        replace(action, route='activation'),
        replace(action, card=card('Wrath of God', 'Sorcery')),
    ):
        quote = prices.quote(bound, wrong, graph=graph, pool=pool)
        assert quote.possible is False and quote.cost is None
    for missing in (
        replace(action, identity=None),
        replace(action, actor=None),
        replace(action, card=None),
        replace(action, base_price=None),
    ):
        assert prices.quote(bound, missing, graph=graph, pool=pool).possible is None


def test_bolt_bend_uses_current_power_and_reduces_once():
    source = card('Bolt Bend', 'Instant', BOLT, mana_cost='{3}{R}')
    graph, bound, action = proposal(source, threshold(POWER, 1, 3))
    action = replace(action, route='other-alternative', base_price=Cost.mana_price('{5}{R}'))
    with pytest.raises(ValueError, match='spell'):
        prices.quote(bound, action, graph=graph, pool=CandidatePool((replace(ANGEL, identity=action.identity),), True))
    for members, expected in (
        ((ANGEL, replace(ANGEL, identity='second')), True),
        ((), False),
        ((replace(ANGEL, controller='b'),), False),
        ((replace(ANGEL, controller=None),), None),
        ((replace(ANGEL, resolution={'type_line': 'Creature', 'power': '3'}),), False),
        ((replace(ANGEL, resolution={'type_line': 'Creature', 'power': '*'}),), None),
    ):
        quote = prices.quote(bound, action, graph=graph, pool=CandidatePool(members, True))
        assert quote.possible is expected
        assert quote.cost == (Cost.mana_price('{2}{R}') if expected else None)


def test_fixed_discount_keeps_a_decisive_witness_despite_unknown_power():
    source = card('Bolt Bend', 'Instant', BOLT, mana_cost='{3}{R}')
    graph, bound, action = proposal(source, threshold(POWER, 1, 3))
    unknown = replace(ANGEL, identity='other', resolution={'type_line': 'Creature', 'power': '*'})
    for members in ((ANGEL,), (ANGEL, unknown), (unknown, ANGEL)):
        quote = prices.quote(bound, action, graph=graph, pool=CandidatePool(members, True))
        assert quote.possible is True and quote.cost == Cost.mana_price('{R}')
    with pytest.raises(ValueError, match='repeat'):
        prices.quote(bound, action, graph=graph, pool=CandidatePool((unknown, ANGEL, ANGEL), True))


def test_threshold_cannot_guess_an_intermediate_count():
    clause = 'This spell costs {3} less to cast if you control exactly two creatures.'
    source = card('Test', 'Instant', clause, mana_cost='{3}{R}')
    per = dict(threshold(dict(CREATURES, controller='you'), 2, 3), condition='count == 2')
    graph, bound, action = proposal(source, per)
    pool = CandidatePool(
        (ANGEL, replace(ANGEL, identity='b', controller=None), replace(ANGEL, identity='c', controller=None)), True
    )
    quote = prices.quote(bound, action, graph=graph, pool=pool)
    assert quote.possible is None and quote.cost is None


def test_gran_gran_checks_ownership_and_the_proposed_spell():
    source = card('Gran-Gran', 'Legendary Creature — Human Peasant Ally', LESSONS)
    spell = card('Divination', 'Sorcery', mana_cost='{2}{U}')
    graph, bound, action = proposal(source, threshold(GRAVE, 3, 1, NONCREATURE), spell)
    lesson = Member(
        'l', 'object', owner='a', zone='graveyard', token=False, resolution={'type_line': 'Sorcery — Lesson'}
    )
    two = (replace(lesson, identity='first'), replace(lesson, identity='second'))
    pool = CandidatePool((*two, lesson), True)
    quote = prices.quote(bound, action, graph=graph, pool=pool)
    assert quote.possible is True and quote.cost == Cost.mana_price('{1}{U}')
    unknown = replace(lesson, owner=None, identity='unknown')
    for members, expected in (((unknown,), False), ((*two, lesson, unknown), True)):
        quote = prices.quote(bound, action, graph=graph, pool=CandidatePool(members, True))
        assert quote.possible is expected
        assert quote.cost == (Cost.mana_price('{1}{U}') if expected else None)
    for other, expected in (
        (replace(lesson, owner='b', controller='a'), False),
        (replace(lesson, zone='hand'), False),
        (replace(lesson, resolution={'type_line': 'Sorcery'}), False),
        (replace(lesson, token=True), False),
        (replace(lesson, owner=None), None),
    ):
        quote = prices.quote(bound, action, graph=graph, pool=CandidatePool((*two, other), True))
        assert quote.possible is expected and quote.cost is None
    for wrong in (replace(action, card=source), replace(action, actor='b')):
        assert prices.quote(bound, wrong, graph=graph, pool=pool).possible is False
    assert prices.quote(bound, replace(action, card=None), graph=graph, pool=pool).possible is None
    assert prices.quote(bound, replace(action, dependencies=True)).possible is None


def test_threshold_requires_a_count_condition_and_a_price_time_selector():
    with pytest.raises(ValidationError):
        declaration(BOLT, dict(threshold(POWER, 1, 3), condition='event.tapped'))
    source = card('Bolt Bend', 'Instant', BOLT)
    for per in (
        threshold(dict(POWER, snapshot='resolution'), 1, 3),
        threshold(dict(POWER, fragment='invalid'), 1, 3),
        threshold(dict(GRAVE, guards=[]), 3, 1, NONCREATURE),
    ):
        graph = deck((source, declaration(BOLT, per)))
        assert graph.gaps and not graph.provisions


def test_conditional_discount_guidance_uses_the_wire_discriminator_and_a_single_predicate():
    from pipeline.transforms.strategy import card_extraction
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_author import SOURCE

    schema = Extraction.model_json_schema()['$defs']['PriceThreshold']
    assert next(iter(schema['properties'])) == schema['required'][0] == 'kind'
    prompt = card_extraction.ability_prompt(card_extraction.card_input(SOURCE))
    assert schema['description'] in prompt
    assert 'Cite printed thresholds in conditions.' not in prompt
    assert 'Keep the printed evidence in conditions.' not in prompt
    reduction = prices.PriceThreshold.model_validate(threshold(POWER, 1, 3))
    assert [reduction.matches(n) for n in (None, 0, 1, 2)] == [None, False, True, True]
