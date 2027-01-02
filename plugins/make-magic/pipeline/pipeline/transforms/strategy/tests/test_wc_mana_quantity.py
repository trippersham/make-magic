"""Each mana result keeps its own count, independent of the number of holders."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, STATIC, grant
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def mana(symbol, quantity):
    return effect(event='mana-produced', subject=ref('self'), symbol=symbol, spell_filter=None, quantity=quantity)


def check_units(graph, producer, units):
    holder = producer.object_id
    facts = {'object': holder, 'source': holder, 'actor': 'you', 'token': bool(producer.holder)}
    ok, bound = graph.bind_pending(producer, Observation('mana-produced', facts, {}))
    assert ok is True and bound.facts.get('amount') == producer.quantity == units
    if units is not None:
        for n in (1, 2, 3):
            pending = Observation('mana-produced', dict(facts, amount=n), {})
            assert graph.bind_pending(producer, pending)[0] is (n == units)


@pytest.mark.parametrize('rule', ['gold', 'vibranium'])
@pytest.mark.parametrize('units', [1, None])
def test_grant_and_intrinsic_mana_on_the_same_holder(units, rule):
    source = card(
        'Jaheira, Friend of the Forest',
        'Legendary Creature — Human Elf Druid',
        'Tokens you control have "{T}: Add {G}."',
    )
    issue = grant({'ability': 'produce'}, subject=dict(OBJ, zone='battlefield', token=True, controller='you'))
    use = dict(ACTIVATE, id='produce', occurrence=2, participants=[], effects=[mana('G', units)])
    maker = card(
        "T'Challa, the Black Panther",
        'Legendary Creature — Human Noble Hero',
        "Whenever T'Challa enters or attacks, create a tapped Vibranium token.",
    )
    event = trigger('creature-attacks', subject='self')
    if rule == 'gold':
        maker = card(
            'Curse of Opulence',
            'Enchantment — Aura Curse',
            'Whenever enchanted player is attacked, create a Gold token.',
        )
        event = trigger('player-is-attacked', subject='player', actor='either')
    create = effect(
        MAKE,
        definition=None,
        rule=rule,
        tapped=True if rule == 'vibranium' else None,
        quantity=1,
        subject=dict(OBJ, token=True, controller='you'),
    )
    action = dict(
        ACTION,
        kind='triggered',
        triggers=[event],
        created_by=None,
        missing_trigger=None,
        participants=[],
        effects=[create],
    )
    graph = deck((source, packet(dict(STATIC, effects=[issue]), use)), (maker, packet(action)))
    assert not graph.gaps
    (granted,) = graph.select(Selector(0, 'mana-produced'))
    (intrinsic,) = graph.select(Selector(1, 'mana-produced'))
    assert granted.holder == intrinsic.holder and granted.granted_by and not intrinsic.granted_by
    check_units(graph, granted, units)
    check_units(graph, intrinsic, 1)


@pytest.mark.parametrize('units', [3, None])
def test_spell_uses_its_own_count(units):
    source = card('Desperate Ritual', 'Instant — Arcane', 'Add {R}{R}{R}.', mana_cost='{1}{R}')
    graph = deck((source, packet(spell([], mana('R', units)))))
    assert not graph.gaps
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    check_units(graph, producer, units)


def test_spell_creating_treasure_supplies_one_unit_per_activation():
    source = card('Strike It Rich', 'Sorcery', 'Create a Treasure token.', mana_cost='{R}')
    create = effect(MAKE, definition=None, rule='treasure', quantity=1, subject=dict(OBJ, token=True, controller='you'))
    graph = deck((source, packet(spell([], create))))
    assert not graph.gaps
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    check_units(graph, producer, 1)


def test_doubling_mana_is_a_mana_ability_without_a_fixed_symbol_or_amount():
    """The result can add mana. No particular pool is needed to classify the action."""
    source = card('Doubling Cube', 'Artifact', '{3}, {T}: Double the amount of each type of unspent mana you have.')
    action = dict(
        ACTIVATE,
        participants=[],
        cost=dict(BASE, mana='{3}', events=[TAP]),
        effects=[effect(event='mana-doubled', subject=ref('you'))],
    )
    graph = deck((source, packet(action)))
    assert not graph.gaps
    (cube,) = graph.select(Selector(0, 'mana-doubled'))
    (tap,) = graph.payment_components
    assert tap.payment_id == cube.payment_id and cube.cost and cube.cost.mana == '{3}'
    assert tap.is_mana_ability is cube.is_mana_ability is True
    assert cube.quantity is None and cube.production is None
    for event in ('mana-produced', 'ability-activated'):
        (supplier,) = [e for e, port in graph.supplies if port.event == event]
        assert supplier is cube
