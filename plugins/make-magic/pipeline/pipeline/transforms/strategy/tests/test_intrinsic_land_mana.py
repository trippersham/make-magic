"""CR 305.6 gives one activation per basic land type on the selected land."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import check_units, mana

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct graph')


def activation(symbols, quantity=1):
    return dict(ACTIVATE, participants=[], effects=[mana(s, quantity) for s in symbols])


def check_routes(graph, colors):
    assert not graph.gaps
    producers = graph.select(Selector(0, 'mana-produced'))
    assert sorted(e.production.symbol for e in producers) == sorted(colors)
    assert len({e.source_id for e in producers}) == len({e.action_id for e in producers}) == len(colors)
    assert len(graph.payments) == len(colors)
    for producer in producers:
        assert producer.is_mana_ability is True and producer.cost.tap
        (tap,) = [p for p in graph.payments if p.payment_id == producer.payment_id]
        assert tap.output.event == 'became-tapped' and tap.source_id == producer.source_id
        assert graph.complete_payment(producer.payment_id, (tap,))
        check_units(graph, producer, 1)
        assert producer.production.accepts('C', None) is False
        for symbol in colors:
            assert producer.production.accepts(symbol, None) is (symbol == producer.production.symbol)
    return producers


@pytest.mark.parametrize(
    ('name', 'types', 'reminder', 'colors'),
    [
        ('Island', 'Basic Land — Island', '({T}: Add {U}.)', 'U'),
        ('Snow-Covered Plains', 'Basic Snow Land — Plains', '({T}: Add {W}.)', 'W'),
        ('Taiga', 'Land — Mountain Forest', '({T}: Add {R} or {G}.)', 'RG'),
        ('Tropical Island', 'Land — Forest Island', '({T}: Add {G} or {U}.)', 'GU'),
    ],
)
def test_optional_reminder_evidence_converges_on_independent_activations(name, types, reminder, colors):
    source = card(name, types, reminder)
    explicit = deck((source, packet(activation(colors))))
    ignored = deck((source, packet(ignored=[1])))
    assert check_routes(explicit, colors) == check_routes(ignored, colors)
    assert explicit.abilities == ignored.abilities


def test_mana_does_not_depend_on_reminder_wording_or_printed_activation():
    arbor = card(
        'Dryad Arbor',
        'Land Creature — Forest Dryad',
        '(This land isn\'t a spell, it\'s affected by summoning sickness, and it has "{T}: Add {G}.")',
    )
    check_routes(deck((arbor, packet(ignored=[1]))), 'G')
    check_routes(deck((card('Island', 'Basic Land — Island'), packet())), 'U')
    wastes = card('Wastes', 'Basic Land', '{T}: Add {C}.')
    (producer,) = deck((wastes, packet(activation('C')))).select(Selector(0, 'mana-produced'))
    assert producer.production and producer.production.symbol == 'C' and producer.line == 1


@pytest.mark.parametrize(
    ('source', 'answer'),
    [
        (card('Island', 'Basic Land — Island', '({T}: Add {U}.)'), activation('R')),
        (card('Island', 'Basic Land — Island', '({T}: Add {U}.)'), activation('U', 2)),
        (card('Island', 'Basic Land — Island', '({T}: Add {U}.)'), activation('UU')),
        (card('Island Sanctuary', 'Enchantment', '({T}: Add {U}.)'), activation('U')),
        (card('Sol Ring', 'Artifact', '({T}: Add {C}{C}.)'), activation('C', 2)),
    ],
)
def test_unrelated_reminders_and_inconsistent_claims_cannot_grant_abilities(source, answer):
    g = deck((source, packet(answer)))
    assert g.gaps
    emitted = g.select(Selector(0, 'mana-produced'))
    assert all(e.production and e.production.symbol == 'U' and e.quantity == 1 for e in emitted)
    if source['type_line'] != 'Basic Land — Island':
        assert not emitted


def test_a_dual_land_cannot_fund_one_color_with_the_other_activations_price():
    from pipeline.transforms.strategy.event_evidence import Observation

    source = card('Taiga', 'Land — Mountain Forest', '({T}: Add {R} or {G}.)')
    graph = deck((source, packet(ignored=[1])))
    first, second = check_routes(graph, 'RG')
    (tap,) = [p for p in graph.payment_components if p.payment_id == first.payment_id]
    card_row = {'0': graph.card_at_rest(0)}
    facts = {'source': '0', 'object': '0', 'actor': 'you', 'activation_id': 'tap', 'token': False}
    paid = dict(facts, origin='battlefield', object_controller='you', tapped=False, entered_this_turn=False)
    price = Observation('became-tapped', paid, card_row, producer_key=tap.key)
    for edge, expected in [(first, True), (second, False)]:
        assert edge.production is not None
        proposal = Observation('mana-produced', dict(facts, mana_symbol=edge.production.symbol, amount=1), card_row)
        outcome = graph.replace_pending(edge, proposal, (), payments=(price,))
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is expected


@pytest.mark.parametrize(
    ('name', 'types', 'text', 'colors'),
    [
        ('Island', 'Basic Land — Island', '({T}: Add {U}.)', 'U'),
        ('Taiga', 'Land — Mountain Forest', '({T}: Add {R} or {G}.)', 'RG'),
    ],
)
def test_intrinsic_mana_survives_extraction_gaps(name, types, text, colors):
    source = card(name, types, text, mana_cost='')
    events = set(load_assets().events)
    fresh = inspect_card(source, record(source, packet(ignored=[1])), events)
    producers = check_routes(fresh, colors)
    stale = record(dict(source, type_line='Land', oracle_text='{T}: Add {B}.'), packet(activation('B')))
    for saved, reason in ((None, 'missing'), (stale, 'stale')):
        graph = inspect_card(source, saved, events)
        assert [gap.reason for gap in graph.gaps] == [reason]
        assert graph.sources[0].fingerprint is None
        assert graph.select(Selector(0, 'mana-produced')) == producers
        assert graph.payments == fresh.payments


def test_missing_record_cannot_turn_a_name_or_unresolved_face_into_mana():
    island = card('Island', 'Basic Land — Island')
    for source in (
        card('Island Sanctuary', 'Enchantment'),
        card('Wastes', 'Basic Land', '{T}: Add {C}.'),
        card('Pair', 'Land — Island // Land — Forest'),
        dict(island, card_faces=[island, card('Other', 'Land — Forest')]),
    ):
        graph = inspect_card(source, None, set(load_assets().events))
        assert not graph.select(Selector(0, 'mana-produced')) and not graph.payments
