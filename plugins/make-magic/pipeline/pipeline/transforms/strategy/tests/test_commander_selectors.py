"""A deck supplies commander roles independently of the card's printed instructions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_activation_allocation import propose
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_produced_mana_allocation import allocate, production
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical commander bindings')

TYMNA = card('Tymna the Weaver', 'Legendary Creature — Human Cleric', role='commander', color_identity=['B', 'W'])
SILAS = card(
    'Silas Renn, Seeker Adept', 'Legendary Artifact Creature — Human', role='commander', color_identity=['B', 'U']
)
KOZILEK = card('Kozilek, the Great Distortion', 'Legendary Creature — Eldrazi', role='commander', color_identity=[])
OTHER = dict(
    card('Myrel, Shield of Argive', 'Legendary Creature — Human Soldier', mana_cost='{3}{W}'),
    cmc=4,
    role='main',
    color_identity=['W'],
)
LIMIT = "in your commander's color identity"
ADD = f'{{T}}: Add one mana of any color {LIMIT}.'
MOVE = 'Put your commander into your hand from the command zone.'
LIFE = "Pay life equal to the number of colors in your commanders' color identity"


def build(source, row, *members):
    return deck((source, packet(row)), *((c, packet()) for c in members))


@pytest.mark.parametrize('name,kind', [('Command Tower', 'Land'), ('Arcane Signet', 'Artifact')])
def test_commander_mana_is_checked_on_issue_and_spend(name, kind):
    source = card(name, kind, ADD)
    row = activate(dict(BASE, events=[TAP]), mana('commander-color', 1))
    graph = build(source, row, OTHER, TYMNA, SILAS)
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    assert producer.is_mana_ability is True and not graph.gaps
    total = CastPaymentTotal('S', '1', 'a', 4)
    unit = production(graph, total, line=1, symbol='U')
    for letter in 'WB':
        other = production(graph, total, line=1, symbol=letter)
        assert allocate(graph, total, (other, 'G', 'G', 'W')) is True
    assert allocate(graph, total, (unit, 'G', 'G', 'W')) is True
    for letter, expected in [('G', False), ('R', False), ('C', False), (None, None)]:
        wrong = replace(unit, facts=dict(unit.facts, mana_symbol=letter))
        assert allocate(graph, total, (wrong, 'G', 'G', 'W')) is expected
    assert allocate(graph, total, (unit, unit, 'G', 'W')) is False


@pytest.mark.parametrize(
    'members,expected',
    [
        ([TYMNA], False),
        ([SILAS], True),
        ([KOZILEK], False),
        ([OTHER], None),
        ([SILAS, dict(TYMNA, color_identity=None)], None),
        ([dict(SILAS, color_identity='U')], None),
        ([dict(SILAS, color_identity=['C'])], None),
    ],
)
def test_identity_never_uses_a_deck_union_or_guesses_missing_evidence(members, expected):
    source = card('Arcane Signet', 'Artifact', ADD)
    row = activate(dict(BASE, events=[TAP]), dict(mana('any-color', 1), conditions=[LIMIT]))
    graph = build(source, row, *members)
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    facts = {'actor': 'you', 'object': '0', 'source': '0', 'token': False}
    for letter, want in [('U', expected), ('C', False), (None, None)]:
        proposal = Observation('mana-produced', dict(facts, mana_symbol=letter), {})
        assert graph.bind_pending(producer, proposal)[0] is want
    assert graph.bind_pending(producer, Observation('mana-produced', facts, {}))[0] is None


def test_identity_needs_its_own_citation():
    source = card('Manalith', 'Artifact', '{T}: Add one mana of any color.')
    row = activate(dict(BASE, events=[TAP]), mana('commander-color', 1))
    assert not build(source, row, TYMNA).select(Selector(0, 'mana-produced'))
    tower = card('Command Tower', 'Land', ADD)
    row = activate(dict(BASE, events=[TAP]), mana('any-color', 1))
    assert not build(tower, row, TYMNA).select(Selector(0, 'mana-produced'))


@pytest.mark.parametrize('symbol,conditions', [('commander-color', []), ('any-color', [LIMIT])])
def test_identity_preserves_its_declaration_and_rejects_foreign_citations(symbol, conditions):
    source = card('Command Tower', 'Land', ADD)
    result = dict(mana(symbol, 1), conditions=conditions)
    row = activate(dict(BASE, events=[TAP]), result)
    (producer,) = build(source, row, TYMNA).select(Selector(0, 'mana-produced'))
    assert producer.production and producer.production.symbol == 'commander-color'
    assert producer.printed_result and producer.printed_result.model_dump(by_alias=True) == result
    assert producer.conditions == tuple(conditions)
    wrong = dict(result, conditions=[*conditions, 'Add {C}.'])
    assert not build(source, dict(row, effects=[wrong]), TYMNA).select(Selector(0, 'mana-produced'))


def room(*members):
    source = card('War Room', 'Land', f'{{3}}, {{T}}, {LIFE}: Draw a card.')
    life = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 'commander-colors'}
    row = activate(dict(BASE, mana='{3}', events=[TAP, life]))
    graph = build(source, row, *members)
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    facts = {
        'activation_id': 'use',
        'source': '0',
        'object': '0',
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'battlefield',
        'tapped': False,
    }
    return graph, draw, Observation('became-tapped', facts, {'0': source}, producer_key=tap.key)


def test_commander_life_is_one_distinct_union_on_this_activation():
    graph, draw, tap = room(TYMNA, SILAS)
    (life,) = graph.select(Selector(0, 'life-loss-drain'))
    assert life.quantity == 3 and life.payment_id == draw.payment_id
    facts = {'activation_id': 'use', 'source': '0', 'object': 'you', 'actor': 'you', 'amount': 3}
    debit = Observation('life-loss-drain', facts, {}, producer_key=life.key)
    assert propose(graph, draw, 'CCC', tap, debit) is True
    assert propose(graph, draw, 'CC', tap, debit) is False
    assert propose(graph, draw, 'CCC', tap) is False
    for change in [
        {'amount': 4},
        {'amount': 2},
        {'actor': 'opponent'},
        {'activation_id': 'other'},
        {'source': '1'},
    ]:
        assert propose(graph, draw, 'CCC', tap, replace(debit, facts=facts | change)) is False
    missing, target, fee = room(dict(TYMNA, color_identity=None), SILAS)
    assert propose(missing, target, 'CCC', fee, debit) is None
    empty, target, fee = room(KOZILEK)
    assert not empty.select(Selector(0, 'life-loss-drain'))
    assert propose(empty, target, 'CCC', fee) is True
    assert propose(empty, target, 'CCC', fee, debit) is False


@pytest.mark.parametrize('altar', [False, True])
def test_commander_move_binds_role_owner_origin_and_destination(altar):
    if altar:
        source = card(
            'Netherborn Altar',
            'Artifact',
            f'{{T}}, Put a soul counter on this artifact: {MOVE} '
            'Then you lose 3 life for each soul counter on this artifact.',
        )
        price = {'event': 'counter-placed', 'subject': ref('self'), 'counter_kind': 'soul', 'quantity': 1}
    else:
        source = card('Command Beacon', 'Land', f'{{T}}, Sacrifice this land: {MOVE}')
        price = {'event': 'permanent-sacrificed', 'subject': ref('self')}
    move = effect(event='card-put-into-hand', subject={'kind': 'commander'})
    row = activate(dict(BASE, events=[TAP, price]), move)
    if altar:
        row['effects'].append(effect(event='life-loss-drain', subject=ref('you'), quantity=None))
    graph = build(source, row, TYMNA, OTHER, SILAS)
    (edge,) = graph.select(Selector(0, 'card-put-into-hand'))
    assert edge.is_mana_ability is False
    assert [p.output.event for p in graph.payment_components if p.output] == ['became-tapped', price['event']]
    facts = {
        'source': '0',
        'actor': 'you',
        'object': '1',
        'object_owner': 'you',
        'origin': 'command',
        'destination': 'hand',
        'token': False,
    }
    for change, want in [
        ({}, True),
        ({'object': '3'}, True),
        ({'object': '2', 'commander': True}, False),
        ({'object_owner': 'opponent'}, False),
        ({'owner': 'opponent'}, False),
        ({'origin': 'graveyard'}, False),
        ({'destination': 'library'}, False),
        ({'token': True}, False),
        ({'origin': None}, None),
        ({'object_owner': None}, None),
        ({'object': None}, None),
    ]:
        proposal = Observation('card-put-into-hand', facts | change, {'1': TYMNA, '2': OTHER, '3': SILAS})
        assert graph.bind_pending(edge, proposal)[0] is want, change


def test_fixed_life_and_unrestricted_color_remain_independent_of_the_commander():
    source = card('Mana Confluence', 'Land', '{T}, Pay 1 life: Add one mana of any color.')
    life = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 1}
    row = activate(dict(BASE, events=[TAP, life]), mana('any-color', 1))
    graph = build(source, row, KOZILEK)
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    assert producer.is_mana_ability and loss.quantity == 1
    facts = {'actor': 'you', 'source': '0', 'object': '0', 'token': False, 'mana_symbol': 'G'}
    assert graph.bind_pending(producer, Observation('mana-produced', facts, {}))[0] is True
    life['quantity'] = 'commander-colors'
    assert not build(source, row, TYMNA).select(Selector(0, 'mana-produced'))


def test_unresolved_life_and_unproducible_mana_cannot_fund_a_listener():
    graph, draw, _ = room(OTHER)
    assert not any(e.payment_id == draw.payment_id for e, _ in graph.supplies)
    for member in (KOZILEK, OTHER):
        source = card('Command Tower', 'Land', ADD)
        graph = build(source, activate(dict(BASE, events=[TAP]), mana('commander-color', 1)), member)
        assert not any(p.event == 'mana-produced' for _, p in graph.supplies)
        assert any(p.event == 'ability-activated' for _, p in graph.supplies)


def test_commander_move_cannot_borrow_a_citation_from_the_same_land():
    second = f'{{T}}, Sacrifice this land: {MOVE}'
    source = card('Command Beacon', 'Land', f'{{T}}: Add {{C}}.\n{second}')
    first = activate(dict(BASE, events=[TAP]), mana('C', 1))
    price = {'event': 'permanent-sacrificed', 'subject': ref('self')}
    move = effect(event='card-put-into-hand', subject={'kind': 'commander'}, conditions=[MOVE])
    row = dict(activate(dict(BASE, events=[TAP, price]), move), line=2)
    graph = deck((source, packet(first, row)), (TYMNA, packet()))
    (edge,) = graph.select(Selector(0, 'card-put-into-hand', line=2, origin='command'))
    assert edge.evidence == second and edge.conditions == (MOVE,)
    wrong = dict(move, conditions=['Add {C}.'])
    graph = deck((source, packet(first, dict(row, effects=[wrong]))), (TYMNA, packet()))
    assert not graph.select(Selector(0, 'card-put-into-hand'))
    (unit,) = graph.select(Selector(0, 'mana-produced', line=1))
    assert unit.production and unit.production.symbol == 'C'


def test_commander_move_cannot_supply_a_library_transfer():
    source = card('Jayemdae Tome', 'Artifact', '{4}, {T}: Draw a card.')
    move = effect(event='card-put-into-hand', subject={'kind': 'commander'})
    row = activate(dict(BASE, mana='{4}', events=[TAP]), move)
    assert not build(source, row, TYMNA).select(Selector(0, 'card-put-into-hand'))


def test_other_instructions_on_one_spell_cannot_supply_a_commander_move():
    source = card('Serum Visions', 'Sorcery', 'Draw a card. Scry 2.', mana_cost='{U}')
    move = effect(event='card-put-into-hand', subject={'kind': 'commander'})
    assert not build(source, spell([], move), TYMNA).select(Selector(0, 'card-put-into-hand'))


@pytest.mark.parametrize(
    'name, command',
    [('Command Beacon', 'Add {C}.'), ('Command Tower', ADD.partition(': ')[2])],
)
def test_mana_instruction_cannot_supply_an_uncited_commander(name, command):
    """The mana source and even a reference to color identity cannot supply a commander object."""
    land = card(name, 'Land', f'{{T}}: {command}')
    transfer = effect(event='card-put-into-hand', subject={'kind': 'commander'})
    graph = build(land, activate(dict(BASE, events=[TAP]), transfer), TYMNA)
    assert not graph.select(Selector(0, 'card-put-into-hand'))
