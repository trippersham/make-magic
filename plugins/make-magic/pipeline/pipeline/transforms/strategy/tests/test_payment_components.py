"""Observable payment Events retain their own role even when a result has the same shape."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_migration import cost_declaration
from pipeline.transforms.strategy.benchmark_contract import project
from pipeline.transforms.strategy.card_rules import payment_bindings
from pipeline.transforms.strategy.conditional_edges import _payment_events
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, RESULT, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True, params=['direct', 'reader'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


PRICE = 'Put a -1/-1 counter on this creature'
UNTAP = dict(RESULT, event='untap', subject=ref('self'), optional=False)
GREEN = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='G', quantity=1, spell_filter=None)
PLACE = 'counter-placed'


def activation(cost, result, *, line=1):
    return dict(ACT, cost=cost_declaration(cost.model_dump()), effects=[result], line=line)


def druid(cost, *listeners, price=PRICE):
    source = card('Devoted Druid', 'Creature — Elf Druid', f'{{T}}: Add {{G}}.\n{price}: Untap this creature.')
    actions = packet(activation(Cost(tap=True), GREEN), activation(cost, UNTAP, line=2))
    return deck((source, actions), *listeners)


def test_compound_payment_never_borrows_an_equal_result():
    source = card('Bell', 'Artifact', '{T}, Pay 2 life: Draw a card.')
    graph = deck((source, packet(activation(Cost(tap=True, life=2), DRAW))))
    assert not graph.gaps
    tap, life, draw = graph.abilities
    assert graph.payments == (tap, life)
    assert tap.payment_id == draw.payment_id == life.payment_id
    for price in (tap, life):
        # Give the effect exactly the same port, then change iteration order and
        # remove the real price. None of these edits can create a receipt.
        sibling = replace(draw, output=price.output)
        assert list(_payment_events([sibling, life, tap])) == [tap, life]
        assert list(_payment_events([tap, life, sibling, tap])) == [tap, life]
        assert not list(_payment_events([sibling]))
    assert (tap.payment_component, life.payment_component, draw.payment_component) == (1, 2, None)


def test_only_the_return_is_a_payment_its_departure_is_a_consequence():
    text = "Return this creature to its owner's hand: Draw a card."
    row = activation(Cost(return_permanent='t:creature'), DRAW)
    graph = deck((card('Courier', 'Creature', text), packet(row)))
    assert not graph.gaps
    returned, leave, draw = graph.abilities
    assert graph.derived_from(leave) is returned and leave.payment_id == draw.payment_id
    assert graph.payments == (returned, leave)
    assert graph.payment_components == (returned,)
    assert list(_payment_events([leave, draw, returned])) == [returned]
    assert (1, 'out', 'permanent-leaves-battlefield') not in project(graph).basic


def test_counter_price_funds_only_its_own_untap():
    cost = Cost(put_counter='-1/-1', put_count=1)
    graph = druid(cost)
    assert not graph.gaps
    tap, mana, placed, untap = graph.abilities
    assert graph.payments == (tap, placed)
    assert tap.payment_id == mana.payment_id != placed.payment_id
    assert mana.is_mana_ability and mana.production and mana.production.symbol == 'G'
    assert placed.payment_id == untap.payment_id == placed.action_id == untap.action_id
    assert placed.source_id == untap.source_id and placed.source_id.line == 2
    assert placed.payment_component == 1 and untap.payment_component is None
    assert placed.declaration == untap.declaration and placed.printed_result is None
    assert placed.cost == untap.cost == cost
    assert placed.output and placed.output.event == PLACE and placed.counter_kind == '-1/-1'
    assert placed.quantity == 1 and placed.object_id == untap.object_id
    assert untap.output and untap.output.event == 'untap' and untap.output.subject == 'self'
    assert not graph.select(Selector(0, 'counter-removed'))
    assert (2, 'pay', 'c') in project(graph).basic
    assert (2, 'out', PLACE) not in project(graph).basic

    facts = {
        'actor': 'you',
        'object': 'd',
        'source': 'd',
        'counter_kind': '-1/-1',
        'amount': 1,
        'origin': 'battlefield',
    }
    for change, expected in [
        ({}, True),
        ({'object': 'other'}, False),
        ({'actor': 'opponent'}, False),
        ({'origin': 'hand'}, False),
        ({'counter_kind': '+1/+1'}, False),
        ({'amount': 2}, False),
        ({'counter_kind': None}, None),
        ({'amount': None}, None),
        ({'source': None}, None),
    ]:
        pending = Observation(PLACE, facts | change, {})
        assert pending.check(placed.output, holder=None, producer=True) is expected


def test_placement_listener_requires_exact_holder_and_kind():
    for kind, expected in [('-1/-1', 'supported'), ('+1/+1', 'incompatible')]:
        listener = watcher(PLACE, guards=[guard(f'event.counter_kind == "{kind}"')], origin='battlefield')
        other = (card('Other', 'Creature'), packet())
        graph = druid(Cost(put_counter='-1/-1', put_count=1), listener, other)
        assert not graph.gaps
        source, target = Selector(0, PLACE), Selector(1, 'draw-a-card')
        assert observe(graph, source, target, participant=0).status == expected
        # Traversal enumerates only the holder for self. An unenumerated
        # alternative is unknown. A supplied wrong object is rejected above.
        assert observe(graph, source, target, participant=2).status == 'unknown'


def test_uncorroborated_placement_withholds_untap_but_keeps_mana():
    cost = Cost(put_counter='-1/-1', put_count=1)
    for price, claimed in [
        (PRICE, Cost(tap=True)),
        (PRICE, Cost(remove_counter='-1/-1')),
        (PRICE, Cost(put_counter='-1/-1', put_count=2)),
        (PRICE, Cost(put_counter='+1/+1', put_count=1)),
        (PRICE, Cost(put_counter='-1/-1', put_count=1, life=1)),
        ('{T}, ' + PRICE, cost),
        (PRICE + ', ' + PRICE, cost),
        (PRICE.replace('this creature', 'another creature'), cost),
        (PRICE.replace('this creature', 'target creature'), cost),
        (PRICE.replace('this creature', 'this card in your graveyard'), cost),
    ]:
        graph = druid(claimed, price=price)
        assert [gap.lines for gap in graph.gaps] == [(2,)]
        tap, mana = graph.abilities
        assert graph.payments == (tap,) and tap.payment_id == mana.payment_id
        assert mana.output and mana.output.event == 'mana-produced'


def test_counter_kind_and_amount_stay_on_the_price_beside_a_different_placement():
    source = card('Device', 'Artifact', '{T}, Put three stun counters on this artifact: Put a charge counter on it.')
    effect = dict(RESULT, event=PLACE, subject=ref('self'), counter_kind='charge', quantity=1, placer=None)
    cost = Cost(tap=True, put_counter='stun', put_count=3)
    graph = deck((source, packet(activation(cost, effect))))
    assert not graph.gaps
    tap, price, result = graph.abilities
    assert graph.payments == (tap, price)
    assert (price.counter_kind, price.quantity) == ('stun', 3)
    assert (result.counter_kind, result.quantity) == ('charge', 1)
    assert list(_payment_events([result, price, tap])) == [tap, price]


def test_exact_source_name_and_short_name_can_identify_the_holder():
    cost = Cost(put_counter='-1/-1', put_count=1)
    name = 'Keeper, the Last'
    for holder in (name, 'Keeper'):
        assert payment_bindings(PRICE.replace('this creature', holder), cost, source_name=name)
    assert not payment_bindings(PRICE.replace('this creature', 'Keep'), cost, source_name=name)


def test_counter_price_requires_one_explicit_kind_and_a_strictly_positive_integer():
    for data in [
        {'put_count': 1},
        {'put_counter': '-1/-1'},
        {'put_counter': '', 'put_count': 1},
        {'put_counter': ' ', 'put_count': 1},
        {'put_counter': '$source', 'put_count': 1},
        {'put_counter': '-1/-1', 'put_count': 1, 'exile_self_from_hand': True},
        *({'put_counter': '-1/-1', 'put_count': n} for n in (True, '1', 1.0, 0, -1)),
    ]:
        with pytest.raises(ValidationError):
            Cost.model_validate({'tap': True, **data})


@pytest.mark.parametrize(
    'price, fields, count, event',
    [
        ('Tap two untapped artifacts you control', {'tap_permanent': 't:artifact'}, 'tap_count', 'became-tapped'),
        (
            "Return two artifacts you control to their owners' hands",
            {'return_permanent': 't:artifact'},
            'return_count',
            'permanent-returned',
        ),
        (
            'Remove two charge counters from this artifact',
            {'remove_counter': 'charge'},
            'remove_count',
            'counter-removed',
        ),
    ],
)
def test_declared_component_count_must_match_exactly(price, fields, count, event):
    def run(amount):
        source = card('Host', 'Artifact', f'{price}: Draw a card.')
        cost = Cost.model_validate({**fields, count: amount})
        return deck((source, packet(activation(cost, DRAW))))

    for n in (1, 3):
        rejected = run(n)
        assert rejected.gaps and not rejected.abilities
    view = run(2)
    assert not view.gaps
    (paid,) = view.payment_components
    assert paid.quantity == 2 and paid.output and paid.output.event == event
    assert paid.cost and getattr(paid.cost, count) == 2
    (draw,) = view.select(Selector(0, 'draw-a-card'))
    assert paid.payment_id == draw.payment_id and draw.quantity == 1
    if event == 'became-tapped':
        assert any(g.slot == 'second' for g in paid.output.guards)
    if event == 'counter-removed':
        assert paid.counter_kind == 'charge'
    for bad in ({'tap': True, count: 1}, *({**fields, count: value} for value in (0, -1, True, '1'))):
        with pytest.raises(ValidationError):
            Cost.model_validate(bad)


def test_authored_order_and_symbol_survive_projection():
    source = card(
        'Engine',
        'Artifact',
        'Put a charge counter on this artifact, Tap an untapped artifact you control, {T}: Draw a card.',
    )
    selected = {
        'kind': 'object',
        'controller': 'you',
        'zone': 'battlefield',
        'destination': None,
        'token': None,
        'fragment': 't:artifact',
        'guards': [],
        'snapshot': 'objects',
    }
    events = [
        {'event': PLACE, 'subject': ref('self'), 'counter_kind': 'charge', 'quantity': 1},
        {'event': 'became-tapped', 'subject': selected, 'symbol': None, 'quantity': 1},
        {'event': 'became-tapped', 'subject': ref('self'), 'symbol': '{T}'},
    ]
    price = {'events': events, 'mana': None, 'additional': None, 'crew_power': None, 'loyalty': None}
    graph = deck((source, packet(dict(ACT, cost=price, effects=[DRAW]))))
    assert not graph.gaps
    assert [
        (a.payment_component, a.output.event, a.output.subject, a.quantity) for a in graph.payments if a.output
    ] == [
        (1, PLACE, 'self', 1),
        (2, 'became-tapped', 'deck', 1),
        (3, 'became-tapped', 'self', None),
    ]
    assert tuple(_payment_events(list(reversed(graph.abilities)))) == graph.payments


def test_projection_requires_one_port_per_authored_component():
    from pipeline.transforms.strategy.ability_proof import payment_events

    price = Cost(tap=True, life=3)
    assert [p.event for p in payment_events(price, order=('life', 'tap'))] == ['life-loss-drain', 'became-tapped']
    for order in [(), ('tap',), ('life', 'life'), ('tap', 'life', 'life'), ('life', 'discard')]:
        with pytest.raises(ValueError):
            payment_events(price, order=order)


def test_quantities_belong_to_components_and_never_change_their_sibling():
    source = card('Relic', 'Artifact', 'Pay 3 life, Discard two cards, Sacrifice a land: Draw a card.')
    cost = Cost(life=3, discard=2, sacrifice='t:land', sacrifice_count=1)
    view = deck((source, packet(activation(cost, DRAW))))
    assert not view.gaps
    assert {a.output.event: a.quantity for a in view.payments if a.output} == {
        'life-loss-drain': 3,
        'discard': 2,
        'permanent-sacrificed': 1,
    }
    (draw,) = view.select(Selector(0, 'draw-a-card'))
    assert draw.quantity == 1 and draw.payment_component is None


def test_duplicate_selected_tap_cannot_share_a_single_count():
    part = 'Tap an untapped artifact you control'
    cost = Cost(tap_permanent='t:artifact', tap_count=1)
    assert payment_bindings(part, cost)
    assert payment_bindings(f'{part}, {part}', cost) is None


@pytest.mark.parametrize('kind', ['stun', None])
def test_placement_result_cannot_borrow_kind_from_its_payment(kind):
    noun = f'{kind} counter' if kind else 'counter'
    source = card('Device', 'Artifact', f'Put a charge counter on this artifact: Put a {noun} on it.')
    effect = dict(RESULT, event=PLACE, subject=ref('self'), counter_kind=kind, quantity=1, placer=None)
    graph = deck((source, packet(activation(Cost(put_counter='charge', put_count=1), effect))))
    assert not graph.gaps
    price, result = graph.abilities
    assert price.counter_kind == 'charge'
    assert result.counter_kind == kind


def test_activation_retains_other_payment_restrictions_with_placement():
    source = card('Device', 'Artifact', 'Discard your hand, Put a charge counter on this artifact: Draw a card.')
    row = activation(Cost(discard=True, put_counter='charge', put_count=1), DRAW)
    graph = deck((source, packet(dict(row, conditions=['Discard your hand']))))
    assert not graph.gaps
    assert len(graph.payments) == 2
    (discard,) = [p for p in graph.payments if p.output and p.output.event == 'discard']
    assert (
        discard.quantity is None
        and discard.output
        and any(g.condition == 'event.discard_hand' for g in discard.output.guards)
    )


def test_payment_cannot_take_the_result_target_as_its_own_recipient():
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    text = 'Put a charge counter on this artifact: Put a +1/+1 counter on target creature you control.'
    effect = dict(RESULT, event=PLACE, subject=ref('body'), counter_kind='+1/+1', quantity=1, placer=None)
    row = activation(Cost(put_counter='charge', put_count=1), effect)
    graph = deck((card('Device', 'Artifact', text), packet(dict(row, targets=[dict(CREATURE, controller='you')]))))
    assert not graph.gaps
    (paid,) = graph.payments
    assert paid.output and paid.output.subject == 'self' and paid.counter_kind == 'charge'
    (result,) = graph.select(Selector(0, PLACE, subject='deck'))
    assert result.output and result.output.fragment == 't:creature' and result.counter_kind == '+1/+1'


def test_instruction_count_without_an_authoring_record_is_preserved_only_if_supplied():
    from pipeline.transforms.strategy.instructions import Action
    from pipeline.transforms.strategy.tests.test_ability_proof import DRAW as draw

    for price, cost, count in [
        ('Put a charge counter on this artifact', Cost(put_counter='charge', put_count=1), 1),
        ('Remove two charge counters from this artifact', Cost(remove_counter='charge', remove_count=2), 2),
        ('Remove a charge counter from this artifact', Cost(remove_counter='charge'), None),
        ('Tap an untapped artifact you control', Cost(tap_permanent='t:artifact', tap_count=1), 1),
        ('Tap an untapped artifact you control', Cost(tap_permanent='t:artifact'), None),
        ("Return this artifact to its owner's hand", Cost(return_permanent='t:artifact', return_count=1), 1),
        ("Return this artifact to its owner's hand", Cost(return_permanent='t:artifact'), None),
    ]:
        command = Action(line=1, kind='activated', cost=cost, effects=[draw])
        paid, result = command.expand(1, [f'{price}: Draw a card.'])
        assert paid.quantity == count and paid.payment_component == 1 and result.payment_component is None


def test_expanding_a_paid_return_does_not_copy_the_component_to_the_departure():
    from pipeline.transforms.strategy.corpus_actions import expand
    from pipeline.transforms.strategy.instructions import Action
    from pipeline.transforms.strategy.tests.test_ability_proof import DRAW as draw

    text = "Return this artifact to its owner's hand: Draw a card."
    cost = Cost(return_permanent='t:artifact')
    view = deck((card('Device', 'Artifact', text), packet(activation(cost, DRAW))))
    (payment,) = view.payment_components
    paid, departure = expand(payment)
    assert paid is payment and departure.payment_id == payment.payment_id
    assert departure.payment_component is None and departure.payment_evidence == payment.payment_evidence
    assert list(_payment_events([departure, payment])) == [payment]
    command = Action(line=1, kind='activated', cost=cost, effects=[draw])
    branch, result = command.expand(1, [text])
    assert type(branch).model_validate_json(branch.model_dump_json()) == branch
    assert type(result).model_validate_json(result.model_dump_json()) == result
    archived = branch.model_dump(exclude_defaults=True)
    assert archived.pop('payment_component') == 1
    assert type(branch).model_validate(archived).payment_component == 1
    assert branch.model_copy(update={'branch': 'routed'}).payment_component == 1
    assert expand(branch)[1].payment_component is None
    with pytest.raises(ValidationError):
        type(result).model_validate({**result.model_dump(), 'payment_component': 1})


def test_continuity_preserves_missing_default_roles_and_detects_a_lost_payment_role():
    from copy import deepcopy

    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot

    current = snapshot(druid(Cost(put_counter='-1/-1', put_count=1)).traverse())
    saved = deepcopy(current)
    for row in saved['refs']:
        if row.get('payment_component') is None:
            row.pop('payment_component', None)
    assert not compare_graphs(saved, current).abilities.lost
    saved['refs'][saved['abilities'][0]].pop('payment_component')
    assert 0 in compare_graphs(saved, current).abilities.gained
