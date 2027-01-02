"""Each paid object supplies its own Event evidence, even in a flat two-object price."""

from dataclasses import replace
from itertools import permutations

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_wc_payment_contract import OTHER
from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener
from pipeline.transforms.strategy.tests.test_wc_payment_zones import (
    CAST,
    FIELD,
    SAC,
    _fee,
    _sacrifice_ban,
    _spell,
    check,
)

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
CARDS = {
    'tool': {'type_line': 'Artifact Creature'},
    'body': {'type_line': 'Creature'},
    'third': {'type_line': 'Creature'},
}


def _build(field, suffix, count):
    condition = f'event.{field}{suffix} && event.actor == "you" && event.amount == {count}'
    guards = [dict(OTHER, condition=condition)]
    ban = _sacrifice_ban("You can't sacrifice modified artifacts.", 't:artifact', guards)
    watch = listener('sacrifice a modified artifact', 'permanent-sacrificed', fragment='t:artifact', guards=guards)
    cost = 'sacrifice two creatures' if count == 2 else 'sacrifice three creatures'
    return _spell(cost, dict(SAC, quantity=count), others=(ban, watch))


def _verify(graph, price, fee, expected):
    (ban,) = graph.modifiers
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (watch,) = graph.select(Selector(2, 'draw-a-card'))
    valid, pending = graph.bind_pending(price, fee)
    assert valid is True and pending.facts['actor'] == 'you'
    complete = graph.replace_pending(price, fee, [])
    assert complete.permitted is True and complete.observed and complete.observed.completed
    assert graph.matches_replacement(ban, price, fee) is expected
    assert graph.matches_outcome(watch, complete) is expected
    allowed = None if expected is None else not expected
    assert graph.replace_pending(price, fee, [ban]).permitted is allowed
    assert check(graph, 'G', spent=1, origin='hand', extras=[fee], modifiers=[ban]).paid is allowed
    result = Observation('draw-a-card', dict(CAST, object='you'), CARDS)
    draw_result = graph.replace_pending(draw, result, [ban], payments=[fee])
    assert draw_result.permitted is allowed
    assert bool(draw_result.observed and draw_result.observed.completed) is (allowed is True)


@pytest.mark.parametrize(
    'field,suffix,yes,no',
    [
        ('modified', '', True, False),
        ('enchanted', '', True, False),
        ('attacking', '', True, False),
        ('has_counters', '', True, False),
        ('counters', ' > 0', 1, 0),
        ('object_name', ' == "Beacon"', 'Beacon', 'Lamp'),
        ('tapped', '', True, False),
    ],
)
def test_paid_state_is_local(field, suffix, yes, no):
    graph = _build(field, suffix, 3)
    (price,) = graph.payment_components
    for order in permutations(CARDS):
        for state, expected in [(yes, True), (no, False), (None, None), (yes, True)]:
            members = []
            for name in order:
                value = state if name == 'tool' else no if expected else yes
                facts = {'actor': 'opponent', 'amount': 91, 'source': 'foreign', 'caster': 'foreign'}
                if value is not None:
                    facts[field] = value
                members.append(Member(name, 'object', controller='you', zone='battlefield', facts=facts))
            fee = replace(_fee(price, *members), objects=CARDS)
            _verify(graph, price, fee, expected)


def test_flat_pair_cannot_supply_its_partners_state():
    graph = _build('modified', '', 2)
    (price,) = graph.payment_components
    for supplied in (True, False):
        fee = replace(
            _fee(price, object='body', second='tool', second_controller='you', modified=supplied, **FIELD),
            objects=CARDS,
        )
        _verify(graph, price, fee, None)


def test_conflicting_price_and_member_evidence_is_rejected():
    graph = _build('modified', '', 2)
    (price,) = graph.payment_components
    group = tuple(
        Member(k, 'object', zone='battlefield', controller='you', facts={'modified': True}) for k in ('tool', 'body')
    )
    for value in (True, False, True):
        fee = replace(_fee(price, *group, modified=value), objects=CARDS)
        assert graph.bind_pending(price, fee)[0] is value


def test_each_event_field_has_a_reviewed_group_scope():
    """A new operand must either follow the selected object or have an independent supplier."""
    from pipeline.transforms.strategy.typed_guards import OBJECT_FIELDS, types

    shared = {
        'source',
        'listener',
        'dealer',
        'trigger_dealer',
        'trigger_dealer_controller',
        'attachment',
        'attacker',
        'counter_source',
        'damaged',
        'recipient',
        'second',
        'target',
        'targeting_source',
        'selected_object',
        'other',
        'actor',
        'subject_player',
        'player',
        'caster',
        'beneficiary',
        'source_controller',
        'attachment_controller',
        'counter_source_controller',
        'dealer_controller',
        'second_controller',
        'targeting_controller',
        'selected_controller',
        'attacked_player',
        'attacking_player',
        'trigger_destination',
        'source_ability',
        'ability_kind',
        'cast_origin',
        'choice',
        'destination',
        'keyword',
        'mana_symbol',
        'source_cast_origin',
        'targeting_kind',
        'trigger_event',
        'victim_type',
        'amount',
        'attackers_attacking_you',
        'cost',
        'count',
        'excess_damage',
        'lands_controlled',
        'mana_spent',
        'players_lost',
        'unspent_mana',
        'charge_counters',
        'poison_counters',
        'rad_counters',
        'target_count',
        'x',
        'cast',
        'combat',
        'dealer_commander',
        'declared',
        'discard_hand',
        'first_in_own_draw_step',
        'first_draw_in_own_draw_step',
        'mana_ability',
        'priority',
        'own_turn',
        'opponent_turn',
        'prior_triggers',
        'turn_player',
        'own_main_phase',
        'empty_stack',
        'paid',
        'played',
        'redirected',
        'source_cast',
        'targeting_cast',
        'targets_self',
        'this_turn',
    }
    assert shared.isdisjoint(OBJECT_FIELDS)
    assert {n.removeprefix('event.') for n in types() if n.startswith('event.')} == shared | OBJECT_FIELDS


def test_absent_state_is_never_inherited_from_the_first_member():
    """Poison every local input at the same time. Keep shared quantity and partner."""
    from pipeline.transforms.strategy.payment_selection import views
    from pipeline.transforms.strategy.typed_guards import OBJECT_FIELDS

    graph = _build('modified', '', 3)
    (price,) = graph.payment_components
    group = tuple(Member(k, 'object', controller='you', zone='battlefield') for k in CARDS)
    marker = 'only-on-the-first-object'
    facts: dict[str, object] = dict.fromkeys(OBJECT_FIELDS, marker)
    facts.update(object='tool', second='body', second_controller='you', amount=3)
    fee = _fee(price, *group, **facts)
    first, *rest = views(price, fee)
    assert first.facts['modified'] == marker
    assert len(rest) == 2
    for item in rest:
        assert item.facts.get('amount') == 3 and item.facts.get('second') == 'body'
        assert item.facts.get('caster') == 'a'
        assert all(item.facts.get(name) != marker for name in OBJECT_FIELDS)


@pytest.mark.parametrize(
    ('field', 'suffix', 'bad', 'good'),
    [
        ('modified', '', 1, True),
        ('modified', '', 0, False),
        ('counters', ' > 0', 1.0, 1),
        ('counters', ' > 0', True, 1),
    ],
)
@pytest.mark.parametrize('position', range(3))
def test_receipt_requires_the_same_typed_evidence(field, suffix, bad, good, position):
    graph = _build(field, suffix, 3)
    (price,) = graph.payment_components
    (watch,) = graph.select(Selector(2, 'draw-a-card'))
    order = ['body', 'third']
    order.insert(position, 'tool')

    def payment(value):
        members = [
            Member(k, 'object', controller='you', zone='battlefield', facts={field: value} if k == 'tool' else {})
            for k in order
        ]
        return graph.replace_pending(price, replace(_fee(price, *members), objects=CARDS), [])

    valid, unknown = payment(good), payment(bad)
    assert graph.matches_outcome(watch, valid) is bool(good)
    assert graph.matches_outcome(watch, unknown) is None
    for original, other in ((valid, unknown), (unknown, valid)):
        assert graph.matches_outcome(watch, replace(original, observed=other.observed)) is False
    assert graph.matches_outcome(watch, replace(valid, observed=payment(good).observed)) is bool(good)


@pytest.mark.parametrize('position', range(3))
def test_completed_payment_keeps_its_materials_when_the_next_proposal_reuses_inputs(position):
    graph = _build('modified', '', 3)
    (price,) = graph.payment_components
    (watch,) = graph.select(Selector(2, 'draw-a-card'))
    order = ['body', 'third']
    order.insert(position, 'tool')
    state = {'modified': False}
    cards = {name: dict(card) for name, card in CARDS.items()}
    group = [
        Member(k, 'object', controller='you', zone='battlefield', facts=state if k == 'tool' else {}) for k in order
    ]
    fee = replace(_fee(price, *group), objects=cards)
    saved = graph.replace_pending(price, fee, graph.modifiers)
    assert saved.permitted is True
    for value, answer in [(True, False), (None, None), (False, True)]:
        state.clear()
        if value is not None:
            state['modified'] = value
        assert graph.replace_pending(price, fee, graph.modifiers).permitted is answer
        assert graph.matches_outcome(watch, saved) is False

    state['modified'] = True
    seen = graph.replace_pending(price, fee, [])
    cards['tool']['type_line'] = 'Creature'
    assert graph.matches_outcome(watch, seen) is True
    assert graph.matches_outcome(watch, graph.replace_pending(price, fee, [])) is False
    assert fee.participants is not None
    assert isinstance(fee.participants.assignments, dict)
    fee.participants.assignments.clear()
    assert graph.matches_outcome(watch, seen) is True
