"""Discard restrictions belong to the selected card and survive payment verification."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_costs import Cost
from pipeline.transforms.strategy.ability_proof import payment_events
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate
from pipeline.transforms.strategy.tests.test_wc_payment_zones import CAST

canonical = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
INSIGHT = card(
    'Magmatic Insight',
    'Sorcery',
    'As an additional cost to cast this spell, discard a land card.\nDraw two cards.',
    mana_cost='{R}',
) | {'cmc': 1}
THRILL = card(
    'Thrill of Possibility',
    'Instant',
    'As an additional cost to cast this spell, discard a card.\nDraw two cards.',
    mana_cost='{1}{R}',
) | {'cmc': 2}
FOREST = card('Forest', 'Basic Land — Forest')
MEMNITE = card('Memnite', 'Artifact Creature — Construct')


def discard(fragment='', quantity: int | None = 1):
    subject = dict(OBJ, controller='you', zone='hand', fragment=fragment)
    return {'event': 'discard', 'subject': subject, 'quantity': quantity}


@pytest.mark.skipif(CANONICAL, reason='Frozen default contract')
def test_default_discard_still_requires_an_empty_fragment():
    schema = Cost.model_json_schema()
    assert schema['$defs']['DiscardCard']['properties']['fragment']['const'] == ''
    with pytest.raises(ValidationError):
        Cost.model_validate(dict(BASE, events=[discard('t:land')]))
    assert Cost.model_validate(dict(BASE, events=[discard()])).as_cost().discard == 1


@canonical
def test_magmatic_insight_preserves_its_selection_in_the_native_price():
    price = Cost.model_validate(dict(BASE, events=[discard('t:land')])).as_cost()
    (port,) = payment_events(price)
    assert (port.event, port.origin, port.fragment) == ('discard', 'hand', 't:land')


def spell(source, operation, *conditions):
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[operation])}
    action = dict(
        ACTION,
        kind='spell',
        participants=[],
        line=2,
        conditions=list(conditions),
        additional=fee,
        effects=[effect(DRAW, quantity=2)],
    )
    return deck((source, accept(action)))


@canonical
@pytest.mark.parametrize(
    ('operation', 'conditions'),
    [
        (discard('t:land'), []),
        (discard('t:land', None), []),
        (discard('t:land'), ['Discard a land card']),
        (discard(), ['discard a land card.']),
        (discard(quantity=None), ['Discard a land card']),
    ],
)
def test_magmatic_insight_checks_the_land_at_payment_cast_and_draw(operation, conditions):
    graph = spell(INSIGHT, operation, *conditions)
    assert not graph.gaps and not graph.incomplete
    (fee,) = graph.payment_components
    assert fee.output and fee.output.fragment == 't:land' and fee.quantity == 1
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = dict(CAST, object='held', origin='hand', object_owner='you', quantity=1)
    for held, want in ((FOREST, True), (MEMNITE, False), ({}, None), (FOREST, True)):
        objects = {'held': held}
        payment = Observation('discard', facts, objects, producer_key=fee.key)
        result = Observation('draw-a-card', dict(CAST, object='you', quantity=2), objects)
        assert graph.replace_pending(fee, payment, []).permitted is want
        assert graph.replace_pending(draw, result, [], payments=[payment]).permitted is want
        assert check(graph, 'R', spent=1, origin='hand', extras=[payment]).permitted is want


@canonical
@pytest.mark.parametrize(
    ('source', 'operation', 'conditions'),
    [
        (INSIGHT, discard(), []),
        (INSIGHT, discard('t:creature'), ['Discard a land card']),
        (INSIGHT, discard('t:land'), ['Discard a creature card']),
        (INSIGHT, discard('t:land or t:creature'), []),
        (INSIGHT, discard('t:land', 2), ['Discard a land card']),
        (THRILL, discard('t:land'), []),
    ],
)
def test_an_unproved_or_conflicting_selector_withholds_the_spell(source, operation, conditions):
    graph = spell(source, operation, *conditions)
    assert graph.gaps and not graph.payment_components and not graph.select(Selector(0, 'draw-a-card'))


def brooch(operation, *conditions):
    text = '{2}, {T}, Discard your hand: Counter target noncreature spell.'
    source = card('Null Brooch', 'Artifact', text, mana_cost='{4}') | {'cmc': 4}
    spell = {'kind': 'spell', 'controller': 'either', 'fragment': '-t:creature', 'guards': [], 'zone': 'stack'}
    target = named(targeting=True, eligible=spell)
    counter = effect(event='spell-countered', subject=ref('chosen'), unrestricted=True, optional=False)
    action = activate(dict(BASE, mana='{2}', events=[TAP, operation]), counter)
    return deck((source, accept(dict(action, participants=[target], conditions=list(conditions)))))


@canonical
@pytest.mark.parametrize('condition', ['Discard your hand', 'discard your hand'])
def test_null_brooch_requires_the_whole_hand_in_either_case(condition):
    graph = brooch(discard(quantity=None), condition)
    assert not graph.gaps and not graph.incomplete
    tap, fee = graph.payment_components
    assert tap.output and fee.output
    assert tap.output.event == 'became-tapped' and fee.output.event == 'discard' and fee.quantity is None
    facts = {
        'actor': 'you',
        'object': 'a',
        'object_owner': 'you',
        'origin': 'hand',
        'second': 'b',
        'second_owner': 'you',
    }
    for hand, want in ((True, True), (False, False), (None, None), (True, True)):
        payment = Observation(
            'discard', dict(facts, discard_hand=hand), {'a': FOREST, 'b': MEMNITE}, producer_key=fee.key
        )
        assert graph.replace_pending(fee, payment, []).permitted is want


@canonical
def test_null_brooch_rejects_missing_or_incompatible_hand_declarations():
    assert brooch(discard(quantity=None)).gaps
    assert brooch(discard(), 'Discard your hand').gaps
    assert brooch(discard('t:land', None), 'Discard your hand').gaps
