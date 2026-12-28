"""The binding establishes *which* occurrence. CEL evaluates the facts on that binding."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_quantities import HIT, outcome


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('player', [ref('you'), {'kind': 'player', 'player': 'you', 'guards': []}])
def test_one_prevention_supplies_two_results_without_rebinding(monkeypatch, builder, player):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card(
        'Observer',
        'Creature',
        'Whenever damage that would be dealt to you is prevented, draw that many cards and put that many '
        '+1/+1 counters on this creature.',
    )
    heard = dict(trigger('damage-prevented', subject='player', amount=None), role='recipient')
    growth = dict(RESULT, event='counter-placed', subject=ref('self'), quantity=HIT, counter_kind='+1/+1', placer=None)
    read = dict(DRAW, subject=player, quantity=HIT)
    graph = deck((source, packet(dict(TRIGGER, triggers=[heard], effects=[read, growth], moves_library=True))))
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (grow,) = graph.select(Selector(0, 'counter-placed'))
    data = {'object': 'me', 'victim_type': 'player', 'actor': 'you', 'dealer': 'them', 'amount': 4}
    saved = Observation('damage-prevented', data, {}, cause=draw.source_id._replace(position=2))
    wrong_player = outcome(draw, saved, object='them', actor='you')
    assert graph.trigger_quantity(draw, saved, wrong_player, actor='me').possible is False
    other = outcome(draw, saved, object='me', actor='you')
    assert graph.trigger_quantity(draw, saved, replace(other, producer_key=grow.key)).possible is False
    for edge, recipient, extra in ((draw, 'me', {}), (grow, '0', {'counter_kind': '+1/+1'})):
        proposed = outcome(edge, saved, object=recipient, actor='you', **extra)
        proof = graph.trigger_quantity(edge, saved, proposed)
        assert proof.possible is True and proof.amount == 4 and proof.trigger is saved
        assert graph.trigger_quantity(edge, replace(saved), proposed).possible is False
        wrong = replace(proposed, facts={**proposed.facts, 'quantity': 5})
        assert graph.trigger_quantity(edge, saved, wrong).possible is False
        missing = replace(saved, facts={**data, 'amount': None})
        assert graph.trigger_quantity(edge, missing, replace(proposed, trigger=missing)).possible is None
        assert graph.replace_pending(edge, proposed, []).proposed.facts['amount'] == 4


def test_binding_with_no_damage_supplier_cannot_launder_a_number(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Observer', 'Creature', 'When this creature enters, draw a card.\nFlying')
    heard = trigger('creature-enters-battlefield', subject='self')
    read = dict(DRAW, quantity=HIT)
    graph = deck((source, packet(dict(TRIGGER, triggers=[heard], effects=[read], moves_library=True), ignored=[2])))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_typed_sources_admit_neither_expression_strings_nor_foreign_properties():
    for bad in ('trigger.amount', {'from': 'trigger', 'property': 'power'}, dict(HIT, expression='1')):
        with pytest.raises(ValidationError):
            ev.CountedResult.model_validate(dict(DRAW, quantity=bad))
    assert ev.CountedResult.model_validate(dict(DRAW, quantity=HIT)).model_dump(by_alias=True)['quantity'] == HIT


def test_value_programs_are_exact_and_reject_wrong_runtime_domains(monkeypatch):
    assert cel.scale(2**53 + 1, -2) == -(2**54 + 2)
    assert cel.scale(0, 3) == 0
    assert cel.adjust(1, -2) == 0
    assert cel.population_size(()) == 0
    assert cel.population_size(('a', 'b')) == 2
    with pytest.raises(TypeError):
        cel.scale(True, 2)
    with pytest.raises(OverflowError):
        cel.scale(2**62, 2)

    def broken(*args, **kwargs):
        raise RuntimeError('failed evaluation')

    monkeypatch.setattr(cel, '_integer', broken)
    with pytest.raises(RuntimeError, match='failed evaluation'):
        cel.scale(2, 3)


def test_archive_upgrade_is_explicit_and_preserves_the_supplier_and_its_context():
    from copy import deepcopy

    from pipeline.transforms.strategy.ability_migration import migrate_values

    old = {
        'abilities': [
            {'amount': {'from': 'action', 'at': 'payment', 'plus': 1}, 'maximum': {'from': 'X', 'at': 'announcement'}},
            {'quantity': {'power_of': ref('self')}},
        ],
        'tokens': [{'delta': {'per': {'members': ref('team'), 'property': 'count'}}}],
    }
    saved = deepcopy(old)
    current = migrate_values(old)
    assert old == saved and current == migrate_values(current)
    assert current['abilities'][0]['amount'] == {'from': 'payment', 'property': 'action', 'plus': 1}
    assert current['abilities'][0]['maximum'] == {'from': 'announcement', 'property': 'X'}
    assert current['abilities'][1]['quantity'] == {'from': ref('self'), 'property': 'power'}
    assert current['tokens'][0]['delta']['per'] == {'from': 'team', 'property': 'count'}
    with pytest.raises(ValueError):
        migrate_values({'quantity': {'members': ref('team', 'source'), 'property': 'count'}})
    with pytest.raises(ValidationError):
        ev.CountedResult.model_validate(dict(DRAW, quantity=old['abilities'][1]['quantity']))


@pytest.mark.parametrize('source,name', [('announcement', 'action.with.dots'), ('result', 'X'), ('payment', 'X')])
@pytest.mark.parametrize('offset', [{}, {'plus': 1}])
def test_bound_contract_rejects_crossed_suppliers_in_both_validators(source, name, offset):
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_participants import BoundedCount

    invalid = {'kind': 'exact', 'amount': {'from': source, 'property': name, **offset}}
    assert not Draft202012Validator(BoundedCount.model_json_schema()).is_valid(invalid)
    with pytest.raises(ValidationError):
        BoundedCount.model_validate(invalid)


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_cast_cost_can_supply_token_count_but_another_cast_cannot(monkeypatch, builder):
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT
    from pipeline.transforms.strategy.tests.test_trigger_quantities import SPENT

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card(
        'Observer', 'Creature', 'Whenever you cast a spell, create a Spirit token for each mana spent to cast it.'
    )
    action = dict(TRIGGER, triggers=[trigger('spell-cast')], effects=[dict(MAKE, quantity=SPENT)])
    graph = deck((source, packet(action, tokens=[{'definition': 'spirit', 'token': SPIRIT}])))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'token-created'))
    assert edge.trigger_amount and edge.trigger_amount.property == 'mana-spent'
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    paid = CastPaymentTotal('a', 'spell', 'me', 2)

    def check(payment, **extra):
        cast = Observation(
            'spell-cast',
            {'object': 'spell', 'actor': 'you', 'caster': 'me', 'cast_id': 'a'},
            {'spell': {'cmc': 6}},
            action=edge.source_id,
            cast_payment=payment,
        )
        proposed = outcome(edge, cast, object='batch', actor='you', **extra)
        return graph.trigger_quantity(edge, cast, proposed, actor='me')

    assert check(paid).amount == 2
    assert check(replace(paid, cast_id='b')).possible is False
    assert check(None).possible is None
    assert check(paid, amount=9, quantity=2).possible is False
