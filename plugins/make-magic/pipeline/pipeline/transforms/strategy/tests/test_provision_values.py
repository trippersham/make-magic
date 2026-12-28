"""Action-local X relationships, including hostile and missing-fact controls."""

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import provision_values as v


def test_closed_announcement_reference_rejects_result_counts():
    from pydantic import ValidationError

    for amount in ({'from': 'announcement', 'property': 'other'}, {'from': 'result', 'property': 'X'}):
        with pytest.raises(ValidationError):
            v.SacrificeValue.model_validate(
                {'kind': 'activation-sacrifice-count', 'clause': 'Sacrifice X relics', 'amount': amount}
            )


def test_values_preserve_zero_large_x_and_unknown():
    assert v.signed_amount(0, -1) == 0
    assert v.signed_amount(130, -1) == -130
    assert v.signed_amount(None, -1) is None


@pytest.mark.parametrize('bad', [-1, True, 2.5])
def test_illegal_amount_fails(bad):
    with pytest.raises(ValueError):
        v.signed_amount(bad, -1)


def stat_case():
    from pipeline.transforms.strategy.ability_contract import ActivatedAbility
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, OBJ, RESULT, ref
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.token_rules import Cost

    amount = {'from': 'announcement', 'property': 'X'}
    event = dict(RESULT, event='power-toughness-changed', subject=ref('victim'))
    target = named('victim', targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield'))
    owner = ActivatedAbility.model_validate(
        dict(ACT, cost=Cost(mana='{B}', sacrifice='t:treasure').model_dump(), targets=[target], effects=[event])
    )
    price = v.SacrificeValue.model_validate(
        {'kind': 'activation-sacrifice-count', 'clause': 'Sacrifice X relics', 'amount': amount}
    )
    stat = v.StatValue.model_validate(
        {
            'kind': 'signed-stat-value',
            'clause': 'gets -X/-X',
            'amount': amount,
            'result_index': 0,
            'power': -1,
            'toughness': -1,
            'until': 'end-of-turn',
        }
    )
    return owner, price, stat


def quantity_case():
    from pipeline.transforms.strategy.ability_contract import SpellAbility
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL

    amount = {'from': 'announcement', 'property': 'X'}

    event = dict(
        RESULT, rule='investigate', participant={'kind': 'player', 'player': 'you', 'guards': []}, quantity=None
    )
    owner = SpellAbility.model_validate(dict(SPELL, effects=[event]))
    rule = v.QuantityValue.model_validate(
        {'kind': 'event-quantity', 'clause': 'investigate X times', 'amount': amount, 'result_index': 0}
    )
    return owner, rule


def test_semantic_validator_checks_backward_event_and_price_scope():
    owner, price, stat = stat_case()
    v.validate(price, owner, 1, ('unused',))
    from pipeline.transforms.strategy.ability_events import ProvisionResult
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT

    owner = owner.model_copy(
        update={'effects': [*owner.effects, ProvisionResult.model_validate(dict(RESULT, provision=price.model_dump()))]}
    )
    v.validate(stat, owner, 2, ('unused',))
    with pytest.raises(ValueError):
        v.validate(stat, owner, 0, ('unused',))
    with pytest.raises(ValueError):
        v.validate(price, owner.model_copy(update={'kind': 'spell'}), 1, ('unused',))
    with pytest.raises(ValueError):
        v.validate(stat, quantity_case()[0], 1, ('unused',))


def test_quantity_is_announced_x_not_number_of_successful_exiles():
    owner, rule = quantity_case()
    v.validate(rule, owner, 1, ('unused',))
    assert rule.amount.origin == 'announcement'
    assert rule.amount.property == 'X'


def compiled(kind):
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    if kind == 'stat':
        owner, price, stat = stat_case()
        price = price.model_copy(update={'clause': 'Sacrifice X Treasures'})
        stat = stat.model_copy(update={'clause': 'Target creature gets -X/-X until end of turn.'})
        raw = owner.model_dump(mode='json')
        raw['conditions'] = ['Sacrifice X Treasures']
        raw['effects'].extend([dict(RESULT, provision=price.model_dump()), dict(RESULT, provision=stat.model_dump())])
        text = '{B}, Sacrifice X Treasures: Target creature gets -X/-X until end of turn.'
    else:
        from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, ref
        from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

        owner, quantity = quantity_case()
        raw = owner.model_dump(mode='json')
        raw['targets'] = [
            named(
                'victims',
                targeting=True,
                count={'kind': 'exact', 'amount': {'from': 'announcement', 'property': 'X'}},
                eligible=dict(OBJ, zone='battlefield', fragment='t:creature'),
            )
        ]
        raw['effects'].insert(0, dict(RESULT, event='card-exiled', subject=ref('victims')))
        quantity = quantity.model_copy(update={'result_index': 1})
        raw['effects'].append(dict(RESULT, provision=quantity.model_dump()))
        text = 'Exile X target creatures, then investigate X times.'
    doc = packet(raw)
    graph = deck(
        (card('Value source', 'Creature' if kind == 'stat' else 'Instant', text), doc),
        (card('Target creature', 'Creature'), packet()),
    )
    assert not graph.gaps, graph.gaps
    for bound in graph.provisions:
        assert isinstance(bound.rule, (v.StatValue, v.QuantityValue, v.SacrificeValue))
        v.validate(bound.rule, bound.declaration, bound.result_index, (text,))
    return graph


def test_real_graph_keeps_black_mana_target_and_same_x(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('stat')
    price, stat = graph.provisions
    assert price.edge.cost
    assert price.edge.cost.mana == '{B}'
    assert price.edge.cost.sacrifice == 't:treasure'
    assert isinstance(stat.rule, v.StatValue)
    result = stat.declaration.effects[stat.rule.result_index]
    assert isinstance(result, ev.ObjectResult) and isinstance(result.subject, p.Ref)
    assert result.subject.origin == 'victim'
    for x in (0, 3, 150):
        context = v.ValueContext(price.edge.source_id, x, x, True)
        assert v.evaluate(price, context).possible is True
        proof = v.evaluate(stat, context)
        assert proof.possible is True and proof.power == proof.toughness == -x
        assert proof.bound is stat
    assert v.evaluate(price, v.ValueContext(price.edge.source_id, 3, 2)).possible is False
    assert v.evaluate(price, v.ValueContext(price.edge.source_id, 3)).possible is None
    assert v.evaluate(stat, v.ValueContext(stat.edge.source_id, 3)).possible is None


def test_real_graph_investigate_keeps_announcement_after_partial_exile(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph = compiled('quantity')
    (bound,) = graph.provisions
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    targets = tuple(
        Member(f'creature-{i}', 'object', position=1, controller='p0', zone='battlefield') for i in range(2)
    )
    assert (
        graph.participants(exile, {'victims': targets}, actor='p0', scalars={('announcement', 'X'): 2}).possible is True
    )
    assert (
        graph.participants(exile, {'victims': targets[:1]}, actor='p0', scalars={('announcement', 'X'): 2}).possible
        is False
    )
    # The successful exile count cannot enter this context or replace announced X.
    assert v.evaluate(bound, v.ValueContext(bound.edge.source_id, 2, resolves=True)).amount == 2
    assert v.evaluate(bound, v.ValueContext(bound.edge.source_id, 2, resolves=False)).possible is False
    assert v.evaluate(bound, v.ValueContext(bound.edge.source_id, None, resolves=True)).possible is None
    assert v.evaluate(bound, v.ValueContext(bound.edge.source_id, 0, resolves=True)).amount == 0


def test_bound_query_rejects_wrong_source_and_forged_result(monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    (bound,) = compiled('quantity').provisions
    for invalid in (replace(bound, line=999), replace(bound, rule=bound.rule.model_copy())):
        with pytest.raises(ValueError):
            v.evaluate(invalid, v.ValueContext(bound.edge.source_id, 2, resolves=True))
    source = bound.edge.source_id
    for wrong in (source._replace(position=2), source._replace(occurrence=2), source._replace(line=2)):
        with pytest.raises(ValueError):
            v.evaluate(bound, v.ValueContext(wrong, 2, resolves=True))
    with pytest.raises(ValueError):
        v.evaluate(replace(bound, result_index=0), v.ValueContext(source, 2, resolves=True))


def test_stat_cannot_silently_lose_its_shared_variable_price(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    _, stat = compiled('stat').provisions
    from pipeline.transforms.strategy import ability_events as ev

    effects = list(stat.declaration.effects)
    effects[1] = effects[1].model_copy(update={'provision': stat.rule})
    broken = stat.declaration.model_copy(update={'effects': effects})
    assert isinstance(effects[1], ev.ProvisionResult)
    assert isinstance(stat.rule, v.StatValue)
    with pytest.raises(ValueError, match='sacrifice'):
        v.validate(stat.rule, broken, stat.result_index, ())


@pytest.mark.parametrize('announced, expected', [(0, False), (2, True), (3, False), (None, None)])
def test_proposed_targets_and_quantity_share_one_announcement(monkeypatch, announced, expected):
    from pipeline.transforms.strategy.participant_assignments import Member

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('quantity')
    (bound,) = graph.provisions
    targets = tuple(Member(name, 'object', position=1, zone='battlefield') for name in ('first', 'second'))
    context = v.ValueContext(bound.edge.source_id, announced, resolves=True)
    proof = v.propose(graph, bound.edge, context, {'victims': targets})
    assert proof.possible is expected
    assert proof.selection.possible is expected
    assert proof.values[0].amount == announced
    with pytest.raises(ValueError):
        v.propose(graph, compiled('quantity').provisions[0].edge, context, {'victims': targets})


@pytest.mark.parametrize('sacrificed, expected', [(0, False), (3, True), (2, False), (None, None)])
def test_shared_price_cannot_be_omitted_from_stat_proposal(monkeypatch, sacrificed, expected):
    from pipeline.transforms.strategy.participant_assignments import Member

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('stat')
    price, stat = graph.provisions
    victim = Member('a', 'object', position=1, zone='battlefield')
    proposal = v.ValueContext(stat.edge.source_id, 3, sacrificed, True)
    proof = v.propose(graph, stat.edge, proposal, {'victim': (victim,)})
    assert proof.possible is expected
    assert tuple(p.bound.edge for p in proof.values) == (price.edge, stat.edge)
    assert proof.values[0].amount == 3
    assert proof.values[1].power == proof.values[1].toughness == -3
    with pytest.raises(ValueError):
        v.propose(graph, stat.edge, v.ValueContext(stat.edge.source_id._replace(occurrence=2), 3, 3, True), {})
