"""Action-local X relationships, including hostile and missing-fact controls."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import provision_values as v
from pipeline.transforms.strategy.action_values import action_values


def test_sacrifice_price_rejects_result_counts_and_effective_x():
    from pydantic import ValidationError

    for amount in (
        {'from': 'announcement', 'property': 'other'},
        {'from': 'result', 'property': 'X'},
        {'from': 'action', 'property': 'other'},
        {'from': 'action', 'property': 'effective_x'},
    ):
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

    amount = {'from': 'action', 'property': 'chosen_x'}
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
            'amount': {'from': 'action', 'property': 'effective_x'},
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

    amount = {'from': 'action', 'property': 'effective_x'}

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


def test_quantity_uses_effective_x_independently_of_successful_exiles():
    owner, rule = quantity_case()
    v.validate(rule, owner, 1, ('unused',))
    assert rule.amount.origin == 'action'
    assert rule.amount.property == 'effective_x'


def test_effects_reject_the_unmodified_price_reference():
    from pydantic import ValidationError

    _, price, stat = stat_case()
    _, quantity = quantity_case()
    for effect in (stat, quantity):
        raw = effect.model_dump(by_alias=True)
        raw['amount'] = price.amount.model_dump(by_alias=True)
        with pytest.raises(ValidationError):
            type(effect).model_validate(raw)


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
        source = card('Value source', 'Creature', text)
    else:
        from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, ref
        from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

        owner, quantity = quantity_case()
        raw = owner.model_dump(mode='json')
        raw['targets'] = [
            named(
                'victims',
                targeting=True,
                count={'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}},
                eligible=dict(OBJ, zone='battlefield', fragment='t:creature'),
            )
        ]
        raw['effects'].insert(0, dict(RESULT, event='card-exiled', subject=ref('victims')))
        quantity = quantity.model_copy(update={'result_index': 1})
        raw['effects'].append(dict(RESULT, provision=quantity.model_dump()))
        text = 'Exile X target creatures, then investigate X times.'
        source = card('Value source', 'Instant', text, mana_cost='{X}{U}') | {'cmc': 1}
    doc = packet(raw)
    graph = deck(
        (source, doc),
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
        use = action_values(graph, price.edge, identity=f'activate-{x}', actor='you', chosen_x=x)
        context = v.ValueContext(source=price.edge.source_id, action=use, sacrificed=x, resolves=True)
        assert v.evaluate(price, context).possible is True
        proof = v.evaluate(stat, context)
        assert proof.possible is True and proof.power == proof.toughness == -x
        assert proof.bound is stat
    use = action_values(graph, price.edge, identity='unpaid', actor='you', chosen_x=3)
    missing = v.ValueContext(source=price.edge.source_id, action=use)
    assert v.evaluate(price, replace(missing, sacrificed=2)).possible is False
    assert v.evaluate(price, missing).possible is None
    assert v.evaluate(stat, missing).possible is None


def test_unknown_effective_x_preserves_the_chosen_sacrifice_price(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('stat')
    price, stat = graph.provisions
    use = action_values(graph, price.edge, identity='activate', actor='you', chosen_x=3, resolved=None)
    context = v.ValueContext(source=price.edge.source_id, action=use, sacrificed=3, resolves=True)
    assert v.evaluate(price, context).possible is True
    effect = v.evaluate(stat, context)
    assert effect.possible is None and effect.power is None and effect.toughness is None


def test_real_graph_investigate_keeps_effective_x_after_partial_exile(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph = compiled('quantity')
    (bound,) = graph.provisions
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    targets = tuple(
        Member(f'creature-{i}', 'object', position=1, controller='p0', zone='battlefield') for i in range(2)
    )
    use = action_values(graph, exile, identity='cast', actor='p0', chosen_x=2)
    assert graph.participants(exile, {'victims': targets}, actor='p0', context=use.context()).possible is True
    assert graph.participants(exile, {'victims': targets[:1]}, actor='p0', context=use.context()).possible is False
    for member, expected in [('unselected', False), ('creature-1', True)]:
        partial = graph.participants(
            exile, {'victims': targets}, actor='p0', context=use.context(), uses={(0, 'subject'): (member,)}
        )
        assert partial.possible is expected
    # The successful exile count cannot replace the resolving spell's X.
    context = v.ValueContext(source=bound.edge.source_id, action=use, resolves=True)
    assert v.evaluate(bound, context).amount == 2
    assert v.evaluate(bound, replace(context, resolves=False)).possible is False
    missing = action_values(graph, exile, identity='missing', actor='p0', chosen_x=None)
    zero = action_values(graph, exile, identity='zero', actor='p0', chosen_x=0)
    assert v.evaluate(bound, replace(context, action=missing)).possible is None
    assert v.evaluate(bound, replace(context, action=zero)).amount == 0


def test_bound_query_rejects_wrong_source_and_forged_result(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('quantity')
    (bound,) = graph.provisions
    use = action_values(graph, bound.edge, identity='cast', actor='you', chosen_x=2)
    source = bound.edge.source_id
    context = v.ValueContext(source=source, action=use, resolves=True)
    assert v.evaluate(bound, context).possible is True
    for invalid in (replace(bound, line=999), replace(bound, rule=bound.rule.model_copy())):
        with pytest.raises(ValueError):
            v.evaluate(invalid, context)
    for wrong in (source._replace(position=2), source._replace(occurrence=2), source._replace(line=2)):
        with pytest.raises(ValueError):
            v.evaluate(bound, replace(context, source=wrong))
    with pytest.raises(ValueError):
        v.evaluate(replace(bound, result_index=0), context)
    other = compiled('quantity')
    decoy = action_values(other, other.provisions[0].edge, identity='cast', actor='you', chosen_x=2)
    with pytest.raises(ValueError):
        v.evaluate(bound, replace(context, action=decoy))
    assert v.evaluate(bound, context).amount == 2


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


@pytest.mark.parametrize('chosen_x, expected', [(0, False), (2, True), (3, False), (None, None)])
def test_proposed_targets_and_quantity_share_one_cast(monkeypatch, chosen_x, expected):
    from pipeline.transforms.strategy.participant_assignments import Member

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('quantity')
    (bound,) = graph.provisions
    targets = tuple(Member(name, 'object', position=1, zone='battlefield') for name in ('first', 'second'))
    use = action_values(graph, bound.edge, identity='cast', actor='you', chosen_x=chosen_x)
    context = v.ValueContext(source=bound.edge.source_id, action=use, resolves=True)
    proof = v.propose(graph, bound.edge, context, {'victims': targets})
    assert proof.possible is expected
    assert proof.selection.possible is expected
    assert proof.values[0].amount == chosen_x
    with pytest.raises(ValueError):
        v.propose(graph, compiled('quantity').provisions[0].edge, context, {'victims': targets})


def test_locked_targets_cannot_borrow_effective_x_from_another_cast(monkeypatch):
    from pipeline.transforms.strategy.participant_assignments import Member

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('quantity')
    (bound,) = graph.provisions
    targets = {'victims': (Member('first', 'object', position=1, zone='battlefield'),)}
    use = action_values(graph, bound.edge, identity='first-cast', actor='you', chosen_x=1, resolved=None)
    proposal = v.ValueContext(source=bound.edge.source_id, action=use, resolves=True)
    pending = v.propose(graph, bound.edge, proposal, targets)
    assert pending.selection.possible is True
    assert pending.possible is None and pending.values[0].amount is None

    other = action_values(graph, bound.edge, identity='second-cast', actor='you', chosen_x=1)
    with pytest.raises(ValueError, match='same action occurrence'):
        v.propose(graph, bound.edge, proposal, targets, context=other.context())
    restored = v.propose(graph, bound.edge, replace(proposal, action=replace(use, resolved=())), targets)
    assert restored.possible is True and restored.values[0].amount == 1


@pytest.mark.parametrize('sacrificed, expected', [(0, False), (3, True), (2, False), (None, None)])
def test_shared_price_cannot_be_omitted_from_stat_proposal(monkeypatch, sacrificed, expected):
    from pipeline.transforms.strategy.participant_assignments import Member

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('stat')
    price, stat = graph.provisions
    victim = Member('a', 'object', position=1, zone='battlefield')
    use = action_values(graph, stat.edge, identity='activate', actor='you', chosen_x=3)
    proposal = v.ValueContext(source=stat.edge.source_id, action=use, sacrificed=sacrificed, resolves=True)
    proof = v.propose(graph, stat.edge, proposal, {'victim': (victim,)})
    assert proof.possible is expected
    assert tuple(p.bound.edge for p in proof.values) == (price.edge, stat.edge)
    assert proof.values[0].amount == 3
    assert proof.values[1].power == proof.values[1].toughness == -3
    wrong = replace(proposal, source=stat.edge.source_id._replace(occurrence=2), sacrificed=3)
    with pytest.raises(ValueError):
        v.propose(graph, stat.edge, wrong, {})
