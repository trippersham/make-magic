"""Payment-bound replacements retain the exact producer and consuming spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.provision_foundry import PaidSpellResolutionExile
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, RESULT, packet, ref
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def implementation():
    from pipeline.transforms.strategy import provision_foundry

    return provision_foundry


def stack_spell(characteristics=None, **fields):
    from pipeline.transforms.strategy.participant_assignments import Member

    return Member(
        **{
            'identity': 'spell-1',
            'kind': 'spell',
            'controller': 'p0',
            'zone': 'stack',
            'resolution': characteristics if characteristics is not None else {'type_line': 'Instant', 'cmc': 2},
        }
        | fields
    )


def rule_data():
    return {
        'kind': 'paid-spell-resolution-exile',
        'clause': 'When you spend this mana, you may exile that spell as it resolves.',
        'mana': ref('blue'),
        'spell': {
            'kind': 'spell',
            'controller': 'you',
            'zone': 'stack',
            'fragment': '(t:instant or t:sorcery) mv<=3',
            'guards': [],
        },
        'exile_group': 'stored',
        'optional': True,
        'displacement': 'resolution-owner-graveyard',
    }


def setup():
    m = implementation()
    rule = m.PaidSpellResolutionExile.model_validate(rule_data())
    mana = dict(
        RESULT, event='mana-produced', result_id='blue', symbol='U', spell_filter=None, quantity=1, subject=ref('self')
    )
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    doc = packet(
        dict(
            ACT,
            id='producer',
            cost=Cost(tap=True).model_dump(),
            effects=[mana, dict(RESULT, provision=rule_data(), after=[ref('blue', 'action')])],
        )
    )
    graph = deck((card('Reservoir', 'Artifact', '{T}: Add {U}. ' + rule.clause), doc))
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    m.validate(rule, bound.declaration, bound.result_index, (rule.clause,))
    assert bound.edge.output is None
    assert bound.edge.cost is not None
    assert bound.edge.cost.tap
    assert not any(e.output and e.output.event == 'spell-cast' for e in graph.abilities)
    source = m.ProductionIdentity(holder='source-occurrence', action='activation-7', result='blue', position=0)
    payment = m.CastPayment(mana=source, spell='spell-1', caster='p0', paid=True, purpose='casting', stage='payment')
    proposed = m.ResolutionMove(
        spell='spell-1',
        owner='p0',
        destination_owner='p0',
        origin='stack',
        destination='graveyard',
        is_card=True,
        cause='resolution',
        trigger_resolved=True,
        choose_exile=True,
        exile_occurrence='exile-1',
    )
    return m, bound, source, payment, proposed


def test_payment_identity_and_optional_resolution_replacement():
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(bound, source=source, payment=payment, move=move, spell=stack_spell(), actor='p0')
    assert result.payment_linked is True
    assert result.trigger_created is True
    assert result.replacement is True
    assert result.destination == 'exile'
    assert result.spell == 'spell-1'
    assert result.source == source
    assert result.dependencies == ('casting-payment', 'delayed-trigger-resolution', 'optional-choice')


@pytest.mark.parametrize(
    'change, expected',
    [
        ({'spell': 'another-spell'}, False),
        ({'cause': 'counter'}, False),
        ({'destination': 'hand'}, False),
        ({'trigger_resolved': False}, False),
        ({'choose_exile': False}, False),
        ({'spell': None}, None),
        ({'owner': None}, None),
        ({'destination_owner': 'p1'}, False),
        ({'destination_owner': None}, None),
        ({'origin': 'hand'}, False),
        ({'origin': None}, None),
        ({'is_card': False}, False),
        ({'is_card': None}, None),
        ({'cause': None}, None),
        ({'trigger_resolved': None}, None),
        ({'choose_exile': None}, None),
    ],
)
def test_resolution_does_not_invent_payment_or_destination(change, expected):
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(
        bound, source=source, payment=payment, move=replace(move, **change), spell=stack_spell(), actor='p0'
    )
    assert result.replacement is expected
    assert result.trigger_created is True
    if expected is False:
        assert result.destination == change.get('destination', 'graveyard')


@pytest.mark.parametrize(
    'change, expected',
    [
        ({'holder': 'other-source'}, False),
        ({'action': 'other-activation'}, False),
        ({'result': 'other-mana'}, False),
        ({'position': 1}, False),
        ({'holder': None}, None),
        ({'action': None}, None),
        ({'result': None}, None),
        ({'position': None}, None),
    ],
)
def test_two_eligible_spells_cannot_exchange_payment_identity(change, expected):
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(
        bound,
        source=source,
        payment=replace(payment, mana=replace(source, **change)),
        move=move,
        spell=stack_spell(),
        actor='p0',
    )
    assert result.payment_linked is expected
    assert result.replacement is expected


@pytest.mark.parametrize(
    'change, expected',
    [
        ({'paid': False}, False),
        ({'paid': None}, None),
        ({'purpose': 'activation'}, False),
        ({'stage': 'cast'}, False),
        ({'caster': 'p1'}, False),
        ({'caster': None}, None),
        ({'spell': None}, None),
    ],
)
def test_payment_is_on_consuming_cast_before_the_cast_event(change, expected):
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(
        bound, source=source, payment=replace(payment, **change), move=move, spell=stack_spell(), actor='p0'
    )
    assert result.payment_linked is expected
    assert result.replacement is expected


@pytest.mark.parametrize(
    'spell, expected',
    [
        ({'type_line': 'Sorcery', 'cmc': 3}, True),
        ({'type_line': 'Instant', 'cmc': 4}, False),
        ({'type_line': 'Creature', 'cmc': 2}, False),
        ({'type_line': 'Instant'}, None),
    ],
)
def test_same_spell_meets_the_printed_predicate(spell, expected):
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(
        bound, source=source, payment=payment, move=move, spell=stack_spell(spell), actor='p0'
    )
    assert result.replacement is expected


def test_linked_exile_keeps_same_holder_and_exact_exile_occurrence():
    m, bound, source, payment, move = setup()
    applied = m.payment_resolution(bound, source=source, payment=payment, move=move, spell=stack_spell(), actor='p0')
    exile = m.LinkedExile(
        spell='spell-1',
        source_holder='source-occurrence',
        source_group='stored',
        exile_occurrence='exile-1',
        zone='exile',
    )
    assert m.linked_exile(applied, exile, holder='source-occurrence', group='stored', occurrence='exile-1') is True
    for changed in [
        replace(exile, source_holder='different'),
        replace(exile, zone='hand'),
        replace(exile, spell='another'),
        replace(exile, exile_occurrence='exile-2'),
    ]:
        assert (
            m.linked_exile(applied, changed, holder='source-occurrence', group='stored', occurrence='exile-1') is False
        )
    assert (
        m.linked_exile(
            applied, replace(exile, zone=None), holder='source-occurrence', group='stored', occurrence='exile-1'
        )
        is None
    )


def test_characteristics_cannot_substitute_for_the_actual_paid_spell():
    m, bound, source, payment, move = setup()
    result = m.payment_resolution(
        bound, source=source, payment=payment, move=move, spell=stack_spell(identity='other-spell'), actor='p0'
    )
    assert result.payment_linked is False


def offered():
    m, producer, source, payment, move = setup()
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    rule = {
        'kind': 'linked-paid-exile-offer',
        'clause': 'You may cast cards exiled with this artifact without paying their mana costs.',
        'producer': ref('producer', 'action'),
        'exile_group': 'stored',
        'optional': True,
        'window': 'during-resolution',
        'mana_cost': 'waived',
    }
    ability = dict(
        ACT, line=2, cost=Cost(mana='{3}{U}{U}', tap=True).model_dump(), effects=[dict(RESULT, provision=rule)]
    )
    view = deck(
        (
            card(
                'Reservoir', 'Artifact', '{T}: Add {U}. ' + producer.rule.clause + '\n{3}{U}{U}, {T}: ' + rule['clause']
            ),
            packet(producer.declaration.model_dump(), ability),
        )
    )
    assert not view.gaps, view.gaps
    _, offer = view.provisions
    applied = m.payment_resolution(producer, source=source, payment=payment, move=move, spell=stack_spell(), actor='p0')
    exile = m.LinkedExile(
        spell='spell-1',
        source_holder='source-occurrence',
        source_group='stored',
        exile_occurrence='exile-1',
        zone='exile',
    )
    return m, offer, applied, exile


def test_same_source_offer_waives_only_the_spell_mana_cost():
    m, bound, applied, exile = offered()
    assert hasattr(m, 'cast_offer'), 'linked source cast query is missing'
    answer = m.cast_offer(
        bound, applied, exile, holder='source-occurrence', occurrence='exile-1', activated=True, resolving=True
    )
    assert answer.possible is True
    assert answer.mana_cost_waived is True
    assert answer.additional_costs_waived is False
    from pipeline.transforms.strategy.ability_contract import ActivatedAbility

    assert isinstance(bound.declaration, ActivatedAbility)
    assert answer.activation_cost is bound.declaration.cost
    assert answer.activation_cost.mana == '{3}{U}{U}'
    assert answer.activation_cost.tap is True
    assert answer.bound is bound


@pytest.mark.parametrize(
    'change, expected',
    [
        ({'holder': 'another-source'}, False),
        ({'occurrence': 'exile-2'}, False),
        ({'activated': False}, False),
        ({'resolving': False}, False),
        ({'holder': None}, None),
        ({'occurrence': None}, None),
        ({'activated': None}, None),
        ({'resolving': None}, None),
    ],
)
def test_later_offer_requires_same_holder_and_resolution_window(change, expected):
    m, bound, applied, exile = offered()
    fields = {'holder': 'source-occurrence', 'occurrence': 'exile-1', 'activated': True, 'resolving': True}
    answer = m.cast_offer(bound, applied, exile, **(fields | change))
    assert answer.possible is expected


def test_offer_cannot_select_another_producer_or_link_group():
    m, bound, applied, exile = offered()
    for field, value in [('producer', ref('other_producer', 'action')), ('exile_group', 'other_group')]:
        rule = m.LinkedPaidExileOffer.model_validate(bound.rule.model_dump() | {field: value})
        effect = bound.declaration.effects[0].model_copy(update={'provision': rule})
        declaration = bound.declaration.model_copy(update={'effects': [effect]})
        changed = replace(bound, declaration=declaration, rule=rule)
        assert (
            m.cast_offer(
                changed,
                applied,
                exile,
                holder='source-occurrence',
                occurrence='exile-1',
                activated=True,
                resolving=True,
            ).possible
            is False
        )


@pytest.mark.parametrize(
    'change, expected',
    [
        ({'identity': None}, None),
        ({'identity': 'other'}, False),
        ({'kind': 'object'}, False),
        ({'zone': 'hand'}, False),
        ({'zone': None}, None),
        ({'controller': 'p1'}, False),
        ({'controller': None}, None),
        ({'resolution': None}, None),
    ],
)
def test_typed_paid_spell_preserves_identity_and_stack_snapshot(change, expected):
    m, bound, source, payment, move = setup()
    answer = m.payment_resolution(
        bound, source=source, payment=payment, move=move, spell=replace(stack_spell(), **change), actor='p0'
    )
    assert answer.payment_linked is expected


def test_duplicate_or_forward_mana_receipt_and_wrong_scope_fail():
    m, bound, *_ = setup()
    ability = bound.declaration
    original_rule = bound.rule
    assert isinstance(original_rule, PaidSpellResolutionExile)
    with pytest.raises(ValueError, match='earlier local mana'):
        m.validate(original_rule, ability.model_copy(update={'effects': list(reversed(ability.effects))}), 0, ())
    duplicate = ability.model_copy(update={'effects': [ability.effects[0], *ability.effects]})
    with pytest.raises(ValueError, match='earlier local mana'):
        m.validate(original_rule, duplicate, 2, ())
    for rule in [
        original_rule.model_copy(update={'mana': type(original_rule.mana).model_validate(ref('unknown'))}),
        original_rule.model_copy(update={'spell': original_rule.spell.model_copy(update={'zone': 'hand'})}),
    ]:
        effect = ability.effects[1].model_copy(update={'provision': rule})
        altered = ability.model_copy(update={'effects': [ability.effects[0], effect]})
        with pytest.raises(ValueError):
            m.validate(rule, altered, 1, ())


def test_left_and_reentered_card_cannot_relabel_the_original_exile_receipt():
    m, bound, applied, exile = offered()
    returned = replace(exile, exile_occurrence='new-exile-object')
    answer = m.cast_offer(
        bound,
        applied,
        returned,
        holder='source-occurrence',
        occurrence='new-exile-object',
        activated=True,
        resolving=True,
    )
    assert answer.possible is False


def test_a_different_printed_source_cannot_supply_the_linked_cast_offer():
    m, bound, applied, exile = offered()
    wrong = replace(bound, edge=replace(bound.edge, oracle_id='different-source'))
    assert (
        m.cast_offer(
            wrong, applied, exile, holder='source-occurrence', occurrence='exile-1', activated=True, resolving=True
        ).possible
        is False
    )


def test_linked_offer_uses_the_shared_exile_waiver_contract():
    from pipeline.transforms.strategy.provision_exile import CastOffer

    m, bound, applied, exile = offered()
    answer = m.cast_offer(
        bound, applied, exile, holder='source-occurrence', occurrence='exile-1', activated=True, resolving=True
    )
    assert isinstance(answer, CastOffer)


def test_replacement_retains_the_actual_mana_result_success_dependency():
    _, bound, *_ = setup()
    assert len(bound.edge.after) == 1
    assert bound.declaration.effects[1].after[0].origin == 'blue'


def test_compiler_rejects_a_receipt_without_its_mana_success_dependency():
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    _, bound, *_ = setup()
    declaration = bound.declaration.model_dump()
    declaration['effects'][1]['after'] = []
    graph = deck((card('Reservoir', 'Artifact', '{T}: Add {U}. ' + bound.rule.clause), packet(declaration)))
    assert graph.gaps
    assert not graph.provisions


@pytest.mark.parametrize('field, value', [('optional', False), ('displacement', 'counter-graveyard'), ('extra', True)])
def test_replacement_wire_contract_rejects_impossible_or_extra_fields(field, value):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PaidSpellResolutionExile.model_validate(rule_data() | {field: value})


def test_missing_exile_receipt_keeps_the_later_offer_unknown():
    m, bound, applied, exile = offered()
    missing = replace(applied, exile_occurrence=None)
    assert (
        m.cast_offer(
            bound, missing, exile, holder='source-occurrence', occurrence='exile-1', activated=True, resolving=True
        ).possible
        is None
    )


@pytest.mark.parametrize('failure', ['missing', 'different-group', 'other-producer', 'withheld'])
def test_linked_offer_requires_a_surviving_mana_replacement(failure):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    _, offer, applied, _ = offered()
    producer = applied.bound.declaration.model_dump(by_alias=True)
    activation = offer.declaration.model_dump(by_alias=True)
    first = producer['effects'][1]['provision']
    second = activation['effects'][0]['provision']
    text = '{T}: Add {U}. ' + first['clause'] + '\n{3}{U}{U}, {T}: ' + second['clause']
    if failure == 'different-group':
        first['exile_group'] = 'another'
    elif failure == 'other-producer':
        second['producer']['from'] = 'different'
    elif failure == 'withheld':
        first['clause'] = 'This citation is absent.'
    declarations = [activation] if failure == 'missing' else [producer, activation]
    graph = deck((card('Reservoir', 'Artifact', text), packet(*declarations)))
    assert not any(isinstance(b.rule, implementation().LinkedPaidExileOffer) for b in graph.provisions)
    assert any(2 in g.lines for g in graph.gaps)
    if failure in ('different-group', 'other-producer'):
        assert any(isinstance(b.rule, PaidSpellResolutionExile) for b in graph.provisions)


def test_only_an_applied_replacement_supplies_an_exile_identity():
    m, bound, source, payment, move = setup()
    for owner, choice, applied in [('p0', True, True), ('p1', True, False), ('p0', False, False), ('p0', None, None)]:
        result = m.payment_resolution(
            bound,
            source=source,
            payment=payment,
            move=replace(move, choose_exile=choice),
            spell=stack_spell(owner=owner),
            actor='p0',
        )
        assert result.replacement is applied
        assert result.exile_occurrence == ('exile-1' if applied else None)


def test_paid_exile_requires_the_mana_producing_token_route():
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPELL, SPIRIT, card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    m, producer, source, payment, move = setup()
    line = '{T}: Add {U}. ' + producer.rule.clause
    token = dict(SPIRIT, lines=[line], abilities=[producer.declaration])
    create = f'Create two Spirit creature tokens with "{line}"'
    doc = packet(
        dict(SPELL, effects=[MAKE]),
        dict(SPELL, line=2, effects=[dict(MAKE, result_id='second')]),
        tokens=[{'definition': 'spirit', 'token': token}],
    )
    graph = deck((card('Pair', 'Sorcery', create + '\n' + create), doc))
    assert not graph.gaps
    first, second = graph.provisions
    (mana_a,), (mana_b,) = graph.dependencies(first.edge), graph.dependencies(second.edge)
    assert mana_a and mana_b and mana_a.action_id != mana_b.action_id
    a, b = (replace(source, holder=e.object_id) for e in (mana_a, mana_b))
    assert a.holder != b.holder
    for bound, own, other in [(first, a, b), (second, b, a)]:
        missing = replace(own, holder=None)
        for origin, spent, expected in [
            (own, own, True),
            (missing, own, None),
            (other, other, False),
            (missing, other, False),
        ]:
            result = m.payment_resolution(
                bound, source=origin, payment=replace(payment, mana=spent), move=move, spell=stack_spell(), actor='p0'
            )
            assert result.payment_linked is expected
            assert result.replacement is expected
