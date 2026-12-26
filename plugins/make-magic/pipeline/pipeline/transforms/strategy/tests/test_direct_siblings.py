"""Keep a proven result and its exact restrictions on a partially supported line."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, check_absence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_recovery import snapshot
from pipeline.transforms.strategy.token_rules import Cost

TAP = Cost(tap=True)
MANA = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='any-color', quantity=1, spell_filter=None)
ACTIVATE = dict(ACT, cost=TAP.model_dump())
LIMIT = "Spend this mana only to cast a legendary spell, and that spell can't be countered."
ADD = '{T}: Add one mana of any color.'
RESTRICTED = dict(MANA, conditions=[LIMIT], spell_filter='t:legendary')
MISSING = dict(RESULT, unavailable='No separate result for this operation.')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def halfling(effect=RESTRICTED, *, reported=True, text=f'{ADD} {LIMIT}'):
    source = card('Delighted Halfling', 'Creature — Halfling Citizen', f'{{T}}: Add {{C}}.\n{text}')
    first = dict(ACTIVATE, effects=[dict(MANA, symbol='C')])
    second = dict(ACTIVATE, line=2, effects=[effect] if reported else [effect, MISSING])
    gaps = [{'line': 2, 'reason': 'No separate result for this operation.'}] if reported else []
    return snapshot((source, packet(first, second, unsupported=gaps)))


@pytest.mark.parametrize('reported', [True, False], ids=['line-gap', 'unavailable-result'])
def test_restricted_production_survives_its_unsupported_sibling(reported):
    graph = halfling(reported=reported)
    assert [g.lines for g in graph.gaps] == [(2,)]
    (first,) = graph.select(Selector(0, 'mana-produced', line=1))
    assert first.production and first.production.symbol == 'C' and first.is_mana_ability is True
    (payment,) = graph.select(Selector(0, 'became-tapped', line=2))
    (mana,) = graph.select(Selector(0, 'mana-produced', line=2, actor='you', subject='self'))
    assert mana.payment_id == payment.payment_id != first.payment_id
    assert mana.action_id == payment.action_id and mana.cost == payment.cost == TAP
    assert mana.declaration == payment.declaration and mana.result_index == 0
    assert mana.quantity == 1 and mana.production and mana.production.symbol == 'any-color'
    assert mana.production.spell_filter == 't:legendary' and mana.conditions == (LIMIT,)
    assert mana.is_mana_ability is payment.is_mana_ability is None
    assert (
        check_absence(
            graph, Selector(0, 'spell-countered', line=2), required=(Selector(0, 'mana-produced', line=2),)
        ).status
        == 'unknown'
    )


@pytest.mark.parametrize(
    'effect',
    [
        dict(RESTRICTED, conditions=[]),
        dict(RESTRICTED, conditions=['Spend this mana only to cast a spell.']),
        dict(RESTRICTED, spell_filter=None),
        dict(RESTRICTED, spell_filter='t:creature'),
        dict(RESTRICTED, symbol='U'),
        dict(RESTRICTED, quantity=2),
    ],
)
def test_gap_cannot_supply_a_missing_or_different_restriction(effect):
    graph = halfling(effect)
    assert graph.select(Selector(0, 'became-tapped', line=2))
    assert not graph.select(Selector(0, 'mana-produced', line=2))


@pytest.mark.parametrize(
    'text',
    [
        f'{{1}}, {ADD} {LIMIT}',
        f'{{T}}: If you control a creature, add one mana of any color. {LIMIT}',
        f'{ADD} {LIMIT} Activate only once each turn.',
        f'{ADD} {LIMIT.replace("legendary spell", "legendary spell of the chosen type")}',
        f'{ADD} {LIMIT.replace("legendary spell", "legendary creature spell")}',
    ],
)
def test_checked_price_and_whole_restriction_must_match_the_same_activation(text):
    assert not halfling(text=text).select(Selector(0, 'mana-produced', line=2))


@pytest.mark.parametrize('sibling', ['Roll a d20.', 'Scry 2.', 'Draw a card.'])
def test_independent_mana_survives_a_missing_second_command(sibling):
    source = card('Instrument', 'Artifact', f'{ADD} {sibling}')
    graph = snapshot((source, packet(dict(ACTIVATE, effects=[MANA, MISSING]))))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert graph.gaps and mana.is_mana_ability is None
    assert mana.production and not mana.production.spell_filter
    assert mana.cost == TAP and mana.payment_id == graph.payments[0].payment_id


@pytest.mark.parametrize(
    'text',
    [
        f'{ADD} {LIMIT}',
        f'{ADD} Activate only as a sorcery.',
        f'{ADD} If you control a creature, instead add {{G}}{{G}}.',
        "{T}: Add one mana of any color in your commander's color identity.",
    ],
)
def test_missing_sibling_cannot_authorize_unrestricted_mana(text):
    source = card('Instrument', 'Artifact', text)
    graph = snapshot((source, packet(dict(ACTIVATE, effects=[MANA, MISSING]))))
    assert graph.gaps and not graph.select(Selector(0, 'mana-produced'))


def test_missing_prerequisite_cannot_supply_a_payment_or_its_result():
    graph = halfling(dict(RESTRICTED, after=[ref('missing')]))
    assert graph.gaps and not graph.select(Selector(0, line=2))


@pytest.mark.parametrize(
    'symbol, limit', [('U', ''), ('any-color', ''), ('any-color', "in your commander's color identity")]
)
def test_separate_spending_trigger_cannot_erase_the_earlier_production(symbol, limit):
    command = '{T}: Add {U}.' if symbol == 'U' else ADD
    clause = 'When you spend this mana to cast a creature spell, draw a card.'
    if limit:
        command = f'{command[:-1]} {limit}.'
    source = card('Instrument', 'Artifact', f'{command} {clause}')
    action = dict(ACTIVATE, id='source', effects=[dict(MANA, symbol=symbol, conditions=[limit] if limit else [])])
    sibling = dict(
        TRIGGER,
        occurrence=2,
        created_by=ref('source'),
        source_clause=clause,
        triggers=[trigger('spell-cast', fragment='t:creature')],
        effects=[DRAW],
    )
    graph = snapshot((source, packet(action, sibling)))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert mana.production and mana.production.symbol == symbol and mana.is_mana_ability is None
    assert mana.conditions == ((limit,) if limit else ())


def test_mana_restriction_does_not_depend_on_a_card_or_type_name():
    limit = LIMIT.replace('a legendary', 'an artifact')
    effect = dict(RESTRICTED, conditions=[limit], spell_filter='t:artifact')
    source = card('Rock', 'Artifact', f'{ADD} {limit}')
    graph = snapshot((source, packet(dict(ACTIVATE, effects=[effect, MISSING]))))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert mana.production and mana.production.spell_filter == 't:artifact'
    assert graph.gaps and mana.conditions == (limit,)


@pytest.mark.parametrize(
    'change',
    [
        {'conditions': [LIMIT]},
        {'effects': [RESTRICTED, RESTRICTED]},
        {'effects': [dict(RESTRICTED, subject=ref('self', role='subject'))]},
        {
            'effects': [
                dict(
                    RESTRICTED,
                    guards=[
                        {
                            'fragment': 't:creature',
                            'slot': 'object',
                            'bind': [],
                            'snapshot': 'objects',
                            'mv_above': None,
                        }
                    ],
                )
            ]
        },
        {'effects': [dict(RESTRICTED, conditions=[])], 'conditions': [LIMIT]},
    ],
)
def test_partial_line_cannot_certify_ambiguous_or_constrained_results(change):
    source = card('Producer', 'Creature', f'{ADD} {LIMIT}')
    action = dict(ACTIVATE, effects=[RESTRICTED]) | change
    doc = packet(action, unsupported=[{'line': 1, 'reason': 'Independent result'}])
    graph = snapshot((source, doc))
    assert graph.gaps and not graph.select(Selector(0, 'mana-produced'))


def test_mana_only_price_and_two_type_restriction_need_full_source_evidence():
    limit = 'Spend this mana only to cast an artifact creature spell.'
    source = card('Filter', 'Artifact', f'{{1}}: Add {{U}}. {limit}')
    effect = dict(MANA, symbol='U', spell_filter='t:creature t:artifact', conditions=[limit])

    def run(cost, result):
        action = dict(ACT, cost=cost.model_dump(), effects=[result, MISSING])
        return snapshot((source, packet(action))).select(Selector(0, 'mana-produced'))

    price = Cost(mana='{1}')
    (mana,) = run(price, effect)
    assert mana.cost == price and mana.payment_id and mana.conditions == (limit,)
    assert mana.production and mana.production.spell_filter == 't:creature t:artifact'
    assert not run(Cost(mana='{2}'), effect)
    assert not run(price, dict(effect, spell_filter='t:creature'))


@pytest.mark.parametrize('extra', ['for each artifact you control', 'except green', 'or two mana of any one color'])
def test_condition_text_does_not_prove_fixed_output(extra):
    text = f'{{T}}: Add one mana of any color {extra}. Draw a card.'
    source = card('Source', 'Artifact', text)
    graph = snapshot((source, packet(dict(ACTIVATE, effects=[dict(MANA, conditions=[extra]), MISSING]))))
    assert not graph.select(Selector(0, 'mana-produced'))
