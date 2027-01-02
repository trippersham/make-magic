"""Keep same-event results distinct across independent direct graph compilations."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_events import TokenResult
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.replacement_rules import compatible, copied_source, enabled
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import STATIC
from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, MANA
from pipeline.transforms.strategy.tests.test_graph_replacements_and_participants import scute_pair
from pipeline.transforms.strategy.tests.test_restrictions import END
from tools.whole_card_observation import Ref, absence, operation, restriction


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def grants(*keywords):
    source = card('Guide', 'Creature', 'Guide has flying and ward {2}.')
    effects = [
        dict(
            HASTE,
            subject=ref('self'),
            granted_keyword=k,
            grant_amount=2 if k == 'ward' else None,
            until='while-source-applies',
        )
        for k in keywords
    ]
    return deck((source, packet(dict(STATIC, effects=effects))))


def types(*kinds):
    source = card('Change', 'Sorcery', 'Lands you control become artifact creatures until end of turn.')
    effects = [
        dict(
            RESULT,
            event='type-granted',
            granted_type=k,
            conditions=[END['clause']],
            requires=[END],
            subject=dict(OBJ, fragment='t:land', controller='you', zone='battlefield'),
        )
        for k in kinds
    ]
    return deck((source, packet(dict(SPELL, effects=effects))))


def mana(*symbols):
    source = card('Spring', 'Land', '{T}: Add {C}{R}.')
    effects = [dict(MANA, symbol=s) for s in symbols]
    return deck((source, packet(dict(ACTIVATE, effects=effects))))


@pytest.mark.parametrize(
    'build, query, field, left, right',
    [
        (grants, Ref('Guide', 'Guide', 1, 'ability-granted'), 'granted_keyword', 'flying', 'ward'),
        (types, Ref('Change', 'Change', 1, 'type-granted'), 'granted_type', 'artifact', 'creature'),
        (mana, Ref('Spring', 'Spring', 1, 'mana-produced'), 'mana_symbol', 'C', 'R'),
    ],
)
def test_sibling_cannot_fill_a_removed_role(build, query, field, left, right):
    for want, other in [(left, right), (right, left)]:
        target = replace(query, **{field: want})
        sibling = replace(query, **{field: other})
        for values in [(want, other), (other,), (other, want)]:
            graph = build(*values)
            assert not graph.gaps
            assert operation(graph, sibling).status == 'compatible'
            result = operation(graph, target)
            if want not in values:
                assert operation(graph, query).status == 'compatible'
                assert result.status == 'missing' and not result.operations
                continue
            assert operation(graph, query).status == 'invalid'
            assert result.status == 'compatible'
            (edge,) = result.operations
            if field == 'mana_symbol':
                assert edge.production and edge.production.symbol == want
            else:
                assert edge.output and getattr(edge.output, field) == want
            assert restriction(graph, target, lambda a, edge=edge: a is edge).status == 'compatible'
            duplicate = replace(graph, abilities=(*graph.abilities, replace(edge)))
            assert operation(duplicate, target).status == 'invalid'


def test_grant_parameter_and_receipt_keep_the_same_keyword():
    graph = grants('flying', 'ward')
    ward = Ref('Guide', 'Guide', 1, 'ability-granted', granted_keyword='ward', grant_amount=2)
    assert operation(graph, replace(ward, grant_amount=1)).status == 'missing'
    assert operation(graph, replace(ward, granted_keyword='flying')).status == 'missing'
    result = absence(graph, replace(ward, event='lifegain', granted_keyword=None, grant_amount=None), required=(ward,))
    assert result.status == 'absent' and result.receipt
    result.receipt.verify()
    (anchor,) = result.operations
    assert anchor.output and anchor.output.granted_keyword == 'ward' and anchor.output.grant_amount == 2


@pytest.mark.parametrize(
    'role, other, value, count', [('original', 'replacement', 0, 5), ('replacement', 'original', 3, 6)]
)
def test_ordinary_and_copy_are_exclusive_even_when_one_owner_disappears(role, other, value, count):
    query = Ref('Scute', 'Scute', 1, 'token-created', replacement_role=role)
    sibling = replace(query, replacement_role=other)
    graph = deck(scute_pair())
    assert not graph.gaps
    assert operation(graph, replace(query, replacement_role=None)).status == 'invalid'
    result = operation(graph, query)
    assert result.status == 'compatible'
    (maker,) = result.operations
    (decoy,) = operation(graph, sibling).operations
    assert maker.replacement and maker.replacement.role == role and not compatible(maker, decoy)
    assert copied_source(maker) == (maker.position if role == 'replacement' else None)
    assert [t.mana_value for t in graph.tokens if t.maker == maker.key] == [value]
    observation = Observation('token-created', {'lands_controlled': count}, {})
    assert restriction(graph, query, lambda a: enabled(a, observation)).status == 'compatible'
    assert restriction(graph, sibling, lambda a: enabled(a, observation)).status == 'incompatible'
    broken = replace(graph, abilities=tuple(a for a in graph.abilities if a is not maker))
    assert operation(broken, query).status == 'missing'
    assert operation(broken, sibling).operations == (decoy,)
    restored = operation(deck(scute_pair()), query)
    assert restored.status == 'compatible'
    (fresh,) = restored.operations
    assert fresh.replacement and fresh.replacement.role == role


def test_unpaired_token_is_neither_an_original_nor_a_replacement():
    source, document = scute_pair()
    (action,) = document.abilities
    (ordinary,) = (e for e in action.effects if isinstance(e, TokenResult) and e.rule is None)
    lone = action.model_copy(update={'effects': [ordinary]})
    graph = deck((source, packet(lone, tokens=document.tokens)))
    query = Ref('Scute', 'Scute', 1, 'token-created')
    assert not graph.gaps and operation(graph, query).status == 'compatible'
    for role in ('original', 'replacement'):
        assert operation(graph, replace(query, replacement_role=role)).status == 'missing'


@pytest.mark.parametrize(
    'changes',
    [
        {'granted_keyword': 'ward', 'grant_amount': True},
        {'grant_amount': 2},
        {'granted_type': 'creature'},
        {'mana_symbol': 'C'},
        {'replacement_role': 'ordinary'},
    ],
)
def test_invalid_criteria_cannot_certify_absence(changes):
    graph = grants('ward')
    query = Ref('Guide', 'Guide', 1, 'ability-granted')
    broken = replace(query, **changes)
    assert operation(graph, broken).status == 'invalid'
    assert absence(graph, broken, required=(query,)).status == 'invalid'
