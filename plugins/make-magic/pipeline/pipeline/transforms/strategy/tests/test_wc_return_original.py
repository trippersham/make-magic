"""A spell can remain a legal target when a prohibition prevents copying it."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_reversal import (
    CHANGE,
    ORIGINAL,
    TEXT,
    resolve,
    reversal_action,
    scenario,
)
from pipeline.transforms.strategy.typed_guards import PredicateContext

BLOCKED = replace(ORIGINAL, facts={'copyable': False})


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def sequence():
    raw = reversal_action()
    raw['effects'][2]['after'] = []
    return raw


def test_return_follows_the_attempt_even_when_copying_is_prohibited():
    case = scenario(document=declaration(sequence()))
    normal = resolve(case)
    assert normal.copy and normal.targets == CHANGE
    assert normal.returned == 'selected' and normal.hand_owner == 'C'
    blocked = resolve(case, original=BLOCKED, copy_identity=None)
    assert blocked.possible is blocked.targets_valid is False
    assert blocked.copy is blocked.targets is blocked.division is None
    assert blocked.returned == 'selected' and blocked.hand_owner == 'C'
    assert blocked.card_in_hand is True
    assert resolve(case, original=BLOCKED, original_is_card=False).card_in_hand is False
    unknown = resolve(case, original=replace(BLOCKED, owner=None))
    assert unknown.returned == 'selected' and unknown.hand_owner is None
    assert resolve(case) == normal


def test_explicit_success_requirement_still_blocks_the_return():
    case = scenario()
    result = resolve(case, original=BLOCKED)
    assert result.possible is result.targets_valid is False
    assert result.copy is result.returned is result.hand_owner is result.card_in_hand is None
    assert resolve(case).returned == 'selected'


@pytest.mark.parametrize('value', [None, 0, 'false'])
def test_missing_or_malformed_copy_permission_cannot_prove_success(value):
    result = resolve(scenario(), original=replace(ORIGINAL, facts={'copyable': value}))
    assert result.possible is result.targets_valid is None
    assert result.returned is result.copy is None


@pytest.mark.parametrize(('snapshot', 'expected'), [({'type_line': 'Creature'}, False), ({}, None)])
def test_recheck_uses_the_actual_resolution_snapshot(snapshot, expected):
    case = scenario()
    for changes in [
        {'original': replace(ORIGINAL, resolution=snapshot)},
        {'context': PredicateContext({}, {}, {'selected': snapshot})},
    ]:
        result = resolve(case, **changes)
        assert result.possible is expected
        assert result.returned is result.copy is None
    assert resolve(case, original=replace(ORIGINAL, resolution={'type_line': 'Instant'})).copy


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'identity': 'substitute'}, False),
        ({'owner': 'B'}, False),
        ({'identity': None}, None),
        ({'position': 4}, False),
        ({'zone': 'graveyard'}, False),
        ({'zone': None}, None),
        ({'kind': 'ability'}, False),
        ({'resolution': {'type_line': 'Creature'}}, False),
        ({'resolution': {}}, None),
    ],
)
def test_independent_return_requires_the_same_legal_target(changes, expected):
    case = scenario(document=declaration(sequence()))
    changed = replace(BLOCKED, **changes)
    result = resolve(case, selected=ORIGINAL, original=changed, copy_identity=None)
    assert result.returned is result.hand_owner is result.card_in_hand is result.copy is None
    ordinary = resolve(case, selected=ORIGINAL, original=replace(ORIGINAL, **changes))
    assert ordinary.possible is expected
    assert ordinary.returned is ordinary.copy is None
    restored = resolve(case, selected=ORIGINAL, original=replace(BLOCKED, controller='D'))
    assert restored.returned == 'selected' and restored.hand_owner == 'C'


def test_unproven_copy_identity_is_not_a_prohibition():
    case = scenario(document=declaration(sequence()))
    for changes in [
        {'copy_identity': None},
        {'copy_identity': 'selected'},
        {'copy_identity': 'source'},
        {'copy_identity': 'source', 'original': BLOCKED},
        {'copy_identity': 'selected', 'original': BLOCKED},
        {'copy_identity': ' ', 'original': BLOCKED},
        {'stack_identity': None, 'original': BLOCKED},
        {'stack_identity': 'selected', 'original': BLOCKED},
        {'actor': None, 'original': BLOCKED},
        {'selected': replace(ORIGINAL, zone='hand'), 'original': BLOCKED},
    ]:
        result = resolve(case, **changes)
        assert result.copy is result.returned is None


def test_ordinary_sequence_does_not_grant_a_choice():
    raw = sequence()
    effects = raw['effects']
    effects[1]['after'] = []
    graph = deck((card('Redirect', 'Instant', TEXT), declaration(raw)))
    assert graph.gaps
    assert [bound.rule.kind for bound in graph.provisions] == ['return-original']


def test_return_requires_an_earlier_attempt():
    raw = sequence()
    effects = raw['effects']
    effects.insert(0, effects.pop())
    graph = deck((card('Redirect', 'Instant', TEXT), declaration(raw)))
    assert graph.gaps
    assert [bound.rule.kind for bound in graph.provisions] == ['copy-targets']


def test_return_cannot_borrow_a_sibling_attempt():
    raw = sequence()
    effects = raw['effects']
    effects.insert(1, dict(effects[0], result_id='sibling'))
    graph = deck(
        (card('Redirect', 'Instant', TEXT), declaration(raw)),
        (card('Other', 'Instant', 'Draw a card.'), declaration(dict(SPELL, effects=[DRAW]))),
    )
    assert not graph.gaps, graph.gaps
    first, second = graph.select(Selector(0, 'spell-copied'))
    (spell,) = graph.select(Selector(1, 'draw-a-card'))
    result = resolve((graph, second, spell), old={}, new={}, division=None)
    assert result.copy and result.targets_valid is False and result.returned is None
    assert resolve((graph, first, spell), old={}, new=None, division=None).returned == 'selected'
    effects[-1]['after'] = [ref('sibling', 'action')]
    graph = deck((card('Redirect', 'Instant', TEXT), declaration(raw)))
    assert graph.gaps and not any(bound.rule.kind == 'return-original' for bound in graph.provisions)


def test_unknown_copy_permission_preserves_only_an_independent_return():
    original = replace(ORIGINAL, facts={'copyable': None})
    independent = resolve(scenario(document=declaration(sequence())), original=original)
    conditional = resolve(scenario(), original=original)
    for result in (independent, conditional):
        assert result.possible is result.targets_valid is result.copy is result.targets is None
    assert conditional.returned is conditional.hand_owner is conditional.card_in_hand is None
    assert independent.returned == 'selected' and independent.hand_owner == 'C'
    assert independent.card_in_hand is True
