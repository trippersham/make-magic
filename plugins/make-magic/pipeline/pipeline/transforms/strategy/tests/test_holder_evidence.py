"""A persistent counter requirement can qualify the source of a static effect."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_ability_permissions import STATIC
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_evidence import selector_guard

BONUS = 'power-toughness-changed'
CLAUSE = 'As long as this enchantment has seven or more quest counters on it'
OUTPUT = dict(
    RESULT, line=2, event=BONUS, subject=dict(OBJ, fragment='t:creature', controller='you', zone='battlefield')
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def source(printed=CLAUSE, cite=CLAUSE, counter='quest', participant='self', effect_only=False):
    text = (
        'Whenever a creature you control attacks, put a quest counter on this enchantment.'
        + f'\n{printed}, creatures you control get +5/+5.'
    )
    mark = dict(RESULT, event='counter-placed', subject=ref('self'), quantity=1, placer=None, counter_kind='quest')
    seed = dict(TRIGGER, triggers=[trigger('creature-attacks', actor='you', fragment='t:creature')], effects=[mark])
    guard = selector_guard(f'event.counter_kind == "{counter}"')
    if participant != 'self':
        guard['slot'] = participant
    need = {
        'window': 'on-holder',
        'clause': cite,
        'endpoint': {
            'event': 'counter-placed',
            'actor': 'either',
            'subject': 'self',
            'fragment': '',
            'guards': [guard],
        },
    }
    bonus = dict(
        STATIC,
        line=2,
        requires=[] if effect_only else [need],
        effects=[dict(OUTPUT, requires=[need] if effect_only else [])],
    )
    return card('Quest', 'Enchantment', text), packet(seed, bonus)


@pytest.mark.parametrize('kind,number', [('quest', 'seven'), ('quest', 'two'), ('charge', 'two')])
def test_placement_support_is_on_the_issuer_and_never_claims_the_quantity(kind, number):
    clause = f'As long as this enchantment has {number} or more {kind} counters on it'
    graph = deck(source(printed=clause, cite=clause, counter=kind), (card('Body', 'Creature'), packet()))
    (bonus,) = graph.select(Selector(0, BONUS))
    (support,) = graph.traverse().requirements
    assert support.requirement.clause == clause
    assert support.requirement in bonus.requires
    assert [(p.source.position, p.position) for p in support.witnesses] == ([(0, 0)] if kind == 'quest' else [])
    # The attack can trigger placement. Placement cannot trigger the anthem.
    assert not any(p.target == bonus for p in graph.traverse().paths)


@pytest.mark.parametrize(
    'change',
    [
        {'printed': CLAUSE.replace('seven or more', 'no'), 'cite': CLAUSE.replace('seven or more', 'no')},
        {
            'printed': CLAUSE.replace('seven or more', 'two or fewer'),
            'cite': CLAUSE.replace('seven or more', 'two or fewer'),
        },
        {'counter': 'age'},
        {'participant': 'recipient'},
        {'effect_only': True},
        {'cite': 'quest counters on it'},
        {'printed': CLAUSE.replace('seven', 'six')},
        {
            'printed': CLAUSE.replace('this enchantment', 'a creature'),
            'cite': CLAUSE.replace('this enchantment', 'a creature'),
        },
        {'printed': 'Each creature you control with a quest counter on it', 'cite': 'with a quest counter on it'},
    ],
)
def test_missing_or_misassigned_source_counter_never_grants_the_bonus(change):
    graph = deck(source(**change))
    assert graph.gaps and not graph.select(Selector(0, BONUS))
    assert graph.select(Selector(0, 'counter-placed'))
