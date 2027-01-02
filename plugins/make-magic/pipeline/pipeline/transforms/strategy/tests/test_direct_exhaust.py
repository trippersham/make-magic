"""Exhaust belongs to one verified activation, independent of its number of results."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost

EXHAUST = 'exhaust-activated'
MARKER = dict(RESULT, event=EXHAUST, subject=ref('action'))
PAID = dict(ACT, cost=Cost(mana='{2}').model_dump(), moves_library=True, effects=[DRAW])
LIMIT = 'Activate each exhaust ability only once.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def read(text, *actions):
    source = card('Source', 'Artifact', text, keywords=['Exhaust'])
    return deck((source, packet(*actions)), watcher(EXHAUST))


def ports(view, event=EXHAUST):
    return [
        (a.line, a.payment_id, p.subject, p.actor) for a, p in view.supplies if a.position == 0 and p.event == event
    ]


@pytest.mark.parametrize('markers', [[], [dict(MARKER, event='ability-activated')], [MARKER], [MARKER, MARKER]])
def test_one_exhaust_witness_per_paid_action_even_with_repeated_results(markers):
    text = f'Exhaust — {{2}}: Draw a card. Draw a card. ({LIMIT})\n{{2}}: Draw a card.'
    first = dict(PAID, conditions=[LIMIT], effects=[DRAW, *markers, DRAW])
    view = read(text, first, dict(PAID, line=2))
    assert not view.gaps
    assert ports(view) == [(1, (0, 1), 'self', 'you')]
    assert len(ports(view, 'draw-a-card')) == 3
    assert sorted(ports(view, 'ability-activated')) == [(1, (0, 1), 'self', 'you'), (2, (0, 2), 'self', 'you')]
    source = Selector(0, EXHAUST)
    listener = Selector(1, 'draw-a-card')
    (path,) = observe(view, source, listener, participant=0).witnesses
    assert path.source.cost == Cost(mana='{2}') and path.conditions == (LIMIT,)
    assert path.source.action_id == path.source.payment_id == (0, 1)
    assert not observe(view, source, listener, participant=1).witnesses


def test_separate_exhaust_prices_without_reminder_text():
    text = 'Exhaust — {2}: Draw a card.\nExhaust — {2}, {T}: Draw a card.'
    view = read(text, PAID, dict(PAID, line=2, cost=Cost(mana='{2}', tap=True).model_dump()))
    assert not view.gaps
    assert sorted(ports(view)) == [(1, (0, 1), 'self', 'you'), (2, (0, 2), 'self', 'you')]
    assert ports(view, 'became-tapped') == [(2, (0, 2), 'self', 'you')]


@pytest.mark.parametrize(
    'text',
    [
        'Raid — {2}: Draw a card.',
        '{2}: Draw a card. (Activate each exhaust ability only once.)',
        '{2}: Draw a card. You may activate exhaust abilities again.',
        '{2}: Draw a card. Target artifact gains "Exhaust — {2}: Draw a card."',
    ],
)
def test_an_ordinary_activation_cannot_borrow_exhaust_from_a_mention_or_tag(text):
    view = read(text, PAID)
    assert not ports(view) and ports(view, 'ability-activated') == [(1, (0, 1), 'self', 'you')]


@pytest.mark.parametrize(
    ('header', 'declaration'),
    [
        ('Exhaust — {3}', PAID),
        ('Exhaust — {2}, {T}', PAID),
        ('Exhaust — ', PAID),
        ('Exhaust — {2}', dict(SPELL, effects=[DRAW])),
        (
            'Exhaust — {2}, {T}',
            dict(
                PAID,
                cost=Cost(mana='{2}', tap=True).model_dump(),
                effects=[dict(RESULT, unavailable='Unknown result.')],
            ),
        ),
    ],
)
def test_bad_price_or_partial_payment_cannot_use_an_independent_sibling(header, declaration):
    view = read(f'{header}: Draw a card.\n{{2}}: Draw a card.', declaration, dict(PAID, line=2))
    assert view.gaps and not ports(view)
    assert view.select(Selector(0, 'draw-a-card', line=2))


def test_an_activation_cannot_omit_its_price():
    with pytest.raises(ValidationError, match='cost'):
        packet(dict(ACT, effects=[DRAW]))


@pytest.mark.parametrize(
    ('text', 'action'),
    [
        ('{2}: Draw a card.', PAID),
        ('Whenever you activate an exhaust ability, draw a card.', dict(TRIGGER, triggers=[trigger(EXHAUST)])),
    ],
)
def test_an_authored_exhaust_result_still_needs_its_own_paid_header(text, action):
    view = read(text, dict(action, effects=[MARKER, DRAW]))
    assert view.gaps and not ports(view)
    assert view.select(Selector(0, 'draw-a-card'))


def test_an_unrelated_gap_cannot_block_exhaust_or_borrow_its_price():
    view = read('{3}: Draw a card.\nExhaust — {2}: Draw a card.', PAID, dict(PAID, line=2))
    (gap,) = view.gaps
    assert gap.lines == (1,)
    assert ports(view) == ports(view, 'ability-activated')
    assert [line for line, *_ in ports(view)] == [2]


def test_a_granted_exhaust_activation_does_not_belong_to_the_grantor():
    clause = 'Exhaust — {2}: Draw a card.'
    view = read(f'Artifacts you control have "{clause}"', dict(PAID, source_clause=clause))
    assert not ports(view)


def test_a_different_ability_cannot_stand_in_for_this_activation():
    other = {'kind': 'ability', 'fragment': '', 'guards': [], 'controller': 'you'}
    view = read('Exhaust — {2}: Draw a card.', dict(PAID, effects=[dict(MARKER, subject=other), DRAW]))
    assert view.gaps and not ports(view)
    assert view.select(Selector(0, 'draw-a-card'))


@pytest.mark.parametrize('reverse', [False, True])
def test_conflicting_exhaust_conditions_cannot_be_resolved_by_result_order(reverse):
    markers = [MARKER, dict(MARKER, conditions=['Only if you control an artifact.'])]
    if reverse:
        markers.reverse()
    view = read('Exhaust — {2}: Draw a card.', dict(PAID, effects=[*markers, DRAW]))
    assert view.gaps and not ports(view)
    assert view.select(Selector(0, 'draw-a-card'))
