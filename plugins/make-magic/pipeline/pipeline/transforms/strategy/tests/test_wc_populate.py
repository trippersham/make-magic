"""A resolution choice identifies the original token, separate from the new copy."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_events import TokenResult
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    MAKE,
    SPELL,
    SPIRIT,
    TOKEN,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_derivation import Candidate, selection_result
from pipeline.transforms.strategy.token_rules import Cost

LINES = ['{2}, {T}: Choose one —', '• Populate.', '• Draw a card.']
SOURCE = card('Garden', 'Artifact', '\n'.join(LINES))
PRICE = Cost(mana='{2}', tap=True)
ELIGIBLE = dict(TOKEN, zone='battlefield', controller='you', snapshot='resolution', fragment='t:creature')
CHOICE = named('seed', eligible=ELIGIBLE, count={'kind': 'if-possible', 'amount': 1}, mode='grow')
COPY = dict(
    MAKE, subject=ref('seed'), rule='populate', definition=None, result_id=None, quantity=1, line=2, mode='grow'
)
GUARD = guard('resolution', 'event.object != event.source')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def document(slot=CHOICE, effect=COPY):
    modes = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'grow', 'line': 2, 'cost': None}, {'id': 'draw', 'line': 3, 'cost': None}],
    }
    return packet(
        dict(
            ACT,
            cost=PRICE.model_dump(),
            choices=modes,
            targets=[slot] if slot else [],
            effects=[effect, dict(DRAW, mode='draw', line=3)],
        )
    )


def supplier(name, controller='you'):
    make = dict(MAKE, subject=dict(TOKEN, controller=controller))
    text = 'Create two Spirits.' if controller == 'you' else 'An opponent creates two Spirits.'
    return card(name, 'Sorcery', text), packet(
        dict(SPELL, effects=[make]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]
    )


@pytest.mark.parametrize(
    'slot,effect',
    [
        (None, dict(COPY, subject=TOKEN)),
        (CHOICE, COPY),
        (dict(CHOICE, count={'kind': 'exact', 'amount': 1}), dict(COPY, subject=ref('seed', 'subject'))),
    ],
)
def test_only_the_chosen_mode_copies_an_eligible_token(slot, effect):
    food = dict(MAKE, result_id=None, definition=None, rule='food', quantity=1)
    graph = deck(
        (SOURCE, document(slot, effect)),
        supplier('One'),
        supplier('Two'),
        supplier('Foreign', 'opponent'),
        (card('Meal', 'Sorcery', 'Create a Food token.'), packet(dict(SPELL, effects=[food]))),
    )
    assert not graph.gaps
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    (draw,) = graph.select(Selector(0, 'draw-a-card', mode='draw'))
    assert not graph.select(Selector(0, 'became-target'))
    copies = graph.select(Selector(0, 'token-created'))
    sources = {t.maker for t in graph.tokens if t.maker[0] in (1, 2)}
    assert len(copies) == len(sources) == 2
    assert {e.template for e in copies} == sources
    for edge in copies:
        token = next(t for t in graph.tokens if t.maker == edge.key)
        assert token.original == edge.template and token.original != token.maker
        assert edge.line == 2 and edge.mode == 'grow' and edge.targets is False
        assert edge.cost == PRICE and edge.payment_id == tap.payment_id == draw.payment_id
        assert edge.output and token.actor == edge.output.actor == 'you' and edge.quantity == token.quantity == 1
        assert isinstance(edge.printed_result, TokenResult)
        assert edge.printed_result.subject.model_dump() == effect['subject']
        chosen = Candidate(token.subject(), 'you', True, edge.template)
        assert selection_result(edge, [chosen], paid=True, mode='grow') is True
        assert selection_result(edge, [chosen], paid=False, mode='grow') is False
        assert selection_result(edge, [chosen], paid=True, mode='draw') is False
        for wrong in [replace(chosen, maker=edge.key), replace(chosen, actor='opponent'), replace(chosen, token=False)]:
            assert selection_result(edge, [wrong], paid=True, mode='grow') is False


@pytest.mark.parametrize(
    'change',
    [
        {'token': False},
        {'token': None},
        {'controller': 'opponent'},
        {'controller': 'either'},
        {'controller': None},
        {'fragment': 't:creature t:spirit'},
        {'fragment': ''},
        {'zone': 'graveyard'},
        {'destination': 'hand'},
        {'snapshot': 'objects'},
        {'guards': [GUARD]},
    ],
)
def test_the_rule_cannot_erase_or_invent_an_eligibility_test(change):
    rejected(dict(CHOICE, eligible=ELIGIBLE | change), COPY)


@pytest.mark.parametrize(
    'slot,effect',
    [
        ({'targeting': True}, {}),
        ({'distinct_from': ['self']}, {}),
        ({'group_by': 'controller'}, {}),
        ({'mode': 'draw'}, {}),
        ({'mode': None}, {}),
        ({'count': {'kind': 'up-to', 'amount': 1}}, {}),
        ({'count': {'kind': 'range', 'minimum': 0, 'maximum': 1}}, {}),
        ({'count': {'kind': 'each'}}, {}),
        ({'count': {'kind': 'if-possible', 'amount': 2}}, {}),
        ({'eligible': {'kind': 'player', 'player': 'you', 'guards': []}}, {}),
        ({'eligible': {'one_of': [ELIGIBLE, dict(ELIGIBLE, fragment='t:artifact')]}}, {}),
        ({}, {'subject': ref('missing')}),
        ({}, {'subject': ref('self')}),
        ({}, {'subject': ref('seed', 'source')}),
        ({}, {'subject': ref('seed', via='equipped')}),
        ({}, {'guards': [GUARD]}),
        ({}, {'tapped': True}),
        ({}, {'result_id': 'extra'}),
        ({}, {'quantity': 2}),
        ({}, {'definition': 'other'}),
    ],
)
def test_a_different_choice_or_result_must_leave_a_gap(slot, effect):
    rejected(CHOICE | slot, COPY | effect)


def rejected(slot, effect):
    result = compile_card(document(slot, effect), LINES, SOURCE, 0)
    assert 2 in result.gaps and result.diagnostics
    assert not any(edge.rule == 'populate' for edge in result.abilities)
    assert any(edge.mode == 'draw' and edge.output and edge.output.event == 'draw-a-card' for edge in result.abilities)


def test_participant_and_pending_copy_share_the_very_same_template():
    listener = watcher('token-created', guards=[guard('objects', 'event.object_controller == "you"')])
    graph = deck((SOURCE, document()), supplier('One'), supplier('Two'), listener)
    first, second = graph.select(Selector(0, 'token-created'))
    (heard,) = graph.select(Selector(3, trigger='token-created'))
    (choice,) = [edge for edge in graph.select(Selector(0, mode='grow')) if not edge.output]
    original = f'token:{first.template}'
    other = f'token:{second.template}'
    spirit = {'type_line': 'Creature — Spirit'}
    member = Member(original, 'object', controller='A', zone='battlefield', token=True, resolution=spirit)
    assignments = {'seed': (member,)}
    empty = {'seed': CandidatePool((), complete=True)}
    assert graph.participants(choice, {'seed': ()}, pools=empty).possible is True
    assert graph.participants(first, assignments, actor='A', uses={(0, 'subject'): (original,)}).possible is True
    assert graph.participants(first, assignments, actor='A', uses={(0, 'subject'): (other,)}).possible is False
    assert graph.participants(second, assignments, actor='A').possible is False
    assert graph.participants(first, {'seed': ()}, pools=empty).possible is False

    evidence = ParticipantEvidence(first, assignments, {}, 'A')
    facts = {'actor': 'you', 'object_controller': 'A', 'token': True, 'object': 'new', 'original': original}
    pending = Observation('token-created', facts, {'new': spirit}, participants=evidence)

    def check(expected, **patch):
        proposal = replace(pending, **patch)
        outcome = graph.replace_pending(first, proposal, ())
        assert outcome.permitted is expected
        assert graph.matches_outcome(heard, outcome) is expected

    check(True)
    for change in [
        {'identity': other},
        {'controller': 'B'},
        {'token': False},
        {'zone': 'graveyard'},
        {'resolution': {'type_line': 'Artifact'}},
    ]:
        check(False, participants=replace(evidence, assignments={'seed': (replace(member, **change),)}))
    for change in [
        {'actor': 'opponent'},
        {'object_controller': 'B'},
        {'original': other},
        {'object': original},
        {'token': False},
    ]:
        check(False, facts=facts | change)
    check(False, resolution={original: {'type_line': 'Land'}})
    check(False, participants=replace(evidence, edge=second))
    check(False, participants=replace(evidence, assignments=assignments | {'foreign': (member,)}))
    check(False, participants=replace(evidence, assignments={'seed': ()}))
    check(None, participants=None)
    for missing in [{'resolution': None}, {'token': None}, {'controller': None}]:
        check(None, participants=replace(evidence, assignments={'seed': (replace(member, **missing),)}))
    check(True)

    outcome = graph.replace_pending(first, pending, ())
    seen = outcome.observed
    assert seen
    for changed in (
        replace(seen, facts=seen.facts | {'original': other}),
        replace(seen, facts=seen.facts | {'token': False}),
        replace(seen, participants=replace(evidence, assignments={'seed': (replace(member, identity=other),)})),
    ):
        assert graph.matches_outcome(heard, replace(outcome, observed=changed)) is False
