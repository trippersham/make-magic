"""Ordered library assignments use real typed graph edges and occurrence evidence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_participants import Ref
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def built(top: int | dict = 1, *, owner: str | dict = 'you', name='selected'):
    """Compile printed selection examples without an author backend or stored state."""
    destination = 'battlefield' if isinstance(owner, dict) else 'exile'
    slot = named(
        name,
        count={'kind': 'library', 'owner': owner, 'top': top},
        eligible=dict(OBJ, zone='library', destination=destination, token=False),
    )
    move = dict(RESULT, event='card-exiled', subject=ref(name), result_id='moved')
    if owner == 'each-player':
        source = card(
            'Etali, Primal Conqueror',
            'Legendary Creature — Elder Dinosaur',
            'When Etali enters, each player exiles cards from the top of their library '
            'until they exile a nonland card. You may cast any number of spells from among '
            'the nonland cards exiled this way without paying their mana costs.',
        )
        action = dict(
            TRIGGER,
            moves_library=True,
            targets=[slot],
            triggers=[trigger('creature-enters-battlefield', subject='self')],
            effects=[move],
        )
    elif isinstance(owner, dict):
        source = card(
            'Reality Shift',
            'Instant',
            'Exile target creature. Its controller manifests the top card of their library.',
        )
        target = named(
            'target_1',
            targeting=True,
            eligible=dict(OBJ, zone='battlefield', destination='exile', fragment='t:creature'),
        )
        move = dict(RESULT, event='card-manifested', subject=ref(name))
        action = dict(
            SPELL,
            moves_library=True,
            targets=[target, slot],
            effects=[dict(RESULT, event='card-exiled', subject=ref('target_1')), move],
        )
    elif top in (1, 5):
        text = (
            "+1: Exile the top card of your library. If it's red, you may cast it this turn."
            if top == 1
            else '-7: Exile the top five cards of your library. '
            'You may cast red spells from among them this turn. '
            'You get an emblem with "Whenever you cast a red spell, this emblem deals X '
            'damage to any target, where X is the amount of mana spent to cast that spell."'
        )
        source = card('Chandra, Dressed to Kill', 'Legendary Planeswalker — Chandra', text)
        action = dict(
            ACT,
            cost=Cost(loyalty=1 if top == 1 else -7).model_dump(),
            moves_library=True,
            targets=[slot],
            effects=[move],
        )
    else:
        source = card('Three-card selection', 'Sorcery', 'Exile the top three cards of your library.')
        action = dict(SPELL, moves_library=True, targets=[slot], effects=[move])
    graph = deck(
        (source, packet(action)),
        (card('Forest', 'Basic Land — Forest'), packet()),
        (card('Bear', 'Creature — Bear'), packet()),
        (card('Spell', 'Instant'), packet()),
        (card('Relic', 'Artifact'), packet()),
    )
    assert not graph.gaps, graph.gaps
    event = 'card-manifested' if isinstance(owner, dict) else 'card-exiled'
    (edge,) = graph.select(Selector(0, event, origin='library'))
    subject = getattr(edge.printed_result, 'subject', None)
    assert isinstance(subject, Ref) and subject.origin == name
    return graph, edge


def row(identity, rank, *, owner='p0', position: int | None = 2, **fields):
    return Member(
        identity,
        'object',
        position=position,
        owner=owner,
        zone='library',
        token=False,
        facts={'library_rank': rank},
        **fields,
    )


def assign(graph, edge, members, *, pool=None, **kwargs):
    pools = {'selected': pool} if pool is not None else None
    return graph.participants(edge, {'selected': members}, actor='p0', pools=pools, **kwargs)


@pytest.mark.parametrize('amount', [1, 5, 3])
def test_numeric_prefix_from_printed_ability_and_held_out_count(amount):
    graph, edge = built(amount)
    members = tuple(row(f'copy-{i}', i) for i in range(1, amount + 1))
    result = assign(graph, edge, members)
    assert result.possible is True
    assert result.participants['selected'] is True
    assert not graph.select(Selector(0, 'became-target'))
    assert assign(graph, edge, (*members, row('extra', amount + 1))).possible is False


@pytest.mark.parametrize(
    ('problem', 'expected'),
    [
        ('wrong-owner', False),
        ('wrong-zone', False),
        ('token', False),
        ('rank-gap', False),
        ('reversed', False),
        ('same-occurrence', False),
        ('missing-rank', None),
        ('missing-owner', None),
        ('missing-identity', None),
    ],
)
def test_numeric_prefix_rejects_conflicts_and_keeps_missing_evidence_unknown(problem, expected):
    graph, edge = built(5)
    members = [row(f'card-{i}', i) for i in range(1, 6)]
    changes = {
        'wrong-owner': {'owner': 'p1'},
        'wrong-zone': {'zone': 'hand'},
        'token': {'token': True},
        'rank-gap': {'facts': {'library_rank': 6}},
        'same-occurrence': {'identity': 'card-1'},
        'missing-rank': {'facts': {}},
        'missing-owner': {'owner': None},
        'missing-identity': {'identity': None},
    }
    if problem == 'reversed':
        members.reverse()
    else:
        members[-1] = replace(members[-1], **changes[problem])
    assert assign(graph, edge, tuple(members)).possible is expected


@pytest.mark.parametrize('size', [0, 2])
def test_short_numeric_prefix_needs_explicit_exhaustion(size):
    graph, edge = built(5)
    members = tuple(row(f'card-{i}', i) for i in range(1, size + 1))
    assert assign(graph, edge, members).possible is None
    assert assign(graph, edge, members, pool=CandidatePool(members, complete=False)).possible is None
    assert assign(graph, edge, members, pool=CandidatePool(members, complete=True)).possible is True


def test_complete_pool_cannot_hide_an_unselected_library_card():
    graph, edge = built(5)
    first, second = row('first', 1), row('second', 2)
    pool = CandidatePool((first, second), complete=True)
    assert assign(graph, edge, (first,), pool=pool).possible is False


def etali_members():
    return (
        row('my-land', 1, position=1),
        row('my-hit', 2),
        row('their-hit', 1, owner='p1', position=3),
        row('third-land', 1, owner='p2', position=1),
        row('third-hit', 2, owner='p2', position=4),
    )


def test_each_player_stops_at_first_nonland_inclusive_with_several_opponents():
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = (*etali_members(), row('fourth-hit', 1, owner='p3'))
    pool = CandidatePool((), groups=('p0', 'p1', 'p2', 'p3'))
    result = assign(graph, edge, members, pool=pool)
    assert result.possible is True
    assert result.library_groups['selected'] == dict.fromkeys(pool.groups, True)
    assert assign(graph, edge, members).possible is None


@pytest.mark.parametrize('problem', ['past-hit', 'skipped-land', 'early-stop', 'outside-roster', 'wrong-order'])
def test_through_first_checks_each_partition_and_explicit_roster(problem):
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = list(etali_members())
    if problem == 'past-hit':
        members.insert(2, row('past', 3))
    elif problem == 'skipped-land':
        members.pop(0)
    elif problem == 'early-stop':
        members.pop(1)
    elif problem == 'outside-roster':
        members.append(row('outside', 1, owner='p4'))
    else:
        members[:2] = reversed(members[:2])
    expected = None if problem == 'early-stop' else False
    pool = CandidatePool((), groups=('p0', 'p1', 'p2'))
    assert assign(graph, edge, tuple(members), pool=pool).possible is expected


def test_each_player_preserves_known_groups_when_another_library_is_unknown():
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = tuple(m for m in etali_members() if m.owner != 'p1')
    pool = CandidatePool((), groups=('p0', 'p1', 'p2'))
    result = assign(graph, edge, members, pool=pool)
    assert result.possible is None
    assert result.library_groups['selected'] == {'p0': True, 'p1': None, 'p2': True}


@pytest.mark.parametrize('complete', [False, True])
def test_through_first_can_exhaust_a_library_without_a_nonland(complete):
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    land = row('last-land', 1, position=1)
    members = (land, row('their-hit', 1, owner='p1'))
    pool = CandidatePool(members, complete=complete, groups=('p0', 'p1'))
    result = assign(graph, edge, members, pool=pool)
    assert result.possible is (True if complete else None)
    assert result.library_groups['selected'] == {'p0': True if complete else None, 'p1': True}


@pytest.mark.parametrize('complete', [False, True])
def test_each_player_empty_library_is_known_only_with_complete_evidence(complete):
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = (row('my-hit', 1),)
    pool = CandidatePool(members, complete=complete, groups=('p0', 'p1'))
    result = assign(graph, edge, members, pool=pool)
    assert result.possible is (True if complete else None)
    assert result.library_groups['selected'] == {'p0': True, 'p1': True if complete else None}


def test_through_predicate_uses_the_selected_card_facts():
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    unknown = row('unknown', 1, position=None)
    pool = CandidatePool((), groups=('p0',))
    assert assign(graph, edge, (unknown,), pool=pool).possible is None
    supplied = replace(unknown, resolution={'type_line': 'Creature — Bear'})
    assert assign(graph, edge, (supplied,), pool=pool).possible is True


@pytest.mark.parametrize(
    ('owner', 'controller', 'expected'),
    [('p2', 'p2', True), ('p0', 'p2', False), ('p3', 'p2', False), ('p2', None, None)],
)
def test_reality_shift_uses_prior_controller_without_an_exile_success_fact(owner, controller, expected):
    graph, edge = built(owner=ref('target_1', via='controller-before-move'))
    target = Member('stolen-bear', 'object', 2, owner='p0', controller=controller, zone='battlefield')
    assignments = {'target_1': (target,), 'selected': (row('manifested', 1, owner=owner),)}
    assert graph.participants(edge, assignments, actor='p0').possible is expected
    assert graph.participants(edge, {'selected': assignments['selected']}, actor='p0').possible is None


def test_result_use_preserves_occurrences_even_when_printed_positions_are_equal():
    graph, edge = built(5)
    members = tuple(row(f'copy-{i}', i, position=2) for i in range(1, 6))
    assert assign(graph, edge, members, uses={(0, 'subject'): ('copy-1', 'copy-5')}).possible is True
    assert assign(graph, edge, members, uses={(0, 'subject'): ('foreign-copy',)}).possible is False
    assert assign(graph, edge, members, uses={(0, 'subject'): ('copy-1', 'copy-1')}).possible is False


def test_renaming_the_selection_keeps_the_same_occurrence_binding():
    graph, edge = built(name='prefix')
    member = row('stable-copy', 1)
    result = graph.participants(edge, {'prefix': (member,)}, actor='p0', uses={(0, 'subject'): ('stable-copy',)})
    assert result.possible is True


@pytest.mark.parametrize('rank', [0, -1, True, 1.0, '1'])
def test_explicit_invalid_rank_cannot_supply_the_top_card(rank):
    graph, edge = built()
    assert assign(graph, edge, (row('bad-rank', rank),)).possible is False


def test_each_player_reports_true_false_and_unknown_partitions_together():
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = tuple(m for m in etali_members() if m.owner != 'p1')
    members = (*members, row('past-third-hit', 3, owner='p2'))
    pool = CandidatePool((), groups=('p0', 'p1', 'p2'))
    result = assign(graph, edge, members, pool=pool)
    assert result.possible is False
    assert result.library_groups['selected'] == {'p0': True, 'p1': None, 'p2': False}


def test_unknown_preceding_card_cannot_prove_the_first_nonland():
    graph, edge = built({'through': '-t:land'}, owner='each-player')
    members = (row('unknown-first', 1, position=None), row('known-hit', 2))
    pool = CandidatePool((), groups=('p0',))
    assert assign(graph, edge, members, pool=pool).possible is None
    first_is_land = replace(members[0], resolution={'type_line': 'Land'})
    assert assign(graph, edge, (first_is_land, members[1]), pool=pool).possible is True
    first_is_nonland = replace(members[0], resolution={'type_line': 'Creature'})
    assert assign(graph, edge, (first_is_nonland, members[1]), pool=pool).possible is False


def test_candidate_pool_cannot_replace_an_occurrence_at_the_same_rank():
    graph, edge = built()
    selected = row('selected-copy', 1)
    pool = CandidatePool((row('different-copy', 1),))
    assert assign(graph, edge, (selected,), pool=pool).possible is False


@pytest.mark.parametrize('complete', [False, True])
def test_single_library_ignores_only_unselected_foreign_rows(complete):
    graph, edge = built(3)
    prefix = tuple(row(str(i), i) for i in range(1, 4))
    foreign = row('other', 1, owner='p1')
    pool = CandidatePool((*prefix, foreign) if complete else (foreign,), complete=complete)
    assert assign(graph, edge, (foreign, *prefix[1:]), pool=pool).possible is False
    result = assign(graph, edge, prefix, pool=pool)
    assert result.possible is True
    assert result.library_groups['selected'] == {'p0': True}


def test_library_prefix_cannot_reuse_its_battlefield_supplier():
    graph, edge = built(owner=ref('target_1', via='controller-before-move'))
    target = Member('bear', 'object', 2, owner='p0', controller='p2', zone='battlefield')

    def check(identity):
        assignments = {'target_1': (target,), 'selected': (row(identity, 1, owner='p2'),)}
        return graph.participants(edge, assignments, actor='p0').possible

    assert check('other-bear') is True
    assert check(None) is None
    assert check('bear') is False


@pytest.mark.parametrize('complete', [False, True])
def test_controller_before_move_must_agree_for_the_same_target(complete):
    graph, edge = built(owner=ref('target_1', via='controller-before-move'))
    target = Member('bear', 'object', 2, owner='p0', controller='p2', zone='battlefield')
    other = replace(target, identity='other-bear', controller='p1')
    pools = {'target_1': CandidatePool((target, other), complete=complete)}

    def check(controller):
        chosen = replace(target, controller=controller)
        assignments = {'target_1': (chosen,), 'selected': (row('top', 1, owner=controller or 'p2'),)}
        return graph.participants(edge, assignments, actor='p0', pools=pools).possible

    assert check('p2') is True
    assert check(None) is None
    assert check('p1') is False
