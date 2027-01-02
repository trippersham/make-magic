"""Proposed groups run against actual typed graph declarations, without subset search."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, evaluate_participants
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import record


def built(monkeypatch, slot=None, *, slots=None, effects=None, mana_cost=''):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    selected = slots or [slot or named()]
    effects = effects or [dict(RESULT, event='untap', subject=ref(selected[0]['id']))]
    source = card('Choice', 'Instant', 'Choose creatures. Untap them.', mana_cost=mana_cost)
    bodies = [card('First', 'Creature — Dwarf'), card('Second', 'Creature — Dwarf'), card('Third', 'Creature')]
    docs = [packet(dict(SPELL, targets=selected, effects=effects)), packet(), packet(), packet()]
    cards = [source, *bodies]
    records = {c['oracle_id']: record(c, d) for c, d in zip(cards, docs, strict=True)}
    deck = compile_graph(cards, records, set(load_assets().events))
    edges = deck.select(Selector(0, 'untap'))
    assert edges, deck.gaps
    return deck, edges[0]


A = Member('a', 'object', 1, controller='p1', owner='p1', zone='battlefield')
B = Member('b', 'object', 2, controller='p1', owner='p2', zone='battlefield')
C = Member('c', 'object', 3, controller='p2', owner='p2', zone='battlefield')


@pytest.mark.parametrize(
    ('count', 'members', 'scalars', 'expected'),
    [
        ({'kind': 'any'}, (A, B, C), {}, True),
        ({'kind': 'any'}, (), {}, True),
        (
            {'kind': 'exact', 'amount': {'from': 'action', 'property': 'effective_x'}},
            (A,),
            {('announcement', 'X'): 2},
            False,
        ),
        (
            {'kind': 'exact', 'amount': {'from': 'action', 'property': 'effective_x'}},
            (A, B),
            {('announcement', 'X'): 2},
            True,
        ),
        ({'kind': 'exact', 'amount': {'from': 'action', 'property': 'effective_x'}}, (A,), {}, None),
        (
            {'kind': 'up-to', 'amount': {'from': 'action', 'property': 'effective_x'}},
            (A, B),
            {('announcement', 'X'): 1},
            False,
        ),
        ({'kind': 'up-to', 'amount': 2}, (A, B), {}, True),
        ({'kind': 'range', 'minimum': 1, 'maximum': 2}, (), {}, False),
    ],
)
def test_counts_use_exact_suppliers_without_invented_maxima(monkeypatch, count, members, scalars, expected):
    from pipeline.transforms.strategy.action_values import action_values

    deck, edge = built(monkeypatch, named(count=count), mana_cost='{X}{U}')
    # Legacy scalars and guessed effective values cannot stand in for the selected action.
    x = scalars.get(('announcement', 'X'))
    use = action_values(deck, edge, identity='one', actor='p1', chosen_x=x)
    if x is not None:
        loose = {**scalars, ('action', 'effective_x'): x}
        assert evaluate_participants(deck, edge, {'chosen': members}, scalars=loose).possible is None
    result = evaluate_participants(deck, edge, {'chosen': members}, context=use.context())
    assert result.possible is expected


def test_grouping_uses_distinct_actual_controllers(monkeypatch):
    deck, edge = built(monkeypatch, named(count={'kind': 'up-to', 'amount': 1}, group_by='controller', targeting=True))
    assert evaluate_participants(deck, edge, {'chosen': (A, C)}).possible is True
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}).possible is False
    assert evaluate_participants(deck, edge, {'chosen': (A, replace(C, controller=None))}).possible is None
    assert evaluate_participants(deck, edge, {'chosen': (A, A)}).possible is False


def test_owner_group_is_independent_of_controller(monkeypatch):
    deck, edge = built(monkeypatch, named(count={'kind': 'up-to', 'amount': 1}, group_by='owner'))
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}).possible is True
    assert evaluate_participants(deck, edge, {'chosen': (B, C)}).possible is False


@pytest.mark.parametrize(
    ('kind', 'members', 'pool', 'expected'),
    [
        ('if-possible', (), CandidatePool((), complete=True), True),
        ('if-possible', (), CandidatePool((), complete=False), None),
        ('if-possible', (), CandidatePool((A,), complete=True), False),
        ('if-possible', (A,), None, True),
        ('each', (A,), CandidatePool((A, B), complete=True), False),
        ('each', (A, B), CandidatePool((A, B), complete=True), True),
        ('each', (A, B), CandidatePool((A, B), complete=False), None),
    ],
)
def test_empty_complete_and_unknown_pools_differ(monkeypatch, kind, members, pool, expected):
    count = {'kind': kind, 'amount': 1} if kind == 'if-possible' else {'kind': kind}
    deck, edge = built(monkeypatch, named(count=count))
    pools = {'chosen': pool} if pool is not None else None
    assert evaluate_participants(deck, edge, {'chosen': members}, pools=pools).possible is expected


def test_shared_choice_rejects_split_and_survives_empty_dependent_group(monkeypatch):
    recipient = named(
        'recipient',
        count={'kind': 'if-possible', 'amount': 1},
        eligible=dict(OBJ, zone='battlefield', fragment='t:dwarf'),
    )
    gear = named('gear', count={'kind': 'any'})
    effects = [
        dict(RESULT, event='untap', subject=ref('recipient')),
        dict(RESULT, event='untap', subject=ref('recipient')),
    ]
    deck, edge = built(monkeypatch, slots=[recipient, gear], effects=effects)
    selected = {'recipient': (A,), 'gear': ()}
    assert (
        evaluate_participants(deck, edge, selected, uses={(0, 'subject'): ('a',), (1, 'subject'): ('a',)}).possible
        is True
    )
    assert (
        evaluate_participants(deck, edge, selected, uses={(0, 'subject'): ('a',), (1, 'subject'): ('b',)}).possible
        is False
    )
    assert evaluate_participants(deck, edge, {'recipient': (), 'gear': ()}).possible is None
    assert not deck.select(Selector(0, 'became-target'))


def test_graph_membership_eligibility_and_unknowns_do_not_erase_known_positives(monkeypatch):
    slots = [named('first'), named('second')]
    deck, edge = built(monkeypatch, slots=slots)
    result = evaluate_participants(deck, edge, {'first': (A,)})
    assert result.possible is None and result.participants['first'] is True and result.participants['second'] is None
    with pytest.raises(ValueError, match='graph'):
        evaluate_participants(deck, replace(edge, position=99), {'first': (A,)})
    with pytest.raises(ValueError, match='declaration'):
        evaluate_participants(deck, edge, {'unknown': (A,)})
    assert evaluate_participants(deck, edge, {'first': (replace(A, position=0),), 'second': (B,)}).possible is False
    assert evaluate_participants(deck, edge, {'first': (replace(A, position=None),), 'second': (B,)}).possible is None


def test_typed_sum_budget_uses_named_supplier_and_unknown_member_value(monkeypatch):
    count = {
        'kind': 'total-mana-value',
        'maximum': {'from': 'announcement', 'property': 'limit'},
        'snapshot': 'objects',
    }
    deck, edge = built(monkeypatch, named(count=count))
    cards = tuple(dict(c, cmc=value) for c, value in zip(deck._cards, (0, 1, 2, 4), strict=True))
    deck = replace(deck, _cards=cards)
    assert (
        evaluate_participants(deck, edge, {'chosen': (A, B)}, scalars={('announcement', 'limit'): 3}).possible is True
    )
    assert (
        evaluate_participants(deck, edge, {'chosen': (B, C)}, scalars={('announcement', 'limit'): 5}).possible is False
    )
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}).possible is None
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}, scalars={('payment', 'limit'): 3}).possible is None
    unknown = replace(
        deck, _cards=tuple({k: v for k, v in c.items() if k != 'cmc'} if i == 2 else c for i, c in enumerate(cards))
    )
    assert (
        evaluate_participants(unknown, edge, {'chosen': (A, B)}, scalars={('announcement', 'limit'): 3}).possible
        is None
    )


def test_budget_resolution_never_uses_printed_mana_value(monkeypatch):
    count = {'kind': 'total-mana-value', 'maximum': 3, 'snapshot': 'resolution'}
    deck, edge = built(monkeypatch, named(count=count))
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}).possible is None
    a, b = replace(A, resolution={'cmc': 1}), replace(B, resolution={'cmc': 2})
    assert evaluate_participants(deck, edge, {'chosen': (a, b)}).possible is True
    assert evaluate_participants(deck, edge, {'chosen': (a, replace(b, resolution={'cmc': 4}))}).possible is False


def test_count_of_additions_stays_bound_to_announced_cast(monkeypatch):
    count = {'kind': 'exact', 'amount': {'from': 'payment', 'property': 'action', 'plus': 1}}
    deck, edge = built(monkeypatch, named(count=count, targeting=True))
    assert evaluate_participants(deck, edge, {'chosen': (A, B)}, scalars={('payment', 'action'): 1}).possible is True
    assert (
        evaluate_participants(deck, edge, {'chosen': (A, B, C)}, scalars={('payment', 'action'): 1}).possible is False
    )
    assert (
        evaluate_participants(deck, edge, {'chosen': (A, B)}, scalars={('announcement', 'action'): 1}).possible is None
    )


def test_assignment_is_exposed_by_real_compiled_graph(monkeypatch):
    deck, edge = built(monkeypatch, named(count={'kind': 'any'}))
    direct = evaluate_participants(deck, edge, {'chosen': (A, B)})
    assert deck.participants(edge, {'chosen': (A, B)}) == direct
    assert direct.possible is True


def test_numeric_count_cannot_use_a_participant_or_wrong_scope(monkeypatch):
    from pipeline.transforms.strategy.ability_compiler import compile_abilities

    for bound in ({'from': 'result', 'property': 'first'}, {'from': 'payment', 'property': 'missing'}):
        first = named('first')
        second = named('second', count={'kind': 'exact', 'amount': bound})
        doc = packet(dict(SPELL, targets=[first, second], effects=[dict(RESULT, event='untap', subject=ref('second'))]))
        raw = compile_abilities(doc, ['Choose creatures. Untap them.'], source_name='Choice')
        assert raw.diagnostics
        assert not any(b.output and b.output.event == 'untap' for b in raw.compile().branches)


def test_mixed_group_preserves_combined_count_and_each_result_alternative(monkeypatch):
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    slot = named(
        count={'kind': 'exact', 'amount': 2},
        targeting=True,
        eligible={
            'one_of': {
                'player': {'kind': 'player', 'player': 'either', 'guards': []},
                'permanent': dict(OBJ, zone='battlefield', fragment='t:creature'),
            }
        },
    )
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('chosen'), amount=1)
    graph = deck(
        (
            card('Mixed', 'Instant', 'Mixed deals 1 damage to any target.'),
            packet(dict(SPELL, targets=[slot], effects=[hit])),
        ),
        (card('Body', 'Creature'), packet()),
    )
    edges = graph.select(Selector(0, 'damage-dealt'))
    object_edge = next(e for e in edges if e.output and e.output.subject == 'deck')
    player_edge = next(e for e in edges if e.output and e.output.subject == 'player')
    assignment = {'chosen': (A, Member('p1', 'player'))}
    assert graph.participants(object_edge, assignment, uses={(0, 'recipient'): ('a',)}).possible is True
    assert graph.participants(player_edge, assignment, uses={(0, 'recipient'): ('p1',)}).possible is True
    assert graph.participants(object_edge, assignment, uses={(0, 'recipient'): ('p1',)}).possible is False
    players = {'chosen': (Member('p1', 'player'), Member('p2', 'player'))}
    assert graph.participants(object_edge, players, uses={(0, 'recipient'): ()}).possible is False


def test_object_selector_cannot_observe_a_player_only_assignment(monkeypatch):
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    slot = named(
        targeting=True,
        eligible={
            'one_of': {
                'player': {'kind': 'player', 'player': 'either', 'guards': []},
                'permanent': dict(OBJ, zone='battlefield', fragment='t:creature'),
            }
        },
    )
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('chosen'), amount=1)
    graph = deck(
        (
            card('Mixed', 'Instant', 'Mixed deals 1 damage to any target.'),
            packet(dict(SPELL, targets=[slot], effects=[hit])),
        ),
        (card('Body', 'Creature'), packet()),
    )
    (selector,) = graph.select(Selector(0, 'became-target'))
    assert graph.participants(selector, {'chosen': (Member('p1', 'player'),)}).possible is False
    assert graph.participants(selector, {'chosen': (A,)}).possible is True


def test_controller_reference_reads_exact_attacked_player(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER, trigger
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    slot = named(
        targeting=True,
        eligible=dict(OBJ, zone='battlefield', fragment='t:creature', controller=ref('trigger', 'destination')),
    )
    doc = packet(
        dict(
            TRIGGER,
            targets=[slot],
            triggers=[trigger('creature-attacks', subject='self')],
            effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
        )
    )
    graph = deck(
        (
            card(
                'Attacker',
                'Creature',
                'Whenever this creature attacks, untap target creature defending player controls.',
            ),
            doc,
        ),
        (card('Body', 'Creature'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'untap'))
    context = PredicateContext(
        {}, {}, trigger=PredicateContext({'attack_target': 'p1', 'attack_target_kind': 'player'}, {})
    )
    assert graph.participants(edge, {'chosen': (A,)}, context=context).possible is True
    assert graph.participants(edge, {'chosen': (replace(A, controller='p2'),)}, context=context).possible is False
    assert graph.participants(edge, {'chosen': (A,)}).possible is None


def test_controller_from_named_player_binds_identity_not_just_side(monkeypatch):
    player = named('opponents', eligible={'kind': 'player', 'player': 'opponent', 'guards': []}, count={'kind': 'any'})
    body = named(
        eligible=dict(OBJ, zone='battlefield', controller=ref('opponents'), fragment='t:creature'),
        group_by='controller',
    )
    graph, edge = built(monkeypatch, slots=[player, body], effects=[dict(RESULT, event='untap', subject=ref('chosen'))])
    assert edge.output
    assert any(
        g.selection == 'opponents' and g.condition == 'event.object_controller == event.selected_controller'
        for g in edge.output.guards
    )

    def test(players, *objects):
        assignments = {'opponents': tuple(Member(p, 'player') for p in players), 'chosen': objects}
        return graph.participants(edge, assignments, actor='p0').possible

    assert test(['p1'], A) is True
    assert test(['p1'], C) is False
    assert test(['p1', 'p2'], A, C) is True
    assert test(['p1', 'p2'], A, B) is False
    assert test(['p1', 'p2'], A) is False
    assert test(['p1'], replace(A, controller=None)) is None
    assert test([], A) is False
    assert test([]) is True
    assert graph.participants(edge, {'chosen': (A,)}, actor='p0').possible is None


@pytest.mark.parametrize('problem', ['forward', 'not_player', 'wrong_role', 'missing'])
def test_invalid_named_controller_cannot_supply_a_result(monkeypatch, problem):
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    who = (
        named('who', eligible={'kind': 'player', 'player': 'either', 'guards': []})
        if problem != 'not_player'
        else named('who')
    )
    owner = ref('absent' if problem == 'missing' else 'who', 'destination' if problem == 'wrong_role' else None)
    obj = named(eligible=dict(OBJ, zone='battlefield', controller=owner, fragment='t:creature'))
    doc = packet(
        dict(
            SPELL,
            targets=[obj, who] if problem == 'forward' else [who, obj],
            effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
        )
    )
    view = deck((card('Choice', 'Instant', 'Choose a player. Untap a creature they control.'), doc))
    assert view.gaps and not view.select(Selector(0, 'untap'))


def test_partial_identities_retain_known_cardinality_and_result_kind(monkeypatch):
    graph, edge = built(monkeypatch, named(count={'kind': 'each'}))
    unknown = replace(A, identity=None)

    def assign(group, pool):
        return graph.participants(
            edge, {'chosen': group}, pools={'chosen': CandidatePool(pool, complete=True)}
        ).possible

    assert assign((unknown,), (A, B)) is False
    assert assign((unknown,), ()) is False
    assert assign((unknown,), (A,)) is None
    assert assign((), ()) is True
    graph, edge = built(monkeypatch, named())
    assert graph.participants(edge, {'chosen': (unknown,)}, uses={(0, 'subject'): ('a',)}).possible is None


@pytest.mark.parametrize('limit', [2**53, 2**1024])
def test_budget_never_rounds_or_overflows_before_comparison(monkeypatch, limit):
    slot = named(count={'kind': 'total-mana-value', 'maximum': limit, 'snapshot': 'resolution'})
    graph, edge = built(monkeypatch, slot)
    a = replace(A, resolution={'cmc': limit})
    b = replace(B, resolution={'cmc': 1.0})
    assert graph.participants(edge, {'chosen': (a, b)}).possible is False
    assert graph.participants(edge, {'chosen': (a, replace(b, resolution={'cmc': 0.0}))}).possible is True


def test_result_subset_cannot_double_one_occurrence_even_with_an_unused_member(monkeypatch):
    deck, edge = built(monkeypatch, named(count={'kind': 'exact', 'amount': 2}))

    def result(*ids):
        return deck.participants(edge, {'chosen': (A, B)}, uses={(0, 'subject'): ids}).possible

    assert result('a', 'b') is True
    assert result('b') is True
    assert result('b', 'b') is False
    assert result('b', 'a') is True


def test_if_possible_counts_distinct_known_choices_in_a_partial_pool(monkeypatch):
    graph, edge = built(monkeypatch, named(count={'kind': 'if-possible', 'amount': 2}))

    def check(*candidates):
        pools = {'chosen': CandidatePool(candidates)}
        return graph.participants(edge, {'chosen': (A,)}, pools=pools).possible

    assert check(A) is None
    assert check(replace(B, identity=None)) is None
    assert check(B) is False
