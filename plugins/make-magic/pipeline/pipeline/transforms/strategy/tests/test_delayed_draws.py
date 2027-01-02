"""A spell can schedule two draws without successfully countering its legal target."""

from dataclasses import replace
from itertools import product

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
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
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER, GAIN, SHARED, joint

WHEN = "at the beginning of the next turn's upkeep"
LIMIT = {'kind': 'up-to', 'amount': 2}
OFFER = 'may draw up to two cards'
SUBJECT = ref('chosen', via='controller-before-move')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def scheduled(*, effect=None, action=None, target=None, watcher_side='opponent'):
    """Adapt the Postpone case. Use a different fixed count to catch cross-binding."""
    clause = f'Its controller {OFFER} {WHEN}.'
    own = f'You draw three cards {WHEN}.'
    source = card('Stay', 'Instant', f'Counter target spell. {clause}\n{own}')
    selected = {'kind': 'spell', 'controller': 'either', 'fragment': '', 'guards': [], 'zone': 'stack'}
    slot = {
        'id': 'chosen',
        'count': {'kind': 'exact', 'amount': 1},
        'eligible': selected,
        'group_by': None,
        'targeting': True,
        'distinct_from': [],
        'mode': None,
    } | (target or {})
    counter = dict(RESULT, event='spell-countered', subject=ref('chosen'), unrestricted=True, optional=False)
    cast = dict(SPELL, id='parent', targets=[slot], effects=[counter])
    later = dict(
        TRIGGER,
        created_by=ref('parent', 'action'),
        conditions=[WHEN],
        moves_library=True,
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
    )
    offered = dict(DRAW, subject=SUBJECT, conditions=[OFFER], quantity=LIMIT, optional=True) | (effect or {})
    first = dict(later, occurrence=2, source_clause=clause, effects=[offered]) | (action or {})
    fixed = dict(DRAW, subject={'kind': 'player', 'player': 'you', 'guards': []}, quantity=3, optional=False)
    second = dict(later, line=2, source_clause=own, effects=[fixed])
    return deck((source, packet(cast, first, second)), watcher('draw-a-card', subject='player', actor=watcher_side))


def test_delayed_trigger_uses_legal_target_even_if_counter_fails():
    graph = scheduled()
    assert not graph.gaps
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    offer, own = graph.select(Selector(0, 'draw-a-card', trigger='upkeep-begins'))
    assert offer.action_id != own.action_id
    assert offer.optional and own.optional is False and own.quantity == 3
    for edge in (offer, own):
        assert graph.dependency_roles(edge) == {'created-by': (creator,)}
        assert not edge.after and not edge.from_results
    from pipeline.transforms.strategy.delayed_draws import Upkeep

    spell = Member('stack-a', 'spell', controller='opponent', owner='you', zone='stack', facts={'counterable': False})
    proposal = Upkeep(
        creator, turn_offset=1, number=1, resolved=True, target=spell, legal=True, stack_identity='creator'
    )
    assert not [p for p in graph.traverse().paths if p.source is offer]
    for player in ('you', 'opponent'):
        proposed = replace(proposal, target=replace(spell, controller=player))
        draws = graph.delayed_draws(proposed)
        assert [(d.ability, d.player, d.possible) for d in draws] == [(offer, player, True), (own, 'you', True)]
        paths = [p.source for p in graph.traverse(upkeep=proposed).paths if not p.source.position]
        assert paths == ([offer] if player == 'opponent' else [])
    for change in (
        {'turn_offset': 0},
        {'turn_offset': 2},
        {'number': 0},
        {'number': 2},
        {'resolved': False},
        {'legal': False},
        {'target': replace(spell, zone='graveyard')},
        {'target': replace(spell, kind='object')},
    ):
        invalid = replace(proposal, **change)
        assert [d.possible for d in graph.delayed_draws(invalid)] == [False, False]
        assert not [p for p in graph.traverse(upkeep=invalid).paths if not p.source.position]
    for change in ({'turn_offset': None}, {'number': None}, {'resolved': None}, {'legal': None}, {'target': None}):
        assert [d.possible for d in graph.delayed_draws(replace(proposal, **change))] == [None, None]
    missing = replace(proposal, target=replace(spell, controller=None))
    assert [d.possible for d in graph.delayed_draws(missing)] == [None, True]
    with pytest.raises(ValueError):
        graph.delayed_draws(replace(proposal, creator=replace(creator)))


@pytest.mark.parametrize(
    'effect',
    [
        {'subject': ref('other', via='controller-before-move')},
        {'subject': ref('chosen', via='owner')},
        {'subject': ref('chosen', via='controller')},
        {'quantity': 2},
        {'quantity': dict(LIMIT, amount=3)},
        {'optional': False},
        {'quantity': None},
        {'after': [ref('parent', 'action')]},
    ],
)
def test_delayed_unverified_offer_preserves_casters_action(effect):
    graph = scheduled(effect=effect)
    assert graph.gaps
    assert not graph.select(Selector(0, 'draw-a-card', line=1))
    assert graph.select(Selector(0, 'draw-a-card', line=2))


def test_delayed_bounded_draw_distinguishes_zero_from_declining_and_expands_individual_draws():
    graph = scheduled()
    offer, own = graph.select(Selector(0, 'draw-a-card'))
    assert offer.quantity is None
    for n in (-1, 0, 1, 2, 3, 2**80):
        proposal = graph.propose_counts((offer, True, n))
        assert proposal.possible is (0 <= n <= 2)
        assert list(proposal.draws.get(offer.key, ())) == (list(range(1, n + 1)) if n in (1, 2) else [])
        assert graph.propose_counts((offer, False, n)).possible is (n == 0)
        assert graph.propose_counts((own, True, n)).possible is (n == 3)
    assert graph.propose_counts((own, False, 0)).possible is False
    assert graph.propose_counts((offer, None, 0)).possible is None
    assert graph.propose_counts((offer, True, None)).possible is None


def test_delayed_choice_checks_shared_and_independent_instructions_before_replacement():
    for graph, expected in [
        (joint(DRAW_OFFER, SHARED), {(0, 0), (1, 1)}),
        (
            joint(
                DRAW_OFFER,
                dict(GAIN, optional=True, conditions=['you may gain 1 life']),
                text='You may draw a card, then you may gain 1 life.',
            ),
            {(0, 0), (1, 1), (1, 0), (0, 1)},
        ),
    ]:
        draw, gain = graph.select(Selector(0, optional=True))
        assert {
            (a, b)
            for a, b in product((0, 1), repeat=2)
            if graph.propose_counts((draw, bool(a), a), (gain, bool(b), b)).possible
        } == expected


@pytest.mark.parametrize('wording,quantity,expected', [('two cards', 2, {0, 2}), ('up to two cards', LIMIT, {0, 1, 2})])
def test_delayed_count_rule_applies_to_ordinary_draws(wording, quantity, expected):
    text = f'You may draw {wording}.'
    graph = joint(dict(DRAW_OFFER, quantity=quantity, conditions=[text[:-1]]), text=text)
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, optional=True))
    assert {n for n in range(4) for take in (True, False) if graph.propose_counts((draw, take, n)).possible} == expected


def test_delayed_missing_controller_does_not_cancel_trigger_or_other_draw():
    from pipeline.transforms.strategy.delayed_draws import Upkeep

    graph = scheduled(watcher_side='you')
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('stack', 'spell', owner='opponent', zone='stack')
    proposal = Upkeep(creator, 1, 1, True, target, True, stack_identity='creator')
    offer, own = graph.delayed_draws(proposal)
    assert offer.triggers is True and offer.possible is None and offer.player is None
    assert own.triggers is True and own.possible is True and own.player == 'you'
    assert [p.source for p in graph.traverse(upkeep=proposal).paths if not p.source.position] == [own.ability]
    skipped = replace(proposal, number=0)
    assert not [p for p in graph.traverse(upkeep=skipped).paths if not p.source.position]


def test_delayed_choice_receipt_distinguishes_zero_and_unknown_from_decline():
    graph = scheduled()
    offer, own = graph.select(Selector(0, 'draw-a-card'))
    assert offer.optional_choice
    for take in (True, False, None):
        result = graph.propose_counts((offer, take, 0))
        assert result.choices == {offer.optional_choice: take}
    with pytest.raises(ValueError):
        graph.propose_counts((offer, False, 0), (own, True, 3))
    with pytest.raises(ValueError):
        graph.propose_counts((offer, True, 1), (offer, True, 2))
    with pytest.raises(ValueError):
        graph.propose_counts((replace(offer), True, 1))


@pytest.mark.parametrize(
    'change',
    [
        {'conditions': ['upkeep']},
        {'created_by': None},
        {'created_by': ref('wrong', 'action')},
        {'occurrence': 1},
        {'triggers': [trigger('upkeep-begins', actor='you', subject='player')]},
    ],
)
def test_delayed_schedule_requires_the_cited_creator_timing_and_actor(change):
    graph = scheduled(action=change)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=1))
    assert graph.select(Selector(0, 'draw-a-card', line=2))


@pytest.mark.parametrize(
    'change',
    [
        {'targeting': False},
        {'count': {'kind': 'up-to', 'amount': 1}},
        {'eligible': {'kind': 'spell', 'controller': 'opponent', 'fragment': '', 'guards': [], 'zone': 'stack'}},
    ],
)
def test_delayed_both_receipts_need_the_original_target_declaration(change):
    graph = scheduled(target=change)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_delayed_fixed_two_cannot_stand_in_for_an_ordinary_bounded_draw():
    text = 'You may draw up to two cards.'
    graph = joint(dict(DRAW_OFFER, quantity=2, conditions=[text[:-1]]), text=text)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_delayed_path_keeps_target_and_player_even_for_an_unrestricted_listener():
    from pipeline.transforms.strategy.delayed_draws import Upkeep

    graph = scheduled(watcher_side='either')
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('stack-a', 'spell', controller='opponent', zone='stack')
    proposed = Upkeep(creator, 1, 1, True, target, True, stack_identity='creator')
    paths = [p for p in graph.traverse(upkeep=proposed).paths if not p.source.position]
    assert [p.participant for p in paths] == [('player', 'opponent'), ('player', 'you')]
    assert [p.delayed_draw for p in paths] == list(graph.delayed_draws(proposed))


def test_delayed_shared_election_accepts_zero_without_declining_the_second_instruction():
    text = 'You may draw up to two cards and gain 1 life.'
    offer = dict(DRAW_OFFER, quantity=LIMIT, conditions=['you may draw up to two cards'])
    graph = joint(offer, SHARED, text=text)
    draw, gain = graph.select(Selector(0, optional=True))
    assert graph.propose_counts((draw, True, 0), (gain, True, 1)).possible is True
    assert graph.propose_counts((draw, False, 0), (gain, True, 1)).possible is False
    assert graph.propose_counts((draw, True, 0), (gain, False, 0)).possible is False
    assert graph.propose_counts((draw, False, 0), (gain, False, 0)).possible is True


@pytest.mark.parametrize('reverse', [False, True])
def test_delayed_one_explicit_decision_supplies_all_results_of_the_same_choice(reverse):
    graph = joint(DRAW_OFFER, SHARED)
    draw, gain = graph.select(Selector(0, optional=True))
    for take, amount in ((True, 1), (False, 0)):
        pair = [(draw, take, amount), (gain, None, amount)]
        proposal = graph.propose_counts(*(reversed(pair) if reverse else pair))
        assert proposal.possible is True
        assert proposal.choices == {draw.optional_choice: take}
    assert graph.propose_counts((draw, None, 0), (gain, None, 0)).possible is None
    assert graph.propose_counts((draw, False, 0), (gain, None, 1)).possible is False


def test_delayed_caster_only_continuation_can_follow_an_independent_player_target():
    from pipeline.transforms.strategy.delayed_draws import Upkeep

    own = f'You draw a card {WHEN}.'
    source = card('Gift', 'Sorcery', f'Target player gains 1 life.\n{own}')
    slot = {
        'id': 'friend',
        'count': {'kind': 'exact', 'amount': 1},
        'eligible': {'kind': 'player', 'player': 'either', 'guards': []},
        'targeting': True,
        'mode': None,
        'group_by': None,
        'distinct_from': [],
    }
    cast = dict(SPELL, id='giver', targets=[slot], effects=[dict(GAIN, subject=ref('friend'))])
    later = dict(
        TRIGGER,
        line=2,
        created_by=ref('giver', 'action'),
        conditions=[WHEN],
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
        source_clause=own,
        effects=[dict(DRAW, subject={'kind': 'player', 'player': 'you', 'guards': []}, optional=False)],
    )
    graph = deck((source, packet(cast, later)))
    assert not graph.gaps
    (creator,) = graph.select(Selector(0, 'lifegain'))
    (draw,) = graph.delayed_draws(Upkeep(creator, 1, 1, True, Member('opponent', 'player'), True))
    assert draw.possible and draw.player == 'you'


def test_delayed_alias_cannot_turn_a_scoped_walk_into_an_unrestricted_one():
    from pipeline.transforms.strategy.delayed_draws import Upkeep

    graph = scheduled(watcher_side='you')
    (alias,) = graph.select(Selector(0, 'spell-or-ability-countered'))
    wrong = Upkeep(alias, 1, 1, True, Member('selected', 'spell', zone='stack', controller='you'), True)
    assert graph.delayed_draws(wrong) == ()
    with pytest.raises(ValueError):
        graph.traverse(upkeep=wrong)


@pytest.mark.parametrize('maximum', [1, 2])
def test_count_proposal_respects_mode_limit(maximum):
    header = 'Choose one' if maximum == 1 else 'Choose one or both'
    source = card('Modes', 'Sorcery', f'{header} —\n• Draw a card.\n• You gain 3 life.')
    options = [{'id': 'draw', 'line': 2, 'cost': None}, {'id': 'gain', 'line': 3, 'cost': None}]
    choices = {'minimum': 1, 'maximum': maximum, 'repeatable': False, 'options': options}
    effects = [dict(DRAW, line=2, mode='draw'), dict(GAIN, line=3, mode='gain', quantity=3)]
    graph = deck((source, packet(dict(SPELL, choices=choices, effects=effects))))
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (gain,) = graph.select(Selector(0, 'lifegain'))
    assert graph.propose_counts((draw, True, 1)).draws == {draw.key: range(1, 2)}
    assert graph.propose_counts((gain, True, 3)).possible is True
    joint = graph.propose_counts((draw, True, 1), (gain, True, 3))
    assert joint.possible is (maximum == 2)
    assert joint.draws == ({draw.key: range(1, 2)} if maximum == 2 else {})
