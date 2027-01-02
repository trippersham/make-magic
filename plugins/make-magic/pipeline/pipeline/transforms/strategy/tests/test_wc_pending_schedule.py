"""Keep the creating spell, upkeep and both seats on a pending draw."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.delayed_draws import Upkeep
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_delayed_window import OFFERED, _offer, resolution, schedule


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    """The creator links used by schedule() belong to the direct builder."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_scheduled_draw_keeps_the_controller_and_its_own_recipient():
    graph = deck(_offer(OFFERED)) if CANONICAL else schedule()
    window = resolution(graph)
    offered, fixed = graph.delayed_draws(window)

    def draw(receipt, drawer, controller, when: Upkeep | None = window, count: int | None = 1):
        pending = Observation(
            'draw-a-card',
            {'actor': drawer, 'object': drawer, 'amount': count, 'source_controller': controller},
            {},
            action=receipt.ability.source_id,
        )
        return graph.replace_pending(receipt.ability, pending, (), upkeep=when).permitted

    assert draw(offered, 'opponent', 'you', None) is None
    assert draw(offered, 'opponent', 'you') is True
    assert draw(offered, 'opponent', 'opponent') is False
    assert draw(offered, 'opponent', None) is None
    assert draw(offered, 'you', 'you') is False
    assert draw(offered, 'opponent', 'you', count=3) is False
    assert draw(offered, 'opponent', 'you', replace(window, number=2)) is False
    assert draw(offered, 'opponent', 'you', replace(window, legal=None)) is None
    assert window.target
    unknown = replace(window, target=replace(window.target, controller=None))
    assert draw(offered, 'opponent', 'you', unknown) is None
    assert draw(fixed, 'you', 'you', unknown, fixed.ability.quantity) is True
    same = replace(window, target=replace(window.target, controller='you'))
    assert draw(offered, 'you', 'you', same) is True
    assert draw(offered, 'you', 'opponent', same) is False
    assert draw(offered, 'opponent', 'you') is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical target revalidation')
def test_entry_requires_its_own_exile_result():
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
    from pipeline.transforms.strategy.tests.test_schedule_transfer import CAST, ENTER, LATER, TEXT
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

    action = dict(CAST, targets=[named('body', targeting=True)])
    graph = deck((card('Delay', 'Instant', TEXT), declaration(action, LATER)), (card('Bear', 'Creature'), packet()))
    (move,) = graph.select(Selector(0, 'card-exiled'))
    (later,) = graph.select(Selector(0, ENTER))
    member = Member('a', 'object', 1, 'you', 'you', 'battlefield', False)
    proof = ParticipantEvidence(move, {'body': (member,)}, {}, 'you')
    facts = {'object': 'a', 'actor': 'you', 'object_owner': 'you', 'origin': 'battlefield', 'token': False}
    cards = {'a': graph.cards[1]}
    pending = Observation('card-exiled', facts, cards, cards, participants=proof)
    valid = graph.replace_pending(move, pending, ())
    failed = graph.replace_pending(move, replace(pending, resolution={'a': {'type_line': 'Land'}}), ())
    assert valid.observed and failed.permitted is False
    entry = Observation(ENTER, facts | {'origin': 'exile'}, cards, cards, participants=proof)

    def back(*moves):
        return graph.replace_pending(later, entry, (), exiles=moves).permitted

    assert back(valid) is True
    assert back(failed) is False
    assert back() is None
    assert back(replace(valid, observed=None)) is False
    assert back(replace(valid, proposed=replace(valid.proposed, participants=replace(proof)))) is False
    assert back(valid) is True


def test_both_draws_need_their_own_available_creator_and_upkeep():
    """The caster controls the delayed ability even on an opponent's turn."""
    graph = deck(_offer(OFFERED)) if CANONICAL else schedule()
    window = resolution(graph)
    creator = window.creator
    offered, fixed = graph.delayed_draws(window)
    hidden = replace(graph, _withheld=frozenset({creator.key}))
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a is not creator))
    for receipt, player, count in ((offered, 'opponent', 1), (fixed, 'you', fixed.ability.quantity)):
        draw = receipt.ability
        turn = Observation('upkeep-begins', {'actor': 'opponent', 'cast_id': 'creator'}, {}, action=draw.source_id)
        facts = {'actor': player, 'object': player, 'amount': count, 'source_controller': 'you', 'cast_id': 'creator'}
        request = Observation('draw-a-card', facts, {}, action=draw.source_id, trigger=turn)

        def check(view=graph, event=request, when: Upkeep | None = window, draw=draw):
            return view.replace_pending(draw, event, (), upkeep=when).permitted

        assert check() is True
        assert check(event=replace(request, facts=dict(facts, caster='opponent'))) is False
        other = replace(turn, facts=dict(turn.facts, cast_id='other'))
        assert check(event=replace(request, trigger=other)) is False
        assert check(when=None) is None
        assert check(hidden) is None
        assert check(missing) is None
        assert check() is True
    assert [r.triggers for r in hidden.delayed_draws(window)] == [None, None]
    sibling = replace(graph, _withheld=frozenset({offered.ability.key}))
    assert [r.triggers for r in sibling.delayed_draws(window)] == [None, True]
    assert [r.triggers for r in graph.delayed_draws(window)] == [True, True]


@pytest.mark.skipif(not CANONICAL, reason='Canonical target revalidation')
def test_scheduled_return_rechecks_a_completed_exile_and_the_creating_cast():
    from pipeline.transforms.strategy import provision_values as values
    from pipeline.transforms.strategy.action_values import action_values
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_schedule_transfer import GROUP_ENTRY
    from pipeline.transforms.strategy.tests.test_wc_pressure_replay import _group_return

    graph = _group_return()
    (source,) = graph.select(Selector(0, 'card-exiled'))
    (entry,) = graph.select(Selector(0, GROUP_ENTRY, kind='delayed'))
    use = action_values(graph, source, identity='cast', actor='you', chosen_x=2)
    context = values.ValueContext(source.source_id, action=use, resolves=True)
    group = tuple(Member(i, 'object', 1, 'opponent', 'you', 'battlefield', False) for i in ('a', 'b'))
    proof = values.propose(graph, source, context, {'body': group}).selection.evidence
    assert proof
    cards: dict[str, dict] = dict.fromkeys(('a', 'b'), graph.cards[1])
    now = dict(cards, b=graph.cards[2])
    facts = {
        'actor': 'you',
        'origin': 'battlefield',
        'token': False,
        'object_owner': 'you',
        'caster': 'you',
        'cast_id': 'cast',
    }

    def move(key):
        proposal = Observation('card-exiled', dict(facts, object=key), cards, now, announcement=use, participants=proof)
        return graph.replace_pending(source, proposal, ())

    valid, failed = move('a'), move('b')
    seen = valid.observed
    assert seen and failed.permitted is False

    def back(moves, view=graph, **extra):
        data = {'object': 'a', 'actor': 'you', 'object_owner': 'you', 'origin': 'exile', 'token': False}
        event = Observation(GROUP_ENTRY, data | extra, cards, cards, participants=proof)
        return view.replace_pending(entry, event, (), exiles=moves).permitted

    assert back((valid, failed)) is True
    assert back((valid, failed), object='b') is False
    (clue,) = graph.select(Selector(0, 'token-created'))
    assert back((valid,), view=replace(graph, _withheld=frozenset({clue.key}))) is True
    assert back((valid,), cast_id='other') is False
    assert back((valid,), caster='opponent') is False
    assert back((valid,), cast_id='cast', caster='you') is True
    assert back((valid,), view=replace(graph, _withheld=frozenset({source.key}))) is None
    assert back((valid,), view=replace(graph, _withheld=frozenset({entry.key}))) is None
    assert back((replace(valid, observed=replace(seen, cause=entry.source_id)),)) is False
    assert back((replace(valid, observed=replace(seen, facts=dict(seen.facts, cast_id='peer'))),)) is False
    # A failed member cannot borrow the first card's success flags or assignment.
    invented = replace(failed.proposed, completed=True)
    assert back((replace(valid, proposed=failed.proposed, observed=invented),), object='b') is False
    assert back((valid, failed)) is True
