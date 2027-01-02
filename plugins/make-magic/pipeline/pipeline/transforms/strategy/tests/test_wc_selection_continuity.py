"""Compare choices at their consumers, including independent results of one spell."""

import json

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, RESULT, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER
from pipeline.transforms.strategy.tests.test_participant_assignments import A, B
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged
from pipeline.transforms.strategy.tests.test_wc_return_continuity import build


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def offer(value):
    draw = dict(DRAW_OFFER, optional=value)
    source = card('Offer', 'Sorcery', 'You may draw a card.')
    graph = deck((source, packet(dict(SPELL, effects=[draw]))), watcher('draw-a-card', subject='player'))
    assert not graph.gaps
    (result,) = graph.select(Selector(0, 'draw-a-card'))
    assert result.optional is value
    assert bool(graph.select(Selector(0, optional=True))) is (value is True)
    traversal = graph.traverse()
    assert sum(path.source is result for path in traversal.paths) == 1
    return traversal


@pytest.mark.parametrize(('left', 'right'), [(True, False), (True, None), (False, None)])
def test_offer_required_and_unknown_keep_the_interaction_but_change_its_proof(left, right):
    original, altered = offer(left), offer(right)
    report = compare_graphs(original, altered)
    assert report == compare_graphs(*json.loads(json.dumps([snapshot(original), snapshot(altered)])))
    assert report.abilities.lost == report.abilities.gained == (0,)
    ((i, j),) = report.changed_evidence
    assert original.paths[i].source.position == altered.paths[j].source.position == 0
    assert (i, j) in report.assignments.matched
    unchanged(original, offer(left))


def choices(amount=1, *, names=('one', 'two'), reverse=False, shared=False, distinct=False):
    first, second = names
    slots = [named(first), named(second, count={'kind': 'exact', 'amount': amount})]
    if distinct:
        slots[1]['distinct_from'] = [first]
    if reverse:
        slots.reverse()
    effects = [dict(RESULT, event='untap', subject=ref(key)) for key in (first, first if shared else second)]
    spell = dict(SPELL, targets=slots, effects=[*effects, DRAW])
    source = card('Study', 'Instant', 'Choose creatures. Untap them. Draw a card.')
    graph = deck((source, packet(spell)), (card('First', 'Creature'), packet()), (card('Second', 'Creature'), packet()))
    assert [(gap.position, gap.lines) for gap in graph.gaps] == ([(0, (1,))] if distinct else [])
    left, right = graph.select(Selector(0, 'untap'))
    assert left.action_id == right.action_id
    assignment = {first: (A,), second: (B,)}
    uses = {(0, 'subject'): ('a',), (1, 'subject'): ('b',)}
    assert graph.participants(right, assignment, uses=uses).possible is (amount == 1 and not shared)
    assert graph.participants(right, {first: (A,), second: (A,)}).possible is (amount == 1 and not distinct)
    assert graph.participants(right, {first: (A,)}).possible is None
    return graph.traverse()


@pytest.mark.parametrize('change', [{'amount': 2}, {'shared': True}, {'distinct': True}])
def test_only_the_affected_use_loses_its_proof(change):
    original = choices()
    alternate = choices(reverse=True, names=('left', 'right'))
    unchanged(original, alternate)
    delta = compare_graphs(original, choices(**change)).abilities
    assert delta.lost == delta.gained == (1,)
    assert delta.matched == ((0, 0), (2, 2))
    unchanged(original, choices())
    unchanged(choices(distinct=True), choices(distinct=True, names=('left', 'right')))


def test_dropping_entry_control_preserves_the_owner_but_loses_the_return_proof():
    before, controlled = build()
    after, unspecified = build(controlled=False)
    assert controlled.controller_on_entry('Ada') == 'Ada'
    assert unspecified.controller_on_entry('Ada') is None
    delta = compare_graphs(before.traverse(), after.traverse())
    assert delta.abilities.lost == delta.abilities.gained == (0,)
    unchanged(before.traverse(), build()[0].traverse())


def test_repair_keeps_the_untap_when_only_the_grant_changes_its_selection():
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import HASTE

    source = card('Study', 'Instant', 'Choose creatures. Untap one. The other gains haste until end of turn.')

    def study(first, second, amount=1, reverse=False):
        slots = [named(first), named(second, count={'kind': 'exact', 'amount': amount})]
        effects = [dict(RESULT, event='untap', subject=ref(first)), dict(HASTE, subject=ref(second))]
        return packet(dict(SPELL, targets=slots[::-1] if reverse else slots, effects=effects))

    original = study('one', 'two')
    before = deck((source, original))
    assert not before.gaps
    (grant,) = before.select(Selector(0, 'ability-granted'))
    assert grant.output and grant.output.granted_keyword == 'haste'
    for amount in (1, 2, 1):
        candidate = study('left', 'right', amount, reverse=True)
        after = deck((source, candidate))
        assert not after.gaps
        report = compare_graphs(before.traverse(), after.traverse())
        assert report.abilities.lost == report.abilities.gained == ((1,) if amount == 2 else ())
        review = review_evidence(card_input(source), original, candidate)
        assert review.review_required is (amount == 2)
        assert [edge.output.event for edge in review.lost_abilities if edge.output] == (
            ['ability-granted'] if amount == 2 else []
        )


def test_review_retains_an_unconsumed_selection_even_without_a_target_event():
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence

    source = card('Study', 'Instant', 'Choose a creature. Draw a card.')
    data = card_input(source)
    before = packet(dict(SPELL, targets=[named()], effects=[DRAW]))
    after = packet(dict(SPELL, effects=[DRAW]))
    delta = compare_graphs(deck((source, before)).traverse(), deck((source, after)).traverse())
    assert delta.abilities.lost == delta.abilities.gained == (0,)
    review = review_evidence(data, before, after)
    assert not review.before.gaps and not review.after.gaps
    assert review.review_required and len(review.lost_abilities) == 1
    assert not review_evidence(data, before, before).review_required


def test_unreferenced_second_choice_still_requires_repair_review():
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence

    data = card_input(card('Study', 'Instant', 'Choose two creatures. Untap the first.'))
    untap = dict(RESULT, event='untap', subject=ref('chosen'))
    action = dict(SPELL, targets=[named(), named('other')], effects=[untap])
    before = packet(action)
    after = packet(dict(action, targets=[named()]))
    review = review_evidence(data, before, after)
    assert not review.before.gaps and not review.after.gaps
    assert review.review_required
    assert not review_evidence(data, before, before).review_required


@pytest.mark.parametrize(('first', 'second'), [('one', 'two'), ('right', 'left')])
def test_required_choices_without_result_references_match_by_constraint(first, second):
    from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply
    from pipeline.transforms.strategy.tests.test_extraction_repair import saved

    source = card('Study', 'Instant', 'Choose a creature. Choose two creatures. Draw a card.')
    data = card_input(source)

    def study(one, two, *, reverse=False, amount=2):
        slots = [named(one)]
        if amount:
            slots.append(named(two, count={'kind': 'exact', 'amount': amount}))
        doc = packet(dict(SPELL, targets=slots[::-1] if reverse else slots, effects=[DRAW]))
        graph = deck((source, doc), (card('First', 'Creature'), packet()), (card('Second', 'Creature'), packet()))
        assert not graph.gaps
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        assert graph.participants(draw, {one: (A,)}).possible is (None if amount else True)
        if amount:
            assert graph.participants(draw, {one: (A,), two: (A, B)}).possible is (amount == 2)
            assert graph.participants(draw, {one: (A,), two: (B,)}).possible is (amount == 1)
        return doc, graph.traverse()

    original, before = study('one', 'two')
    reordered, after = study(first, second, reverse=True)
    record = saved(data, live_reply(original).encode())
    deleted, single = study(first, second, amount=0)
    changed_count, duplicate = study(first, second, amount=1)
    assert compare_graphs(duplicate, single).abilities.lost == (0,)
    for changed, graph in ((deleted, single), (changed_count, duplicate)):
        delta = compare_graphs(before, graph).abilities
        assert delta.lost == delta.gained == (0,)
        assert review_evidence(data, original, changed).review_required
        with pytest.raises(ValueError, match='Evidence loss'):
            _check_refresh(record, changed, data)
    unchanged(before, after)
    unchanged(after, before)
    assert not review_evidence(data, original, reordered).review_required
    _check_refresh(record, reordered, data)


def controller_choices(first, second, *, reverse=False, tied=False, rewire=False):
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_participant_assignments import C

    def body(name, controller):
        eligible = dict(OBJ, zone='battlefield', fragment='t:creature', controller=ref(controller))
        return named(name, eligible=eligible, group_by='controller')

    source = card('Study', 'Instant', 'Choose opponents. Choose creatures. Draw a card.')
    player = {'kind': 'player', 'player': 'opponent', 'guards': []}
    players = [named(first, eligible=player), named(second, eligible=player, count=None if tied else {'kind': 'any'})]
    bodies = [body('body', second if rewire else first)]
    picks = {first: (Member('p1', 'player'),), second: (Member('p2', 'player'),), 'body': (A,)}
    if not tied:
        bodies.append(body('other', second))
        picks['other'] = (C,)
    if reverse:
        players.reverse()
        bodies.reverse()
    doc = packet(dict(SPELL, targets=[*players, *bodies], effects=[DRAW]))
    creatures = [(card(name, 'Creature'), packet()) for name in ('First', 'Second', 'Third')]
    graph = deck((source, doc), *creatures)
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.participants(draw, picks, actor='p0').possible is (not rewire)
    return graph.traverse()


def test_unconsumed_choice_keeps_its_controller_supplier():
    before = controller_choices('one', 'many')
    rewired = controller_choices('right', 'left', reverse=True, rewire=True)
    delta = compare_graphs(before, rewired).abilities
    assert delta.lost == delta.gained == (0,)
    unchanged(before, controller_choices('right', 'left', reverse=True))


def test_only_one_of_two_identical_player_choices_supplies_the_creature_controller():
    before = controller_choices('one', 'two', tied=True)
    unchanged(before, controller_choices('one', 'two', tied=True, reverse=True))
    unchanged(before, controller_choices('right', 'left', tied=True, reverse=True))


def test_library_owner_breaks_ties_between_the_players_supplying_two_creatures():
    from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, live_reply
    from pipeline.transforms.strategy.tests.test_extraction_repair import saved
    from pipeline.transforms.strategy.tests.test_library_participants import Member, row
    from pipeline.transforms.strategy.tests.test_participant_assignments import C

    source = card(
        'Study',
        'Instant',
        'Choose two opponents separately. Choose a creature controlled by each. '
        "Choose the top card of the first creature's controller's library. Draw a card.",
    )
    data = card_input(source)

    def study(names, order, top=1):
        one, two, first, second, library = names
        player = {'kind': 'player', 'player': 'opponent', 'guards': []}
        creature = dict(OBJ, zone='battlefield', fragment='t:creature')
        slots = [
            named(one, eligible=player),
            named(two, eligible=player),
            named(first, eligible=dict(creature, controller=ref(one))),
            named(second, eligible=dict(creature, controller=ref(two))),
            named(
                library,
                count={'kind': 'library', 'owner': ref(first, via='controller-before-move'), 'top': top},
                eligible=dict(OBJ, zone='library', destination='battlefield', token=False),
            ),
        ]
        doc = packet(dict(SPELL, targets=[slots[i] for i in order], moves_library=True, effects=[DRAW]))
        creatures = [(card(name, 'Creature'), packet()) for name in ('First', 'Second', 'Third')]
        graph = deck((source, doc), *creatures)
        assert not graph.gaps
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        picks: dict[str, tuple[Member, ...]] = {
            one: (Member('p1', 'player'),),
            two: (Member('p2', 'player'),),
            first: (A,),
            second: (C,),
        }
        assert graph.participants(draw, picks, actor='p0').possible is (None if 4 in order else True)
        if 4 in order:
            for owner in ('p1', 'p2'):
                picks[library] = tuple(row(str(i), i, owner=owner) for i in range(1, top + 1))
                assert graph.participants(draw, picks, actor='p0').possible is (owner == 'p1')
        return doc, graph.traverse()

    names = ('one', 'two', 'first', 'second', 'top')
    aliases = ('right', 'left', 'body', 'other', 'card')
    original, before = study(names, range(5))
    record = saved(data, live_reply(original).encode())
    for doc, graph in (study(aliases, range(4)), study(aliases, range(5), top=2)):
        assert compare_graphs(before, graph).abilities.lost == (0,)
        assert review_evidence(data, original, doc).review_required
        with pytest.raises(ValueError, match='Evidence loss'):
            _check_refresh(record, doc, data)
    for doc, graph in (study(names, [1, 0, 2, 3, 4]), study(aliases, [1, 3, 0, 2, 4]), study(names, range(5))):
        unchanged(before, graph)
        unchanged(graph, before)
        assert not review_evidence(data, original, doc).review_required
        _check_refresh(record, doc, data)


def test_alternative_objects_bind_their_own_controller_after_player_reordering():
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_participant_assignments import C

    source = card(
        'Study',
        'Instant',
        'Choose two opponents separately. Choose a creature controlled by the first '
        'or an artifact controlled by the second. Draw a card.',
    )
    data = card_input(source)

    def study(first, second, *, reverse=False, rewire=False):
        player = {'kind': 'player', 'player': 'opponent', 'guards': []}
        players = [named(first, eligible=player), named(second, eligible=player)]
        if reverse:
            players.reverse()
        choices = [
            dict(OBJ, zone='battlefield', fragment='t:creature', controller=ref(second if rewire else first)),
            dict(OBJ, zone='battlefield', fragment='t:artifact', controller=ref(second)),
        ]
        target = named('object', eligible={'one_of': choices})
        doc = packet(dict(SPELL, targets=[*players, target], effects=[DRAW]))
        members = [
            (card(n, t), packet()) for n, t in [('First', 'Creature'), ('Second', 'Artifact'), ('Third', 'Creature')]
        ]
        graph = deck((source, doc), *members)
        assert not graph.gaps
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        picks = {first: (Member('p1', 'player'),), second: (Member('p2', 'player'),)}
        assert graph.participants(draw, picks, actor='p0').possible is None
        verdicts = [graph.participants(draw, dict(picks, object=(body,)), actor='p0').possible for body in (A, C, B)]
        assert verdicts == [not rewire, rewire, False]
        return doc, graph.traverse()

    original, baseline = study('one', 'two')
    renamed, reordered = study('alpha', 'beta', reverse=True)
    unchanged(baseline, reordered)
    assert not review_evidence(data, original, renamed).review_required
    changed, other = study('alpha', 'beta', reverse=True, rewire=True)
    assert compare_graphs(baseline, other).abilities.lost == (0,)
    assert review_evidence(data, original, changed).review_required


@pytest.mark.parametrize('fourth', ['either', 'opponent'])
def test_controller_pairs_keep_their_suppliers_when_choices_move_independently(fourth):
    from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, live_reply
    from pipeline.transforms.strategy.tests.test_extraction_repair import saved
    from pipeline.transforms.strategy.tests.test_participant_assignments import C

    source = card(
        'Study',
        'Instant',
        'Choose players. For each pair, choose a creature controlled by the first '
        'or an artifact controlled by the second. Draw a card.',
    )
    data = card_input(source)

    def study(names, order, *, rewire=False):
        one, two, three, four, left, right = names

        def pair(name, creature, artifact):
            options = [
                dict(OBJ, zone='battlefield', fragment='t:creature', controller=ref(creature)),
                dict(OBJ, zone='battlefield', fragment='t:artifact', controller=ref(artifact)),
            ]
            return named(name, eligible={'one_of': options})

        opponent = {'kind': 'player', 'player': 'opponent', 'guards': []}
        slots = [named(n, eligible=opponent) for n in (one, two, three)]
        slots.append(named(four, eligible=dict(opponent, player=fourth)))
        slots.extend([pair(left, two if rewire else one, three), pair(right, two, four)])
        doc = packet(dict(SPELL, targets=[slots[i] for i in order], effects=[DRAW]))
        members = [
            (card(n, t), packet()) for n, t in [('First', 'Creature'), ('Second', 'Artifact'), ('Third', 'Creature')]
        ]
        graph = deck((source, doc), *members)
        assert not graph.gaps
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        picks: dict[str, tuple[Member, ...]] = {
            name: (Member(f'p{i}', 'player'),) for i, name in enumerate(names[:4], 1)
        }
        if 5 in order:
            picks[right] = (C,)
        assert graph.participants(draw, picks, actor='p0').possible is None
        picks[left] = (A,)
        assert graph.participants(draw, picks, actor='p0').possible is (not rewire)
        return doc, graph.traverse()

    names = ('one', 'two', 'three', 'four', 'left', 'right')
    aliases = ('b', 'a', 'd', 'c', 'second', 'first')
    original, before = study(names, range(6))
    record = saved(data, live_reply(original).encode())
    for changed, graph in (study(aliases, range(6), rewire=True), study(aliases, range(5))):
        assert compare_graphs(before, graph).abilities.lost == (0,)
        assert review_evidence(data, original, changed).review_required
        with pytest.raises(ValueError, match='Evidence loss'):
            _check_refresh(record, changed, data)
    for order in ([1, 0, 2, 3, 4, 5], [0, 1, 3, 2, 5, 4], [1, 3, 5, 0, 2, 4], range(6)):
        doc, graph = study(aliases, order)
        unchanged(before, graph)
        unchanged(graph, before)
        assert not review_evidence(data, original, doc).review_required
        _check_refresh(record, doc, data)


def test_exchange_preserves_named_roles_when_identical_target_declarations_move():
    from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply
    from pipeline.transforms.strategy.tests.test_extraction_repair import saved
    from pipeline.transforms.strategy.tests.test_wc_exchange import CAN, exchange, run

    text = 'Exchange control of two target creatures.'
    source = card('Study', 'Sorcery', text)
    data = card_input(source)
    slots = [named(name, targeting=True) for name in ('anchor', 'peer')]

    def study(choices):
        doc = packet(dict(SPELL, targets=choices, effects=[exchange(text)]))
        graph = deck((source, doc), (card('First', 'Creature'), packet()), (card('Second', 'Creature'), packet()))
        assert not graph.gaps
        assert [run(graph, can=c).exchanged for c in (CAN, {}, CAN | {('first', 'C'): False})] == [True, None, False]
        return doc, graph.traverse()

    original, before = study(slots)
    reordered, after = study(slots[::-1])
    unchanged(before, after)
    assert not review_evidence(data, original, reordered).review_required
    _check_refresh(saved(data, live_reply(original).encode()), reordered, data)


def test_copy_target_roles_survive_renaming_but_retain_the_original_restriction():
    from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.provision_copies import retarget
    from pipeline.transforms.strategy.tests import test_wc_exchange as trade
    from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply
    from pipeline.transforms.strategy.tests.test_extraction_repair import saved

    clause = 'You may choose new targets for the copy.'
    source = card('Study', 'Sorcery', f'Copy this spell. {clause} Choose two target creatures.')
    data = card_input(source)
    duplicate = dict(
        RESULT,
        event='spell-copied',
        original=ref('self'),
        optional=False,
        copy={'kind': 'spell', 'controller': 'you', 'zone': 'stack', 'fragment': '', 'guards': []},
        result_id='duplicate',
    )

    def study(first, second, *, reverse=False, changed=False):
        slots = [named(key, targeting=True) for key in (first, second)]
        if changed:
            slots[1]['eligible']['fragment'] = 't:artifact'
        if reverse:
            slots.reverse()
        rule = {
            'kind': 'copy-targets',
            'clause': clause,
            'copied': ref('duplicate', 'copy'),
            'targets': [first, second],
            'optional': True,
        }
        choice = dict(RESULT, provision=rule, after=[ref('duplicate', 'action')])
        doc = packet(dict(SPELL, targets=slots, effects=[duplicate, choice]))
        graph = deck((source, doc), (card('First', 'Creature'), packet()), (card('Second', 'Creature'), packet()))
        assert not graph.gaps
        (bound,) = graph.provisions
        (copied,) = graph.select(Selector(0, 'spell-copied'))

        def eligible(identity):
            return retarget(
                bound,
                graph,
                copied,
                original_identity='original',
                copy_identity=identity,
                old={first: (trade.A,), second: (trade.B,)},
                new={first: (trade.B,), second: (trade.A,)},
                actor='A',
            ).possible

        # A known illegal target already rules out a change, even if the copy ID is unknown.
        expected = [False, False, False] if changed else [True, None, False]
        assert [eligible(i) for i in ('copy', None, 'original')] == expected
        return doc, graph.traverse()

    original, before = study('anchor', 'peer')
    record = saved(data, live_reply(original).encode())
    reordered, after = study('east', 'west', reverse=True)
    unchanged(before, after)
    _check_refresh(record, reordered, data)
    different, restricted = study('east', 'west', reverse=True, changed=True)
    assert compare_graphs(before, restricted).abilities.lost
    assert review_evidence(data, original, different).review_required
    with pytest.raises(ValueError, match='Evidence loss'):
        _check_refresh(record, different, data)
