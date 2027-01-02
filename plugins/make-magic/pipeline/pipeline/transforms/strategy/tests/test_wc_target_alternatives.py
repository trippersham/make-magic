"""One target announcement must supply the same chosen object through resolution."""

from collections import Counter
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.fuse_rules import split_spell
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests import test_wc_aftermath as aftermath
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_fuse import check


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('alternatives', [False, True])
def test_split_target_has_one_announcement_and_one_bound_result(alternatives):
    split, doc = aftermath.source('Break')
    if alternatives:
        wire = doc.model_dump(by_alias=True)
        target = wire['abilities'][0]['targets'][0]
        target['eligible'] = {
            'one_of': [dict(target['eligible'], fragment=f) for f in ('t:creature', 't:planeswalker')]
        }
        doc = type(doc).model_validate(wire)
    graph = deck(
        (split, doc),
        (card('Ground', 'Land'), packet()),
        (card('Leader', 'Planeswalker'), packet()),
        (card('Scout', 'Creature'), packet()),
    )
    assert not graph.gaps, graph.gaps
    spell = split_spell(graph, 0)
    (targeted,) = graph.select(Selector(0, 'became-target'))
    (destroy,) = spell.effects
    assert targeted.selection_id == 'victim'
    assert graph.dependency_roles(destroy) == {'subject': (targeted,)}
    for edge in (targeted, destroy):
        assert edge.line == 1 and edge.targets and edge.single_target
        assert edge.output and edge.output.origin == 'battlefield'
        matches = compile_fragment(edge.output.fragment)
        assert [matches(graph.cards[i]) for i in (1, 2, 3)] == [False, True, True]
        assert matches({}) is None

    def play(member, **changes):
        options = {'targets': {(1, 'victim'): member}, 'current': {member.identity: member}}
        return check(spell, **(options | changes))

    for position in (2, 3):
        member = replace(aftermath.WALKER, position=position)
        assert play(member).results == ((destroy, member),)
        assert play(member, targets={}).permitted is None
        assert play(member, targets={(1, 'victim'): member, (3, 'pick'): member}).permitted is False
        assert play(replace(member, position=1)).permitted is False
        assert play(replace(member, zone='graveyard')).permitted is False
        for other in (replace(member, identity='other'), replace(member, resolution={'type_line': 'Land'})):
            assert play(member, current={member.identity: other}).resolves is False
        assert play(member).resolves is True


@pytest.mark.parametrize('side', ['you', 'opponent'])
@pytest.mark.parametrize('long', [False, True])
def test_target_and_derived_death_require_the_same_type_and_controller(side, long):
    # Each arm fits the fragment limit even when their union exceeds it.
    suffix = ' -t:land' * (26 if long else 1)
    options = [
        dict(OBJ, zone='battlefield', controller='opponent', fragment=kind + suffix)
        for kind in ('t:artifact', 't:creature')
    ]
    target = named(targeting=True, eligible={'one_of': options})
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('chosen'))
    source = card('Break', 'Instant', 'Destroy target nonland artifact or nonland creature an opponent controls.')
    graph = deck(
        (source, packet(dict(SPELL, targets=[target], effects=[destroy]))),
        (card('Relic', 'Artifact'), packet()),
        (card('Ground', 'Artifact Land'), packet()),
        (card('Scout', 'Creature'), packet()),
        (card('Both', 'Artifact Creature'), packet()),
        watcher('permanent-dies', actor=side, origin='battlefield'),
    )
    assert not graph.gaps, graph.gaps
    (result,) = graph.select(Selector(0, 'permanent-destroyed'))
    member = Member('item', 'object', 1, controller='Ben', zone='battlefield')
    for actor, expected in [('Ada', True), ('Ben', False), (None, None)]:
        assert graph.participants(result, {'chosen': (member,)}, actor=actor).possible is expected
    assert (
        graph.participants(result, {'chosen': (member,)}, actor='Ada', uses={(0, 'subject'): ('other',)}).possible
        is False
    )
    deaths = [p.position for p in graph.traverse().paths if p.source.position == 0 and p.event == 'permanent-dies']
    assert Counter(deaths) == Counter([1, 3, 4] if side == 'opponent' else [])


def transfer(first, second):
    target = named(targeting=True, eligible={'one_of': [first, second]})
    result = dict(RESULT, event='permanent-returned', subject=ref('chosen'))
    text = "Return target artifact or enchantment an opponent controls to its owner's hand."
    return deck((card('Recall', 'Instant', text), packet(dict(SPELL, targets=[target], effects=[result]))))


PERMANENT = dict(OBJ, zone='battlefield', destination='hand', token=False, controller='opponent')


@pytest.mark.parametrize('shared', [True, False])
def test_transfer_checks_the_controller_and_the_guard_of_the_matching_arm(shared):
    first = dict(PERMANENT, fragment='t:artifact -t:land', guards=[authored_guard('event.goaded')])
    second = dict(
        PERMANENT, fragment='t:enchantment', guards=[authored_guard('event.goaded' if shared else 'event.suspected')]
    )
    graph = transfer(first, second)
    assert not graph.gaps, graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    (move,) = graph.select(Selector(0, 'permanent-returned'))
    assert graph.dependency_roles(move) == {'subject': (target,)}
    assert move.output and move.output.destination == 'hand'

    def verify(edge, actor):
        port = edge.output
        assert port and port.actor == actor and port.origin == 'battlefield' and port.token is False

        def eligible(kind, **changes):
            facts = {
                'object': 'item',
                'actor': actor,
                'object_controller': 'opponent',
                'token': False,
                'origin': 'battlefield',
            }
            observed = Observation(port.event, facts | changes, {'item': {'type_line': kind}})
            return observed.check(port, holder=edge.object_id, producer=True)

        assert eligible('Artifact', goaded=True, suspected=False) is True
        assert eligible('Artifact', goaded=False, suspected=True) is False
        assert eligible('Artifact', suspected=True) is None
        assert eligible('Enchantment', goaded=shared, suspected=not shared) is True
        assert eligible('Enchantment', goaded=not shared, suspected=shared) is False
        assert eligible('Artifact Land', goaded=True, suspected=True) is False
        assert eligible('Creature', goaded=True, suspected=True) is False
        assert eligible('Artifact', goaded=True, token=True) is False
        assert eligible('Artifact', goaded=True, actor='opponent' if actor == 'you' else 'you') is False
        if edge is target:
            assert eligible('Artifact', goaded=True, object_controller='you') is False
            assert eligible('Artifact', goaded=True, object_controller=None) is None

    verify(target, 'you')
    verify(move, 'opponent')


@pytest.mark.parametrize(
    'change',
    [
        {'controller': 'you'},
        {'zone': 'graveyard'},
        {'destination': 'exile'},
        {'token': True},
        {'snapshot': 'resolution'},
    ],
)
def test_incompatible_alternative_cannot_borrow_the_first_route(change):
    first = dict(PERMANENT, fragment='t:artifact')
    second = dict(PERMANENT, fragment='t:enchantment') | change
    graph = transfer(first, second)
    assert graph.gaps
    assert not graph.select(Selector(0, 'permanent-returned'))


def test_only_the_owning_mode_can_use_the_announcement():
    choices = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'ready', 'line': 2, 'cost': None}, {'id': 'draw', 'line': 3, 'cost': None}],
    }
    options = [dict(OBJ, zone='battlefield', fragment=f) for f in ('t:artifact', 't:land')]
    slot = named(mode='ready', targeting=True, eligible={'one_of': options})
    source = card('Refresh', 'Instant', 'Choose one —\n• Untap target artifact or land.\n• Draw a card.')

    def build(mode, line):
        untap = dict(RESULT, mode=mode, line=line, event='untap', subject=ref('chosen'))
        draw = dict(DRAW, mode='draw', line=3)
        return deck((source, packet(dict(SPELL, choices=choices, targets=[slot], effects=[untap, draw]))))

    graph = build('ready', 2)
    assert not graph.gaps, graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    (untap,) = graph.select(Selector(0, 'untap'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert target.mode == untap.mode == 'ready'
    assert graph.dependency_roles(untap) == {'subject': (target,)}
    assert draw.mode == 'draw' and not draw.targets and not draw.from_results
    wrong = build('draw', 3)
    assert wrong.gaps and not wrong.select(Selector(0, 'untap'))
