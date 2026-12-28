"""CR 115.5 applies to the acting stack occurrence, including a copy choosing targets."""

from dataclasses import replace
from typing import Literal

import pytest

from pipeline.transforms.strategy.delayed_draws import Upkeep
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.provision_copies import retarget
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_delayed_draws import scheduled
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def counter(kind, *, activated=False, targeting=True, copy=False, count=None):
    """Use the admitted counter and copy provisions with a single stack selection."""
    eligible = {'kind': kind, 'controller': 'either', 'fragment': '', 'guards': []}
    if kind == 'spell':
        eligible['zone'] = 'stack'
    slot = named('target_1', targeting=targeting, eligible=eligible, count=count)
    event = f'{kind}-countered'
    effect = dict(RESULT, event=event, subject=ref('target_1'), unrestricted=True, optional=False)
    text = f'Counter target {kind}.' if targeting else f'Choose a {kind}. Counter it.'
    action = dict(ACT, cost=Cost(tap=True).model_dump()) if activated else SPELL
    effects = [effect]
    if activated:
        text = '{T}: ' + text
    if copy:
        template, document = candidate_graph('spell', copy_role='copy')
        text += ' ' + template.cards[0]['oracle_text'].split('. ', 1)[1]
        effects.extend(document.model_dump(by_alias=True)['abilities'][0]['effects'][1:])
        event = 'spell-copied'
    source = card('Interruption', 'Artifact' if activated else 'Sorcery' if copy else 'Instant', text)
    graph = deck((source, packet(dict(action, targets=[slot], effects=effects))))
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, event))
    return graph, edge


def target(identity, kind: Literal['object', 'spell', 'ability'] = 'spell'):
    return {'target_1': (Member(identity, kind, position=0, zone='stack'),)}


@pytest.mark.parametrize('kind', ['spell', 'ability'])
def test_original_and_changed_target_follow_the_acting_occurrence(kind):
    graph, edge = counter(kind, activated=kind == 'ability')
    for identity, expected in [('other', True), ('acting', False), (None, None), ('other', True)]:
        result = graph.participants(edge, target(identity, kind), stack_identity='acting')
        assert result.participants == {'target_1': expected}
        assert result.possible is expected


@pytest.mark.parametrize('kind', ['spell', 'ability'])
def test_position_holder_and_target_facts_cannot_supply_the_actor(kind):
    graph, edge = counter(kind, activated=kind == 'ability')
    member = Member('chosen', kind, 0, zone='stack', facts={'stack_identity': 'decoy', 'cast_id': 'decoy'})
    assert graph.participants(edge, {'target_1': (member,)}).possible is None
    assert graph.participants(edge, target(edge.object_id, kind), stack_identity='distinct').possible is True


@pytest.mark.parametrize('kind', ['spell', 'ability'])
def test_nontargeting_choice_allows_the_acting_occurrence(kind):
    graph, edge = counter(kind, activated=kind == 'ability', targeting=False)
    assert graph.participants(edge, target('acting', kind), stack_identity='acting').possible is True
    assert graph.participants(edge, target('acting', kind)).possible is True


def test_complete_pool_excludes_self_before_counting_eligible_targets():
    graph, edge = counter('spell', count={'kind': 'if-possible', 'amount': 1})
    pools = {'target_1': CandidatePool(target('acting')['target_1'], complete=True)}
    for acting, expected in [('acting', True), ('other', False), (None, None)]:
        result = graph.participants(edge, {'target_1': ()}, stack_identity=acting, pools=pools)
        assert result.possible is expected


@pytest.mark.parametrize(
    ('old', 'new', 'expected'),
    [
        ('other', 'copy', False),
        ('other', 'original', True),
        ('other', 'other', True),
        ('original', 'other', False),
        ('original', None, False),
        ('copy', None, False),
        ('other', None, True),
    ],
)
def test_copy_checks_the_old_and_new_target_against_their_own_occurrences(old, new, expected):
    graph, edge = counter('spell', copy=True)
    (bound,) = graph.provisions
    choice = retarget(
        bound,
        graph,
        edge,
        original_identity='original',
        copy_identity='copy',
        old=target(old),
        new=target(new) if new else None,
    )
    assert choice.possible is expected
    assert choice.changed is (new is not None)


def test_copy_can_change_target_to_an_ability_on_the_same_printing():
    graph, edge = counter('ability', copy=True)
    (bound,) = graph.provisions
    choice = retarget(
        bound,
        graph,
        edge,
        original_identity='original',
        copy_identity='copy',
        old=target('first', 'ability'),
        new=target('second', 'ability'),
    )
    assert choice.possible is True


def test_legal_flag_cannot_replace_the_creating_stack_occurrence():
    graph = scheduled()
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    spell = Member('chosen', 'spell', controller='opponent', zone='stack')
    proposal = Upkeep(creator, 1, 1, True, spell, True)
    for identity, expected in [(None, None), ('chosen', False), ('other', True)]:
        supplied = replace(proposal, stack_identity=identity)
        assert [draw.possible for draw in graph.delayed_draws(supplied)] == [expected, expected]


@pytest.mark.parametrize(
    ('original', 'copy', 'old', 'expected'),
    [
        (None, 'copy', target('old'), None),
        ('original', None, target('old'), None),
        ('original', ' ', target('old'), None),
        ('original', 'copy', target(None), None),
        ('original', 'copy', target('original', 'object'), False),
        ('original', 'copy', target('other', 'ability'), False),
    ],
)
def test_kept_target_requires_the_original_stack_domain_and_proof(original, copy, old, expected):
    graph, edge = counter('spell', copy=True)
    (bound,) = graph.provisions
    choice = retarget(bound, graph, edge, original_identity=original, copy_identity=copy, old=old, new=None)
    assert choice.possible is expected


def test_ability_can_target_its_source_permanent():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ

    slot = named(targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:artifact'))
    effect = dict(RESULT, event='untap', subject=ref('chosen'))
    action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=[slot], effects=[effect])
    graph = deck((card('Key', 'Artifact', '{T}: Untap target artifact.'), packet(action)))
    (edge,) = graph.select(Selector(0, 'untap'))
    holder = Member(edge.object_id, 'object', position=0, zone='battlefield')
    assert graph.participants(edge, {'chosen': (holder,)}).possible is True
