"""A chapter belongs to the controller at placement, even with no chosen targets."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import migrate_costs
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_entry_bindings import issue
from pipeline.transforms.strategy.tests.test_wc_saga_evidence import search_chapter


@pytest.fixture
def chapters(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')

    def packet(*abilities):
        raw = dict(EMPTY, abilities=list(abilities))
        return Extraction.model_validate(issue(migrate_costs(raw)) if CANONICAL else raw)

    source, issuer, activation, _ = chapter()
    archive, search = search_chapter()
    graph = deck((source, packet(issuer, activation)), (archive, packet(search)))
    assert not graph.gaps
    return graph


def proposal(edge, controller: str | None = 'A', **changes):
    holder = edge.object_id
    facts = {
        'actor': 'opponent',
        'object': holder,
        'object_controller': controller,
        'counter_kind': 'lore',
        'amount': 3,
    }
    placement = Observation('counter-placed', facts | changes, {}, completed=True)
    return Observation(
        edge.output.event,
        {'source': holder, 'source_controller': 'A', 'actor': 'you'},
        {},
        resolution={holder: {'controller': 'B', 'counters': 0}},
        action=edge.source_id,
        trigger=placement,
    )


@pytest.mark.parametrize('position,event', [(0, 'ability-granted'), (1, 'search-library')])
def test_empty_assignment_keeps_the_chapter_controller(chapters, position, event):
    (edge,) = chapters.select(Selector(position, event))

    def check(actor, request):
        return chapters.participants(edge, {}, actor=actor, context=request.context(), stack_identity='slot').possible

    request = proposal(edge)
    assert check('A', request) is True
    assert check('B', request) is False
    other = proposal(edge, 'B', actor='you')
    assert check('B', replace(other, facts=dict(other.facts, source_controller='B'))) is True
    assert check(None, request) is None
    assert check('A', proposal(edge, None)) is None
    assert check('A', proposal(edge, 'either')) is None
    assert check('A', proposal(edge, object='other')) is False
    assert check('A', proposal(edge, counter_kind='charge')) is False
    assert request.trigger is not None
    assert check('A', replace(request, trigger=replace(request.trigger, event='became-tapped'))) is False
    (use,) = chapters.select(Selector(0, 'mana-produced'))
    assert check('A', replace(request, action=use.source_id)) is False
    assert check('A', request) is True


def test_chapter_does_not_own_the_later_activation(chapters):
    (grant,) = chapters.select(Selector(0, 'ability-granted'))
    (use,) = chapters.select(Selector(0, 'mana-produced'))
    assert chapters.requires(use) == (grant,)
    request = proposal(use)
    context = replace(request, facts=dict(request.facts, source_controller='B')).context()
    assert chapters.participants(use, {}, actor='B', context=context).possible is True


@pytest.mark.skipif(not CANONICAL, reason='Pending participant evidence uses the canonical contract')
def test_untargeted_result_keeps_the_controller_after_control_changes(chapters):
    (find,) = chapters.select(Selector(1, 'search-library'))
    (grant,) = chapters.select(Selector(0, 'ability-granted'))

    def permitted(controller, issuer=find):
        proof = ParticipantEvidence(issuer, {}, {}, 'A')
        original = proposal(find, controller)
        assert original.resolution is not None
        artifact = {'type_line': 'Artifact', 'mana_cost': '{1}'}
        request = replace(
            original,
            facts=dict(original.facts, object='x', origin='library', object_owner='A', token=False),
            objects={'x': artifact},
            resolution=dict(original.resolution, x=artifact),
            participants=proof,
        )
        return chapters.replace_pending(find, request, ()).permitted

    assert permitted('A') is True
    assert permitted('B') is False
    assert permitted(None) is None
    assert permitted('A', grant) is False
    assert permitted('A') is True
