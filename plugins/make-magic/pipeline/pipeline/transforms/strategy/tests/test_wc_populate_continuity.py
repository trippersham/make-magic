"""A copy depends on one surviving token maker, even after independent actions move."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, TOKEN, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged
from pipeline.transforms.strategy.tests.test_wc_populate import COPY, SOURCE, document, supplier
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(params=['named', 'implicit'])
def build(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    choice = document() if request.param == 'named' else document(None, dict(COPY, subject=TOKEN))
    source, doc = supplier('One')
    maker = dict(source, type_line='Artifact', oracle_text='{T}: Create two Spirits.\n{T}: Draw a card.')
    tap = dict(ACT, cost=Cost(tap=True).model_dump())

    def compile_deck(reverse=False, event='token-created'):
        actions = [dict(tap, effects=doc.abilities[0].effects), dict(tap, line=2, effects=[DRAW])]
        if reverse:
            actions.reverse()
        graph = deck((SOURCE, choice), (maker, packet(*actions, tokens=doc.tokens)), supplier('Two'), watcher(event))
        assert not graph.gaps and not graph.incomplete
        first, second = graph.select(Selector(0, 'token-created'))
        assert first.template and second.template
        assert (first.template[0], second.template[0]) == (1, 2)
        (listener,) = graph.select(Selector(3, trigger=event))
        return graph, first, second, listener

    return compile_deck


def proposal(edge):
    original = f'token:{edge.template}'
    spirit = {'type_line': 'Creature — Spirit'}
    member = Member(original, 'object', controller='A', zone='battlefield', token=True, resolution=spirit)
    slots = {slot.id: (member,) for slot in edge.declaration.targets}
    facts = {'actor': 'you', 'object_controller': 'A', 'token': True, 'object': 'new', 'original': original}
    evidence = ParticipantEvidence(edge, slots, {}, 'A')
    return Observation('token-created', facts, {'new': spirit}, participants=evidence)


def check(graph, edge, listener, pending, expected):
    outcome = graph.replace_pending(edge, pending, ())
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is (expected is True)
    assert graph.matches_outcome(listener, outcome) is expected
    return outcome


def test_independent_order_preserves_the_binding_and_its_proof(build):
    before, first, _, _ = build()
    moved, other, _, _ = build(True)
    assert first.template != other.template and first.conditions != other.conditions
    for reverse in (False, True, False):
        graph, copy, sibling, listener = build(reverse)
        pending = proposal(copy)
        check(graph, copy, listener, pending, True)
        for facts, expected in (
            ({'original': f'token:{sibling.template}'}, False),
            ({'source': str(sibling.template[0])}, False),
            ({'original': None}, None),
        ):
            check(graph, copy, listener, replace(pending, facts=pending.facts | facts), expected)
        check(graph, copy, listener, pending, True)
    original = before.traverse()
    assert len(original.paths) == 4
    unchanged(original, moved.traverse())
    unchanged(original, build()[0].traverse())


@pytest.mark.parametrize('change', ['condition', 'path', 'template', 'payment', 'source'])
def test_only_the_bound_maker_label_can_move(build, change):
    graph, first, second, _ = build()
    original = graph.traverse()
    saved = json.loads(json.dumps(snapshot(original)))
    candidate = deepcopy(saved)
    index = next(i for i, path in enumerate(original.paths) if path.source is first)
    path = candidate['paths'][index]
    edge = candidate['refs'][path['source']]
    if change == 'condition':
        edge['conditions'][-1] += ' Only during your turn.'
    elif change == 'path':
        path['conditions'][-1] += ' Only during your turn.'
    elif change == 'template':
        edge['template'] = list(second.template)
        edge['conditions'] = path['conditions'] = list(second.conditions)
    elif change == 'payment':
        edge['payment_id'] = [0, 77]
    else:
        maker = next(a for a in candidate['refs'] if a['position'] == 1 and a['branch'] == first.template[2])
        maker['source_id'][-1] += 1
    result = compare_graphs(original, candidate)
    assert result == compare_graphs(saved, candidate)
    assert index in result.paths.lost
    assert bool(result.abilities.lost) is (change != 'path')
    assert not compare_graphs(original, saved).paths.lost


def projections(graph, first, sibling):
    """Keep the consumer and the other maker intact. Stale lookups do not establish membership."""
    key = first.template
    maker = graph._makers[key]
    missing = tuple(a for a in graph.abilities if a is not maker)
    tokens = tuple(t for t in graph.tokens if t.maker != key)
    makers = {k: a for k, a in graph._makers.items() if k != key}
    subjects = {k: v for k, v in graph._subjects.items() if k != key}
    yield replace(
        graph,
        abilities=missing,
        tokens=tokens,
        _makers=makers,
        _subjects=subjects,
        _ordinary=tuple(p for p in graph._ordinary if p[0] is not maker),
    )
    yield replace(graph, abilities=missing)
    yield replace(graph, tokens=tokens)
    yield replace(graph, _makers=makers)
    yield replace(graph, _subjects=subjects)
    yield replace(graph, _withheld=graph._withheld | {key})
    yield replace(graph, sources=tuple(s for s in graph.sources if s.position != maker.position))
    yield replace(graph, _makers=graph._makers | {key: replace(maker)})
    yield replace(graph, _makers=graph._makers | {key: graph._makers[sibling.template]})


def assert_copy_path(graph, edge, event, supported):
    result = observe(graph, Selector(0, 'token-created'), Selector(3, trigger=event), participant=('token', edge.key))
    result.verify()
    assert result.status == ('supported' if supported else 'unknown')
    assert bool(result.witnesses) is supported
    assert any(path.source is edge for path in graph.traverse().paths) is supported


@pytest.mark.parametrize('event', ['token-created', 'creature-enters-battlefield'])
def test_traversal_requires_the_same_supplier_as_occurrence_evidence(build, event):
    graph, first, sibling, _ = build(event=event)
    assert_copy_path(graph, first, event, True)
    for view in projections(graph, first, sibling):
        assert_copy_path(view, sibling, event, True)
        assert_copy_path(view, first, event, False)
    assert_copy_path(graph, first, event, True)


@pytest.mark.parametrize('event', ['token-created', 'creature-enters-battlefield'])
@pytest.mark.parametrize('completed', [False, True])
def test_missing_supplier_blocks_only_its_copy_and_completed_receipt(build, completed, event):
    graph, first, sibling, listener = build(event=event)
    pending = proposal(first)
    receipt = check(graph, first, listener, pending, True)
    for view in projections(graph, first, sibling):
        check(view, sibling, listener, proposal(sibling), True)
        if completed:
            assert view.matches_outcome(listener, receipt) is None
        else:
            check(view, first, listener, pending, None)
    check(graph, first, listener, pending, True)
    assert graph.matches_outcome(listener, receipt) is True


def test_completed_copy_still_needs_its_own_source_and_original(build):
    graph, first, sibling, listener = build()
    receipt = check(graph, first, listener, proposal(first), True)
    seen = receipt.observed
    assert seen and seen.completed
    wrong = str(sibling.template[0])
    for changed in (
        replace(seen, facts=seen.facts | {'source': wrong}),
        replace(seen, action=graph._makers[sibling.template].source_id),
    ):
        assert graph.matches_outcome(listener, replace(receipt, observed=changed)) is False
    for field, value in [('source', wrong), ('original', f'token:{sibling.template}')]:
        proposed = replace(receipt.proposed, facts=receipt.proposed.facts | {field: value})
        changed = replace(seen, facts=seen.facts | {field: value})
        assert graph.matches_outcome(listener, replace(receipt, proposed=proposed, observed=changed)) is False
    assert graph.matches_outcome(listener, receipt) is True


@pytest.mark.parametrize('event', ['token-created', 'creature-enters-battlefield'])
def test_template_is_required_even_if_a_projection_removes_the_link(build, event):
    graph, first, sibling, listener = build(event=event)
    pending = proposal(first)
    check(graph, first, listener, pending, True)
    unlinked = replace(first, template=None)

    def project(edge):
        return unlinked if edge is first else edge

    view = replace(
        graph,
        abilities=tuple(map(project, graph.abilities)),
        _makers={key: project(edge) for key, edge in graph._makers.items()},
        _ordinary=tuple((project(edge), port) for edge, port in graph._ordinary),
    )
    assert_copy_path(view, unlinked, event, False)
    assert_copy_path(view, sibling, event, True)
    assert_copy_path(graph, first, event, True)
    assert pending.participants
    for name in (first.template, None, sibling.template):
        reference = f'token:{name}' if name else None
        evidence = replace(pending.participants, edge=unlinked)
        request = replace(pending, participants=evidence, facts=pending.facts | {'original': reference})
        check(view, unlinked, listener, request, None)
    check(view, sibling, listener, proposal(sibling), True)
    check(graph, first, listener, pending, True)


@pytest.mark.parametrize('event', ['token-created', 'creature-enters-battlefield'])
def test_completed_evidence_cannot_bypass_a_withheld_participant(build, event):
    graph, first, sibling, listener = build(event=event)
    pending = proposal(first)
    receipt = check(graph, first, listener, pending, True)
    unavailable = replace(graph, _withheld=graph._withheld | {first.key})
    assert_copy_path(unavailable, first, event, False)
    assert_copy_path(unavailable, sibling, event, True)
    assert_copy_path(graph, first, event, True)
    check(unavailable, first, listener, pending, None)
    assert unavailable.matches_outcome(listener, receipt) is None
    check(unavailable, sibling, listener, proposal(sibling), True)
    blocked = replace(graph, _withheld=graph._withheld | {listener.key})
    assert blocked.matches_outcome(listener, receipt) is None
    assert graph.matches_outcome(listener, receipt) is True


def test_changing_the_link_alone_cannot_change_the_original_of_a_created_token(build):
    graph, first, sibling, listener = build()
    crossed = replace(first, template=sibling.template)
    view = replace(
        graph,
        abilities=tuple(crossed if edge is first else edge for edge in graph.abilities),
        _makers={key: crossed if edge is first else edge for key, edge in graph._makers.items()},
        _ordinary=tuple((crossed if edge is first else edge, port) for edge, port in graph._ordinary),
    )
    check(view, crossed, listener, proposal(crossed), None)
    check(view, sibling, listener, proposal(sibling), True)
    check(graph, first, listener, proposal(first), True)
