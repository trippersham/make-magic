"""A nested typed reference also names the supplier, regardless of local spelling."""

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
from pipeline.transforms.strategy.result_references import ReferenceLabels
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_participants import built
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force
from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged


@pytest.fixture
def use_direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def build(source, action, **labels):
    doc = packet(action)
    wire = doc.model_dump_json(by_alias=True, context=ReferenceLabels(labels))
    graph = deck((source, type(doc).model_validate_json(wire)))
    assert not graph.gaps
    return graph.traverse()


def test_replacement_pending_and_outcome_are_local_names(use_direct):
    source = card('Counter', 'Instant', FORCE)
    original = build(source, force())
    renamed = build(source, force(), countered='first', exiled='second')
    assert {e.replacement.role for e in original.abilities if e.replacement} == {'cause', 'replacement'}
    unchanged(original, renamed)
    assert compare_graphs(original, build(source, force(replacement=False))).abilities.lost
    unchanged(original, build(source, force()))


def test_the_library_owner_comes_from_the_same_selection_under_a_new_name(use_direct):
    source = card('Shift', 'Instant', 'Exile target creature. Its controller manifests the top card of their library.')
    _, edge = built(owner=ref('target_1', via='controller-before-move'))
    original = build(source, edge.declaration)
    renamed = build(source, edge.declaration, target_1='victim', selected='top')
    unchanged(original, renamed)


def test_a_choice_without_a_consumer_still_restricts_the_selecting_action(use_direct):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL
    from pipeline.transforms.strategy.tests.test_participant_assignments import A, B
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    source = card('Study', 'Instant', 'Choose two creatures. Untap the first.')

    def study(second):
        slots = [named(), named(second)] if second else [named()]
        action = dict(SPELL, targets=slots, effects=[dict(RESULT, event='untap', subject=ref('chosen'))])
        graph = deck(
            (source, packet(action)), (card('First', 'Creature'), packet()), (card('Second', 'Creature'), packet())
        )
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'untap'))
        assert graph.participants(edge, {'chosen': (A,)}).possible is (None if second else True)
        if second:
            assert graph.participants(edge, {'chosen': (A,), second: (B,)}).possible is True
        return graph.traverse()

    before, missing = study('other'), study(None)
    for left, right in [(before, missing), (missing, before)]:
        delta = compare_graphs(left, right)
        assert delta.abilities.lost == delta.abilities.gained == (0,)
    unchanged(before, study('different'))
    unchanged(before, study('other'))
