"""Keep each printed multiplier on the same creation through compilation and comparison."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    MAKE,
    SPELL,
    SPIRIT,
    TRIGGER,
    card,
    packet,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_pending_replacement import static
from pipeline.transforms.strategy.token_rules import Cost

DOUBLE = 'If one or more tokens would be created under your control, twice that many tokens are created instead.'
PENDING = Observation(
    'token-created', {'actor': 'you', 'object': 'new', 'token': True}, {'new': {'type_line': 'Creature — Spirit'}}
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def issuer(name, copies, tap_last):
    """Move only the independent declaration. Printed lines and their citations stay fixed."""
    tap = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW])
    rules = [
        static(DOUBLE, trigger('token-created')['match'], {'kind': 'multiply', 'factor': 2}, line=line)
        for line in range(2, 2 + copies)
    ]
    source = card(name, 'Artifact', '\n'.join(['{T}: Draw a card.'] + [DOUBLE] * copies))
    abilities = [*rules, tap] if tap_last else [tap, *rules]
    return source, packet(*abilities)


def build(first, second, *, tap_last=False):
    maker = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    eight = trigger('token-created', guards=[guard('event.amount == 8')])
    graph = deck(
        (card('Maker', 'Sorcery', 'Create two 1/1 Spirit creature tokens.'), maker),
        issuer('First', first, tap_last),
        issuer('Second', second, tap_last),
        watcher('creature-enters-battlefield'),
        (
            card('Eight', 'Enchantment', 'Whenever you create exactly eight tokens, draw a card.'),
            packet(dict(TRIGGER, triggers=[eight], effects=[DRAW])),
        ),
    )
    assert not graph.gaps
    return graph


def check_creation(graph, citations, amount):
    """Use the requested application order regardless of the compiler's enumeration order."""
    (maker,) = graph.select(Selector(0, 'token-created'))
    (listener,) = graph.select(Selector(4, 'draw-a-card'))
    rules = {(m.position, m.line): m for m in graph.modifiers}
    assert len(rules) == len(graph.modifiers) == len(citations)
    modifiers = tuple(rules[c] for c in citations)
    outcome = graph.replace_pending(maker, PENDING, modifiers)
    assert outcome.status == 'modified' and outcome.producer is maker
    assert outcome.applied == tuple(m.key for m in modifiers)
    assert outcome.proposed.facts['amount'] == 2 and not outcome.proposed.completed
    seen = outcome.observed
    assert seen and seen.completed and seen.producer_key == maker.key and seen.cause == maker.source_id
    assert seen.facts['amount'] == amount
    assert seen.facts['actor'] == 'you' and seen.facts['object'] == 'new'
    assert seen.objects['new']['type_line'] == 'Creature — Spirit'
    assert graph.matches_outcome(listener, outcome) is (amount == 8)
    projected = graph.modified_creation(maker, PENDING, modifiers)
    assert projected and projected.producer is maker and projected.result.quantity == amount
    assert projected.applied == outcome.applied
    return graph.traverse()


@pytest.mark.parametrize(
    ('copies', 'citations'),
    [((2, 0), ((1, 2), (1, 3))), ((1, 1), ((1, 2), (2, 2)))],
)
def test_reordering_independent_activation_preserves_both_multipliers(copies, citations):
    before = check_creation(build(*copies), citations, 8)
    after = check_creation(build(*copies, tap_last=True), citations, 8)
    report = compare_graphs(before, after)
    assert any(
        before.paths[i].event == after.paths[j].event == 'creature-enters-battlefield' for i, j in report.paths.matched
    )
    assert not report.changed_evidence
    assert not report.paths.lost and not report.paths.gained
    assert not report.abilities.lost and not report.abilities.gained
    assert all(before.abilities[i].source_id == after.abilities[j].source_id for i, j in report.abilities.matched)
    paired = [before.abilities[i] for i, _ in report.abilities.matched]
    assert sorted((m.position, m.line) for m in paired if m.replacement) == sorted(citations)
    assert compare_graphs(snapshot(before), snapshot(after)) == report
    rebuilt = check_creation(build(*copies, tap_last=True), citations[::-1], 8)
    assert compare_graphs(before, rebuilt) == report


def test_removing_or_moving_a_multiplier_preserves_only_the_surviving_supplier():
    both = check_creation(build(1, 1), ((1, 2), (2, 2)), 8)
    single = check_creation(build(1, 0), ((1, 2),), 4)
    moved = check_creation(build(2, 0), ((1, 2), (1, 3)), 8)

    def citations(graph, indexes):
        return [(graph.abilities[i].position, graph.abilities[i].line) for i in indexes]

    for other, gained in ((single, []), (moved, [(1, 3)])):
        delta = compare_graphs(both, other).abilities
        assert citations(both, delta.lost) == [(2, 2)]
        assert citations(other, delta.gained) == gained
        assert any(
            both.abilities[i].source_id == other.abilities[j].source_id
            and both.abilities[i].position == 1
            and both.abilities[i].line == 2
            for i, j in delta.matched
        )
    # Keep the same line and quantity, changing only which card supplies the multiplier.
    other_only = check_creation(build(0, 1), ((2, 2),), 4)
    transfer = compare_graphs(single, other_only).abilities
    assert citations(single, transfer.lost) == [(1, 2)]
    assert citations(other_only, transfer.gained) == [(2, 2)]

    restored = check_creation(build(1, 1), ((1, 2), (2, 2)), 8)
    recovery = compare_graphs(both, restored)
    assert not recovery.abilities.lost and not recovery.abilities.gained
    assert recovery.paths.matched and not recovery.changed_evidence


def test_one_installation_cannot_apply_twice_or_reopen_a_completed_creation():
    graph = build(2, 0)
    (maker,) = graph.select(Selector(0, 'token-created'))
    first, second = graph.modifiers
    for repeated in ((first, first), (first, second, first)):
        rejected = graph.replace_pending(maker, PENDING, repeated)
        assert rejected.status == 'rejected' and not rejected.applied and rejected.observed is None
        assert graph.modified_creation(maker, PENDING, repeated) is None

    # An unmodified receipt still has exactly the proposed amount. Only its completion bars reuse.
    receipt = graph.replace_pending(maker, PENDING, ()).observed
    assert receipt and receipt.completed and receipt.facts['amount'] == 2
    assert graph.replace_pending(maker, receipt, graph.modifiers).status == 'rejected'
    assert graph.modified_creation(maker, receipt, graph.modifiers) is None
    check_creation(graph, ((1, 2), (1, 3)), 8)


def test_missing_actor_and_wrong_producer_give_different_listener_decisions():
    graph = build(1, 1)
    (maker,) = graph.select(Selector(0, 'token-created'))
    (listener,) = graph.select(Selector(4, 'draw-a-card'))
    missing = replace(PENDING, facts={'object': 'new', 'token': True})
    wrong = replace(PENDING, producer_key=graph.modifiers[0].key)
    for proposal, status, decision in ((missing, 'unknown', None), (wrong, 'rejected', False)):
        for modifier in graph.modifiers:
            assert graph.matches_replacement(modifier, maker, proposal) is decision
        outcome = graph.replace_pending(maker, proposal, graph.modifiers)
        assert outcome.status == status and outcome.permitted is decision
        assert outcome.observed is None and not outcome.applied
        assert graph.matches_outcome(listener, outcome) is decision
        assert graph.modified_creation(maker, proposal, graph.modifiers) is None
    check_creation(graph, ((1, 2), (2, 2)), 8)
