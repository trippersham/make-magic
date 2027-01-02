"""CR 702.116. A proposed Myriad creation needs the attack of its own bearer."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.myriad_rules import Choice
from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_myriad import attack, body, gear, maker, proposal


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def check(graph, edge, pending, expected):
    (listener,) = graph.select(Selector(3, trigger='creature-enters-battlefield'))
    valid, _ = graph.bind_pending(edge, pending)
    outcome = graph.replace_pending(edge, pending, ())
    assert valid is expected
    assert outcome.permitted is expected
    assert graph.matches_outcome(listener, outcome) is expected
    if expected is True:
        assert outcome.observed and outcome.observed.producer_key == edge.key
        assert outcome.observed.facts['object'] == 'T'
    else:
        assert outcome.observed is None


def creation(graph, edge, declaration):
    result = proposal(graph, Choice('Cy', 'T'), edge=edge, declaration=declaration)
    assert result.possible and result.cleanup
    (entry,) = result.entries
    assert not graph.combat_triggers(edge, [entry]).triggers
    return replace(entry, event='token-created')


def test_two_equipped_attackers_cannot_exchange_declarations():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    assert not graph.gaps
    first, second = maker(graph), maker(graph, 2)
    a = attack(attacking=True)
    b = replace(attack(object='2', attached_to='2', attacking=True), objects=a.objects | {'2': graph.cards[2]})
    one, two = creation(graph, first, a), creation(graph, second, b)
    for edge, own, other in [(first, one, b), (second, two, a)]:
        check(graph, edge, own, True)
        assert proposal(graph, Choice('Cy', 'T'), edge=edge, declaration=other).possible is False
        check(graph, edge, replace(own, trigger=other), False)
        check(graph, edge, own, True)


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'source': '2'}, False),
        ({'declared': False}, False),
        ({'attacking': False}, False),
        ({'attachment': '2'}, False),
        ({'attached_to': '2'}, False),
        ({'attached_to': None}, None),
        ({'declared': None}, None),
        ({'occurrence': None}, None),
        ({'object_controller': None}, None),
    ],
)
def test_pending_and_dedicated_queries_check_the_same_attack(change, expected):
    graph = deck(gear(), body(), gear('Spare'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    a = replace(attack(attacking=True, source='1'), resolution={'0': {'attached_to': None}})
    own = creation(graph, edge, a)
    check(graph, edge, own, True)
    other = replace(a, facts=a.facts | change)
    assert proposal(graph, Choice('Cy', 'T'), declaration=other).possible is expected
    check(graph, edge, replace(own, trigger=other), expected)
    check(graph, edge, own, True)


def test_creation_stays_with_its_combat_and_controller_even_for_printed_myriad():
    graph = deck(gear(), body(printed=True), body('Other'), watcher('creature-enters-battlefield'))
    (native,) = [edge for edge in graph.select(Selector(1, 'token-created')) if not edge.granted_by]
    a = attack(attacking=True)
    for edge in (native, maker(graph)):
        own = creation(graph, edge, a)
        check(graph, edge, own, True)
        check(graph, edge, replace(own, trigger=None), None)
        for change in ({'occurrence': 'combat-b'}, {'object_controller': 'Eve'}):
            check(graph, edge, replace(own, trigger=replace(a, facts=a.facts | change)), False)
            check(graph, edge, replace(own, facts=own.facts | change), False)
        check(graph, edge, replace(own, facts=own.facts | {'occurrence': None}), None)
        check(graph, edge, own, True)


def test_copy_of_the_holder_requires_its_own_declaration():
    graph = deck(gear(), body(), gear('Spare'), watcher('creature-copied'))
    (edge,) = graph.select(Selector(1, 'creature-copied', grant=maker(graph).granted_by))
    (listener,) = graph.select(Selector(3, trigger='creature-copied'))
    a = attack()
    facts = {'object': '1', 'actor': 'you', 'occurrence': 'combat-a'}
    for incoming, expected in [
        (a, True),
        (attack(attachment='2'), False),
        (attack(declared=False), False),
        (attack(occurrence='combat-b'), False),
        (None, None),
        (a, True),
    ]:
        pending = Observation('creature-copied', facts, a.objects, trigger=incoming)
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)
        assert graph.matches_outcome(listener, outcome) is expected


def test_lost_grant_keeps_printed_myriad_and_an_entry_cannot_declare():
    graph = deck(gear(), body(printed=True), body('Other'), watcher('creature-enters-battlefield'))
    granted = maker(graph)
    (native,) = [edge for edge in graph.select(Selector(1, 'token-created')) if not edge.granted_by]
    own = creation(graph, granted, attack())
    printed = creation(graph, native, attack(attached_to=None))
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a.key != granted.granted_by))
    check(graph, granted, own, True)
    check(missing, granted, own, False)
    check(missing, native, printed, True)
    for changes in ({'declared': True}, {'attacking': False}, {'tapped': False}):
        check(graph, granted, replace(own, facts=own.facts | changes), False)
    check(graph, granted, own, True)


def test_attack_citations_must_identify_the_bearer_when_supplied():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    sources = {a.object_id: a for a, port in graph.supplies if port.event == 'creature-attacks'}
    first, second = sources['1'], sources['2']
    a = replace(attack(), cause=first.source_id, producer_key=first.key)
    # A proposal cites the right bearer without asserting a completed occurrence.
    assert not graph.combat_triggers(edge, [a]).triggers
    assert graph.combat_triggers(edge, [replace(a, completed=True)]).triggers
    own = creation(graph, edge, a)
    check(graph, edge, own, True)
    for other in (
        replace(a, cause=second.source_id),
        replace(a, producer_key=second.key),
        replace(a, action=second.source_id),
    ):
        assert proposal(graph, Choice('Cy', 'T'), declaration=other).possible is False
        check(graph, edge, replace(own, trigger=other), False)
    check(graph, edge, own, True)


def test_pending_copy_cannot_attack_the_original_defending_player():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    own = creation(graph, edge, attack())
    excluded = attack(attack_target_kind='player', attack_target='Cy', defending_player='Cy')
    check(graph, edge, own, True)
    assert proposal(graph, Choice('Cy', 'T'), declaration=excluded).possible is False
    check(graph, edge, replace(own, trigger=excluded), False)
    check(graph, edge, own, True)


def test_pending_creation_needs_the_matching_copy_edge():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    own = creation(graph, edge, attack())
    (copy,) = graph.select(Selector(1, 'creature-copied'))
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a is not copy))
    assert proposal(missing, Choice('Cy', 'T')).possible is False
    check(missing, edge, own, False)
    check(graph, edge, own, True)


def test_pending_attacker_must_attack_the_chosen_opponent_or_their_planeswalker():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    a = replace(attack(), resolution={'plane': {'type_line': 'Planeswalker', 'controller': 'Cy'}})
    own = creation(graph, edge, a)
    (entry,) = proposal(graph, Choice('Cy', 'T', 'plane'), declaration=a).entries
    walker = replace(entry, event='token-created')
    check(graph, edge, own, True)
    check(graph, edge, walker, True)
    for candidate, change in [
        (own, {'attack_target': 'Ada'}),
        (own, {'attack_target_actor': 'you'}),
        (walker, {'defending_player': 'Di'}),
        (walker, {'attack_target_kind': 'battle'}),
    ]:
        check(graph, edge, replace(candidate, facts=candidate.facts | change), False)
    check(graph, edge, replace(walker, trigger=attack()), None)
    check(graph, edge, walker, True)


def test_pending_copy_uses_the_same_opponent_evidence_as_the_election():
    graph = deck(gear(), body(), body('Other'), watcher('creature-enters-battlefield'))
    edge = maker(graph)
    pending = creation(graph, edge, attack())
    assert proposal(graph, Choice('Eve', 'T')).possible is False
    check(
        graph, edge, replace(pending, facts=pending.facts | {'attack_target': 'Eve', 'defending_player': 'Eve'}), False
    )
    check(graph, edge, replace(pending, facts={k: v for k, v in pending.facts.items() if k != 'opponents'}), None)
    check(graph, edge, pending, True)
