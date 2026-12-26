"""Qualify entrant comparisons through direct construction and actual traversal."""

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.tests.test_typed_guards import operand, predicate
from pipeline.transforms.strategy.token_rules import Cost

ENTRY = 'permanent-enters-battlefield'


def authored_guard(*rules):
    return {'fragment': '', 'bind': list(rules), 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}


def linked_deck(monkeypatch, *, snapshot='objects', cause=True, additional_cause=False):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    source = card(
        'Kodama of the East Tree',
        'Legendary Creature — Spirit',
        "Reach\nWhenever another permanent you control enters, if it wasn't put onto the battlefield "
        'with this ability, '
        'you may put a permanent card with equal or lesser mana value from your hand onto the battlefield.',
    )
    source['cmc'] = 6
    second = dict(source, name='Second holder', oracle_id='second-holder')
    small = card('Small', 'Creature')
    small['cmc'] = 2
    large = card('Large', 'Creature')
    large['cmc'] = 4
    cause_rule = predicate(operand('event', 'source_ability'), 'ne', operand('action', 'source_ability'))
    limit = predicate(operand('candidate', 'mana_value', snapshot), 'lte', operand('trigger', 'mana_value', snapshot))
    incoming = trigger(ENTRY, subject='other', guards=[authored_guard(cause_rule)] if cause else [])
    subject = dict(OBJ, controller='you', zone='hand', destination='battlefield', token=False, snapshot=snapshot)
    effect = dict(RESULT, event=ENTRY, subject=subject, tapped=None, guards=[authored_guard(limit)])
    action = dict(TRIGGER, line=2, triggers=[incoming], effects=[effect])
    reach = dict(BASE, keyword={'name': 'reach', 'clause': 'Reach', 'value': None, 'mana': None, 'land_type': None})
    first = packet(action, keywords=[reach])
    if additional_cause:
        source['oracle_text'] += '\n{1}: Put a permanent card from your hand onto the battlefield.'
        activation = dict(ACT, line=3, cost=Cost(mana='{1}').model_dump(), effects=[dict(effect, guards=[])])
        first = packet(action, activation, keywords=[reach])
    docs = [first, packet(action, keywords=[reach]), packet(), packet()]
    cards = [source, second, small, large]
    saved = {c['oracle_id']: record(c, d) for c, d in zip(cards, docs, strict=True)}
    compiled = compile_graph(cards, saved, set(load_assets().events))
    assert not any(2 in gap.lines for gap in compiled.gaps)
    return compiled.traverse()


def incoming(graph, entrant=2, holder=0):
    return next(
        p
        for p in graph.paths
        if p.source.position == entrant and p.source.line == 0 and p.target.position == holder and p.event == ENTRY
    )


def assignments(paths):
    return {(p.source.position, p.target.position, p.position) for p in paths}


def test_downstream_uses_this_entrant_and_rejects_this_producing_ability(monkeypatch):
    graph = linked_deck(monkeypatch)
    first = incoming(graph)
    steps = graph.downstream(first)
    assert (0, 1, 2) in assignments(steps)
    assert all(p.position != 3 for p in steps)
    assert all(p.target.position != 0 for p in steps)
    assert (0, 1, 3) in assignments(graph.downstream(incoming(graph, entrant=3)))
    # The first output belongs to holder 0; holder 1 can trigger on it.
    step = next(p for p in steps if p.target.position == 1 and p.position == 2)
    assert (1, 0, 2) in assignments(graph.downstream(step))
    # Binding the same entrant under a second holder does not collapse ability identity.
    assert (1, 0, 2) in assignments(graph.downstream(incoming(graph, holder=1)))


def test_supplied_resolution_cannot_borrow_printed_values_or_another_entrant(monkeypatch):
    graph = linked_deck(monkeypatch, snapshot='resolution')
    first = incoming(graph)
    assert graph.downstream(first) == ()
    assert assignments(graph.downstream(first, resolution={'2': {'cmc': 2}, '3': {'cmc': 4}})) == {(0, 1, 2)}
    assert graph.downstream(first, resolution={'3': {'cmc': 4}}) == ()
    assert (0, 1, 3) in assignments(graph.downstream(first, resolution={'2': {'cmc': 4}, '3': {'cmc': 1}}))
    assert graph.downstream(first, resolution={'2': {'cmc': None}, '3': {'cmc': 1}}) == ()


def test_removing_cause_guard_allows_same_holder_but_keeps_the_value_limit(monkeypatch):
    graph = linked_deck(monkeypatch, cause=False)
    steps = graph.downstream(incoming(graph))
    assert {(0, 0, 2), (0, 1, 2)} <= assignments(steps)
    assert all(p.position != 3 for p in steps)


def test_another_immediate_cause_on_the_same_holder_can_trigger(monkeypatch):
    graph = linked_deck(monkeypatch, additional_cause=True)
    assert any(
        p.source.position == p.target.position == 0 and p.source.line == 3 and p.target.line == 2 and p.position == 2
        for p in graph.paths
    )
