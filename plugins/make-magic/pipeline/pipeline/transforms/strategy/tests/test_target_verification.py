"""Replay saved instruction shapes, then break the evidence on one cited action."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.conditional_edges import conditional_graph
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.semantic_verification import Obligation
from pipeline.transforms.strategy.target_verification import ClosedSource, verify_target
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

TARGET = 'became-target'
DESTROY = end('permanent-destroyed', 'deck', 't:creature', 'either', origin='battlefield')
SWEEP = ClosedSource(
    targets=False,
    required=(
        Obligation(
            id='sweep',
            why='Destroy all creatures affects each without selecting a permanent.',
            line=2,
            match={'output': 'permanent-destroyed', 'trigger': None},
            expect={'kind': 'spell', 'output.fragment': 't:creature', 'output.actor': 'either'},
        ),
    ),
)


def panel(tmp_path, source, instructions):
    """Admit one saved source and a cast-only listener using the actual reader."""
    hero = card(
        'Hero of Iroas',
        'Creature',
        'Whenever you cast a spell that targets this creature, put a +1/+1 counter on this creature.',
    )
    trigger = end(TARGET, 'self', guards=[{'bind': {'targeting_kind': 'spell', 'targeting_cast': True}}])
    reward = action(end('counter-placed', 'self'), kind='triggered', targets=False, trigger=trigger)
    reward['effects'][0]['relation'] = 'same'
    deck = [source, hero]
    graph = read(tmp_path, deck, Author(**{source['name']: instructions, hero['name']: [reward]}))
    return graph, load_store(tmp_path).cards, deck


def test_only_reviewed_complete_sweep_gets_absence_credit(tmp_path):
    source = card('Supreme Verdict', 'Sorcery', "This spell can't be countered.\nDestroy all creatures.")
    graph, records, _ = panel(tmp_path, source, [action(DESTROY, line=2, kind='spell', targets=False)])

    def check(g, closed: ClosedSource | None = SWEEP):
        return verify_target(g, records, (0, 2), (1, 1), expected=False, closed=closed)

    assert not graph.paths and 0 in graph.incomplete  # The unrelated first line has no receipt.
    assert check(graph) == 'absence'
    assert check(graph, None) == 'missing'
    assert check(graph, ClosedSource(targets=False, required=())) == 'missing'
    for pos in (0, 1):
        assert check(replace(graph, abilities=tuple(a for a in graph.abilities if a.position != pos))) == 'missing'
    # A death projection is not a replacement for the cited destroy instruction.
    rest = tuple(a for a in graph.abilities if not a.output or a.output.event != 'permanent-destroyed')
    assert check(replace(graph, abilities=rest)) == 'missing'
    other = replace(graph.abilities[0], branch='alternative', action_id=(0, 7))
    assert check(replace(graph, abilities=(*graph.abilities, other))) == 'unknown'


@pytest.mark.parametrize('fields', [{}, {'targets': True}, {'targets': False}])
def test_missing_label_conflict_or_unsupported_line_cannot_certify_a_sweep(tmp_path, fields):
    source = card('Supreme Verdict', 'Sorcery', "This spell can't be countered.\nDestroy all creatures.")
    graph, records, deck = panel(tmp_path, source, [action(DESTROY, line=2, kind='spell', **fields)])
    if fields.get('targets') is False:
        record = records[source['oracle_id']]
        data = record.model_dump(by_alias=True)
        data['extraction']['unsupported'].append(2)
        records[source['oracle_id']] = type(record).model_validate(data)
        graph = conditional_graph(deck, records, set(load_assets().events))
    assert any(a.position == 0 and a.output for a in graph.abilities)
    assert verify_target(graph, records, (0, 2), (1, 1), expected=False, closed=SWEEP) == 'unknown'


@pytest.mark.parametrize(
    'name,kind,rule,clause,verdict',
    [
        ('Swiftfoot Boots', 'Artifact — Equipment', 'equip', 'Equip {1}', 'incompatible'),
        ("Shardmage's Rescue", 'Enchantment — Aura', 'enchant', 'Enchant creature you control', 'positive'),
    ],
)
def test_targeting_alias_needs_a_real_conflict_or_cast_path(tmp_path, name, kind, rule, clause, verdict):
    graph, records, _ = panel(tmp_path, card(name, kind, clause), [keyword(rule, clause)])

    def check(g, expected=False):
        return verify_target(g, records, (0, 1), (1, 1), expected=expected)

    assert check(graph, verdict == 'positive') == verdict
    assert check(replace(graph, abilities=()), verdict == 'positive') == 'missing'
    if verdict == 'positive':
        assert check(graph) == 'false_positive'
        assert check(replace(graph, paths=(), unresolved=graph.paths)) == 'unknown'
        assert check(replace(graph, paths=())) == 'unknown'
    else:
        # Remove the cast restriction. An empty graph alone cannot prove incompatibility.
        arms = tuple(
            replace(a, trigger=a.trigger.model_copy(update={'guards': []})) if a.trigger else a for a in graph.abilities
        )
        assert check(replace(graph, abilities=arms)) == 'unknown'


def test_an_unlabelled_spell_cannot_close_the_line(tmp_path):
    source = card('Supreme Verdict', 'Sorcery', "This spell can't be countered.\nDestroy all creatures.")
    graph, records, _ = panel(tmp_path, source, [action(DESTROY, line=2, kind='spell')])

    # No evidence that this spell lacks targets. A missing reviewer label cannot supply it.
    closed = replace(SWEEP, targets=None)
    assert verify_target(graph, records, (0, 2), (1, 1), expected=False, closed=closed) == 'unknown'


def test_unknown_listener_and_competing_selection_block_an_otherwise_complete_source(tmp_path):
    source = card('Supreme Verdict', 'Sorcery', "This spell can't be countered.\nDestroy all creatures.")
    graph, records, _ = panel(tmp_path, source, [action(DESTROY, line=2, kind='spell', targets=False)])

    def check(arms):
        return verify_target(replace(graph, abilities=arms), records, (0, 2), (1, 1), expected=False, closed=SWEEP)

    unqualified = tuple(replace(a, unqualified_target=True) if a.position else a for a in graph.abilities)
    assert check(unqualified) == 'unknown'
    effect = next(a for a in graph.abilities if a.output and a.output.event == 'permanent-destroyed')
    assert effect.output
    target = replace(effect, branch='selection', output=effect.output.model_copy(update={'event': TARGET}))
    assert check((*graph.abilities, target)) == 'unknown'
    # A derived holder reuses the local number but cannot witness the missing printed action.
    displaced = tuple(replace(a, created_by=(0, 1, 'maker')) if a == effect else a for a in graph.abilities)
    assert check(displaced) == 'missing'


def test_stack_response_without_output_needs_the_reviewed_operation(tmp_path):
    clause = 'You may choose new targets for target spell or ability.'
    source = card('Deflecting Swat', 'Instant', clause)
    instruction = action(None, kind='spell', targets=True, single_target=True)
    instruction['effects'][0]['response'] = {'operation': 'change', 'kind': 'either', 'clause': clause}
    graph, records, _ = panel(tmp_path, source, [instruction])
    claim = Obligation(
        id='change',
        line=1,
        why='Select a spell or ability. That action owns the new targets.',
        match={'output': None, 'trigger': None},
        expect={'kind': 'spell', 'response.operation': 'change', 'response.kind': 'either'},
    )

    def check(g, obligation=claim):
        closed = ClosedSource(targets=True, required=(obligation,))
        return verify_target(g, records, (0, 1), (1, 1), expected=False, closed=closed)

    assert check(graph) == 'absence'
    assert check(graph, claim.model_copy(update={'expect': {'kind': 'spell'}})) == 'missing'
    assert check(graph, claim.model_copy(update={'expect': {'response.operation': 'counter'}})) == 'missing'
    assert check(graph, claim.model_copy(update={'match': {'trigger': None}})) == 'missing'
    stripped = tuple(replace(a, response=None) if a.position == 0 else a for a in graph.abilities)
    assert check(replace(graph, abilities=stripped)) == 'missing'


def test_stack_response_counter_needs_the_protected_permanent_filter(tmp_path):
    clause = 'Counter target spell that targets a permanent you control.'
    source = card('Rebuff the Wicked', 'Instant', clause)
    output = end('spell-countered', 'deck', actor='either', origin='stack')
    instruction = action(output, kind='spell', targets=True, single_target=True)
    instruction['effects'][0]['response'] = {
        'operation': 'counter',
        'kind': 'spell',
        'controlled': '',
        'clause': clause,
    }
    graph, records, _ = panel(tmp_path, source, [instruction])
    claim = Obligation(
        id='counter',
        line=1,
        why='The spell on the stack must target a permanent you control.',
        match={'output': 'spell-countered'},
        expect={'response.operation': 'counter', 'response.kind': 'spell', 'response.controlled': ''},
    )

    def check(g):
        return verify_target(g, records, (0, 1), (1, 1), expected=False, closed=ClosedSource(True, (claim,)))

    assert check(graph) == 'absence'
    stripped = tuple(replace(a, response=None) if a.position == 0 else a for a in graph.abilities)
    assert check(replace(graph, abilities=stripped)) == 'missing'
