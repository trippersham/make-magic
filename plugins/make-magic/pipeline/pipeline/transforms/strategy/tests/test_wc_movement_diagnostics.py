"""A failed immediate offer must identify each submitted operand that prevents the route."""

import json
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.extraction_repair import repair_prompt
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, live_reply, ref
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_grouped_diagnostics import HEADER, PRICE
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report
from pipeline.transforms.strategy.tests.test_wc_immediate_destination import HAND, draft

WRONG = 'event.destination == "graveyard"'
ACTOR = 'event.actor == "opponent"'


def assess_route(data, doc):
    packet = Extraction.model_validate(doc)
    raw = live_reply(packet).encode()
    admission = report(replace(OK, raw=raw), data)
    graph = compile_card(packet, data['lines'], data, 0)
    assert live_reply(packet).encode() == raw
    assert [(d.line, d.code, d.pointer) for d in admission.diagnostics] == [
        (d.line, d.code, d.pointer) for d in graph.diagnostics
    ]
    return admission, graph


def grouped_route(*guards):
    owner, doc = draft(*guards)
    # A shared price combines the paragraphs. Internal ordinals differ from the submitted indices.
    owner['oracle_text'] = owner['oracle_text'].replace('\n', f'\n{HEADER}\nDraw a card.\n')
    doc['abilities'][0].update(line=4, additional=dict(PRICE, line=2))
    doc['abilities'].insert(0, dict(SPELL, line=3, moves_library=True, effects=[DRAW]))
    return card_input(owner), doc


def rejected_group(data, doc):
    result, graph = assess_route(data, doc)
    assert result.status == 'compiler' and result.gaps == (4,) and graph.gaps == {4}
    assert [(e.line, e.result_index) for e in result.retained if e.line != 1] == [(2, None), (3, 0), (4, 2)]
    assert [e.output and e.output.event for e in graph.abilities if e.line > 2] == ['draw-a-card', 'library-shuffled']
    blocked = [d.pointer for d in graph.diagnostics if d.code == 'reference-unavailable']
    assert blocked == [f'/abilities/1/effects/{i}' for i in (1, 3, 4)]
    prices = {e.payment_id for e in graph.abilities if e.line >= 2}
    assert len(prices) == 1 and None not in prices
    return graph


@pytest.mark.parametrize('location', ['shared', 'local', 'both'])
@pytest.mark.parametrize('challenge', ['none', 'choice', 'choice-and-guard'])
def test_grouped_citations_reach_repair_at_the_submitted_slots(monkeypatch, location, challenge):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    data, doc = grouped_route(HAND)
    clean, original = assess_route(data, doc)
    assert clean.status == 'admitted' and not original.diagnostics

    changed = deepcopy(doc)
    action = changed['abilities'][1]
    effects = action['effects']
    clause = 'exile it face down'
    expected = {}
    if location in ('shared', 'both'):
        action['conditions'].append(clause)
        expected['/abilities/1/conditions/0'] = clause
    if location in ('local', 'both'):
        # Slot zero is the valid fallback. Identical text on the paragraph must not shift this slot.
        effects[4]['conditions'].append(clause)
        expected['/abilities/1/effects/4/conditions/1'] = clause
    if challenge != 'none':
        effects[0]['optional'] = True
        expected['/abilities/1/effects/0/optional'] = True
    if challenge == 'choice-and-guard':
        effects[1]['guards'].append(dict(HAND, condition=ACTOR))
        expected['/abilities/1/effects/1/guards/0/condition'] = ACTOR

    raw = live_reply(Extraction.model_validate(changed)).encode()
    wire = json.loads(raw)
    graph = rejected_group(data, wire)
    prompt = repair_prompt(data, raw, record=saved(data, raw))
    body = json.loads(prompt.split('\nBEGIN REPAIR DATA\n')[1].removesuffix('\nEND REPAIR DATA'))
    assert body == {'previous': wire, 'diagnostics': [asdict(d) for d in graph.diagnostics]}
    restored, again = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == clean.retained and again == original

    # The optional search can also fail as a whole. Check every individual operand separately.
    operands = [
        d
        for d in body['diagnostics']
        if d['code'] != 'reference-unavailable' and d['pointer'] != '/abilities/1/effects/0'
    ]
    assert sorted(d['pointer'] for d in operands) == sorted(expected)
    for issue in operands:
        pointer = issue['pointer']
        value = body['previous']
        for part in pointer.split('/')[1:]:
            value = value[int(part)] if isinstance(value, list) else value[part]
        assert issue['line'] == 4 and issue['expected']
        assert value == expected[pointer] and repr(value) in issue['observed']


@pytest.mark.parametrize(
    'faults',
    [
        [(1, {'condition': ACTOR})],
        [(4, {'condition': WRONG})],
        [(4, {'condition': None})],
        [(4, {'slot': 'source'})],
        [(1, {'condition': ACTOR}), (4, {'condition': WRONG})],
        [(0, {'condition': ACTOR}), (3, {'condition': ACTOR}), (4, {'condition': WRONG})],
        [(4, {'slot': 'source', 'snapshot': 'resolution', 'fragment': 't:creature', 'condition': WRONG})],
        [(1, {'condition': ACTOR}), (1, {'condition': ACTOR}), (4, {'condition': WRONG}), (4, {'condition': WRONG})],
    ],
)
def test_route_failures_point_to_each_guard_operand_and_keep_independent_results(monkeypatch, faults):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    data, doc = grouped_route(HAND, dict(HAND, condition='"hand" == event.destination'))
    clean, original = assess_route(data, doc)
    assert clean.status == 'admitted' and not original.diagnostics
    effects = doc['abilities'][1]['effects']
    expected = {}
    for index, changes in faults:
        guards = effects[index]['guards']
        prefix = f'/abilities/1/effects/{index}/guards/{len(guards)}'
        guards.append(dict(HAND, **changes))
        for field, value in changes.items():
            expected[f'{prefix}/{field}'] = value

    graph = rejected_group(data, doc)
    causes = [d for d in graph.diagnostics if d.code != 'reference-unavailable']
    assert sorted(d.pointer or '' for d in causes) == sorted(expected)
    for issue in causes:
        assert issue.code == 'movement-guard' and issue.line == 4
        assert issue.expected and repr(expected[issue.pointer]) in issue.observed

    for index, _ in reversed(faults):
        effects[index]['guards'].pop()
    restored, graph = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == clean.retained and graph == original


@pytest.mark.parametrize(
    'index,change,operands',
    [
        (4, {'after': [ref('find', 'action')]}, {'after/0/from': ('away', 'find')}),
        (4, {'after': [ref('away', 'found')]}, {'after/0/role': ('action', 'found')}),
        (
            4,
            {'subject': ref('find', 'found')},
            {'subject/from': ('away', 'find'), 'subject/role': ('subject', 'found')},
        ),
        (4, {'optional': None}, {'optional': ('False', None)}),
        (0, {'subject': ref('opponent')}, {'subject/from': ('you', 'opponent')}),
        (0, {'library_owner': ref('opponent')}, {'library_owner/from': ('you', 'opponent')}),
        (0, {'library_owner': None}, {'library_owner': ('you', None)}),
        (0, {'maximum': 2}, {'maximum': ('1', 2)}),
        (1, {'subject': ref('find', 'subject')}, {'subject/role': ('found', 'subject')}),
        (3, {'after': [ref('find', 'action')]}, {'after/0/from': ('away', 'find')}),
        (4, {'check': [{'participant': ref('away'), 'guard': HAND}]}, {'check/0': ('check', 'away')}),
        (4, {'conditions': ['exile it face down']}, {'conditions/0': ('citation', 'exile it face down')}),
    ],
)
def test_route_operand_and_guard_survive_each_others_failure_and_repair(monkeypatch, index, change, operands):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    owner, doc = draft(HAND)
    data = card_input(owner)
    clean, original = assess_route(data, doc)
    assert clean.status == 'admitted' and not original.diagnostics
    effects = doc['abilities'][0]['effects']
    saved = {key: effects[index][key] for key in change}
    prefix = '/abilities/0/effects/'
    guard = prefix + '1/guards/0/condition'

    def rejected():
        result, graph = assess_route(data, doc)
        assert result.status == 'compiler' and result.gaps == (2,) and graph.gaps == {2}
        assert [e.result_index for e in result.retained if e.line == 2] == [2]
        assert [e.output and e.output.event for e in graph.abilities if e.line == 2] == ['library-shuffled']
        blocked = [d.pointer for d in graph.diagnostics if d.code == 'reference-unavailable']
        assert blocked == [prefix + str(i) for i in (1, 3, 4)]
        primary = [d for d in graph.diagnostics if d.code != 'reference-unavailable']
        assert len({d.pointer for d in primary}) == len(primary)
        return {d.pointer: d for d in primary}

    effects[index].update(change)
    alone = rejected()
    effects[1]['guards'].append(dict(HAND, condition=ACTOR))
    together = rejected()
    effects[index].update(saved)
    guard_only = rejected()
    effects[1]['guards'].pop()
    restored, graph = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == clean.retained and graph == original
    assert list(guard_only) == [guard] and guard_only[guard].code == 'movement-guard'
    assert together == alone | guard_only
    assert set(alone) == {f'{prefix}{index}/{suffix}' for suffix in operands}
    for suffix, (expected, observed) in operands.items():
        issue = alone[f'{prefix}{index}/{suffix}']
        assert issue.line == 2 and expected in issue.expected and repr(observed) in issue.observed


def test_missing_fallback_does_not_borrow_operands_from_an_unbound_move(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    owner, doc = draft(HAND)
    data = card_input(owner)
    clean, original = assess_route(data, doc)
    assert clean.status == 'admitted'
    effects = doc['abilities'][0]['effects']
    binding = effects[3]['provision']['consequence']['binding']
    binding['fallback'] = 'absent'
    effects[1]['guards'].append(dict(HAND, condition=ACTOR))
    effects[4]['optional'] = None
    result, graph = assess_route(data, doc)
    assert result.status == 'compiler'
    primary = [d for d in graph.diagnostics if d.code != 'reference-unavailable']
    assert sorted(d.pointer or '' for d in primary) == [
        '/abilities/0/effects/1/guards/0/condition',
        '/abilities/0/effects/3/provision/consequence/binding/fallback',
    ]
    binding['fallback'] = 'return'
    effects[1]['guards'].pop()
    effects[4]['optional'] = False
    restored, graph = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == clean.retained and graph == original


@pytest.mark.parametrize('optional,guard', [(4, 1), (1, 4), (0, 4), (0, 1), (0, 0)])
def test_explicit_choice_cannot_mask_a_guard_on_the_other_movement(monkeypatch, optional, guard):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    owner, doc = draft(HAND)
    data = card_input(owner)
    effects = doc['abilities'][0]['effects']
    clean, original = assess_route(data, doc)
    assert clean.status == 'admitted'

    def causes():
        result, graph = assess_route(data, doc)
        assert result.status == 'compiler' and [e.result_index for e in result.retained if e.line == 2] == [2]
        return {d.pointer: d for d in graph.diagnostics if d.code != 'reference-unavailable'}

    effects[optional]['optional'] = True
    choice = causes()
    guard_index = len(effects[guard]['guards'])
    effects[guard]['guards'].append(dict(HAND, condition=ACTOR if guard == 1 else WRONG))
    both = causes()
    effects[optional]['optional'] = False
    guarded = causes()
    assert both == choice | guarded
    issue = choice[f'/abilities/0/effects/{optional}/optional']
    assert 'False' in issue.expected and 'True' in issue.observed
    issue = guarded[f'/abilities/0/effects/{guard}/guards/{guard_index}/condition']
    assert issue.code == 'movement-guard'
    effects[guard]['guards'].pop()
    restored, graph = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == clean.retained and graph == original


@pytest.mark.parametrize(
    'search,field',
    [
        (
            {'check': [{'participant': ref('self'), 'guard': dict(HAND, fragment='t:sorcery', condition=None)}]},
            'check/0',
        ),
        ({'payment': 'missing'}, 'payment'),
        ({'after': [ref('missing', 'action')]}, 'after/0'),
    ],
)
def test_search_validation_cannot_hide_other_movement_faults(monkeypatch, search, field):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    owner, doc = draft(HAND)
    data = card_input(owner)
    original, clean = assess_route(data, doc)
    assert original.status == 'admitted' and not clean.diagnostics
    effects = doc['abilities'][0]['effects']
    saved = effects[0].copy()

    def issues():
        result, graph = assess_route(data, doc)
        assert result.status == 'compiler'
        assert [e.result_index for e in result.retained if e.line == 2] == [2]
        return {d for d in graph.diagnostics if d.code != 'reference-unavailable'}

    effects[0].update(search)
    first = issues()
    effects[0]['maximum'] = 2
    effects[1]['guards'].append(dict(HAND, condition=ACTOR))
    joint = issues()
    effects[0] = dict(saved, maximum=2)
    rest = issues()
    assert joint == first | rest
    for suffix in (f'0/{field}', '0/maximum', '1/guards/0/condition'):
        pointer = f'/abilities/0/effects/{suffix}'
        assert any(d.pointer == pointer and d.expected and d.observed for d in joint)
    effects[0] = saved
    effects[1]['guards'].pop()
    restored, graph = assess_route(data, doc)
    assert restored.status == 'admitted' and restored.retained == original.retained and graph == clean
