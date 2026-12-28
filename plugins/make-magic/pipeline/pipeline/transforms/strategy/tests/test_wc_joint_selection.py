"""Two named selections bind two occurrences to the same bounded condition."""

from dataclasses import replace
from itertools import product

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.cel_program import compile_condition
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph
from pipeline.transforms.strategy.joint_selection import SHARED_COLOR, SHARED_PERMANENT_TYPE, overlap
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet
from pipeline.transforms.strategy.tests.test_participant_assignments import A, B
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.typed_guards import PredicateContext


def slots(condition, fragment):
    eligible = dict(OBJ, zone='battlefield', fragment=fragment, controller='either')
    left = named('anchor', eligible=eligible, targeting=True)
    right = dict(named('peer', eligible=eligible, targeting=True), distinct_from=['anchor'])
    return [left, dict(right, joint_with='anchor', joint_condition=condition)]


def pair(monkeypatch, condition=SHARED_PERMANENT_TYPE, fragment='t:permanent'):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'Exchange control of two target permanents that share a permanent type.'
    source = card('Role Reversal', 'Sorcery', text)
    doc = packet(dict(SPELL, targets=slots(condition, fragment), effects=[dict(RESULT, unavailable=text)]))
    cards = [source, card('First', 'Artifact'), card('Second', 'Artifact Creature')]
    records = {c['oracle_id']: record(c, packet() if i else doc) for i, c in enumerate(cards)}
    graph = compile_graph(cards, records, set(load_assets().events))
    edges = graph.select(Selector(0, 'became-target'))
    assert len(edges) == 2
    return graph, edges


def test_named_occurrences_share_a_type_only_on_the_type_head(monkeypatch):
    graph, edges = pair(monkeypatch)
    a, b = replace(A, position=None), replace(B, position=None)

    def check(line):
        context = PredicateContext({}, {'a': {'type_line': 'Legendary Artifact'}, 'b': {'type_line': line}})
        verdicts = [
            graph.participants(edge, {'peer': (b,), 'anchor': (a,)}, context=context).possible for edge in edges
        ]
        assert verdicts[0] is verdicts[1]
        return verdicts[0]

    assert check('Artifact Creature') is True
    assert check('Legendary Creature') is False
    assert check('Creature — Artifact') is False
    assert check('Artifact Unknown') is None
    assert check('Artifact // Creature') is None
    assert check('Artifact Artifact') is None
    assert check('Artifact') is True
    assert check('Instant') is False
    assert check('Kindred Creature — Wizard') is False


def test_all_ordered_subsets_through_graph(monkeypatch):
    graph, edges = pair(monkeypatch, fragment='')
    types = ('Artifact', 'Battle', 'Creature', 'Enchantment', 'Land', 'Planeswalker')
    # A sorcery has a known empty set of permanent types. The blank selector
    # deliberately isolates the comparison from ordinary permanent eligibility.
    lines = [' '.join(t for k, t in enumerate(types) if mask & (1 << k)) or 'Sorcery' for mask in range(64)]
    selected = {'anchor': (replace(A, position=None),), 'peer': (replace(B, position=None),)}
    for x, y in product(range(64), repeat=2):
        ctx = PredicateContext({}, {'a': {'type_line': lines[x]}, 'b': {'type_line': lines[y]}})
        assert graph.participants(edges[0], selected, context=ctx).possible is bool(x & y), (x, y)


def test_identity_and_supplier_integrity(monkeypatch):
    graph, edges = pair(monkeypatch)

    def check(peer):
        return graph.participants(edges[1], {'anchor': (A,), 'peer': (peer,)}).possible

    assert check(B) is True
    decoy = PredicateContext({}, {'a': {'type_line': 'Land'}, 'b': {'type_line': 'Creature'}})
    assert graph.participants(edges[0], {'anchor': (A,), 'peer': (B,)}, context=decoy).possible is True
    assert check(A) is False
    assert check(replace(B, position=A.position)) is True
    assert check(replace(B, identity=None)) is None
    assert check(replace(B, kind='player')) is False
    assert graph.participants(edges[0], {'anchor': (A,)}).possible is None
    assert graph.participants(edges[0], {'anchor': (A,), 'peer': (A, B)}).possible is False


def test_resolution_never_borrows_a_printing_or_another_occurrence(monkeypatch):
    condition = overlap('permanent_types', 'resolution')
    graph, edges = pair(monkeypatch, condition)
    a = replace(A, resolution={'type_line': 'Artifact'})

    def check(snapshot):
        b = replace(B, resolution=snapshot, facts={'right.resolution.permanent_types': ['artifact']})
        ctx = PredicateContext({}, {}, {'other': {'type_line': 'Artifact'}})
        return graph.participants(edges[0], {'anchor': (a,), 'peer': (b,)}, context=ctx).possible

    assert check(None) is None
    assert check({}) is None
    assert check({'type_line': '???'}) is None
    assert check({'type_line': 'Land'}) is False
    assert check({'type_line': 'Artifact Creature'}) is True


def test_color_transfer_distinguishes_colorless_and_unknown(monkeypatch):
    graph, edges = pair(monkeypatch, SHARED_COLOR, fragment='')
    selected = {'anchor': (replace(A, position=None),), 'peer': (replace(B, position=None),)}

    def check(colors):
        ctx = PredicateContext({}, {'a': {'colors': ['W', 'U']}, 'b': {'colors': colors, 'color_identity': ['U']}})
        return graph.participants(edges[0], selected, context=ctx).possible

    assert check(['U', 'B']) is True
    assert check(['R']) is False
    assert check([]) is False
    assert check(['G']) is False
    for bad in (None, 'U', ['U', 'U'], ['U', 1], ['U', 'C'], ['U', 'foo']):
        assert check(bad) is None


def test_joint_scope_is_local_and_membership_only():
    with pytest.raises(ValueError):
        compile_condition(SHARED_COLOR)
    for invalid in (
        'true || event.token',
        'left.objects.colors == right.objects.colors',
        'left.objects.colors.exists(c, c in right.objects.colors)',
        '"W" in left.objects.colors && "W" in right.resolution.colors',
        '"legendary" in left.objects.permanent_types',
        '"R" in left.objects.colors',
        'true || "artifact" in left.objects.colors',
        '"W" in left.objects.colors && "G" in right.objects.colors',
    ):
        with pytest.raises(ValueError):
            slots_for_packet = slots(invalid, '')
            packet(dict(SPELL, targets=slots_for_packet, effects=[dict(RESULT, unavailable='gap')]))


@pytest.mark.parametrize(
    'change',
    [
        {'mode': 'other'},
        {'count': {'kind': 'any'}},
        {'group_by': 'owner'},
        {'eligible': {'kind': 'player', 'player': 'either', 'guards': []}},
        {'id': 'peer'},
    ],
)
def test_wrong_peer_is_not_a_binding(change):
    left, right = slots(SHARED_COLOR, '')
    with pytest.raises(ValueError):
        packet(dict(SPELL, targets=[left | change, right], effects=[dict(RESULT, unavailable='gap')]))


def test_changed_snapshot_uses_both_exact_context_keys(monkeypatch):
    graph, edges = pair(monkeypatch, overlap('permanent_types', 'resolution'))
    ctx = PredicateContext({}, {}, {'a': {'type_line': 'Land'}, 'b': {'type_line': 'Artifact'}})
    selected = {'anchor': (A,), 'peer': (B,)}
    assert graph.participants(edges[0], selected, context=ctx).possible is False
    selected['peer'] = (replace(B, resolution={'type_line': 'Land'}),)
    assert graph.participants(edges[0], selected, context=ctx).possible is True
    selected['peer'] = (replace(B, identity='other'),)
    assert graph.participants(edges[0], selected, context=ctx).possible is None


def test_scope_tolerates_reordered_disjunction_and_round_trips(monkeypatch):
    source = ' || '.join(reversed(SHARED_PERMANENT_TYPE.split(' || ')))
    graph, edges = pair(monkeypatch, source)
    assert graph.participants(edges[1], {'anchor': (A,), 'peer': (B,)}).possible is True
    doc = packet(dict(SPELL, targets=slots(source, ''), effects=[dict(RESULT, unavailable='gap')]))
    assert type(doc).model_validate_json(doc.model_dump_json()) == doc
