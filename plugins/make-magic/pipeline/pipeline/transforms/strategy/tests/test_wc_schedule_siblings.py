"""A rejected delayed return cannot erase or supply a spell's Investigate operation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.direct_graph import _Graph
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_schedule_transfer import (
    CAST,
    EXILE,
    GROUP_CLAUSE,
    GROUP_ENTRY,
    GROUP_OWNER,
    LATER,
    RETURN,
)
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

COMMAND = 'investigate X times'
INVESTIGATE = dict(RESULT, rule='investigate', participant=ref('you'), quantity=None, conditions=[COMMAND])
COUNT = {
    'kind': 'event-quantity',
    'clause': COMMAND,
    'amount': {'from': 'action', 'property': 'effective_x'},
    'result_index': 1,
}
VALUE = dict(RESULT, provision=COUNT)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def _case(*effects, broken=True, draw=False, unsupported=False, schedule=None, after='removed'):
    prefix = 'Draw a card. ' if draw else ''
    source = card(
        'Trace', 'Instant', f'{prefix}Exile X target creatures, then {COMMAND}. {GROUP_CLAUSE}', mana_cost='{X}{U}'
    )
    slot = named(
        'group',
        targeting=True,
        count={'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}},
        eligible=dict(OBJ, zone='battlefield', destination='exile', fragment='t:creature', controller='either'),
    )
    exile = dict(EXILE, subject=ref('group'), result_id='removed')
    spell = dict(
        CAST, id='cast', targets=[slot], effects=([DRAW] if draw else []) + [exile, *effects], moves_library=draw
    )
    entry: dict = dict(RETURN, subject=ref('removed'), event=GROUP_ENTRY, conditions=[GROUP_OWNER])
    if broken:
        entry['after'] = [ref(after, 'action')]
    later = dict(LATER, created_by=ref('cast', 'action'), source_clause=GROUP_CLAUSE, effects=[entry]) | (
        schedule or {}
    )
    gaps = [{'line': 1, 'reason': 'Missing restriction'}] if unsupported else []
    return source, packet(spell, later, unsupported=gaps)


def _spell(*effects, **options):
    return deck(_case(*effects, **options), (card('Body', 'Creature'), packet()))


@pytest.mark.parametrize('broken', [False, True, False], ids=['complete', 'cross-action', 'restored'])
def test_effective_quantity_belongs_to_the_spell_even_if_the_later_action_fails(broken):
    graph = _spell(INVESTIGATE, VALUE, broken=broken)
    assert bool(graph.gaps) is broken
    assert len(graph.select(Selector(0, GROUP_ENTRY))) == int(not broken)
    (target,) = graph.select(Selector(0, 'became-target'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    assert graph.dependencies(exile) == (target,)
    (token,) = graph.select(Selector(0, 'token-created', actor='you'))
    (bound,) = graph.provisions
    assert token.rule == 'clue' and token.conditions == (COMMAND,)
    assert token.action_id == exile.action_id == bound.edge.action_id
    assert graph.dependencies(token) == ()
    members = tuple(Member(key, 'object', 1, zone='battlefield') for key in ('a', 'b'))
    for chosen, possible in ((2, True), (None, None), (3, False), (2, True)):
        use = action_values(graph, exile, identity='use', actor='you', chosen_x=chosen)
        context = values.ValueContext(exile.source_id, action=use, resolves=True)
        proof = values.propose(graph, exile, context, {'group': members})
        assert proof.possible is possible
        (amount,) = proof.values
        assert amount.amount == chosen and amount.result_index == token.result_index


@pytest.mark.parametrize(
    'effects',
    [
        [INVESTIGATE],
        [INVESTIGATE, dict(VALUE, provision=dict(COUNT, result_index=0))],
        [INVESTIGATE, VALUE, VALUE],
        [dict(INVESTIGATE, participant=ref('missing')), VALUE],
        [dict(INVESTIGATE, participant={'kind': 'player', 'player': 'opponent', 'guards': []}), VALUE],
        [dict(INVESTIGATE, optional=True), VALUE],
        [dict(INVESTIGATE, after=[ref('removed', 'action')]), VALUE],
        [dict(INVESTIGATE, conditions=[]), VALUE],
        [INVESTIGATE, VALUE, dict(EXILE, subject=ref('missing'), result_id='extra')],
        [INVESTIGATE, VALUE, dict(RESULT, unavailable='Unresolved shared result')],
        [dict(INVESTIGATE, after=[ref('missing', 'action')]), VALUE],
        [INVESTIGATE, dict(VALUE, after=[ref('missing', 'action')])],
    ],
)
def test_a_disputed_line_needs_both_the_operation_and_its_unique_quantity(effects):
    graph = _spell(*effects)
    assert graph.gaps and graph.select(Selector(0, 'card-exiled'))
    assert not graph.select(Selector(0, GROUP_ENTRY))
    assert not graph.select(Selector(0, 'token-created'))
    assert not graph.provisions


@pytest.mark.parametrize(
    'changes',
    [
        {'unsupported': True},
        {'after': 'missing'},
        {'schedule': {'created_by': ref('unknown', 'action')}},
        {'schedule': {'occurrence': 1}},
        {'schedule': {'source_clause': None}},
    ],
)
def test_a_later_failure_cannot_excuse_a_disputed_spell(changes):
    graph = _spell(INVESTIGATE, VALUE, **changes)
    assert graph.gaps and not graph.select(Selector(0, 'token-created'))
    assert not graph.provisions


def test_another_ordinary_result_keeps_its_own_index_and_does_not_supply_the_quantity():
    value = dict(VALUE, provision=dict(COUNT, result_index=2))
    graph = _spell(INVESTIGATE, value, draw=True)
    assert graph.gaps and not graph.select(Selector(0, GROUP_ENTRY))
    (draw,) = graph.select(Selector(0, 'draw-a-card', kind='spell'))
    (activation,) = graph.select(Selector(0, 'draw-a-card', kind='activated'))
    (token,) = graph.select(Selector(0, 'token-created'))
    (amount,) = graph.provisions
    assert activation.holder == token.key and activation.payment_id
    assert draw.result_index == 0 and token.result_index == 2
    assert isinstance(amount.rule, values.QuantityValue)
    assert amount.rule.result_index == token.result_index
    assert amount.edge.action_id == token.action_id == draw.action_id


@pytest.mark.parametrize('unsupported', [False, True])
def test_diagnostic_presentation_never_decides_which_siblings_survive(unsupported):
    source, doc = _case(INVESTIGATE, VALUE, unsupported=unsupported)

    def compile_with(redact):
        builder = _Graph(doc, [source['oracle_text']], source, 0, False, False)
        builder.visit()
        assert builder.diagnostics
        if redact:
            builder.diagnostics = [
                replace(d, pointer=None, reason='redacted', observed='', expected='') for d in builder.diagnostics
            ]
        return builder.finish()

    expected, gaps = compile_with(False)
    assert gaps == {1}
    assert [e.output.event for e in expected if e.output] == ['became-target', 'card-exiled'] + (
        [] if unsupported else ['token-created']
    )
    assert compile_with(True) == (expected, gaps)


def test_an_undisputed_wrong_recipient_never_credits_the_issuer():
    """Admission alone cannot prove that the issuer received the token or its paid draw."""
    wrong = dict(INVESTIGATE, participant={'kind': 'player', 'player': 'opponent', 'guards': []})
    for operation, actor, excluded in (
        (INVESTIGATE, 'you', 'opponent'),
        (wrong, 'opponent', 'you'),
        (INVESTIGATE, 'you', 'opponent'),
    ):
        graph = _spell(operation, VALUE, broken=False)
        assert not graph.gaps
        (token,) = graph.select(Selector(0, 'token-created', actor=actor))
        (draw,) = graph.select(Selector(0, 'draw-a-card', kind='activated', actor=actor))
        assert draw.holder == token.key and draw.payment_id
        assert not graph.select(Selector(0, 'token-created', actor=excluded))
        assert not graph.select(Selector(0, 'draw-a-card', actor=excluded))


@pytest.mark.parametrize('missing', [None, 0, 1, 2])
def test_losing_any_supplier_receipt_blocks_recovery_until_restored(missing):
    source, doc = _case(INVESTIGATE, VALUE)
    for remove in (False, True, False):
        builder = _Graph(doc, [source['oracle_text']], source, 0, False, False)
        builder.visit()
        if remove:
            (branch,) = [key for key, receipt in builder.evidence.items() if receipt.effect == missing]
            del builder.evidence[branch]
        edges, gaps = builder.finish()
        assert gaps == {1}
        assert [e.output.event for e in edges if e.output] == ['became-target', 'card-exiled'] + (
            [] if remove else ['token-created']
        )
        assert len([e for e in edges if e.result_index == 2]) == int(not remove)


def test_cross_scope_failure_must_name_a_result_of_the_actual_creator():
    other = dict(SPELL, id='other', moves_library=True, effects=[dict(DRAW, result_id='foreign')])
    for name, retained in (('removed', True), ('foreign', False), ('removed', True)):
        source, doc = _case(INVESTIGATE, VALUE, after=name)
        source['oracle_text'] = 'Draw a card.\n' + source['oracle_text']
        abilities = [a.model_copy(update={'line': 2}) for a in doc.abilities]
        graph = deck((source, packet(other, *abilities)))
        assert graph.gaps and not graph.select(Selector(0, GROUP_ENTRY))
        assert graph.select(Selector(0, 'draw-a-card', kind='spell', line=1))
        assert graph.select(Selector(0, 'card-exiled', line=2))
        assert len(graph.select(Selector(0, 'token-created', line=2))) == len(graph.provisions) == int(retained)
