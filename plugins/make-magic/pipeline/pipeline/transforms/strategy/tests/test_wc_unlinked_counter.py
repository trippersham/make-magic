"""A stack selection alone cannot prove that a contingent counter resolves."""

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

STACK = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '', 'guards': []}
TARGET = named('chosen', targeting=True, eligible=STACK)
COUNTER = dict(RESULT, event='spell-countered', subject=ref('chosen'), unrestricted=True, optional=False)
CLAUSE = 'unless its controller pays {1}'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize(
    'conditions, link', [([CLAUSE], None), ([], None), ([CLAUSE], 'missing'), ([CLAUSE], 'choice')]
)
def test_runeboggle_keeps_the_draw_without_a_free_counter(conditions, link):
    source = card('Runeboggle', 'Instant', f'Counter target spell {CLAUSE}.\nDraw a card.')
    cost = {'mana': '{1}', 'events': [], 'loyalty': None, 'additional': None, 'crew_power': None}
    price = {'id': 'choice', 'line': 1, 'cost': cost, 'optional': True, 'sacrifice_guards': []}
    counter = dict(COUNTER, conditions=conditions, payment=link)
    doc = declaration(dict(SPELL, targets=[TARGET], payments=[price], effects=[counter, dict(DRAW, line=2)]))
    report = compile_card(doc, card_input(source)['lines'], source, 0)
    issues = {(d.code, d.pointer) for d in report.diagnostics}
    if link == 'choice':
        # Naming an accepted price cannot establish a decision to decline it.
        assert ('invalid-payment', '/abilities/0/payments/0') in issues
    else:
        assert ('unlinked-payment', '/abilities/0/payments') in issues
    graph = deck((source, doc))
    assert graph.gaps and not graph.payments
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert draw.result_index == 1 and not draw.cost
    check_target(graph, draw)
    if not CANONICAL and link is None:
        # The archive preserves the unsupported partial route for replay.
        assert graph.select(Selector(0, 'spell-countered'))
        return
    for event in ('spell-countered', 'spell-or-ability-countered', 'card-enters-graveyard'):
        assert not graph.select(Selector(0, event))


def test_counterspell_keeps_stack_eligibility_without_a_contingent_payment():
    source = card('Counterspell', 'Instant', 'Counter target spell.')
    graph = deck((source, declaration(dict(SPELL, targets=[TARGET], effects=[COUNTER]))))
    assert not graph.gaps
    (counter,) = graph.select(Selector(0, 'spell-countered'))
    check_target(graph, counter)


def check_target(graph, edge):
    for kind, identity, expected in [('spell', 'cast', True), ('ability', 'cast', False), ('spell', None, None)]:
        chosen = Member('other', kind, zone='stack', controller='b')
        assignment = graph.participants(edge, {'chosen': (chosen,)}, actor='a', stack_identity=identity)
        assert assignment.possible is expected
