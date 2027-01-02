"""Combat restrictions follow the proposed attacker or blocker, independently of who controls it."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction, evaluate
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, EMPTY, RESULT, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

pytestmark = pytest.mark.skipif(not CANONICAL, reason='canonical action terms')
PACIFISM = "Enchanted creature can't attack or block."
DODGE = "Target creature can't be blocked this turn."


def prohibition(operation, kind, clause, subject, until):
    terms = {'kind': kind, 'clause': clause, 'subject': subject, 'until': until}
    return {k: v for k, v in RESULT.items() if k not in ('check', 'after')} | {
        'regulate': {'operation': operation, 'disposition': terms}
    }


def pacifism():
    effects = [
        prohibition(op, op + '-prohibition', PACIFISM, ref('self', via='enchanted'), 'while-source-applies')
        for op in ('attack', 'block')
    ]
    action = dict(BASE, line=2, kind='static', payments=[], choices=None, effects=effects)
    enchant = dict(BASE, keyword={'name': 'enchant', 'clause': 'Enchant creature'})
    return dict(EMPTY, abilities=[action], keywords=[enchant])


def dodge():
    effect = prohibition('block', 'be-blocked-prohibition', DODGE, ref('chosen'), 'end-of-turn')
    action = dict(
        BASE,
        kind='spell',
        payments=[],
        choices=None,
        participants=[named(targeting=True)],
        additional=None,
        effects=[effect],
    )
    return dict(EMPTY, abilities=[action])


def compile_card(raw):
    source = (
        card('Pacifism', 'Enchantment — Aura', 'Enchant creature\n' + PACIFISM)
        if raw['keywords']
        else card('Artful Dodge', 'Sorcery', DODGE)
    )
    doc = Extraction.model_validate(raw)
    return deck((source, Extraction.model_validate_json(doc.model_dump_json(by_alias=True))))


def test_pacifism_follows_the_current_attachment_only_at_declaration():
    graph = compile_card(pacifism())
    assert not graph.gaps
    facts = PermissionFacts(0, '0', 'a', applies=True, result_eligible=True, attached_to='one')
    for proposal in (ProposedAction('attack', 'b', 'one'), ProposedAction('block', 'b', 'one')):
        (route,) = graph.discover_regulations(proposal)
        assert isinstance(route, ProvisionRegulation)
        assert route.operation == proposal.kind and route.edge.output is None
        assert evaluate(route.bound, proposal, facts).applies is True
        assert evaluate(route.bound, replace(proposal, subject='another'), facts).applies is False
        assert evaluate(route.bound, replace(proposal, kind='enter-attacking'), facts).applies is False
        for change, expected in [
            ({'attached_to': 'two'}, False),
            ({'attached_to': None}, None),
            ({'applies': False}, False),
            ({'applies': None}, None),
            ({'source': 'other'}, False),
            ({'result_eligible': None}, None),
        ]:
            assert evaluate(route.bound, proposal, replace(facts, **change)).applies is expected


def test_artful_dodge_restricts_blocks_against_the_target_even_after_source_loss():
    graph = compile_card(dodge())
    assert not graph.gaps
    action = ProposedAction('block', 'b', 'blocker', attacker='one')
    (route,) = graph.discover_regulations(action)
    assert isinstance(route, ProvisionRegulation)
    assert route.operation == 'block' and route.edge.output is None
    assert not graph.discover_regulations(replace(action, kind='attack'))
    facts = PermissionFacts(
        0, '0', 'a', applies=False, resolved=True, result_eligible=True, current_turn='t', effect_turn='t'
    )
    selected = {'chosen': ('one',)}
    for proposal, expected in [
        (action, True),
        (replace(action, attacker='other'), False),
        (replace(action, subject='one', attacker='other'), False),
        (replace(action, subject='one'), False),
        (replace(action, attacker=None), None),
        (replace(action, kind='attack'), False),
    ]:
        assert evaluate(route.bound, proposal, facts, assignments=selected).applies is expected
    for change, expected in [
        ({'current_turn': 'next'}, False),
        ({'effect_turn': None}, None),
        ({'resolved': False}, False),
        ({'resolved': None}, None),
        ({'result_eligible': False}, False),
    ]:
        assert evaluate(route.bound, action, replace(facts, **change), assignments=selected).applies is expected
    for chosen, expected in [(None, None), ((None,), None), ((), False), (('one', 'two'), False)]:
        assignment = {'chosen': chosen} if chosen is not None else {}
        assert evaluate(route.bound, action, facts, assignments=assignment).applies is expected


@pytest.mark.parametrize(
    'change',
    [
        {'subject': ref('missing')},
        {'subject': ref('chosen', via='enchanted')},
        {'until': 'while-source-applies'},
        {'kind': 'block-prohibition'},
        {'clause': 'unprinted'},
    ],
)
def test_dodge_rejects_invalid_scope_or_reversed_direction(change):
    raw = dodge()
    raw['abilities'][0]['effects'][0]['regulate']['disposition'].update(change)
    graph = compile_card(raw)
    assert graph.gaps and not graph.discover_regulations()


def test_pacifism_cannot_follow_an_unrelated_holder_or_change_operation():
    for field, value in [
        ('subject', ref('self')),
        ('subject', ref('chosen', via='enchanted')),
        ('kind', 'block-prohibition'),
    ]:
        raw = pacifism()
        raw['abilities'][0]['effects'][0]['regulate']['disposition'][field] = value
        graph = compile_card(raw)
        assert graph.gaps and not graph.discover_regulations(ProposedAction('attack', 'b', 'one'))
