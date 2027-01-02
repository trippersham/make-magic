"""A player qualifies via a single attacker at resolution, independently of the triggering creature."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    MAKE,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.typed_guards import PredicateContext


def guard(snapshot, condition=None):
    return {
        'slot': 'object',
        'snapshot': snapshot,
        'fragment': '',
        'condition': condition,
    }


def reward(monkeypatch, *, token=False, event='creature-attacks', **changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    condition = guard('resolution', 'event.attack_target == event.trigger_destination') | changes
    group = named(
        'players',
        count={'kind': 'each'},
        eligible={'kind': 'player', 'player': 'opponent', 'guards': [condition]},
    )
    observed = guard('objects', 'event.attack_target_kind == "player" && event.attached_to == event.attack_target')
    subject = 'player' if event == 'player-is-attacked' else 'any'
    start = trigger(event, actor='either', subject=subject, guards=[observed])
    if token:
        result = dict(MAKE, result_id=None, definition=None, rule='gold', quantity=1)
        rewards = [dict(result, subject=dict(TOKEN, controller=actor)) for actor in ('you', ref('players'))]
        operation = 'create a Gold token'
    else:
        rewards = [DRAW, dict(DRAW, subject=ref('players'))]
        operation = 'draw a card'
    action = dict(TRIGGER, triggers=[start], targets=[group], effects=rewards, moves_library=not token)
    text = f'Whenever enchanted player is attacked, you {operation}. Each opponent attacking that player does the same.'
    source = card('Bounty', 'Enchantment — Aura', text)
    graph = compile_graph([source], {source['oracle_id']: record(source, packet(action))}, set(load_assets().events))
    return graph, graph.select(Selector(0, 'token-created' if token else 'draw-a-card'))


def evidence(**changes):
    facts = {
        'object': 'initial',
        'attack_target': 'defender',
        'attack_target_kind': 'player',
        'attached_to': 'defender',
    }
    return PredicateContext({}, {}, trigger=PredicateContext(facts | changes, {}))


def attacker(
    controller: str | None = 'p', defender: str | None = 'defender', identity: str | None = 'a', kind='player'
):
    return Member(
        identity, 'object', controller=controller, facts={'attack_target': defender, 'attack_target_kind': kind}
    )


P = Member('p', 'player')
Q = Member('q', 'player')


def check(graph, edge, *attackers, context=None, chosen=(P,), complete=True, uses=None):
    return graph.participants(
        edge,
        {'players': chosen},
        actor='me',
        context=context or evidence(),
        uses=uses,
        pools={'players': CandidatePool((P, Q), complete=True)},
        attackers=CandidatePool(attackers, complete=complete),
    ).possible


@pytest.mark.parametrize('token', [False, True])
def test_one_reward_per_attacking_opponent_on_both_result_roles(monkeypatch, token):
    graph, edges = reward(monkeypatch, token=token)
    assert len(edges) == 2, graph.gaps
    edge = next(e for e in edges if e.result_index == 1)
    role = 'controller' if token else 'subject'
    assert check(graph, edge, attacker(), uses={(1, role): ('p',)}) is True
    assert check(graph, edge, attacker(), uses={(1, role): ('q',)}) is False
    assert check(graph, edge, attacker(), attacker(identity='b')) is True
    assert check(graph, edge, attacker(), attacker(identity='b'), chosen=(P, P)) is False
    assert check(graph, edge, attacker(), attacker('q', identity='b')) is False
    assert check(graph, edge, attacker(), attacker('q', identity='b'), chosen=(P, Q)) is True
    assert check(graph, edge, attacker(defender='other'), attacker('q', identity='b')) is False
    assert check(graph, edge, attacker(kind='battle')) is False
    assert check(graph, edge, attacker(), context=evidence(attached_to='other')) is False
    assert check(graph, edge, attacker(), context=evidence(attack_target_kind='planeswalker')) is False
    assert check(graph, edge, attacker(), context=evidence(attack_target=None)) is None
    assert check(graph, edge, attacker(controller=None)) is None
    assert check(graph, edge, attacker(defender=None)) is None
    assert check(graph, edge, complete=False) is None
    assert check(graph, edge) is False
    assert check(graph, edge, chosen=()) is True


def test_trigger_and_outer_facts_cannot_supply_resolution_attacker(monkeypatch):
    graph, edges = reward(monkeypatch)
    edge = next(e for e in edges if e.result_index == 1)
    facts = {'attack_target': 'defender', 'trigger_destination': 'defender', 'object_controller': 'p'}
    context = PredicateContext(facts, {}, trigger=evidence().trigger)
    participant = Member('p', 'player', facts=facts)
    assert (
        graph.participants(
            edge,
            {'players': (participant,)},
            actor='me',
            context=context,
            pools={'players': CandidatePool((participant,), complete=True)},
        ).possible
        is None
    )
    assert check(graph, edge, attacker(), context=PredicateContext(facts, {})) is None


@pytest.mark.parametrize(
    'changes',
    [
        {'event': 'creature-enters-battlefield'},
        {'snapshot': 'objects'},
        {'slot': 'source'},
        {'condition': 'event.attack_target == event.source'},
    ],
)
def test_invalid_supplier_does_not_release_unqualified_reward(monkeypatch, changes):
    graph, edges = reward(monkeypatch, **changes)
    assert graph.gaps
    assert all(edge.result_index != 1 for edge in edges)


def test_wrong_trigger_cannot_be_rebranded_as_an_attack_even_for_empty_groups(monkeypatch):
    from dataclasses import replace

    from pipeline.transforms.strategy.event_evidence import Observation

    graph, edges = reward(monkeypatch)
    edge = next(e for e in edges if e.result_index == 1)
    ctx = evidence()
    assert ctx.trigger
    wrong = Observation('draw-a-card', dict(ctx.trigger.facts), {}).context()
    assert check(graph, edge, attacker(), context=replace(ctx, trigger=wrong)) is False
    assert check(graph, edge, chosen=(), context=replace(ctx, trigger=wrong)) is False
    assert check(graph, edge, chosen=(), context=PredicateContext({}, {})) is None
    assert check(graph, edge, attacker(), context=replace(ctx, action=edge.source_id._replace(line=42))) is False
    assert check(graph, edge, attacker(), context=evidence(attack_target='player', attached_to='player')) is None


@pytest.mark.parametrize('token', [False, True])
def test_shared_attacker_identity_and_each_player_use(monkeypatch, token):
    graph, edges = reward(monkeypatch, token=token)
    edge = next(e for e in edges if e.result_index == 1)
    role = 'controller' if token else 'subject'
    assert check(graph, edge, attacker(), uses={(1, role): ('p', 'p')}) is False
    assert check(graph, edge, attacker(), attacker()) is True
    assert check(graph, edge, attacker(), attacker('q'), chosen=(P, Q)) is False
    assert check(graph, edge, attacker(), attacker(defender='other')) is False
    assert check(graph, edge, attacker(identity=None)) is None


def test_missing_attacker_controller_cannot_hide_a_conflict(monkeypatch):
    from itertools import permutations

    graph, edges = reward(monkeypatch, token=False)
    edge = next(e for e in edges if e.result_index == 1)
    rows = (attacker(controller=None), attacker('p'), attacker('q'))
    for order in permutations(rows):
        assert check(graph, edge, *order, chosen=(P, Q)) is False
