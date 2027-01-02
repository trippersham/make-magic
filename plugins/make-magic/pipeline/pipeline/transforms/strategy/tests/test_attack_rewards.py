"""Carry the proposed attacking group through to individual draw and creation results."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, TOKEN, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_attacking_players import P, Q, attacker, guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_grouped_combat import ATTACKED, attack
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def rewards(token):
    """The same attacked player supplies both the draw and the creation group."""
    condition = guard('resolution', 'event.attack_target == event.trigger_destination')
    group = named(
        'players',
        count={'kind': 'each'},
        eligible={'kind': 'player', 'player': 'opponent', 'guards': [condition]},
    )
    observed = guard('objects', 'event.attack_target_kind == "player" && event.attached_to == event.attack_target')
    heard = trigger(ATTACKED, actor='either', subject='player', guards=[observed])
    if token:
        result = effect(MAKE, result_id=None, definition=None, rule='gold', quantity=1)
        outputs = [dict(result, subject=dict(TOKEN, controller=actor)) for actor in ('you', ref('players'))]
        operation = 'create a Gold token'
    else:
        player = {'kind': 'player', 'player': 'you', 'guards': []}
        outputs = [effect(event='draw-a-card', subject=actor, quantity=1) for actor in (player, ref('players'))]
        operation = 'you draw a card'
    action = dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        triggers=[heard],
        participants=[group],
        effects=outputs,
    )
    text = f'Whenever enchanted player is attacked, {operation}. Each opponent attacking that player does the same.'
    graph = deck((card('Bounty', 'Enchantment — Aura Curse', text), packet(action)))
    assert not graph.gaps
    return graph, graph.select(Selector(0, 'token-created' if token else 'draw-a-card'))


@pytest.mark.parametrize('token', [False, True])
def test_attack_reward_replays_the_assignment_on_the_same_trigger(token):
    graph, (own, other) = rewards(token)
    incoming = attack()
    (trigger,) = graph.combat_triggers(other, [incoming]).triggers
    role = 'controller' if token else 'subject'
    attackers = CandidatePool((attacker('p'),), True)
    choices = {'players': (P,)}
    pools = {'players': CandidatePool((P, Q), True)}

    def choose(pool):
        return graph.participants(
            other, choices, pools=pools, attackers=pool, actor='me', context=trigger.context(), uses={(1, role): ('p',)}
        )

    proof = choose(attackers)
    assert proof.possible is True
    assert choose(None).possible is None
    assert choose(CandidatePool((), True)).possible is False
    assert choose(CandidatePool((attacker(defender='other'),), True)).possible is False
    assert choose(CandidatePool((attacker(),), False)).possible is None
    assert other.output
    facts = {'source': '0', 'source_controller': 'me', 'object': 'p', 'actor': 'opponent', 'amount': 1}
    objects = {}
    if token:
        facts.update(object='gold', token=True, object_controller='p')
        objects['gold'] = next(t.subject() for t in graph.tokens if t.maker == other.key)
    proposal = Observation(other.output.event, facts, objects, participants=proof.evidence, trigger=incoming)
    key = 'object_controller' if token else 'object'

    def result(proposed=proposal):
        return graph.replace_pending(other, proposed, ()).permitted

    assert result() is True
    assert proof.evidence is not None
    assert result(replace(proposal, facts=facts | {key: 'q'})) is False
    assert result(replace(proposal, facts=facts | {'source_controller': 'p'})) is False
    assert result(replace(proposal, facts=facts | {key: None})) is None
    assert result(replace(proposal, participants=None)) is None
    assert result(replace(proposal, trigger=None)) is None
    assert result(replace(proposal, trigger=attack(declared=False))) is False
    assert result(replace(proposal, trigger=attack(occurrence='other'))) is False
    assert result(replace(proposal, trigger=attack(target='other', attached_to='other'))) is False
    assert result(replace(proposal, trigger=attack(occurrence=None))) is None
    assert result(replace(proposal, participants=replace(proof.evidence, edge=own))) is False
    assert result(replace(proposal, participants=replace(proof.evidence))) is None
    choices['players'] = (Q,)
    pools.clear()
    assert result() is True
