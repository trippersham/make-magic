"""Keep attack declarations, entry and blockers separate on the same combat participants."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    DRAW,
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def attack(**changes):
    facts = {
        'object': '0',
        'actor': 'you',
        'object_controller': 'you',
        'attack_target': 'p2',
        'attack_target_kind': 'player',
        'attack_target_actor': 'opponent',
        'occurrence': 'combat-a',
        'declared': True,
    }
    return Observation('creature-attacks', facts | changes, {'0': {'type_line': 'Creature'}})


def opponent():
    return trigger(
        'creature-attacks',
        subject='self',
        guards=[guard('objects', 'event.attack_target_kind == "player" && event.attack_target_actor == "opponent"')],
    )


def test_attack_listener_rejects_entry_and_inconsistent_player_relationship():
    card_in = card('Scout', 'Creature', 'Whenever this creature attacks an opponent, draw a card.')
    graph = deck((card_in, packet(dict(TRIGGER, triggers=[opponent()], effects=[DRAW]))))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    assert edge.trigger
    assert attack().check(edge.trigger, holder=edge.object_id) is True
    assert attack(declared=False).check(edge.trigger, holder=edge.object_id) is False
    assert attack(attack_target='you').check(edge.trigger, holder=edge.object_id) is False
    assert attack(attack_target_actor=None).check(edge.trigger, holder=edge.object_id) is None
    assert not graph.combat_triggers(edge, [attack(attack_target='opponent')]).triggers
    assert not graph.combat_triggers(edge, [replace(attack(), event='creature-enters-battlefield')]).triggers


def unblocked(**changes):
    return Observation(
        'creature-unblocked',
        dict(attack().facts, object='1', attacking=True, declared=False, declared_blockers=0) | changes,
        {'1': {'type_line': 'Creature — Demon'}},
    )


def payoff() -> dict:
    life = dict(RESULT, event='life-total-set', quantity=1, subject=ref('trigger', 'destination'))
    heard = trigger(
        'creature-unblocked', subject='self', guards=[guard('objects', 'event.attack_target_kind == "player"')]
    )
    return dict(TRIGGER, triggers=[heard], effects=[life])


def test_unblocked_needs_blocker_history_and_binds_the_attacked_player():
    source = card(
        'Rider',
        'Creature — Demon',
        "Whenever this creature attacks a player and isn't blocked, that player's life total becomes 1.",
    )
    graph = deck((card('Scout', 'Creature'), packet()), (source, packet(payoff())))
    (edge,) = graph.select(Selector(1, 'life-total-set'))
    assert edge.trigger and edge.output and edge.quantity == 1
    for change, expected in [
        ({}, True),
        ({'declared': True}, True),
        ({'attacking': False}, False),
        ({'declared_blockers': 1, 'blocked': False}, False),
        ({'declared_blockers': 0, 'blocked': True}, False),
        ({'declared_blockers': None, 'blocked': False}, None),
        ({'attack_target_kind': 'planeswalker'}, False),
        ({'attack_target': 'opponent'}, None),
        ({'occurrence': None}, None),
        ({'object': '0'}, False),
    ]:
        witness = unblocked(**change)
        assert witness.check(edge.trigger, holder='1') is expected
        result = graph.combat_triggers(edge, [witness, witness])
        assert len(result.triggers) == int(expected is True)
        assert bool(result.unresolved) == (expected is None)
    (hit,) = graph.combat_triggers(edge, [unblocked()]).triggers
    assert hit.player == 'p2'
    assert not graph.combat_triggers(
        edge, [attack(object='1'), replace(unblocked(), event='combat-damage-dealt')]
    ).triggers
    for player, expected in [('p2', True), ('p3', False), ('opponent', None)]:
        uses = {(0, 'subject'): (player,)}
        assert graph.participants(edge, {}, context=hit.context(), uses=uses).possible is expected
        facts = {'object': player, 'actor': 'opponent', 'source': '1', 'trigger_destination': player}
        observed = Observation('life-total-set', facts, {}, trigger=unblocked())
        assert observed.check(edge.output, holder='1', producer=True) is expected
    assert graph.participants(edge, {}, uses={(0, 'subject'): ('p2',)}).possible is None
    assert not any(a is edge and p.event in ('life-loss-drain', 'combat-damage-dealt') for a, p in graph.supplies)


def placement() -> dict:
    body = dict(
        OBJ,
        fragment='t:creature t:demon',
        zone='hand',
        token=False,
        snapshot='resolution',
        controller='either',
        guards=[guard('objects', 'event.object_owner == event.actor')],
    )
    result = dict(
        RESULT,
        event='creature-enters-battlefield',
        subject=ref('chosen'),
        optional=True,
        tapped=True,
        conditions=[
            'may put a Demon creature card from your hand onto the battlefield tapped and attacking that opponent.'
        ],
        attacking=ref('trigger', 'destination'),
        guards=[guard('objects', 'event.actor == "you"')],
    )
    return dict(TRIGGER, targets=[named(eligible=body)], triggers=[opponent()], effects=[result])


def entry(triggered=None, **changes):
    facts = {
        'actor': 'you',
        'object': '1',
        'object_owner': 'you',
        'object_controller': 'you',
        'source': '0',
        'origin': 'hand',
        'destination': 'battlefield',
        'token': False,
        'tapped': True,
        'declared': False,
        'attack_target': 'p2',
    }
    objects = {'1': {'type_line': 'Creature — Demon'}}
    return Observation('creature-enters-battlefield', facts | changes, objects, objects, trigger=triggered or attack())


def scout():
    return card(
        'Scout',
        'Creature',
        'Whenever this creature attacks an opponent, you may put a Demon creature card from your hand '
        'onto the battlefield tapped and attacking that opponent.',
    )


def test_entry_preserves_original_opponent_and_the_independent_tapped_entry():
    graph = deck((scout(), packet(placement())), (card('Rider', 'Creature — Demon'), packet()))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'creature-enters-battlefield'))
    assert edge.optional and edge.tapped and not graph.select(Selector(0, 'creature-attacks'))
    entrant = Member('1', 'object', 1, owner='you', zone='hand', token=False, resolution=graph.cards[1])
    assert graph.attacking_entry(edge, entrant).attacking is True
    for observed, expected in [
        (entry(), True),
        (entry(attack_target='p3'), False),
        (entry(attack_target=None), None),
        (entry(attack(object='other')), False),
        (entry(attack(attack_target=None)), None),
        (entry(attack(attack_target_actor='teammate')), False),
        (entry(attack(attack_target_kind='planeswalker')), False),
        (entry(attack(attack_target_actor=None)), None),
        (entry(attack_target='p3', trigger_destination='p3'), False),
        (entry(attack(attack_target='p3'), attack_target='p3'), True),
        (entry(attack(attack_target='opponent'), attack_target='opponent'), None),
        (entry(declared=True), False),
        (entry(declared=None), None),
        (entry(object='0'), False),
        (entry(attack_target_actor='teammate'), False),
        (entry(attack(attack_target='you'), attack_target='you'), False),
        (entry(attack(declared=False)), False),
        (entry(attack(object_controller='p2')), False),
        (entry(attack(attack_target_kind='battle')), False),
        (entry(attack(attack_target_actor='you')), False),
        (entry(attack_target_kind='planeswalker'), False),
        (entry(destination='exile'), False),
        (replace(entry(), cause=edge.source_id._replace(line=9)), False),
        (entry(tapped=False), False),
        (replace(entry(), trigger=None), None),
    ]:
        assert graph.attacking_entry(edge, entrant, entry=observed).attacking is expected, observed
    gone = graph.attacking_entry(edge, entrant, entry=entry(defender_present=False, attack_target=None))
    assert gone.enters is True and gone.attacking is False
    assert graph.attacking_entry(edge, replace(entrant, zone='graveyard')).enters is False
    assert graph.attacking_entry(edge, replace(entrant, resolution=None)).attacking is None
    with pytest.raises(ValueError):
        graph.attacking_entry(replace(edge), entrant)


def test_only_declared_attackers_count_and_assignment_belongs_to_this_combat():
    from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction, evaluate

    alone = 'This creature can only attack alone.'
    skip = 'This creature assigns no combat damage this combat.'
    text = (
        alone
        + "\nWhenever this creature attacks a player and isn't blocked, that player's life total becomes 1. "
        + skip
    )
    source = card('Rider', 'Creature — Demon', text)
    action = payoff()
    action['line'] = 2
    action['effects'].append(
        dict(RESULT, provision={'kind': 'combat-assignment-prohibition', 'clause': skip, 'until': 'end-of-combat'})
    )
    static = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[dict(RESULT, provision={'kind': 'attack-alone', 'clause': alone})],
    )
    graph = deck((card('Scout', 'Creature'), packet()), (source, packet(static, action)))
    assert not graph.gaps
    restriction, suppression = graph.provisions
    facts = PermissionFacts(1, '1', 'you', result_eligible=True, applies=True, resolved=True)
    proposal = ProposedAction('attack', 'you', '1', declared_attackers=2)
    for args, expected in [
        ({}, True),
        ({'declared_attackers': 1}, False),
        ({'declared_attackers': None}, None),
        ({'subject': '0'}, False),
        ({'kind': 'enter-attacking'}, False),
    ]:
        assert evaluate(restriction, replace(proposal, **args), facts).applies is expected
    (life,) = graph.select(Selector(1, 'life-total-set'))
    assert suppression.edge.source_id == life.source_id and suppression.edge.action_id == life.action_id
    assignment = ProposedAction('assign-combat-damage', 'you', '1', combat='combat-a')
    for args, observed, expected in [
        ({}, unblocked(), True),
        ({'combat': 'extra'}, unblocked(), False),
        ({'combat': None}, unblocked(), None),
        ({'subject': '0'}, unblocked(), False),
        ({}, unblocked(declared_blockers=1), False),
        ({}, unblocked(object='0'), False),
        ({}, None, None),
        ({}, replace(unblocked(), action=restriction.edge.source_id), False),
    ]:
        assert evaluate(suppression, replace(assignment, **args), replace(facts, trigger=observed)).applies is expected


def test_entry_and_blocker_evidence_cannot_change_attacker_defender_or_combat():
    rider = card(
        'Rider',
        'Creature — Demon',
        "Whenever this creature attacks a player and isn't blocked, that player's life total becomes 1.",
    )
    graph = deck((scout(), packet(placement())), (rider, packet(payoff())))
    (edge,) = graph.select(Selector(0, 'creature-enters-battlefield'))
    (life,) = graph.select(Selector(1, 'life-total-set'))
    entrant = Member('1', 'object', 1, owner='you', zone='hand', token=False, resolution=rider)
    actual = graph.attacking_entry(edge, entrant, entry=entry())
    symbolic = graph.attacking_entry(edge, entrant)
    for change, expected in [
        ({}, True),
        ({'attack_target': 'p3'}, False),
        ({'occurrence': 'combat-b'}, False),
        ({'declared': True}, False),
    ]:
        (triggered,) = graph.combat_triggers(life, [unblocked(**change)]).triggers
        assert actual.matches(triggered) is expected
        if not change:
            assert symbolic.matches(triggered) is None
    for player, expected in [('p2', True), ('opponent', None), ('p3', False)]:
        assert (
            graph.participants(
                edge, {'chosen': (entrant,)}, actor='you', context=entry().context(), uses={(0, 'attacking'): (player,)}
            ).possible
            is expected
        )


def test_bad_destination_withholds_only_its_result():
    route = placement()
    route['effects'][0]['attacking'] = ref('chosen', 'destination')
    route['effects'].append(DRAW)
    source = scout()
    source['oracle_text'] += ' Draw a card.'
    graph = deck((source, packet(route)))
    assert graph.gaps and not graph.select(Selector(0, 'creature-enters-battlefield'))
    assert graph.select(Selector(0, 'draw-a-card'))


def test_legacy_reader_cannot_drop_the_attacking_reference(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    graph = deck((scout(), packet(placement())))
    assert graph.gaps and not graph.select(Selector(0, 'creature-enters-battlefield'))


def test_explicit_destination_guard_reads_the_trigger_instead_of_the_entrants_claim():
    route = placement()
    result = route['effects'][0]
    result.pop('attacking')
    result['guards'].append(guard('resolution', 'event.attack_target == event.trigger_destination && !event.declared'))
    graph = deck((scout(), packet(route)))
    (edge,) = graph.select(Selector(0, 'creature-enters-battlefield'))
    assert edge.output
    for candidate, expected in [
        (entry(), True),
        (entry(attack_target='p3', trigger_destination='p3'), False),
        (entry(attack(attack_target='opponent'), attack_target='opponent'), None),
        (entry(attack(attack_target=None), trigger_destination='p2'), None),
        (entry(attack(attack_target_kind='planeswalker')), False),
        (entry(attack(declared=False)), False),
        (entry(attack(object='other')), False),
        (entry(declared=True), False),
        (replace(entry(trigger_destination='p2'), trigger=None), None),
    ]:
        assert candidate.check(edge.output, holder=edge.object_id, producer=True) is expected


def test_attack_destination_controller_uses_the_seat_and_the_opposing_relationship():
    from pipeline.transforms.strategy.tests.test_ability_bindings import ATTACK, _goad

    source = card('Provoker', 'Enchantment', ATTACK)
    graph = deck((source, _goad(ref('trigger', 'destination'))))
    (edge,) = graph.select(Selector(0, 'creature-goaded'))
    assert edge.trigger
    incoming = replace(attack(object='1'), objects={'1': {'type_line': 'Creature — Knight'}})
    assert incoming.check(edge.trigger, holder=edge.object_id) is True
    wrong = replace(incoming, facts=dict(incoming.facts, attack_target_actor='teammate'))
    assert wrong.check(edge.trigger, holder=edge.object_id) is False
