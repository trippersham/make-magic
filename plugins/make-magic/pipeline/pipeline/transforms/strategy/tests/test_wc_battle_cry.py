"""Check CR 508.4 and 702.91a on independent attack triggers and their shared combat."""

from dataclasses import fields, replace

import pytest

from pipeline.transforms.strategy.battle_cry import Defender, attacking_tokens, battle_cry
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    MAKE,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    packet,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_combat_entry import attack
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

PUMP = 'power-toughness-changed'
ENTRY = 'creature-enters-battlefield'
CREATION = 'token-created'
ATTACK = 'creature-attacks'
STATE = 'event.attacking && !event.declared'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def formation(count=2, condition: str | None = STATE, *, cry=True):
    amount = {1: 'a 1/1 Spirit creature token that is', 2: 'two 1/1 Spirit creature tokens that are'}[count]
    text = f'Whenever this creature attacks, create {amount} tapped and attacking.'
    keyword = {'name': 'battle-cry', 'clause': 'Battle cry', 'value': None, 'mana': None, 'land_type': None}
    source = card('Rider', 'Creature — Scout', ('Battle cry\n' if cry else '') + text)
    guards = [guard('objects', condition)] if condition else []
    subject = dict(TOKEN, fragment='t:creature', controller='you', zone='battlefield', guards=guards)
    make = dict(MAKE, quantity=count, result_id=None, subject=subject, tapped=True, optional=False)
    ability = dict(TRIGGER, line=2 if cry else 1, triggers=[trigger(ATTACK, subject='self')], effects=[make])
    return source, packet(
        ability,
        tokens=[{'definition': 'spirit', 'token': SPIRIT}],
        keywords=[dict(BASE, keyword=keyword)] if cry else [],
    )


def edges(graph):
    assert not graph.gaps, graph.gaps
    (cry,) = graph.select(Selector(0, PUMP))
    (maker,) = graph.select(Selector(0, CREATION))
    assert cry.source_id != maker.source_id
    return cry, maker


def test_output_requires_another_attacking_creature():
    graph = deck(formation())
    cry, _ = edges(graph)
    assert cry.output
    for identity, attacking, want in [
        ('ally', True, True),
        ('0', True, False),
        ('ally', False, False),
        ('ally', None, None),
        ('ally', True, True),
    ]:
        facts = {'source': '0', 'object': identity, 'actor': 'opponent', 'attacking': attacking}
        event = Observation(PUMP, facts, {identity: {'type_line': 'Creature'}})
        assert event.check(cry.output, holder='0', producer=True) is want


@pytest.mark.parametrize(
    'condition,expected',
    [
        (STATE, 'supported'),
        ('!event.declared && event.attacking == true', 'supported'),
        (None, 'unknown'),
        ('event.attacking || !event.declared', 'unknown'),
    ],
)
def test_created_attackers_reach_an_exact_listener_only_with_both_facts(condition, expected):
    graph = deck(formation(condition=condition), watcher(ENTRY, fragment='t:spirit', guards=[guard('objects', STATE)]))
    _, maker = edges(graph)
    result = observe(graph, Selector(0, CREATION), Selector(1, 'draw-a-card'), participant=('token', maker.key))
    assert result.status == expected
    assert len(result.witnesses) == int(expected == 'supported')


def recipient(identity, attacking: bool | None = True, body='Creature', **facts):
    return Member(
        identity,
        'object',
        controller='p4',
        resolution={'type_line': body},
        facts={'attacking': attacking, 'occurrence': 'combat-a', **facts},
    )


def test_trigger_and_resolution_have_separate_witnesses():
    graph = deck(formation())
    cry, _ = edges(graph)
    for subject, expected in [
        (recipient('0'), False),
        (recipient('a', False), False),
        (recipient('a', None), None),
        (recipient('a', body='Land'), False),
        (recipient('a', occurrence='combat-b'), False),
        (replace(recipient('a'), resolution=None), None),
        (recipient(None), None),
        (recipient('a', declared=False, attack_target='walker'), True),
    ]:
        proof = battle_cry(graph, cry, attack(), subject)
        assert proof.triggered is True and proof.applies is expected
        assert (proof.change is not None) == (expected is True)
    assert proof.change and proof.delta
    assert proof.change.producer_key == cry.key
    assert proof.change.facts['object'] == 'a'
    assert (proof.delta.power, proof.delta.toughness, proof.until) == (1, 0, 'end-of-turn')


def choice(name, target='p3', kind='player', controller='you'):
    return Member(
        name, 'object', token=True, controller=controller, facts={'attack_target': target, 'attack_target_kind': kind}
    )


def propose(graph, maker, declaration, *choices):
    defenders = (Defender('p2', planeswalkers=('walker',)), Defender('p3', battles=('siege',)))
    return attacking_tokens(graph, maker, declaration, choices, defenders=defenders)


@pytest.mark.parametrize(
    'updates,expected',
    [
        ({'declared': False}, False),
        ({'declared': None}, None),
        ({'object': 'another'}, False),
        ({'occurrence': None}, None),
        ({'actor': 'opponent'}, False),
        ({}, True),
    ],
)
def test_both_triggers_require_the_holders_declaration(updates, expected):
    graph = deck(formation())
    cry, maker = edges(graph)
    incoming = attack(attacking=True, **updates)
    creation = propose(graph, maker, incoming, choice('a'), choice('b'))
    boost = battle_cry(graph, cry, incoming, recipient('ally'))
    assert creation.triggered is boost.triggered is expected
    assert boost.applies is creation.valid is expected


@pytest.mark.parametrize(
    'target,kind,expected',
    [
        ('walker', 'planeswalker', True),
        ('siege', 'battle', True),
        ('siege', 'planeswalker', False),
        ('p2', 'player', True),
        ('p3', 'player', True),
        ('you', 'player', False),
        ('absent', 'player', False),
        (None, 'player', None),
        ('walker', 'creature', False),
    ],
)
def test_each_token_chooses_a_destination_and_never_declares(target, kind, expected):
    graph = deck(formation(), watcher(ATTACK))
    cry, maker = edges(graph)
    proof = propose(graph, maker, attack(), choice('a'), choice('b', target, kind))
    assert proof.triggered is True and proof.valid is expected
    if expected:
        first, second = proof.entries
        assert [row.facts['attack_target'] for row in proof.entries] == ['p3', target]
        assert [row.facts['object'] for row in proof.entries] == ['a', 'b']
        (listener,) = graph.select(Selector(1, 'draw-a-card'))
        assert graph.combat_triggers(listener, [attack()]).triggers
        for row in (first, second):
            assert row.event == ENTRY and row.producer_key == maker.key
            assert row.facts['attacking'] and row.facts['tapped'] and row.facts['declared'] is False
            assert row.facts['object_controller'] == 'you'
            for edge in (listener, maker, cry):
                assert not graph.combat_triggers(edge, [row]).triggers
                assert not graph.combat_triggers(edge, [replace(row, event=ATTACK)]).triggers
    else:
        assert not proof.entries


@pytest.mark.parametrize('first,expected', [(True, True), (False, False), (None, None)])
def test_creation_order_only_controls_the_new_attackers(first, expected):
    graph = deck(formation())
    cry, maker = edges(graph)
    creation = propose(graph, maker, attack(), choice('a'), choice('b', 'walker', 'planeswalker'))
    for name in ('a', 'b'):
        member = replace(recipient(name, body='Creature — Spirit'), token=True, controller='you')
        result = battle_cry(graph, cry, attack(), member, creation=creation, creation_first=first)
        assert result.triggered is True and result.applies is expected
        assert (result.change is not None) == (expected is True)
    assert battle_cry(graph, cry, attack(), recipient('other')).applies
    assert creation.valid and len(creation.entries) == 2


def test_maker_and_combat_cannot_be_substituted():
    graph = deck(formation())
    cry, maker = edges(graph)
    for changes, expected in [({'occurrence': 'combat-b'}, False), ({}, True)]:
        creation = propose(graph, maker, attack(**changes), choice('a'), choice('b'))
        for name, state, want in [('a', True, expected), ('b', False, False), ('decoy', True, False)]:
            member = replace(recipient(name, state, 'Creature — Spirit'), token=True, controller='you')
            assert battle_cry(graph, cry, attack(), member, creation=creation, creation_first=True).applies is want
    with pytest.raises(ValueError):
        propose(graph, replace(maker), attack(), choice('a'), choice('b'))


def test_a_different_maker_without_battle_cry_can_create_one_attacker():
    graph = deck(formation(1, cry=False))
    assert not graph.gaps and not graph.select(Selector(0, PUMP))
    (maker,) = graph.select(Selector(0, CREATION))
    for choices, expected in [
        ((choice('a'), choice('b')), False),
        ((choice('a', controller='opponent'),), False),
        ((choice('0'),), False),
        ((choice('a'),), True),
    ]:
        assert propose(graph, maker, attack(), *choices).valid is expected


def test_a_conditional_boost_reaches_only_an_attacker_listener():
    for condition, expected in [('event.attacking', True), ('!event.attacking', False)]:
        graph = deck(formation(), watcher(PUMP, guards=[guard('objects', condition)]))
        cry, maker = edges(graph)
        result = observe(graph, Selector(0, PUMP), Selector(1, 'draw-a-card'), participant=('token', maker.key))
        assert bool(result.witnesses) is expected
        if expected:
            (path,) = result.witnesses
            assert path.source is cry and path.support is maker
        else:
            assert result.status == 'incompatible'


def test_a_choice_cannot_contradict_the_creator_or_supply_missing_entry_evidence():
    graph = deck(formation())
    cry, maker = edges(graph)
    for updates, expected in [
        ({'declared': True}, False),
        ({'attacking': False}, False),
        ({'tapped': False}, False),
        ({'occurrence': 'wrong'}, False),
        ({'object': 'decoy'}, False),
        ({'attack_target_actor': 'you'}, False),
        ({'defender_present': False}, False),
        ({}, True),
    ]:
        other = choice('b')
        proposal = replace(other, facts={**other.facts, **updates})
        assert propose(graph, maker, attack(), choice('a'), proposal).valid is expected
    assert propose(graph, maker, attack(), choice('a'), choice('a')).valid is False
    for condition in (None, 'event.attacking', '!event.declared', 'event.attacking || !event.declared'):
        graph = deck(formation(condition=condition))
        cry, maker = edges(graph)
        assert propose(graph, maker, attack(), choice('a'), choice('b')).valid is None
        assert battle_cry(graph, cry, attack(), recipient('a')).applies


def test_missing_declaration_and_substituted_receipts_cannot_certify_resolution():
    graph = deck(formation())
    cry, maker = edges(graph)
    incoming = attack(attacking=True)
    del incoming.facts['declared']
    assert propose(graph, maker, incoming, choice('a'), choice('b')).triggered is None
    assert battle_cry(graph, cry, incoming, recipient('a')).triggered is None
    made = propose(graph, maker, attack(), choice('a'), choice('b'))
    a, b = made.entries
    subject = replace(recipient('a'), token=True, controller='you')
    for bad in (
        replace(a, producer_key=cry.key),
        replace(a, event=ATTACK),
        replace(a, facts=dict(a.facts, declared=True)),
        replace(a, facts=dict(a.facts, object_controller='wrong')),
    ):
        forged = replace(made, entries=(bad, b))
        assert battle_cry(graph, cry, attack(), subject, creation=forged, creation_first=True).applies is False
    assert battle_cry(graph, cry, attack(), subject, creation=made, creation_first=True).applies


@pytest.mark.parametrize('missing', ['definition', 'reference'])
def test_bad_token_binding_preserves_the_independent_boost(missing):
    source, doc = formation()
    raw = doc.model_dump(mode='json', by_alias=True)
    if missing == 'definition':
        raw['tokens'] = []
    else:
        raw['abilities'][0]['effects'][0]['definition'] = 'other'
    graph = deck((source, type(doc).model_validate(raw)))
    assert graph.gaps and not graph.select(Selector(0, CREATION))
    (cry,) = graph.select(Selector(0, PUMP))
    assert battle_cry(graph, cry, attack(), recipient('ally')).applies


def test_a_second_holder_cannot_supply_the_first_holders_entrants():
    source, doc = formation()
    graph = deck((source, doc), (source, doc))
    cry, _ = edges(graph)
    (other,) = graph.select(Selector(1, CREATION))
    incoming = replace(attack(object='1'), objects={'1': source})
    group = propose(graph, other, incoming, choice('a'), choice('b'))
    assert group.valid
    body = replace(recipient('a'), token=True, controller='you')
    assert battle_cry(graph, cry, attack(), body, creation=group, creation_first=True).applies is False


def test_a_concrete_seat_can_witness_entry_without_becoming_a_relative_role():
    graph = deck(formation(), watcher(ENTRY, fragment='t:spirit', guards=[guard('objects', STATE)]))
    _, maker = edges(graph)
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    assert watch.trigger
    for controller, want in [('p2', False), (None, None), ('p1', True)]:
        proof = propose(
            graph,
            maker,
            attack(object_controller='p1'),
            choice('a', controller='p1'),
            choice('b', controller=controller),
        )
        assert proof.valid is want
    assert proof.controller == 'p1' and len(proof.entries) == 2
    for entry in proof.entries:
        assert entry.check(watch.trigger, holder=watch.object_id) is True


def test_resolution_cannot_borrow_a_different_object_or_source():
    graph = deck(formation())
    cry, _ = edges(graph)
    for proposal in (
        recipient('a', object='b'),
        recipient('a', source='another'),
        replace(recipient('a'), zone='hand'),
    ):
        assert battle_cry(graph, cry, attack(), proposal).applies is False
    assert battle_cry(graph, cry, attack(), recipient('a')).applies is True


def test_only_attack_destinations_trigger_the_two_results():
    graph = deck(formation())
    cry, maker = edges(graph)
    for kind, expected in [('land', False), ('player', True), ('planeswalker', True), ('battle', True)]:
        incoming = attack(attack_target_kind=kind)
        assert battle_cry(graph, cry, incoming, recipient('a')).triggered is expected
        assert propose(graph, maker, incoming, choice('a'), choice('b')).triggered is expected


@pytest.mark.parametrize(
    'condition,valid,status',
    [
        (STATE, True, 'supported'),
        ('!(event.declared || !event.attacking)', True, 'supported'),
        ('event.attacking in [true] && event.declared in [false]', True, 'supported'),
        ('!(event.declared || !event.attacking) && event.tapped', True, 'supported'),
        ('event.attacking == event.tapped && !event.declared', True, 'supported'),
        ('!(event.declared || !event.attacking) || !event.tapped', True, 'supported'),
        ('event.attacking in [true] && (!event.declared || !event.token)', True, 'supported'),
        ('!(event.declared || !event.attacking) && !event.tapped', False, 'incompatible'),
        ('!(event.declared || !event.attacking) && event.blocked', None, 'unknown'),
        ('event.attacking in [true, false] && !event.declared', None, 'unknown'),
        ('(event.attacking && !event.declared) || event.blocked', None, 'unknown'),
        ('event.attacking == !event.declared', None, 'unknown'),
    ],
)
def test_entry_proof_keeps_the_whole_guard(condition, valid, status):
    listen = watcher(ENTRY, fragment='t:spirit', guards=[guard('objects', STATE + ' && event.tapped')])
    graph = deck(formation(condition=condition), listen)
    cry, maker = edges(graph)
    proof = propose(graph, maker, attack(), choice('a'), choice('b'))
    result = observe(graph, Selector(0, CREATION), Selector(1, 'draw-a-card'), participant=('token', maker.key))
    assert proof.triggered is True and proof.valid is valid
    assert result.status == status
    assert battle_cry(graph, cry, attack(), recipient('ally')).applies is True
    if valid:
        assert [row.facts['object'] for row in proof.entries] == ['a', 'b']
        assert not graph.combat_triggers(maker, proof.entries).triggers
        (path,) = result.witnesses
        assert path.source is maker
    else:
        assert not proof.entries and not result.witnesses


@pytest.mark.parametrize('occupied', ['a', 'b'])
def test_existing_objects_cannot_be_created_again(occupied):
    graph = deck(formation())
    cry, maker = edges(graph)
    incoming = attack()
    collision = replace(incoming, objects=incoming.objects | {occupied: {'type_line': 'Creature'}})
    for declaration, expected in [(incoming, True), (collision, False), (incoming, True)]:
        proof = propose(graph, maker, declaration, choice('a'), choice('b'))
        assert proof.triggered is True and proof.valid is expected
        assert len(proof.entries) == (2 if expected else 0)
        assert battle_cry(graph, cry, declaration, recipient('ally')).applies is True


def test_pending_boost_requires_its_declaration_in_the_same_combat():
    graph = deck(formation())
    cry, maker = edges(graph)
    change = battle_cry(graph, cry, attack(), recipient('ally')).change
    assert change and graph.bind_pending(cry, change)[0] is True
    for pending, expected in (
        (replace(change, trigger=attack(occurrence='combat-b')), False),
        (replace(change, facts=dict(change.facts, occurrence='combat-b')), False),
        (replace(change, trigger=attack(object='other')), False),
        (replace(change, trigger=replace(attack(), action=maker.source_id)), False),
        (replace(change, trigger=replace(attack(), objects={'0': {'type_line': 'Land'}})), False),
        (replace(change, trigger=replace(attack(), objects={})), None),
        (replace(change, trigger=attack(actor='opponent')), False),
        (replace(change, trigger=attack(object_controller='other')), False),
        (replace(change, trigger=attack(attack_target='p3')), False),
        (replace(change, trigger=attack(attack_target_kind='battle')), False),
        (replace(change, trigger=attack(attack_target=None)), None),
        (replace(change, trigger=attack(declared=False)), False),
        (replace(change, trigger=attack(attacking=False)), False),
        (replace(change, trigger=attack(occurrence=None)), None),
        (replace(change, trigger=None), None),
        (change, True),
    ):
        assert graph.bind_pending(cry, pending)[0] is expected
        outcome = graph.replace_pending(cry, pending, [])
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)


def test_change_cannot_discard_or_reassign_its_bound_recipient_and_combat():
    graph = deck(formation())
    cry, _ = edges(graph)
    change = battle_cry(graph, cry, attack(), recipient('ally')).change
    assert change
    plain = Observation(**{field.name: getattr(change, field.name) for field in fields(Observation)})
    for pending, expected in (
        (plain, None),
        (replace(plain, trigger=None), None),
        (replace(plain, trigger=attack(occurrence='combat-b')), False),
        (replace(change, facts=dict(change.facts, object='other'), objects={'other': change.objects['ally']}), False),
        (change, True),
    ):
        assert graph.bind_pending(cry, pending)[0] is expected
        outcome = graph.replace_pending(cry, pending, [])
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)


def test_chooser_of_same_attack_triggers_is_bound_at_declaration():
    from pipeline.transforms.strategy.combat_events import attack_order

    graph = deck(formation())
    cry, maker = edges(graph)
    facts = {
        'object': '0',
        'actor': 'you',
        'object_controller': 'A',
        'occurrence': 'combat',
        'declared': True,
        'attacking': True,
        'attack_target': 'B',
        'attack_target_actor': 'opponent',
        'attack_target_kind': 'player',
    }
    origin = dict(graph.cards[0], controller='A', zone='battlefield')
    hit = Observation(ATTACK, facts, {'0': origin}, {'0': dict(origin, controller='C')})
    for proposal, expected in (
        (hit, True),
        (replace(hit, objects={'0': dict(origin, controller='B')}), False),
        (replace(hit, objects={'0': dict(origin, zone='hand')}), False),
        (replace(hit, objects={'0': dict(origin, type_line='Land')}), False),
        (replace(hit, facts=dict(facts, declared=False)), False),
        (replace(hit, facts=dict(facts, attack_target_kind='land')), False),
        (hit, True),
    ):
        for order in ((cry, maker), (maker, cry)):
            assert attack_order(graph, [(event, proposal) for event in order], chooser='A') is expected
    for player, expected in (('A', True), ('B', False), ('C', False), (None, None), ('A', True)):
        assert attack_order(graph, [(cry, hit), (maker, hit)], chooser=player) is expected
    assert attack_order(graph, [(cry, hit), (cry, hit)], chooser='A') is False
    assert (
        attack_order(
            graph,
            [(cry, replace(hit, action=cry.source_id)), (maker, replace(hit, action=maker.source_id, resolution=None))],
            chooser='A',
        )
        is True
    )
