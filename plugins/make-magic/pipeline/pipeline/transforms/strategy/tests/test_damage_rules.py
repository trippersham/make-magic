"""Damage can be replaced, prevented, or dealt with different consequences."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_damage_prevention import VINDICATOR, guard, squire, vindicator
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import (
    BAN,
    BATCH,
    MINUS,
    VIZIER,
    modifier,
    prohibitions,
    static,
)
from pipeline.transforms.strategy.tests.test_trigger_quantities import HIT

MAGE = (
    'If a source you control would deal noncombat damage to a creature an opponent controls, '
    'put that many -1/-1 counters on that creature instead.'
)
VIGOR = (
    'If damage would be dealt to another creature you control, prevent that damage. '
    'Put a +1/+1 counter on that creature for each 1 damage prevented this way.'
)
LIFE = "Players can't gain life."
SHIELDS = "Damage can't be prevented."
WITHER = 'All damage is dealt as though its source had wither.'
WALL = 'Prevent all damage that would be dealt to you.'
YOU = {'kind': 'player', 'player': 'you', 'guards': []}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def damage(actor='either', subject='any', **changes):
    return trigger('damage-dealt', actor=actor, subject=subject, amount=None, **changes)['match']


def counters(kind):
    return dict(
        RESULT,
        event='counter-placed',
        counter_kind=kind,
        subject=ref('trigger', 'recipient'),
        placer=YOU,
        quantity=HIT,
        optional=False,
    )


def shield(result=None, amount=None):
    return {'kind': 'prevent', 'amount': amount, 'result': result}


def vigor():
    return modifier('Vigor', VIGOR, damage('you', 'other', fragment='t:creature'), shield(counters('+1/+1')))


def mage():
    guards = [
        guard('event.controller == "you"', slot='source'),
        guard('!event.combat'),
    ]
    return modifier(
        'Soul-Scar Mage',
        MAGE,
        damage('opponent', fragment='t:creature', guards=guards),
        {'kind': 'substitute', 'result': counters('-1/-1')},
    )


def torment():
    return card('Everlasting Torment', 'Enchantment', '\n'.join((LIFE, SHIELDS, WITHER))), packet(
        static(LIFE, trigger('lifegain', actor='either', subject='player')['match'], BAN),
        static(SHIELDS, dict(damage(), event='damage-prevented'), BAN, line=2),
        static(WITHER, damage(), {'kind': 'as-wither'}, line=3),
    )


def spark(*others, player=False, amount=3):
    recipient = YOU if player else dict(OBJ, zone='battlefield', fragment='t:creature', controller='either')
    source = card('Spark', 'Instant', f'Spark deals {amount} damage to ' + ('you.' if player else 'each creature.'))
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=recipient, amount=amount)
    graph = deck((source, packet(dict(SPELL, effects=[hit]))), *others)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    return graph, edge


def proposed(*, player=False, **changes):
    facts = {'dealer': '0', 'dealer_controller': 'you', 'amount': 3, 'combat': False, 'actor': 'you'}
    if player:
        facts.update(object='me', victim_type='player')
    else:
        facts.update(object='body', victim_type='creature', object_controller='you', origin='battlefield')
    facts.update(changes)
    objects = {'0': {'type_line': 'Instant'}, 'body': {'type_line': 'Creature'}}
    return Observation('damage-dealt', facts, objects)


def events(result):
    return [(e.event, e.facts.get('counter_kind'), e.facts['amount']) for e in result.consequences]


def test_damage_schema_excludes_unrelated_or_malformed_dispositions():
    claim = static(WITHER, damage(), {'kind': 'as-wither'})['effects'][0]
    parsed = ev.ReplacementResult.model_validate(claim).replace
    assert isinstance(parsed, ev.PendingReplacement) and isinstance(parsed.disposition, ev.AsWither)
    for invalid in (
        dict(claim['replace'], match=BATCH),
        dict(claim['replace'], disposition={'kind': 'as-wither', 'result': counters('-1/-1')}),
        dict(claim['replace'], disposition=shield(dict(counters('+1/+1'), quantity=3))),
        dict(claim['replace'], disposition=shield(dict(counters('+1/+1'), subject=ref('self')))),
    ):
        with pytest.raises(ValidationError):
            ev.ReplacementResult.model_validate(dict(RESULT, replace=invalid))
    wrong = modifier('Bad', MAGE, damage(), {'kind': 'as-wither'})
    graph = deck(wrong)
    assert graph.gaps and not graph.modifiers


def test_vigor_only_rewards_actual_prevention_on_another_creature():
    graph, edge = spark(vigor(), prohibitions(), watcher('damage-dealt', amount=None))
    protect, _, forbid = graph.modifiers
    (listen,) = graph.select(Selector(3, 'draw-a-card'))
    result = graph.replace_pending(edge, proposed(), [protect])
    assert result.status == 'prevented' and result.prevented == 3 and result.observed is None
    assert result.applied == (protect.key,)
    assert graph.matches_outcome(listen, result) is False
    assert events(result) == [('damage-prevented', None, 3), ('counter-placed', '+1/+1', 3)]
    receipt, placement = result.consequences
    assert receipt.cause == protect.source_id and receipt.producer_key == protect.key
    assert receipt.trigger and receipt.trigger is result.proposed and receipt.trigger.cause == edge.source_id
    assert receipt.facts['dealer'] == '0' and receipt.facts['source'] == protect.object_id
    assert placement.trigger is receipt and placement.facts['object'] == receipt.facts['object'] == 'body'
    assert placement.facts['placer'] == 'you'
    blocked = graph.replace_pending(edge, proposed(), [forbid, protect])
    assert blocked.observed is None and events(blocked) == [('damage-prevented', None, 3)]
    for pending in (
        replace(proposed(object='1'), objects={'1': {'type_line': 'Creature'}}),
        proposed(actor='opponent', object_controller='opponent'),
    ):
        wrong = graph.replace_pending(edge, pending, [protect])
        assert wrong.observed and wrong.observed.facts['marked'] == 3 and not wrong.consequences
    assert graph.replace_pending(edge, proposed(), [protect, protect]).status == 'rejected'


def test_partial_prevention_keeps_causes_separate_and_reduces_the_next_shield():
    first = modifier(
        'Shield',
        'Prevent the next 1 damage that would be dealt to a creature.',
        damage(fragment='t:creature'),
        shield(amount=1),
    )
    graph, edge = spark(first, vigor())
    one, rest = graph.modifiers
    partial = graph.replace_pending(edge, proposed(), [one])
    assert partial.observed and partial.observed.facts['amount'] == partial.observed.facts['marked'] == 2
    assert events(partial) == [('damage-prevented', None, 1)]
    all_hits = graph.replace_pending(edge, proposed(), [one, rest])
    assert all_hits.observed is None and all_hits.prevented == 3
    assert events(all_hits) == [
        ('damage-prevented', None, 1),
        ('damage-prevented', None, 2),
        ('counter-placed', '+1/+1', 2),
    ]
    assert [e.cause for e in all_hits.consequences] == [one.source_id, rest.source_id, rest.source_id]
    assert graph.replace_pending(edge, proposed(), [rest, one]).applied == (rest.key,)


def test_squire_and_vindicator_receive_only_matching_real_receipts():
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_trigger_quantities import outcome

    wall = modifier('Wall', WALL, damage('you', 'player'), shield())
    graph, edge = spark(wall, squire(), player=True)
    (listen,) = graph.select(Selector(2, 'counter-placed'))
    answer = graph.replace_pending(edge, proposed(player=True), graph.modifiers)
    assert graph.matches_outcome(listen, answer) is True
    assert graph.damage_listener(listen, answer.consequences[0]) is True
    put = Observation(
        'counter-placed',
        {'object': '2', 'actor': 'you', 'counter_kind': '+1/+1', 'origin': 'battlefield'},
        {'2': {'type_line': 'Creature'}},
        trigger=answer.consequences[0],
    )
    placed = graph.replace_pending(listen, put, [])
    assert placed.observed and placed.observed.facts['amount'] == 3
    for change in ({'amount': 0}, {'preventable': False}):
        skipped = graph.external_damage(proposed(player=True, **change), graph.modifiers)
        assert not any(event.event == 'damage-prevented' for event in skipped.consequences)
        assert graph.matches_outcome(listen, skipped) is False

    prevent = static(VINDICATOR.split('. ')[0] + '.', damage('either', 'self'), shield())
    graph, edge = spark(vindicator(prevent), vigor())
    direct, other = graph.modifiers
    listener = next(e for e in graph.select(Selector(1, 'damage-dealt')) if e.output and e.output.subject == 'player')
    hit = replace(proposed(object='1'), objects={'1': {'type_line': 'Creature'}})
    for rule, expected in ((direct, True), (other, False)):
        answer = graph.replace_pending(edge, hit, [rule])
        assert graph.matches_outcome(listener, answer) is expected
        assert graph.damage_listener(listener, answer.consequences[0]) is expected
        receipt = answer.consequences[0]
        result = outcome(listener, receipt, object='them', victim_type='player', dealer='1', amount=3)
        read = graph.trigger_quantity(
            listener, receipt, result, assignments={'other': (Member('them', 'player'),)}, actor='me'
        )
        assert read.possible is expected and read.amount == (3 if expected else None)


def test_mage_substitution_survives_unpreventability_and_does_not_restore_damage_on_prohibition():
    graph, edge = spark(mage(), torment(), prohibitions(), watcher('damage-dealt', actor='either', amount=None))
    convert, _, ban, wither, _, forbid = graph.modifiers
    (listen,) = graph.select(Selector(4, 'draw-a-card'))
    pending = proposed(actor='opponent', object_controller='opponent', lifelink=True)
    for changes in ([convert], [ban, wither, convert]):
        result = graph.replace_pending(edge, pending, changes)
        assert result.status == 'substituted' and not result.observed and result.prevented == 0
        assert graph.matches_outcome(listen, result) is False
        assert events(result) == [('counter-placed', '-1/-1', 3)]
        (put,) = result.consequences
        assert put.cause == convert.source_id and put.facts['placer'] == 'you' and put.facts['object'] == 'body'
    blocked = graph.replace_pending(edge, pending, [forbid, convert])
    assert not blocked.observed and blocked.status == 'substituted' and not blocked.consequences
    wrong = graph.replace_pending(edge, proposed(), [convert])
    assert wrong.observed and wrong.observed.facts['marked'] == 3
    assert graph.matches_outcome(listen, wrong) is True
    ordinary = graph.replace_pending(edge, pending, [])
    assert ordinary.observed and events(ordinary) == [('lifegain', None, 3)] and ordinary.observed.facts['marked'] == 3


def test_torment_changes_surviving_consequences_once_even_when_prevention_would_apply():
    graph, edge = spark(vigor(), torment(), prohibitions(), modifier('Vizier', VIZIER, BATCH, MINUS))
    protect, life, ban, wither, _, prohibit, reduce = graph.modifiers
    for native in ({}, {'wither': True}, {'infect': True}):
        pending = proposed(lifelink=True, **native)
        result = graph.replace_pending(edge, pending, [protect, ban, life, wither])
        assert result.prevented == 0 and result.observed and result.observed.facts['amount'] == 3
        assert result.observed.facts['marked'] == 0 and result.observed.facts['preventable'] is False
        assert events(result) == [('counter-placed', '-1/-1', 3)]
        assert result.consequences[0].facts['placer'] == 'you'
        assert protect.key in result.applied and ban.key in result.applied
    result = graph.replace_pending(edge, proposed(), [wither, reduce])
    assert (
        result.observed and events(result) == [('counter-placed', '-1/-1', 2)] and result.observed.facts['amount'] == 3
    )
    blocked = graph.replace_pending(edge, proposed(), [wither, prohibit])
    assert not blocked.consequences and blocked.observed and blocked.observed.facts['marked'] == 0
    assert blocked.observed.cause == edge.source_id
    assert graph.replace_pending(edge, blocked.observed, []).status == 'rejected'


def test_lifegain_prohibition_is_independent_of_player_damage_and_ordinary_loss():
    graph, edge = spark(torment(), player=True)
    pending = proposed(player=True, lifelink=True)
    result = graph.replace_pending(edge, pending, graph.modifiers)
    assert result.observed and events(result) == [('life-loss-drain', None, 3)]
    assert result.consequences[0].facts['object'] == 'me'
    restored = graph.replace_pending(edge, pending, graph.modifiers[1:])
    assert events(restored) == [('life-loss-drain', None, 3), ('lifegain', None, 3)]


def test_damage_identity_and_missing_evidence_are_never_a_free_conversion():
    graph, edge = spark(mage(), vigor())
    for field in ('dealer', 'object', 'dealer_controller', 'victim_type'):
        result = graph.replace_pending(
            edge, replace(proposed(), facts={**proposed().facts, field: None}), graph.modifiers
        )
        assert result.status == 'unknown' and result.observed is None and not result.consequences
    for invalid in (
        proposed(dealer='wrong'),
        proposed(combat=True),
        proposed(object_controller='opponent'),
        replace(proposed(), cause=graph.modifiers[0].source_id),
    ):
        assert graph.replace_pending(edge, invalid, graph.modifiers).status == 'rejected'


def test_supplied_combat_damage_checks_the_dealer_and_retains_surviving_damage():
    graph = deck(mage(), vigor(), torment(), watcher('damage-dealt', actor='either', amount=None))
    substitute, protect, life, ban, wither = graph.modifiers
    (listen,) = graph.select(Selector(3, 'draw-a-card'))
    incoming = replace(
        proposed(dealer='enemy', dealer_controller='opponent', combat=True, lifelink=True), event='combat-damage-dealt'
    )
    check = graph.external_damage(incoming, [protect])
    assert check.status == 'prevented' and events(check)[0] == ('damage-prevented', None, 3)
    assert graph.matches_outcome(listen, check) is False
    result = graph.external_damage(incoming, [substitute, protect, wither, life, ban])
    assert result.observed and result.observed.event == 'combat-damage-dealt'
    assert result.observed.facts['marked'] == 0 and events(result) == [('counter-placed', '-1/-1', 3)]
    assert result.consequences[0].facts['placer'] == 'opponent'
    assert graph.matches_outcome(listen, result) is True
    assert graph.external_damage(result.observed, [protect]).status == 'rejected'
    rival = proposed(actor='opponent', object_controller='opponent', combat=True)
    assert graph.external_damage(rival, [substitute]).observed
    rival.facts.update(combat=False, dealer_controller='opponent', source='your-ability')
    assert graph.external_damage(rival, [substitute]).observed
    rival.facts.update(dealer_controller='you')
    assert graph.external_damage(rival, [substitute]).status == 'substituted'
    for key in ('combat', 'dealer', 'object', 'actor', 'amount'):
        missing = replace(rival, facts={**rival.facts, key: None})
        assert graph.external_damage(missing, [substitute]).status == 'unknown'


@pytest.mark.parametrize('identity', ['body', '0', 'opponent'])
def test_known_objects_and_opponents_cannot_impersonate_the_protected_player(identity):
    wall = modifier('Wall', WALL, damage('you', 'player'), shield())
    graph, edge = spark(wall, squire(), player=True)
    (listen,) = graph.select(Selector(2, 'counter-placed'))
    attempted = proposed(player=True, object=identity)
    for result in (
        graph.replace_pending(edge, attempted, graph.modifiers),
        graph.external_damage(attempted, graph.modifiers),
    ):
        assert result.status == 'rejected' and not result.consequences and not result.observed
        assert graph.matches_outcome(listen, result) is False
    fake = replace(attempted, event='damage-prevented')
    assert graph.damage_listener(listen, fake) is False


def test_damage_listener_consumes_a_completed_hit_only_from_its_admitted_producer():
    graph, edge = spark(vigor(), watcher('damage-dealt', actor='either', amount=None))
    (listen,) = graph.select(Selector(2, 'draw-a-card'))
    result = graph.replace_pending(edge, proposed(), [])
    assert result.observed and graph.matches_outcome(listen, result) is True
    assert graph.damage_listener(listen, result.observed) is True
    assert graph.matches_outcome(listen, replace(result, producer=listen)) is False
    assert graph.matches_outcome(listen, replace(result, producer=None)) is False
    assert graph.external_damage(proposed(quantity=4), []).status == 'rejected'


def test_damage_listener_rejects_a_sibling_hit_from_the_same_spell():
    source = card('Twice', 'Instant', 'Twice deals 1 damage to you. Twice deals 3 damage to you.')
    effects = [dict(RESULT, event='damage-dealt', source=ref('self'), recipient=YOU, amount=n) for n in (1, 3)]
    graph = deck((source, archived_packet(dict(SPELL, effects=effects))), watcher('damage-dealt', amount=3))
    first, second = graph.select(Selector(0, 'damage-dealt'))
    (listener,) = graph.select(Selector(1, 'draw-a-card'))
    assert first.source_id == second.source_id and first.key != second.key
    small = graph.replace_pending(first, proposed(player=True, amount=1), [])
    large = graph.replace_pending(second, proposed(player=True), [])
    assert small.observed and graph.matches_outcome(listener, small) is False
    assert large.observed and graph.matches_outcome(listener, large) is True
    assert graph.matches_outcome(listener, replace(small, observed=large.observed)) is False


@pytest.fixture
def directed_damage():
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    source = card(
        'Rebuke',
        'Sorcery',
        'Target creature you control deals damage equal to its power to target creature an opponent controls.',
    )
    creature = dict(OBJ, zone='battlefield', fragment='t:creature')
    targets = [
        named('one', targeting=True, eligible=dict(creature, controller='you')),
        named('two', targeting=True, eligible=dict(creature, controller='opponent')),
    ]
    amount = {'from': ref('one'), 'property': 'power'}
    effect = dict(RESULT, event='damage-dealt', source=ref('one'), recipient=ref('two'), amount=amount)
    graph = deck(
        (source, archived_packet(dict(SPELL, targets=targets, effects=[effect]))),
        (card('Cat', 'Creature'), packet()),
        (card('Dog', 'Creature'), packet()),
    )
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    hit = proposed(dealer='cat', actor='opponent', object_controller='opponent')
    hit.objects['cat'] = {'type_line': 'Creature', 'power': 5}
    return graph, edge, hit


@pytest.mark.parametrize(
    'power,claim,status',
    [(2, 2, 'unchanged'), (2, None, 'unchanged'), (2, 5, 'rejected'), (None, 5, 'unknown'), (0, 5, 'rejected')],
)
def test_directed_damage_reads_only_the_dealers_resolution_power(directed_damage, power, claim, status):
    graph, edge, hit = directed_damage
    hit.facts['amount'] = claim
    hit.resolution = {'cat': {'power': power}, 'body': {'power': 5}}
    result = graph.replace_pending(edge, hit, [])
    assert result.status == status
    if status == 'unchanged':
        assert result.observed and result.observed.facts['amount'] == power
        assert hit.facts['amount'] == claim
    else:
        assert result.observed is None


def test_an_equally_powerful_creature_cannot_replace_the_selected_dealer(directed_damage):
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence

    graph, edge, hit = directed_damage
    hit.resolution = {'cat': {'power': 3}, 'other': {'power': 3}}
    victim = Member('body', 'object', 2, controller='opponent', zone='battlefield')
    for chosen, expected in (('cat', True), ('other', False)):
        dealer = Member(chosen, 'object', 1, controller='you', zone='battlefield')
        evidence = ParticipantEvidence(edge, {'one': (dealer,), 'two': (victim,)}, {}, 'you')
        result = graph.replace_pending(edge, replace(hit, participants=evidence), [])
        assert result.permitted is expected


def test_dealer_power_requires_consistent_resolution_snapshots(directed_damage):
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence

    graph, edge, hit = directed_damage
    dealer = Member('cat', 'object', 1, controller='you', zone='battlefield', resolution={'power': 3})
    victim = Member('body', 'object', 2, controller='opponent', zone='battlefield')
    hit.participants = ParticipantEvidence(edge, {'one': (dealer,), 'two': (victim,)}, {}, 'you')
    result = graph.replace_pending(edge, hit, [])
    assert result.observed and result.observed.facts['amount'] == 3
    conflict = replace(hit, resolution={'cat': {'power': 2}}, facts=dict(hit.facts, amount=2))
    assert graph.replace_pending(edge, conflict, []).status == 'rejected'


@pytest.mark.parametrize('recipient', ['first', 'second'])
def test_reused_damage_selection_requires_the_same_dealer_and_recipient(recipient):
    from pipeline.transforms.strategy.tests.test_damage_roles import spell

    graph = deck(spell(recipient), vigor())
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    same = proposed(dealer='body', amount=1)
    assert graph.replace_pending(edge, same, graph.modifiers).status == 'prevented'
    other = proposed(dealer='other', amount=1)
    other.objects['other'] = {'type_line': 'Creature'}
    separate = graph.replace_pending(edge, other, graph.modifiers)
    assert separate.status == ('rejected' if recipient == 'first' else 'prevented')
    other.objects['other'] = {'type_line': 'Land'}
    assert graph.replace_pending(edge, other, graph.modifiers).status == 'rejected'
    no_supplier = replace(graph, abilities=tuple(e for e in graph.abilities if e.selection_id != 'first'))
    assert no_supplier.replace_pending(edge, same, no_supplier.modifiers).status == 'unknown'


def test_external_player_requires_consistent_quantity_and_identity():
    wall = modifier('Wall', WALL, damage('you', 'player'), shield())
    graph = deck(wall, squire())
    (listen,) = graph.select(Selector(1, 'counter-placed'))
    for changes in ({'quantity': 8}, {'quantity': True}, {'object': 'opponent'}, {'dealer': 'me'}):
        result = graph.external_damage(proposed(player=True, **changes), graph.modifiers)
        assert result.status == 'rejected' and not result.consequences
        assert graph.matches_outcome(listen, result) is False
    result = graph.external_damage(proposed(player=True, quantity=3), graph.modifiers)
    assert graph.matches_outcome(listen, result) is True


def test_completed_hit_can_supply_a_downstream_quantity_but_its_proposal_cannot():
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER

    effect = dict(counters('-1/-1'), placer=None, optional=None)
    entry = trigger('damage-dealt', subject='self', amount=None)
    suffer = (
        card('Suffer', 'Creature', 'Whenever this creature is dealt damage, put that many -1/-1 counters on it.'),
        packet(dict(TRIGGER, triggers=[entry], effects=[effect])),
    )
    graph, edge = spark(suffer, vigor())
    (listen,) = graph.select(Selector(1, 'counter-placed'))
    hit = replace(proposed(object='1'), objects={'1': {'type_line': 'Creature'}})

    def check(receipt, expected):
        proposed_put = Observation(
            'counter-placed',
            {'object': '1', 'actor': 'you', 'counter_kind': '-1/-1', 'origin': 'battlefield'},
            hit.objects,
            trigger=receipt,
        )
        assert graph.damage_listener(listen, receipt) is expected
        result = graph.replace_pending(listen, proposed_put, [])
        if expected:
            assert result.observed and result.observed.facts['amount'] == 3
            assert result.observed.trigger is receipt
        else:
            assert result.status == 'rejected' and not result.observed

    for resolve in (
        lambda changes: graph.replace_pending(edge, hit, changes),
        lambda changes: graph.external_damage(hit, changes),
    ):
        ordinary = resolve([])
        assert ordinary.observed and graph.matches_outcome(listen, ordinary) is True
        check(ordinary.observed, True)
        protected = resolve(graph.modifiers)
        assert protected.observed is None and graph.matches_outcome(listen, protected) is False
        for result in (ordinary, protected):
            check(result.proposed, False)
            check(replace(result.proposed, action=listen.source_id), False)
    check(replace(hit, action=listen.source_id), True)


def test_one_creature_cannot_have_two_controllers_in_the_same_hit():
    graph = deck(mage(), vigor())
    hit = proposed(dealer='body', dealer_controller='you', actor='opponent', object_controller='opponent')
    result = graph.external_damage(hit, graph.modifiers)
    assert result.status == 'rejected' and not result.consequences
