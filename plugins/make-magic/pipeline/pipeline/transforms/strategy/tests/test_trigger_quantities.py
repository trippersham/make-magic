"""A result reads its incoming hit or cast, even on repeated uses of one source."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import event_evidence as evidence
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_player_exclusions import PLAYER, RECIPIENT, bound
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

HIT = {'from': 'trigger', 'property': 'amount'}
SPENT = {'from': 'trigger', 'property': 'mana-spent'}


@pytest.fixture(params=['direct', 'reader'], autouse=True)
def builder(monkeypatch, request):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def placement(quantity=HIT, *, sibling=False):
    line = 'Whenever this artifact deals damage to a player, that player gets that many energy counters.'
    entry = dict(trigger('damage-dealt', subject='self', guards=[RECIPIENT], amount=None), role='source')
    effect = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        quantity=quantity,
        counter_kind='energy',
        placer=None,
    )
    doc = packet(dict(TRIGGER, triggers=[entry], effects=[effect, DRAW] if sibling else [effect]))
    return deck((card('Meter', 'Artifact', line + (' Draw a card.' if sibling else '')), doc))


def outcome(edge, incoming, **facts):
    return Observation(
        edge.output.event,
        {'source': edge.object_id, 'actor': 'opponent', **facts},
        {},
        action=edge.source_id,
        cause=edge.source_id,
        trigger=incoming,
    )


def test_counters_follow_only_this_hit_on_this_player():
    graph = placement()
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    assert edge.trigger_amount and edge.trigger_amount.property == 'amount'
    assert edge.quantity is None

    def check(hit, **overrides):
        result = outcome(edge, hit, **{'object': 'first', 'counter_kind': 'energy', **overrides})
        return graph.trigger_quantity(edge, hit, result)

    first = bound(edge, amount=2)
    for n in (0, 5, 2, 2**70):
        hit = bound(edge, amount=n)
        proof = check(hit)
        assert proof.possible is True and proof.amount == n and proof.trigger is hit
    assert check(first).amount == 2
    assert check(first, object='second').possible is False
    assert check(first, counter_kind='poison').possible is False
    assert check(first, quantity=5).possible is False
    assert check(bound(edge, amount=2, dealer='other')).possible is False
    assert check(replace(first, action=edge.source_id._replace(line=2))).possible is False
    assert check(bound(edge)).possible is None and check(bound(edge)).amount is None
    assert check(None).possible is None
    result = outcome(edge, first, object='first', counter_kind='energy')
    assert graph.trigger_quantity(edge, replace(first), result).possible is False
    assert graph.trigger_quantity(edge, first, replace(result, trigger=None)).possible is None
    with pytest.raises(ValueError):
        graph.trigger_quantity(replace(edge), first, result)
    for bad in (-1, True, '2', 2.5):
        assert check(bound(edge, amount=bad)).possible is False


def test_damage_per_selected_opponent_keeps_dealer_and_whole_hit():
    line = 'Whenever a creature deals damage to an opponent, it deals that much damage to each other opponent.'
    entry = trigger('damage-dealt', subject='player', actor='opponent', guards=[RECIPIENT], amount=None)
    group = dict(named('rest', eligible=PLAYER, count={'kind': 'each'}), distinct_from=['trigger'])
    effect = dict(RESULT, event='damage-dealt', recipient=ref('rest'), source=ref('trigger', 'source'), amount=HIT)
    doc = packet(dict(TRIGGER, triggers=[entry], targets=[group], effects=[effect]))
    graph = deck((card('Reflection', 'Enchantment', line), doc))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    hit = bound(edge, dealer='other', amount=7)
    players = tuple(Member(name, 'player') for name in ('first', 'second', 'third'))

    def check(who, dealer='other', selected=players[1:]):
        result = outcome(edge, hit, object=who, victim_type='player', dealer=dealer)
        return graph.trigger_quantity(
            edge,
            hit,
            result,
            actor='me',
            assignments={'rest': selected},
            pools={'rest': CandidatePool(players, complete=True)},
        )

    assert [check(who).amount for who in ('second', 'third')] == [7, 7]
    assert check('first').possible is False
    assert check('second', dealer=edge.object_id).possible is False
    assert check('second', selected=players[1:2]).possible is False


def test_cast_payment_total_is_local_to_the_cast_and_selected_target():
    line = (
        'Whenever you cast a blue spell, this artifact deals damage to target opponent '
        'equal to the amount of mana spent to cast that spell.'
    )
    slot = named('chosen', eligible=PLAYER, targeting=True)
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('chosen'), amount=SPENT)
    doc = packet(dict(TRIGGER, triggers=[trigger('spell-cast', fragment='c:u')], targets=[slot], effects=[effect]))
    graph = deck((card('Relay', 'Artifact', line), doc))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    assert edge.trigger_amount and edge.trigger_amount.property == 'mana-spent'
    assert edge.output and edge.output.amount is None
    assert not graph.payments
    cast = Observation(
        'spell-cast',
        {'object': 'spell', 'actor': 'you', 'caster': 'me', 'cast_id': 'a'},
        {'spell': {'cmc': 6, 'colors': ['U']}},
        action=edge.source_id,
    )

    def check(payment, witness=cast, target='second', **extra):
        incoming = replace(witness, cast_payment=payment)
        result = outcome(edge, incoming, object=target, victim_type='player', dealer=edge.object_id, **extra)
        return graph.trigger_quantity(
            edge, incoming, result, actor='me', assignments={'chosen': (Member('second', 'player'),)}
        )

    paid = evidence.CastPaymentTotal('a', 'spell', 'me', 2)
    for amount in (0, 2, 9):
        proof = check(replace(paid, mana_spent=amount))
        assert proof.possible is True and proof.amount == amount
    assert check(None).possible is None and check(None).amount is None
    assert check(replace(paid, mana_spent=None)).possible is None
    assert check(replace(paid, mana_spent=True)).possible is False
    for change in ({'spell': 'other'}, {'caster': 'opponent'}, {'cast_id': 'b'}):
        proof = check(replace(paid, **change))
        assert proof.possible is False and proof.amount is None
    assert check(paid, replace(cast, objects={'spell': {'colors': ['G'], 'cmc': 6}})).possible is False
    assert check(paid, replace(cast, event='spell-copied')).possible is False
    assert check(paid, target='third').possible is False
    assert check(paid, replace(cast, facts={**cast.facts, 'caster': 'other'})).possible is False
    assert check(paid, replace(cast, facts={**cast.facts, 'cast_id': None})).possible is None
    assert check(paid, replace(cast, facts={**cast.facts, 'object': 'wrong'})).possible is False
    assert check(paid, amount=6).possible is False
    assert check(paid, amount=2).amount == 2
    assert check(paid, replace(cast, facts={**cast.facts, 'caster': None})).possible is None


def test_incompatible_trigger_read_does_not_remove_sibling():
    graph = placement(SPENT, sibling=True)
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))
    assert graph.select(Selector(0, 'draw-a-card'))
    with pytest.raises(ValidationError):
        placement({'from': 'trigger', 'property': 'mana-value'})
    with pytest.raises(ValidationError):
        placement({**HIT, 'via': 'owner'})


def test_downstream_keeps_cast_for_unknown_spend():
    line = (
        'Whenever you cast a blue spell, this creature deals damage to each opponent '
        'equal to the amount of mana spent to cast that spell.'
    )
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=PLAYER, amount=SPENT)
    doc = packet(dict(TRIGGER, triggers=[trigger('spell-cast', fragment='c:u')], effects=[effect]))
    graph = deck(
        (card('Pulse', 'Creature', line), doc),
        (card('Blue', 'Sorcery', colors=['U']), packet()),
        watcher('damage-dealt', subject='player', actor='opponent', amount=None),
    )
    walk = graph.traverse()
    (path,) = [p for p in walk.paths if p.source.position == 1 and p.target.position == 0]
    (step,) = [p for p in walk.downstream(path) if p.target.position == 2]
    assert step.trigger_observation is not None
    assert step.trigger_observation.action == path.target.source_id
    assert step.trigger_observation.facts['object'] == '1'
    assert step.trigger_observation.cast_payment is None
    assert step.source.trigger_amount and step.source.trigger_amount.property == 'mana-spent'


def test_downstream_keeps_literal_hit_on_its_creature():
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('body'), amount=3)
    spell = packet(dict(SPELL, targets=[CREATURE], effects=[hit]))
    entry = trigger('damage-dealt', subject='self', amount=None)
    effect = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        quantity=HIT,
        counter_kind='+1/+1',
        placer=None,
    )
    doc = packet(dict(TRIGGER, triggers=[entry], effects=[effect]))
    line = 'Whenever this creature is dealt damage, put that many +1/+1 counters on it.'
    graph = deck(
        (card('Spark', 'Sorcery', 'Spark deals 3 damage to target creature.'), spell),
        (card('Grow', 'Creature', line), doc),
        watcher('counter-placed'),
    )
    walk = graph.traverse()
    (path,) = [p for p in walk.paths if p.source.position == 0 and p.target.position == 1]
    (step,) = [p for p in walk.downstream(path) if p.target.position == 2]
    incoming = step.trigger_observation
    assert incoming and incoming.facts.get('amount') == 3
    proposal = outcome(step.source, incoming, actor='you', object='1', counter_kind='+1/+1')
    assert graph.trigger_quantity(step.source, incoming, proposal).amount == 3


def test_selected_dealer_is_bound_independently_of_recipient():
    line = (
        'Whenever you cast a spell, target creature deals damage equal to the mana spent to cast it to each opponent.'
    )
    effect = dict(RESULT, event='damage-dealt', source=ref('body'), recipient=PLAYER, amount=SPENT)
    doc = packet(dict(TRIGGER, triggers=[trigger('spell-cast')], targets=[CREATURE], effects=[effect]))
    graph = deck((card('Duel', 'Artifact', line), doc))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    cast = Observation(
        'spell-cast',
        {'object': 'spell', 'actor': 'you', 'caster': 'me', 'cast_id': 'a'},
        {},
        action=edge.source_id,
        cast_payment=evidence.CastPaymentTotal('a', 'spell', 'me', 3),
    )

    def check(snapshot, dealer):
        result = outcome(edge, cast, object='other', dealer=dealer, victim_type='player')
        result.objects.update({'chosen': {'type_line': 'Creature'}, 'unselected': {'type_line': 'Creature'}})
        return snapshot.trigger_quantity(
            edge, cast, result, actor='me', assignments={'body': (Member('chosen', 'object', zone='battlefield'),)}
        )

    assert check(graph, 'chosen').amount == 3
    assert check(graph, 'unselected').possible is False
    assert check(replace(graph, abilities=(edge,)), 'chosen').possible is None


@pytest.mark.parametrize('event', ['damage-dealt', 'combat-damage-dealt'])
def test_static_quantity_can_be_zero_without_emitting_a_zero_hit(event):
    line = (
        'Whenever this artifact deals '
        + ('combat ' if event == 'combat-damage-dealt' else '')
        + 'damage to a player, that player gets that many energy counters.'
    )
    entry = dict(
        trigger(event, subject='self', guards=[RECIPIENT], **({'amount': None} if event == 'damage-dealt' else {})),
        role='source',
    )
    effect = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        quantity=HIT,
        counter_kind='energy',
        placer=None,
    )
    graph = deck((card('Receiver', 'Artifact', line), packet(dict(TRIGGER, triggers=[entry], effects=[effect]))))
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    for value in [2, 0, 3]:
        hit = bound(edge, amount=value)
        counter = outcome(edge, hit, object='first', counter_kind='energy')
        assert graph.trigger_quantity(edge, hit, counter).amount == value
        assert graph.damage_listener(edge, hit) is (value > 0)
        assert (graph.replace_pending(edge, counter, ()).observed is not None) is (value > 0)


def test_pending_cast_damage_keeps_the_selected_recipient_and_payer():
    """A pending result must use the same selection and payment as its quantity proof."""
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    line = (
        'Whenever you cast a red spell, this artifact deals damage to target opponent '
        'equal to the amount of mana spent to cast that spell.'
    )
    slot = named('chosen', eligible=PLAYER, targeting=True)
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('chosen'), amount=SPENT)
    doc = packet(dict(TRIGGER, triggers=[trigger('spell-cast', fragment='c:r')], targets=[slot], effects=[effect]))
    graph = deck((card('Relay', 'Artifact', line), doc))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    paid = evidence.CastPaymentTotal('a', 'spell', 'me', 2)
    cast = Observation(
        'spell-cast',
        {'object': 'spell', 'actor': 'you', 'caster': 'me', 'cast_id': 'a'},
        {'spell': {'cmc': 6, 'colors': ['R']}},
        action=edge.source_id,
        cast_payment=paid,
    )
    selection = ParticipantEvidence(edge, {'chosen': (Member('B', 'player'),)}, {}, 'me')
    hit = replace(
        outcome(
            edge,
            cast,
            object='B',
            victim_type='player',
            dealer=edge.object_id,
            dealer_controller='you',
            combat=False,
            amount=2,
        ),
        participants=selection,
    )

    def possible(observation):
        return graph.replace_pending(edge, observation, ()).permitted

    assert possible(hit) is True
    assert possible(replace(hit, trigger=replace(cast, cast_payment=None))) is None
    assert possible(replace(hit, trigger=replace(cast, cast_payment=replace(paid, cast_id='b')))) is False
    assert possible(replace(hit, trigger=replace(cast, cast_payment=replace(paid, mana_spent=0)))) is False
    assert possible(replace(hit, participants=replace(selection, actor='B'))) is False
    assert possible(replace(hit, participants=replace(selection, edge=replace(edge)))) is False
    assert possible(replace(hit, facts=hit.facts | {'object': 'C'})) is False
    assert graph.trigger_quantity(edge, cast, hit, actor='B').possible is False
    assert graph.trigger_quantity(edge, cast, hit, assignments={}).possible is False
    assert possible(hit) is True
