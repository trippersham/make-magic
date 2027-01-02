"""CR 729.1. The placement, the beginning of main and the mill have distinct witnesses."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Step
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    TRIGGER,
    archived_packet,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

PRE = Step(step='precombat-main', player='opponent')
PAT = Member('Pat', 'player', facts={'rad_counters': 2}, resolution={'rad_counters': 3})
LAND = 'land-enters-battlefield'


@pytest.fixture
def graph(monkeypatch):
    """Compile the relevant Oracle clauses and an independent listener through the direct builder."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    master = card(
        'The Master, Transcendent',
        'Legendary Artifact Creature — Mutant',
        'When The Master enters, target player gets two rad counters.',
    )
    slot = named('recipient', eligible={'kind': 'player', 'player': 'either', 'guards': []}, targeting=True)
    rad = dict(RESULT, event='counter-placed', subject=ref('recipient'), counter_kind='rad', quantity=2, placer=None)
    target = dict(
        TRIGGER, triggers=[trigger('permanent-enters-battlefield', subject='self')], targets=[slot], effects=[rad]
    )

    offer = 'you may get two rad counters.'
    farmer = card(
        'Tato Farmer', 'Creature — Zombie Mutant Peasant', 'Landfall — Whenever a land you control enters, ' + offer
    )
    take = dict(rad, subject=ref('you'), optional=True, conditions=[offer])
    landfall = dict(TRIGGER, triggers=[trigger(LAND)], effects=[take])

    hub = card('Aether Hub', 'Land', 'When this land enters, you get {E} (an energy counter).')
    energy = dict(RESULT, event='energy', subject=ref('you'))
    entry = dict(TRIGGER, triggers=[trigger(LAND, subject='self')], effects=[energy])

    zombie = card('Glowing One', 'Creature — Zombie Mutant', 'Whenever a player mills a nonland card, you gain 1 life.')
    nonland = trigger('card-milled', actor='either', fragment='-t:land', origin='library')
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=1)
    listener = dict(TRIGGER, triggers=[nonland], effects=[gain])
    blood = card('Exquisite Blood', 'Enchantment', 'Whenever an opponent loses life, you gain that much life.')
    # Test the listener only. The graph need not infer the amount gained.
    loss = trigger('life-loss-drain', actor='opponent', subject='player')
    drain = dict(TRIGGER, triggers=[loss], effects=[dict(gain, quantity=None)])
    g = deck(
        (master, archived_packet(target)),
        (farmer, archived_packet(landfall)),
        (hub, archived_packet(entry)),
        (zombie, archived_packet(listener)),
        (blood, archived_packet(drain)),
    )
    assert not g.gaps
    return g


def place(g, who='Pat', *, selected: str | None = 'Pat', entrant='0', event='counter-placed', side=None):
    (edge,) = g.select(Selector(0, 'counter-placed', line=1))
    evidence = None
    if selected:
        evidence = ParticipantEvidence(edge, {'recipient': (Member(selected, 'player'),)}, {}, 'you')
    cards = {str(i): row for i, row in enumerate(g.cards)}
    incoming = Observation(
        'permanent-enters-battlefield', {'object': entrant, 'actor': 'you', 'destination': 'battlefield'}, cards
    )
    facts = {'object': who, 'actor': side or ('you' if who == 'you' else 'opponent'), 'placer': 'you'}
    return g.replace_pending(edge, Observation(event, facts, cards, trigger=incoming, participants=evidence), ())


def move(g, identity='1', **updates):
    facts = {
        'object': identity,
        'object_owner': 'Pat',
        'actor': 'opponent',
        'origin': 'library',
        'destination': 'graveyard',
        'token': False,
        'stack_identity': 'main',
    } | updates
    return Observation('card-milled', facts, {identity: g.cards[int(identity)]}, completed=True)


def test_placement_is_required_but_cannot_supply_the_precombat_stock(graph):
    g = graph
    receipt = place(g)
    assert receipt.observed and receipt.observed.facts['amount'] == 2
    assert not any(port.event == 'mill' for _, port in g.supplies)
    for placement, expected in (
        (receipt, True),
        (place(g, entrant='1'), False),
        (place(g, who='Rae'), False),
        (place(g, selected='Rae'), False),
        (place(g, 'you', selected='you'), False),
        (place(g, selected=None), None),
        (None, None),
        (replace(receipt, observed=receipt.proposed), False),
        (place(g, event='rad'), True),
    ):
        result = g.radiation(placement, PAT, PRE)
        assert result.triggers is expected
        assert (result.mill is not None) == (expected is True)
    wrong = place(g, side='you')
    assert g.radiation(wrong, PAT, Step(step='precombat-main', player='you')).triggers is False
    assert g.radiation(receipt, Member('Pat', 'player'), PRE).triggers is None
    assert g.radiation(receipt, PAT, PRE).triggers is True


@pytest.mark.parametrize(('player', 'side'), [('you', 'you'), ('Pat', 'opponent')])
def test_the_same_player_must_have_rad_at_both_windows(graph, player, side):
    receipt = place(graph, player, selected=player)
    active = replace(PAT, identity=player)
    pre = Step(step='precombat-main', player=side)
    post = Step(step='postcombat-main', player=side)
    wrong = Step(step='precombat-main', player='opponent' if side == 'you' else 'you')
    for step, member, fires, resolves in [
        (pre, active, True, True),
        (post, active, False, False),
        (wrong, active, False, False),
        (None, active, None, None),
        (pre, replace(active, identity='Rae'), False, False),
        (pre, replace(active, identity=None), None, None),
        (pre, replace(active, identity='opponent'), None, None),
        (pre, replace(active, kind='object'), False, False),
        (pre, replace(active, facts={'rad_counters': 0}), False, False),
        (pre, replace(active, facts={'rad_counters': True}), None, None),
        (pre, replace(active, resolution={'rad_counters': 0}), True, False),
        (pre, replace(active, resolution=None), True, None),
        (pre, active, True, True),
    ]:
        rule = graph.radiation(receipt, member, step)
        assert (rule.triggers, rule.resolves) == (fires, resolves)
        assert rule.controller == (player if fires else None)
        if resolves:
            assert rule.mill and rule.mill.event == 'mill'
            assert rule.mill.facts['amount'] == 3 and rule.mill.facts['object'] == player
            assert rule.mill.facts['actor'] == side and rule.mill.facts.get('source') is None
            assert rule.mill.cause is rule.mill.producer_key is None
            assert rule.linked is None and not rule.consequences
        else:
            assert rule.mill is None and not rule.consequences


def test_only_actual_nonlands_supply_loss_and_removal(graph):
    g = graph
    receipt = place(g)
    land, farmer, zombie = (move(g, i) for i in ('2', '1', '3'))
    (listener,) = g.select(Selector(3, 'lifegain'))
    (blood,) = g.select(Selector(4, 'lifegain'))
    assert listener.trigger and blood.trigger
    for cards, count in [
        ((land, farmer, zombie), 2),
        ((land,), 0),
        ((), 0),
        ((farmer,), 1),
        ((land, farmer, zombie), 2),
    ]:
        rule = g.radiation(receipt, PAT, PRE, stack_identity='main', milled=cards)
        assert rule.linked is True and rule.mill and rule.mill.facts['amount'] == 3
        assert sum(c.check(listener.trigger, holder='3') is True for c in cards) == count
        if not count:
            assert not rule.consequences
            continue
        loss, removal = rule.consequences
        assert (loss.event, removal.event) == ('life-loss-drain', 'counter-removed')
        assert removal.facts['counter_kind'] == 'rad'
        assert loss.check(blood.trigger, holder=blood.object_id) is True
        assert removal.check(blood.trigger, holder=blood.object_id) is False
        for result in rule.consequences:
            assert result.trigger is rule.mill and result.producer_key is None and result.cause is None
            assert result.facts['amount'] == count and result.facts['object'] == 'Pat'
            assert result.facts['actor'] == 'opponent' and result.facts['stack_identity'] == 'main'


def test_mill_evidence_cannot_be_borrowed_from_another_occurrence(graph):
    g = graph
    receipt = place(g)
    good = move(g)
    assert g.radiation(receipt, PAT, PRE, milled=(good,)).linked is None
    assert g.radiation(receipt, PAT, PRE, milled=()).linked is None
    for moves, expected in [
        ((good,), True),
        ((move(g, stack_identity='other'),), False),
        ((move(g, object_owner='Rae'),), False),
        ((move(g, owner='Rae'),), False),
        ((move(g, origin_player='Pat', destination_player='Pat'),), True),
        ((move(g, origin_player='Rae'),), False),
        ((move(g, destination_player='Rae'),), False),
        ((move(g, origin_player=None),), None),
        ((move(g, origin='hand'),), False),
        ((replace(good, trigger=receipt.observed),), False),
        ((move(g, actor='you'),), False),
        ((move(g, token=True),), False),
        ((move(g, destination='hand'),), False),
        ((replace(good, event='discard'),), False),
        ((replace(good, completed=False),), False),
        ((replace(good, producer_key=receipt.producer.key),), False),
        ((good, good), False),
        (tuple(move(g, str(i)) for i in range(4)), False),
        ((move(g, stack_identity=None),), None),
        ((move(g, object_owner=None),), None),
        ((replace(good, objects={}),), None),
        (None, None),
        ((good,), True),
    ]:
        rule = g.radiation(receipt, PAT, PRE, stack_identity='main', milled=moves)
        assert rule.linked is expected
        assert rule.mill and rule.mill.facts['amount'] == 3
        assert bool(rule.consequences) == (expected is True)


def test_landfall_radiation_is_independent_of_the_lands_energy(graph):
    g = graph
    rows = {str(i): row for i, row in enumerate(g.cards)}
    land = Observation(LAND, {'object': '2', 'actor': 'you', 'origin': 'hand', 'destination': 'battlefield'}, rows)
    active = replace(PAT, identity='you')
    window = Step(step='precombat-main', player='you')
    for position, event, expected in [(1, 'counter-placed', True), (2, 'energy', False), (1, 'rad', True)]:
        (edge,) = (edge for edge, port in g.supplies if edge.position == position and port.event == event)
        pending = Observation(event, {'object': 'you', 'actor': 'you', 'placer': 'you'}, rows, trigger=land)
        receipt = g.replace_pending(edge, pending, ())
        assert receipt.observed and receipt.observed.completed
        card_move = move(g, actor='you', object_owner='you')
        rule = g.radiation(receipt, active, window, stack_identity='main', milled=(card_move,))
        assert rule.triggers is expected
        assert [c.event for c in rule.consequences] == (['life-loss-drain', 'counter-removed'] if expected else [])
        assert all(c.facts['object'] == 'you' for c in rule.consequences)
        if expected:
            (blood,) = g.select(Selector(4, 'lifegain'))
            assert rule.consequences[0].check(blood.trigger, holder=blood.object_id) is False
            missing = g.replace_pending(edge, replace(pending, trigger=None), ())
            assert g.radiation(missing, active, window).triggers is None


def test_named_rad_and_generic_placement_share_one_receipt_only_within_their_graph(graph):
    ambusher = card(
        'Nightkin Ambusher',
        'Creature — Mutant Warrior',
        'When this creature enters, target player gets four rad counters.',
    )
    slot = named('foe', eligible={'kind': 'player', 'player': 'either', 'guards': []}, targeting=True)
    resource = dict(RESULT, event='rad', subject=ref('foe'))
    action = dict(
        TRIGGER,
        triggers=[trigger('creature-enters-battlefield', subject='self')],
        targets=[slot],
        effects=[resource],
    )
    other = deck((ambusher, archived_packet(action)))
    assert not other.gaps
    (edge,) = other.select(Selector(0, 'rad'))
    choice = ParticipantEvidence(edge, {'foe': (Member('Pat', 'player'),)}, {}, 'you')
    rows = {'0': other.cards[0]}
    entry = Observation('creature-enters-battlefield', {'object': '0', 'actor': 'you'}, rows)
    facts = {'object': 'Pat', 'actor': 'opponent', 'placer': 'you', 'amount': 4}
    pending = Observation('counter-placed', facts, rows, trigger=entry, participants=choice)
    receipt = other.replace_pending(edge, pending, ())
    assert receipt.observed and receipt.observed.facts['counter_kind'] == 'rad'
    for g, expected in [(other, True), (graph, None), (other, True)]:
        result = g.radiation(receipt, PAT, PRE)
        assert result.triggers is expected
        if expected:
            assert result.mill and result.mill.facts['amount'] == 3
