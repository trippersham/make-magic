"""Check printed count relationships through the same selection and result consumers."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.regulations import Source
from pipeline.transforms.strategy.tests import test_wc_population as p
from pipeline.transforms.strategy.tests.test_cost_events import BASE

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical population declarations')

OPPOSING = dict(p.OBJ, zone='battlefield', controller='opponent', fragment='t:creature', snapshot='resolution')
PLAYER = {'kind': 'player', 'player': 'you', 'guards': []}
CREATURE = Member('one', 'object', controller='b', zone='battlefield', resolution={'type_line': 'Creature — Elf'})


def play(source, event, eligible, action=p.SPELL):
    """Isolate the counted instruction from independent prevention or tap abilities."""
    result = p.effect(event=event, subject=PLAYER, quantity=p.SIZE, optional=False)
    graph = p.build(source, action, result, eligible)
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == event]
    return graph, edge


def check_amount(graph, edge, pool, selected, roster=None):
    evidence = ParticipantEvidence(
        edge, {'team': selected}, {'team': CandidatePool(pool, True)}, 'a', affiliations=roster
    )
    pending = Observation(edge.output.event, {'actor': 'you', 'object': 'a'}, {}, participants=evidence)
    ok, bound = graph.bind_pending(edge, pending)
    assert ok is True and bound.facts['amount'] == len(selected)
    wrong = replace(pending, facts=dict(pending.facts, amount=len(selected) + 1))
    assert graph.bind_pending(edge, wrong)[0] is False
    # Knowing which creatures count doesn't establish who receives the result.
    for recipient, expected in [('b', False), ('opponent', False), (None, None), ('you', True)]:
        hit = replace(pending, facts=dict(pending.facts, object=recipient))
        assert graph.bind_pending(edge, hit)[0] is expected, recipient
    conflict = replace(pending, facts=dict(pending.facts, source_controller='b'))
    assert graph.bind_pending(edge, conflict)[0] is False
    partial = replace(evidence, pools={'team': CandidatePool(pool, False)})
    assert graph.bind_pending(edge, replace(pending, participants=partial))[0] is None
    assert graph.bind_pending(edge, replace(pending, participants=None))[0] is None


def test_riot_control_needs_opponents_but_no_tap_state():
    card = p.card('Riot Control', 'Instant', 'You gain 1 life for each creature your opponents control.')
    graph, edge = play(card, 'lifegain', OPPOSING)
    roster = Source(holder=edge.object_id, controller='a', active=True, opponents=('b', 'c'))
    enemy = replace(CREATURE, identity='two', controller='c', token=True)
    ally = replace(CREATURE, identity='ally', controller='d')
    land = replace(CREATURE, identity='land', resolution={'type_line': 'Land'})
    pool = (CREATURE, enemy, ally, land)
    assert p.read(graph, edge, *pool).amount is None
    check_amount(graph, edge, pool, (CREATURE, enemy), roster)
    check_amount(graph, edge, (ally, land), (), roster)


def test_hyldas_crown_only_draws_for_tapped_opposing_creatures():
    card = p.card(
        "Hylda's Crown of Winter",
        'Legendary Artifact',
        "{3}, Sacrifice Hylda's Crown of Winter: Draw a card for each tapped creature your opponents control.",
    )
    sacrifice = {'event': 'permanent-sacrificed', 'subject': p.ref('self')}
    activation = dict(p.ACTION, kind='activated', cost=dict(BASE, mana='{3}', events=[sacrifice]))
    graph, edge = play(card, 'draw-a-card', dict(OPPOSING, guards=[p.guard('event.tapped')]), activation)
    assert graph.payments and all(e.payment_id == edge.payment_id for e in graph.payments)
    roster = Source(holder=edge.object_id, controller='a', active=True, opponents=('b',))
    tapped = replace(CREATURE, facts={'tapped': True})
    other = replace(tapped, identity='other', controller='a')
    untapped = replace(CREATURE, identity='up', facts={'tapped': False})
    check_amount(graph, edge, (tapped, untapped, other), (tapped,), roster)
    assert p.read(graph, edge, CREATURE, affiliations=roster).amount is None


def test_fog_of_war_counts_all_creatures_without_needing_controllers():
    card = p.card('Fog of War', 'Instant', 'You gain 1 life for each creature on the battlefield.')
    graph, edge = play(card, 'lifegain', dict(OPPOSING, controller='either'))
    pool = (CREATURE, replace(CREATURE, identity='two', controller=None))
    check_amount(graph, edge, pool, pool)


@pytest.mark.parametrize(
    'condition', ['event.amount > 0', 'event.paid', 'event.count > 0', 'trigger.identity == candidate.identity']
)
def test_a_pool_member_cannot_supply_an_unbound_action_or_result(condition):
    source = p.card(
        'Leafkin Avenger',
        'Creature — Elemental Druid',
        '{T}: Add {G} for each creature with power 4 or greater you control.',
    )
    from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE

    graph = p.build(
        source, ACTIVATE, p.mana('G', p.SIZE), dict(OPPOSING, controller='you', guards=[p.guard(condition)])
    )
    assert graph.gaps and not any(a.output and a.output.event == 'mana-produced' for a in graph.abilities)


def test_leafkin_avenger_reads_power_from_the_supplied_resolution_snapshot():
    from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE

    source = p.card(
        'Leafkin Avenger',
        'Creature — Elemental Druid',
        '{T}: Add {G} for each creature with power 4 or greater you control.',
    )
    guard = p.guard('candidate.resolution.power >= 4')
    group = dict(OPPOSING, controller='you', guards=[guard])
    graph = p.build(source, ACTIVATE, p.mana('G', p.SIZE), group)
    assert not graph.gaps
    edge = next(a for a in graph.abilities if a.output and a.output.event == 'mana-produced')
    large = replace(CREATURE, controller='a', resolution={'type_line': 'Creature', 'power': '4'})
    small = replace(large, identity='small', resolution={'type_line': 'Creature', 'power': '3'})
    assert p.read(graph, edge, large, small).members == ('one',)
    missing = replace(small, resolution={'type_line': 'Creature'}, facts={'power': 9})
    assert p.read(graph, edge, large, missing).amount is None


@pytest.mark.parametrize(
    'expression', ['event.count >= 3', '!(event.count < 3)', 'event.count == 3 || event.count > 3']
)
def test_razorfield_rhino_threshold_uses_the_battlefield_population(expression):
    card = p.card(
        'Razorfield Rhino',
        'Artifact Creature — Rhino',
        'Metalcraft — This creature gets +2/+2 as long as you control three or more artifacts.',
    )
    test = {'participant': p.ref('team'), 'guard': p.guard(expression)}
    result = p.effect(p.CHANGE, delta={'power': 2, 'toughness': 2, 'per': None}, requires=[test], optional=False)
    graph = p.build(card, p.STATIC, result, dict(OPPOSING, controller='you', fragment='t:artifact'))
    assert not graph.gaps
    edge = next(a for a in graph.abilities if a.output and a.output.event == 'power-toughness-changed')
    holder = replace(CREATURE, identity=edge.object_id, controller='a', resolution=card)
    cards = [replace(holder, identity=str(n)) for n in range(1, 4)]
    for n, delta in enumerate((0, 0, 2, 2)):
        change = p.read(graph, edge, holder, *cards[:n])
        assert (change.power, change.toughness) == (delta, delta)
    assert p.read(graph, edge, holder, *cards, complete=False).applies is None


def test_member_identity_fields_cannot_be_forged_in_the_facts_dictionary():
    card = p.card('Fog of War', 'Instant', 'You gain 1 life for each creature on the battlefield.')
    # Mutate the printed selector to observe each alias on the same supplied member.
    fields = 'event.controller == candidate.controller && event.owner == candidate.owner && event.token'
    group = dict(OPPOSING, controller='either', guards=[p.guard(fields)])
    graph, edge = play(card, 'lifegain', group)
    row = replace(CREATURE, token=True, owner='c', facts={'owner': 'other', 'controller': 'other', 'token': False})
    assert p.read(graph, edge, row).amount == 1
    assert p.read(graph, edge, replace(row, token=False)).amount == 0
    assert p.read(graph, edge, replace(row, token=None)).amount is None
