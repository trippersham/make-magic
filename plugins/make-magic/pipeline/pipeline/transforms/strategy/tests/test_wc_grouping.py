"""Printed trigger clauses with supplied members. A deck path supplies no actual occurrence."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction, Trigger
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, MAKE, OBJ, TOKEN, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_grouped_combat import attack
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

ARRIVAL = 'card-enters-graveyard'
ATTACK = 'creature-attacks'
LAND = trigger(
    ARRIVAL, actor='either', token=False, fragment='t:land', guards=[guard('objects', 'event.object_owner == "you"')]
)
GITROG = card(
    'The Gitrog Monster',
    'Legendary Creature — Frog Horror',
    'Whenever one or more land cards are put into your graveyard from anywhere, draw a card.',
)
SLOGURK = card(
    'Slogurk, the Overslime',
    'Legendary Creature — Ooze',
    'Whenever a land card is put into your graveyard from anywhere, put a +1/+1 counter on Slogurk.',
)
TEO = card(
    'Teo, Spirited Glider',
    'Legendary Creature — Human Pilot Ally',
    'Whenever one or more creatures you control with flying attack, draw a card, then discard a card.',
)
canonical = pytest.mark.skipif(not CANONICAL, reason='Canonical collection subject')


def listener(source, entry, *effects, participants=()):
    action = dict(
        ACTION,
        kind='triggered',
        participants=list(participants),
        created_by=None,
        missing_trigger=None,
        triggers=[entry],
        effects=list(effects),
    )
    return source, packet(action)


def lands():
    place = effect(event='counter-placed', counter_kind='+1/+1', quantity=1, placer=None, subject=ref('self'))
    return deck(listener(GITROG, dict(LAND, role='collection'), effect(DRAW)), listener(SLOGURK, LAND, place))


def arrival(obj, occurrence: str | None = 'mill', types: str | None = 'Basic Land — Forest', **changes):
    facts = {
        'object': obj,
        'occurrence': occurrence,
        'actor': 'you',
        'object_owner': 'you',
        'token': False,
        'origin': 'library',
    }
    return Observation(ARRIVAL, facts | changes, {obj: {'type_line': types}})


@canonical
def test_simultaneous_lands_supply_one_draw_and_two_individual_placements():
    graph = lands()
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card', trigger=ARRIVAL))
    (place,) = graph.select(Selector(1, 'counter-placed', trigger=ARRIVAL))
    a = arrival('a')
    b = arrival('b', actor='opponent', object_controller='opponent', origin='battlefield')
    later = arrival('a', 'second')
    batch = [a, arrival('other', object_owner='opponent'), arrival('spell', types='Instant'), b, a, later]
    groups = graph.occurrence_triggers(draw, batch)
    singles = graph.occurrence_triggers(place, batch)
    assert not groups.unresolved and not singles.unresolved
    assert [(g.occurrence, g.members) for g in groups.triggers] == [('mill', (a, b)), ('second', (later,))]
    assert [g.members for g in singles.triggers] == [(a,), (b,), (later,)]
    assert len({g.key for g in (*groups.triggers, *singles.triggers)}) == 5
    assert groups.triggers[0].key == graph.occurrence_triggers(draw, [b, a]).triggers[0].key
    assert not graph.occurrence_triggers(draw, []).triggers


@canonical
def test_unknown_conflicting_and_unrelated_arrivals_cannot_supply_members():
    graph = lands()
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (place,) = graph.select(Selector(1, 'counter-placed'))
    a = arrival('a')
    missing = (arrival('b', None), arrival('c', object_owner=None), arrival('d', types=None), arrival(None))
    excluded = [
        arrival('e', token=True),
        arrival('f', destination='exile'),
        arrival('g', destination_player='opponent'),
        arrival('copy', origin='stack', kind='spell', is_card=False),
        arrival('conflict', owner='opponent'),
        replace(a, action=place.source_id),
        replace(a, event='mill'),
        replace(a, producer_key=place.key),
    ]
    result = graph.occurrence_triggers(draw, [*missing, *excluded, a])
    assert result.unresolved == missing
    (group,) = result.triggers
    assert group.members == (a,)
    with pytest.raises(ValueError):
        graph.occurrence_triggers(draw, [a, arrival('a', object_owner='opponent')])
    with pytest.raises(ValueError):
        graph.occurrence_triggers(replace(draw), [a])


def attacker(obj, defender, *, flying=True, types='Creature — Bird', **facts):
    member = attack(obj, defender, controller='you', actor='you', declared=True, **facts)
    return replace(member, objects={obj: {'type_line': types, 'keywords': ['Flying'] if flying else []}})


@canonical
def test_declaration_retains_flyers_across_defenders_and_shares_identity_between_results():
    entry = dict(trigger(ATTACK, fragment='t:creature kw:flying'), role='collection')
    chosen = named(
        'card',
        eligible=dict(
            OBJ,
            zone='hand',
            controller='either',
            token=False,
            snapshot='resolution',
            guards=[guard('resolution', 'event.object_owner == event.actor')],
        ),
    )
    discard = effect(event='discard', quantity=1, subject=ref('card'))
    pair = listener(TEO, entry, effect(DRAW), discard, participants=[chosen])
    graph = deck(pair, pair)
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (other,) = graph.select(Selector(1, 'draw-a-card'))
    (drop,) = graph.select(Selector(0, 'discard'))
    a, b = attacker('a', 'p'), attacker('b', 'q')
    later = attacker('a', 'p', occurrence='extra')
    batch = [a, attacker('c', 'p', flying=False), b, later, a]
    groups = graph.combat_triggers(draw, batch)
    assert not groups.unresolved
    first, second = groups.triggers
    assert first.members == (a, b) and first.player is None and second.members == (later,)
    assert first.key == graph.occurrence_triggers(drop, [b, a]).triggers[0].key
    assert first.key != second.key and first.key != graph.combat_triggers(other, [a, b]).triggers[0].key
    with pytest.raises(ValueError):
        first.context()
    for update in ({'declared': False}, {'actor': 'opponent'}, {'object_controller': 'opponent'}):
        assert not graph.combat_triggers(draw, [replace(a, facts=a.facts | update)]).triggers
    assert graph.combat_triggers(draw, [attacker('x', None)]).unresolved


@canonical
def test_vampires_share_one_blood_creation_without_needing_flying():
    source = card(
        'Glass-Cast Heart', 'Artifact', 'Whenever one or more Vampires you control attack, create a Blood token.'
    )
    entry = dict(trigger(ATTACK, fragment='t:vampire'), role='collection')
    blood = effect(
        MAKE, result_id=None, rule='blood', definition=None, quantity=1, subject=dict(TOKEN, controller='you')
    )
    graph = deck(listener(source, entry, blood))
    assert not graph.gaps
    (create,) = graph.select(Selector(0, 'token-created', trigger=ATTACK))
    a = attacker('a', 'p', flying=False, types='Creature — Vampire')
    b = attacker('b', 'q', types='Creature — Vampire Rogue')
    (group,) = graph.combat_triggers(create, [a, attacker('c', 'q'), b]).triggers
    assert group.members == (a, b) and group.edge.rule == 'blood' and group.edge.quantity == 1


def test_collection_is_a_trigger_role_only_on_supported_events():
    entry = dict(LAND, role='collection')
    for invalid in (
        dict(trigger('spell-cast'), role='collection'),
        dict(entry, same_as=ref('self')),
        dict(LAND, frequency='once'),
    ):
        with pytest.raises(ValidationError):
            Trigger.model_validate(invalid)
    if not CANONICAL:
        with pytest.raises(ValidationError):
            Trigger.model_validate(entry)
        return
    examples = Extraction.model_json_schema()['$defs']['Trigger']['examples']
    (example,) = (item for item in examples if item['role'] == 'collection')
    assert example == entry
    graph = deck(listener(GITROG, example, effect(DRAW)))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.occurrence_triggers(draw, [arrival('a'), arrival('b')]).triggers[0].members == (
        arrival('a'),
        arrival('b'),
    )


@pytest.fixture
def mill_graph():
    analyst = card('Aftermath Analyst', 'Creature — Elf Detective', 'When this creature enters, mill three cards.')
    mill = listener(
        analyst, trigger('permanent-enters-battlefield', subject='self'), effect(DRAW, event='mill', quantity=3)
    )
    graph = deck(
        listener(GITROG, dict(LAND, role='collection'), effect(DRAW)),
        mill,
        (card('Swamp', 'Basic Land — Swamp'), packet()),
        (card('Dryad Arbor', 'Land Creature — Forest Dryad'), packet()),
    )
    assert not graph.gaps
    return graph


@canonical
def test_mill_paths_are_candidates_and_only_supplied_arrivals_can_form_a_group(mill_graph):
    graph = mill_graph
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (move,) = graph.select(Selector(1, ARRIVAL))
    (instruction,) = graph.select(Selector(1, 'mill'))
    assert instruction.quantity == 3
    paths = [p for p in graph.traverse().paths if p.target is draw and p.source is move]
    assert {p.position for p in paths} == {2, 3}
    supplied = replace(arrival('a', None), cause=move.source_id, producer_key=move.key, completed=True)
    unknown = graph.occurrence_triggers(draw, [supplied])
    assert unknown.unresolved == (supplied,) and not unknown.triggers
    batch = [replace(supplied, facts=supplied.facts | {'occurrence': n}) for n in ('first', 'second')]
    assert [g.members for g in graph.occurrence_triggers(draw, batch).triggers] == [(batch[0],), (batch[1],)]
    for wrong in (replace(batch[0], cause=draw.source_id), replace(batch[0], producer_key=instruction.key)):
        assert not graph.occurrence_triggers(draw, [wrong]).triggers
    no_cause = replace(batch[0], cause=None)
    assert graph.occurrence_triggers(draw, [no_cause]).unresolved == (no_cause,)


@canonical
def test_collection_cannot_export_an_arbitrary_member_as_the_trigger_object():
    # Hostile declaration. The extra result tries to exile one unnamed member.
    invalid = effect(event='card-exiled', subject=ref('trigger'))
    graph = deck(listener(GITROG, dict(LAND, role='collection'), effect(DRAW), invalid))
    assert graph.gaps and not graph.select(Selector(0, 'card-exiled'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (group,) = graph.occurrence_triggers(draw, [arrival('a'), arrival('b')]).triggers
    assert len(group.members) == 2


@canonical
def test_group_completed_mill_receipts_without_rewriting_the_supplier(mill_graph):
    graph = mill_graph
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (move,) = graph.select(Selector(1, ARRIVAL))
    entered = Observation(
        'creature-enters-battlefield',
        {'object': '1', 'actor': 'you', 'object_controller': 'you'},
        {'1': graph.cards[1]},
    )
    receipts = []
    for index in (2, 3):
        obj = str(index)
        pending = replace(arrival(obj), trigger=entered, objects={obj: graph.cards[index]})
        outcome = graph.replace_pending(move, pending, ())
        assert graph.matches_outcome(draw, outcome) is True
        assert outcome.observed and outcome.observed.completed
        receipts.append(outcome.observed)
    matches = graph.occurrence_triggers(draw, receipts)
    (group,) = matches.triggers
    assert not matches.unresolved and group.members == tuple(receipts)
    assert all(member.action == move.source_id for member in group.members)
    first = receipts[0]
    for wrong in (
        replace(first, action=draw.source_id),
        replace(first, action=None, facts=first.facts | {'source': draw.object_id}),
        replace(first, cause=draw.source_id),
        replace(first, action=None, producer_key=None, cause=draw.source_id),
        replace(arrival('a'), cause=draw.source_id),
    ):
        assert not graph.occurrence_triggers(draw, [wrong]).triggers


@canonical
@pytest.mark.parametrize('query', ['combat_triggers', 'occurrence_triggers'])
def test_keyed_attacks_need_the_native_attacker_and_its_own_cause(query):
    entry = dict(trigger(ATTACK, fragment='t:creature kw:flying'), role='collection')
    flyer = card('Flying Men', 'Creature — Human', keywords=['Flying'])
    graph = deck(listener(TEO, entry, effect(DRAW)), (flyer, packet()))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (native,) = [edge for edge, port in graph.native if edge.position == 1 and port.event == ATTACK]
    check = getattr(graph, query)
    a = attacker('1', 'p')
    receipt = replace(a, completed=True, producer_key=native.key, cause=native.source_id)
    for good in (a, receipt, replace(receipt, action=native.source_id)):
        (group,) = check(draw, [good]).triggers
        assert group.members == (good,)
    for wrong in (
        replace(receipt, cause=draw.source_id),
        replace(receipt, producer_key=draw.key),
        replace(receipt, producer_key=None, cause=draw.source_id),
        replace(receipt, facts=receipt.facts | {'source': '0'}),
        replace(receipt, facts=receipt.facts | {'object': '0'}, objects={'0': TEO}),
        replace(receipt, completed=False),
    ):
        result = check(draw, [wrong])
        assert not result.triggers and not result.unresolved
    unknown = replace(receipt, cause=None)
    assert check(draw, [unknown]).unresolved == (unknown,)


@canonical
@pytest.mark.parametrize('event', [ARRIVAL, ATTACK])
@pytest.mark.parametrize('zone_only', [True, False])
def test_collection_checks_explicit_listener_zone(event, zone_only):
    if event == ARRIVAL:
        graph, member = lands(), arrival('a')
    else:
        entry = dict(trigger(ATTACK, fragment='t:creature kw:flying'), role='collection')
        graph, member = deck(listener(TEO, entry, effect(DRAW))), attacker('a', 'p')
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for zone in ('battlefield', 'hand', 'exile', 'graveyard'):
        snapshot = {'zone': zone} if zone_only else dict(graph.cards[0], zone=zone)
        observed = replace(member, objects=member.objects | {'0': snapshot})
        result = graph.occurrence_triggers(draw, [observed])
        assert len(result.triggers) == int(zone == 'battlefield') and not result.unresolved


@canonical
def test_explicit_noncard_cannot_supply_a_graveyard_member_without_spell_kind():
    source = card('Observer', 'Enchantment', 'Whenever one or more instant cards enter a graveyard, draw a card.')
    entry = dict(trigger(ARRIVAL, actor='either', token=False, fragment='t:instant'), role='collection')
    graph = deck(listener(source, entry, effect(DRAW)))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    real = arrival('real', types='Instant', origin='stack', is_card=True)
    copy = arrival('copy', types='Instant', origin='stack', is_card=False)
    (group,) = graph.occurrence_triggers(draw, [real, copy]).triggers
    assert group.members == (real,)


@canonical
@pytest.mark.parametrize('explicit', [False, True])
def test_declining_a_single_upkeep_price_preserves_its_polarity(explicit):
    from pipeline.transforms.strategy.tests.test_cost_events import BASE
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice

    clause = 'unless you sacrifice a land'
    frog = card(
        GITROG['name'], GITROG['type_line'], f'At the beginning of your upkeep, sacrifice this creature {clause}.'
    )
    guard = {'slot': 'action', 'snapshot': 'objects', 'fragment': '', 'condition': '!event.paid'}
    result = effect(
        event='permanent-sacrificed', subject=ref('self'), conditions=[clause], guards=[guard] if explicit else []
    )
    payment = {'id': 'land', 'line': 1, 'optional': True, 'cost': dict(BASE, events=[sacrifice(fragment='t:land')])}
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        payments=[payment],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger('upkeep-begins', subject='player')],
        effects=[result],
    )
    doc = packet(action)
    graph = deck((frog, doc))
    assert not graph.gaps
    (unpaid,) = graph.select(Selector(0, 'permanent-sacrificed', subject='self'))
    (price,) = graph.select(Selector(0, 'permanent-sacrificed', subject='deck'))
    assert price.payment_id and not unpaid.payment_id
    assert price.output and unpaid.output
    assert not price.output.guards and len(unpaid.output.guards) == 1
    for facts, expected in [({}, None), ({'paid': True}, False), ({'paid': False}, True)]:
        assert unpaid.output.guards[0].check(facts, {}) is expected
    assert len(doc.abilities[0].effects[0].guards) == int(explicit)
