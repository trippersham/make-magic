"""Check consequences of a supplied choice or legality check on the compiled holders."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_auras
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.rule_departures import AuraCheck, AuraSpell, LegendChoice
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    MAKE,
    RESULT,
    SPIRIT,
    TRIGGER,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_nested_token_creation import DEATH, TREASURE
from pipeline.transforms.strategy.tests.test_wc_aura_links import bound, build, entry
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_myriad import keyword
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card

DIES = 'permanent-dies'
LEAVE = 'permanent-leaves-battlefield'
GRAVE = 'card-enters-graveyard'
SAC = 'permanent-sacrificed'
AURA = 'Enchantment — Aura'
FIRST = Member('0', 'object', 0, 'you', 'B', 'battlefield', False)
SECOND = Member('1', 'object', 1, 'you', 'A', 'battlefield', False)


def mysteries():
    """Only the first printed ability listens for a nontoken death."""
    text = 'Whenever a nontoken creature you control dies, investigate.'
    clue = dict(MAKE, definition=None, rule='clue', quantity=1, result_id=None)
    dies = trigger(DIES, fragment='t:creature', token=False)
    return card('Ulvenwald Mysteries', 'Enchantment', text), declaration(dict(TRIGGER, triggers=[dies], effects=[clue]))


def test_choice_moves_only_the_other_legend_and_supplies_a_real_death():
    # Two copies of the same legendary creature and a differently named legend.
    isamaru = (card('Isamaru, Hound of Konda', 'Legendary Creature — Dog'), packet())
    graph = deck(isamaru, isamaru, mysteries(), (card('Jasmine Boreal', 'Legendary Creature — Human'), packet()))
    assert not graph.gaps
    (listener,) = graph.select(Selector(2, 'token-created', trigger=DIES))
    choice = LegendChoice(FIRST, SECOND, '1', True)
    for proposal, expected in (
        (choice, True),
        (replace(choice, first=replace(FIRST, identity='3', position=3)), False),
        (replace(choice, second=FIRST), False),
        (replace(choice, second=replace(SECOND, controller='opponent')), False),
        (replace(choice, second=replace(SECOND, controller=None)), None),
        (replace(choice, first=replace(FIRST, zone='hand')), False),
        (replace(choice, first=replace(FIRST, position=1)), False),
        (replace(choice, first=replace(FIRST, token=True)), False),
        (replace(choice, first=replace(FIRST, identity=None)), None),
        (replace(choice, kept='3'), False),
        (replace(choice, kept=None), None),
        (replace(choice, state_check=False), False),
        (replace(choice, state_check=None), None),
        (choice, True),
    ):
        result = graph.departure(proposal)
        assert result.possible is expected
        assert graph.matches_outcome(listener, result) is expected
        assert bool(result.events) is (expected is True)
    # Two unidentified opponents need not be the same player.
    for controller, expected in [('B', True), ('opponent', None), ('B', True)]:
        left = replace(FIRST, controller=controller)
        right = replace(SECOND, controller=controller)
        assert graph.departure(LegendChoice(left, right, right.identity, True)).possible is expected
    for kept, departing, owner in [('1', '0', 'B'), ('0', '1', 'A'), ('1', '0', 'B')]:
        result = graph.departure(replace(choice, kept=kept))
        assert {obs.event for obs in result.events} == {DIES, LEAVE, GRAVE}
        for move in result.events:
            assert move.completed and move.facts['object'] == departing
            assert move.facts['object_controller_before_move'] == 'you'
            assert move.facts['destination_player'] == move.facts['object_owner'] == owner
            assert move.facts['origin'] == 'battlefield' and move.facts['destination'] == 'graveyard'
    partial = replace(graph, sources=graph.sources[1:])
    assert partial.departure(choice).possible is None
    assert partial.matches_outcome(listener, result) is None
    assert graph.matches_outcome(listener, result) is True
    other = deck(isamaru, isamaru, mysteries())
    (foreign,) = other.select(Selector(2, 'token-created', trigger=DIES))
    assert other.matches_outcome(foreign, result) is False
    # An unknown owner leaves the graveyard owner unknown. It does not prevent a death.
    unowned = graph.departure(replace(choice, first=replace(FIRST, owner=None)))
    arrival = unowned.event(GRAVE)
    assert arrival and arrival.facts['destination_player'] is None
    assert graph.matches_outcome(listener, unowned) is True
    # A receipt cannot be reassigned to the surviving legend.
    death = result.event(DIES)
    assert death
    death.facts['object'] = '1'
    assert graph.matches_outcome(listener, result) is False
    assert graph.matches_outcome(listener, graph.departure(choice)) is True


@pytest.mark.parametrize(
    ('name', 'line'),
    [
        ('Grizzly Bears', 'Creature — Bear'),
        ("Kamahl's Druidic Vow", 'Legendary Sorcery'),
    ],
)
def test_sharing_a_name_alone_never_supplies_the_choice(name, line):
    source = (card(name, line), packet())
    d = deck(source, source)
    outcome = d.departure(LegendChoice(FIRST, SECOND, '0', True))
    assert outcome.possible is False and not outcome.events


def saga():
    """Use the nested token fixture with the migration for the active author contract."""
    chapter = f'III — Create Smaug, a legendary 6/6 red Dragon creature token with flying, haste, and "{DEATH}"'
    dies = dict(TRIGGER, triggers=[trigger(DIES, subject='self')], effects=[TREASURE])
    dragon = dict(
        SPIRIT,
        name='Smaug',
        type_line='Legendary Creature — Dragon',
        power=6,
        toughness=6,
        colors=['R'],
        keywords=['flying', 'haste'],
        lines=[DEATH],
        abilities=[dies],
    )
    make = dict(MAKE, definition='dragon', quantity=1, result_id=None)
    third = dict(TRIGGER, triggers=[trigger('counter-placed', subject='self', actor='either')], effects=[make])
    source = card('There and Back Again', 'Enchantment — Saga', chapter)
    return source, archived_packet(third, tokens=[{'definition': 'dragon', 'token': dragon}])


def test_token_choice_requires_both_makers_and_only_the_departing_smaug_hears_it(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(saga(), saga(), mysteries())
    assert not graph.gaps
    (left, right, clue) = (graph.select(Selector(i, 'token-created', trigger=DIES))[0] for i in range(3))
    a = replace(FIRST, token=True, identity=left.object_id)
    b = replace(SECOND, token=True, identity=right.object_id)
    choice = LegendChoice(a, b, right.object_id, True)
    result = graph.departure(choice)
    assert {e.event for e in result.events} == {DIES, LEAVE}
    assert [graph.matches_outcome(edge, result) for edge in (left, right, clue)] == [True, False, False]
    assert graph.departure(replace(choice, first=replace(a, position=1))).possible is False
    unknown = replace(choice, second=replace(b, identity='token:unknown'))
    assert graph.departure(unknown).possible is False  # The chosen survivor is absent from this pair.
    assert graph.departure(replace(unknown, kept=a.identity)).possible is None
    reverse = graph.departure(replace(choice, kept=a.identity))
    assert [graph.matches_outcome(edge, reverse) for edge in (left, right, clue)] == [False, True, False]
    for maker in (left.holder, right.holder):
        partial = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge.key != maker))
        assert partial.departure(choice).possible is None
        assert partial.matches_outcome(left, result) is None
        assert graph.matches_outcome(left, result) is True


def test_one_token_route_does_not_identify_distinct_legendary_occurrences(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(saga())
    (dragon,) = graph.select(Selector(0, 'token-created', trigger=DIES))
    a = replace(FIRST, token=True, identity=dragon.object_id)
    choice = LegendChoice(a, replace(a), a.identity, True)
    result = graph.departure(choice)
    assert result.possible is None and not result.events
    assert graph.departure(replace(choice, second=replace(a, controller='opponent'))).possible is False


def test_subtype_setting_on_the_same_source_is_required(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = build(*entry(False))
    setting = bound(graph, provision_auras.AuraSubtypeSetting)
    (leave,) = graph.select(Selector(0, SAC, trigger=LEAVE))
    check = AuraCheck(FIRST, False, True, setting)
    for proposal, expected in (
        (check, True),
        (replace(check, legal=True), False),
        (replace(check, legal=None), None),
        (replace(check, state_check=False), False),
        (replace(check, state_check=None), None),
        (replace(check, aura=replace(FIRST, identity='other')), False),
        (replace(check, aura=replace(FIRST, identity=None)), None),
        (replace(check, setting=None), False),
        (replace(check, setting=bound(graph, provision_auras.AuraLinkedEnchant)), False),
        (check, True),
    ):
        result = graph.departure(proposal)
        assert result.possible is expected
        assert graph.matches_outcome(leave, result) is expected
        assert result.event(SAC) is None
    (grant,) = graph.select(Selector(0, 'type-granted'))
    partial = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not grant))
    assert partial.departure(check).possible is None
    assert graph.departure(check).possible is True


def rancor():
    """Isolate the printed target and return trigger on the same Aura."""
    text = "When this Aura is put into a graveyard from the battlefield, return it to its owner's hand."
    source = card('Rancor', AURA, 'Enchant creature\n' + text)
    enters = trigger(GRAVE, subject='self', origin='battlefield', actor='either')
    move = dict(RESULT, event='recursion-from-graveyard', subject=ref('trigger'), destination='hand', tapped=None)
    action = dict(TRIGGER, line=2, triggers=[enters], effects=[move])
    return source, archived_packet(action, keywords=[keyword('enchant', 'Enchant creature', 1)])


@pytest.mark.parametrize('name', ['Rancor', 'Pacifism'])
def test_failed_cast_and_unattached_permanent_are_distinct(name):
    aura = rancor() if name == 'Rancor' else property_card(name, 'Enchant creature', AURA)
    graph = deck(aura, (card('Grizzly Bears', 'Creature — Bear'), packet()), aura)
    assert not graph.gaps
    (enchant,) = graph.select(Selector(0, property_name='enchant'))
    before = {'1': graph.cards[1]}
    after = {'1': dict(graph.cards[1], type_line='Artifact')}
    spell = Member('cast-A', 'spell', 0, 'you', 'B', 'stack', False)
    facts = {
        'source': '0',
        'object': '1',
        'actor': 'you',
        'targeting_source': '0',
        'targeting_kind': 'spell',
        'targeting_cast': True,
        'origin': 'battlefield',
        'object_controller': 'opponent',
        'token': False,
        'cast_id': spell.identity,
        'target_count': 1,
    }
    target = Observation('became-target', facts, before, after, action=enchant.source_id)
    protected = {'1': dict(before['1'], keywords=['Hexproof'])}
    friendly = {'1': dict(protected['1'], controller='you')}
    for aim, expected in (
        (replace(target, resolution=protected), True),
        (replace(target, objects=protected), False),
        (replace(target, resolution=friendly), False),
        (target, True),
        (replace(target, resolution=before), False),
        (replace(target, resolution=None), None),
        (replace(target, resolution={'2': after['1']}), None),
        (replace(target, objects=after), False),
        (replace(target, objects={'1': dict(before['1'], zone='exile')}), False),
        (replace(target, resolution={'1': graph.cards[2]}), False),
        (replace(target, facts=dict(facts, targeting_cast=False)), False),
        (replace(target, facts=dict(facts, source='2')), False),
        (replace(target, facts=dict(facts, target_count=2)), False),
        (replace(target, facts=dict(facts, targeting_source='2')), False),
        (replace(target, facts=dict(facts, cast_id='cast-B')), False),
        (replace(target, facts=dict(facts, cast_id=None)), None),
        (replace(target, action=None), None),
        (target, True),
    ):
        result = graph.departure(AuraSpell(spell, aim))
        assert result.possible is expected
        assert [e.event for e in result.events] == ([GRAVE] if expected else [])
        if move := result.event(GRAVE):
            assert move.facts['origin'] == 'stack'
            assert move.facts['object'] == '0' and move.facts['cast_id'] == 'cast-A'
            assert move.facts['destination_player'] == 'B'
    partial = replace(graph, abilities=tuple(e for e in graph.abilities if e is not enchant))
    assert partial.departure(AuraSpell(spell, target)).possible is None
    failed = graph.departure(AuraSpell(spell, target))
    assert failed.possible is True
    assert graph.departure(AuraSpell(FIRST, target)).possible is False
    assert graph.departure(AuraCheck(spell, False, True)).possible is False
    result = graph.departure(AuraCheck(FIRST, False, True))
    assert {e.event for e in result.events} == {GRAVE, LEAVE}
    assert all(e.facts['origin'] == 'battlefield' for e in result.events)
    assert graph.departure(AuraCheck(SECOND, False, True)).possible is False
    if name == 'Rancor':
        (own,) = graph.select(Selector(0, 'recursion-from-graveyard'))
        (peer,) = graph.select(Selector(2, 'recursion-from-graveyard'))
        assert graph.matches_outcome(own, result) is True
        assert graph.matches_outcome(own, failed) is False
        assert graph.matches_outcome(peer, result) is False
        assert graph.matches_outcome(own, result) is True
