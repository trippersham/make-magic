"""Equivalent CEL guards must preserve the same direct witnesses and exclusions."""

import pytest

from pipeline.transforms.strategy import provision_permissions as pp
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_attacking_players import attacker, check, reward
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_holder_evidence import BONUS, CLAUSE, source
from pipeline.transforms.strategy.tests.test_inherited_activations import draw, relic
from pipeline.transforms.strategy.tests.test_meld import LIMIT, face_document
from pipeline.transforms.strategy.tests.test_player_exclusions import LINE, bound, document
from pipeline.transforms.strategy.tests.test_scoped_prevention import ENTRY, FOG, entry, fog, prevention
from pipeline.transforms.strategy.tests.test_trigger_damage_source import COMBAT, DAMAGE, combat_response
from pipeline.transforms.strategy.tests.test_trigger_damage_source import LINE as DAMAGE_LINE


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


@pytest.mark.parametrize(
    'condition',
    ['event.combat', 'event.combat == true', '(event.combat)'],
    ids=['original', 'equivalent_true', 'equivalent_group'],
)
def test_combat_filter_preserves_the_hit_and_its_cause(condition):
    spell, _ = fog()
    match = damage(guards=[guard(condition)])
    graph = deck((spell, packet(dict(SPELL, effects=[prevention(FOG, match)]))))
    assert not graph.gaps
    (rule,) = graph.modifiers
    hit = proposed(combat=True)
    assert graph.external_damage(hit, []).observed
    result = graph.external_damage(hit, [rule])
    assert result.prevented == 3
    (receipt,) = result.consequences
    assert receipt.cause == rule.source_id and receipt.producer_key == rule.key
    assert graph.external_damage(proposed(combat=False), [rule]).observed
    assert graph.external_damage(proposed(combat=None), [rule]).status == 'unknown'


@pytest.mark.parametrize('condition', ['event.combat && event.amount > 0', 'event.combat || !event.combat'])
def test_a_different_scope_cannot_replace_the_printed_combat_filter(condition):
    spell, _ = fog()
    match = damage(guards=[guard(condition)])
    graph = deck((spell, packet(dict(SPELL, effects=[prevention(FOG, match)]))))
    assert graph.gaps and not graph.modifiers


player_recipient = pytest.mark.parametrize(
    'condition',
    [
        'event.kind == "player"',
        '"player" == event.kind',
        '"player" == event . kind',
        '!(event.kind != "player")',
        'event.kind in ["player"]',
    ],
    ids=['original', 'reversed', 'whitespace', 'negation', 'singleton'],
)


@player_recipient
def test_entry_protection_stays_with_the_printed_player(condition):
    match = damage('you', 'player', guards=[guard(condition, slot='recipient')])
    action = dict(entry(), effects=[prevention(ENTRY, match)])
    graph = deck((card('Guard', 'Creature', ENTRY), packet(action)))
    assert not graph.gaps
    (rule,) = graph.modifiers
    assert graph.external_damage(proposed(player=True), [rule]).prevented == 3
    assert graph.external_damage(proposed(player=True, actor='opponent'), [rule]).observed
    assert graph.external_damage(proposed(), [rule]).observed


@player_recipient
def test_dealer_listener_checks_the_actual_player_recipient(condition):
    victim = guard(condition, slot='recipient')
    hit = trigger('combat-damage-dealt', subject='self', actor='either', guards=[victim])
    graph = deck((card('Echo', 'Creature', LINE), document(entry=dict(hit, role='source'))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    assert edge.trigger
    assert bound(edge).check(edge.trigger, holder=edge.object_id) is True
    assert bound(edge, dealer='spell').check(edge.trigger, holder=edge.object_id) is False
    assert bound(edge, victim_type='planeswalker').check(edge.trigger, holder=edge.object_id) is False


@pytest.mark.parametrize(
    'condition', ['event.counter_kind == "quest"', '"quest" == event.counter_kind'], ids=['original', 'equivalent']
)
def test_holder_support_stays_with_its_own_placement(condition):
    issuer, doc = source()
    data = doc.model_dump(by_alias=True)
    data['abilities'][1]['requires'][0]['endpoint']['guards'][0]['condition'] = condition
    graph = deck((issuer, Extraction.model_validate(data)), (card('Body', 'Creature'), packet()))
    assert not graph.gaps
    (bonus,) = graph.select(Selector(0, BONUS))
    walk = graph.traverse()
    (support,) = walk.requirements
    assert support.requirement in bonus.requires and support.requirement.clause == CLAUSE
    assert [(p.source.position, p.position) for p in support.witnesses] == [(0, 0)]
    assert not any(p.target == bonus for p in walk.paths)


@pytest.mark.parametrize(
    'condition', ['event.counter_kind == "+1/+1"', '"+1/+1" == event.counter_kind'], ids=['original', 'equivalent']
)
def test_inherited_activation_keeps_the_donor_and_counter_recipient(condition):
    issuer, doc = relic()
    data = doc.model_dump(by_alias=True)
    need = data['abilities'][0]['effects'][0]['requires'][0]
    need['endpoint']['guards'][0]['condition'] = condition
    graph = deck(
        (issuer, Extraction.model_validate(data)),
        draw('Archivist'),
        draw('Tome', 'Artifact'),
        (card('Ally', 'Creature'), packet()),
    )
    assert not graph.gaps
    (route,) = graph.traverse().inherited_activations
    assert route.grant.position == route.exile.position == 0
    assert route.donor.position == 1 and route.donor.output and route.donor.output.event == 'draw-a-card'
    assert route.recipient.participant == ('printed', 3)


@pytest.mark.parametrize(
    'condition', ['event.counter_kind == "lore"', '"lore" == event.counter_kind'], ids=['original', 'equivalent']
)
def test_chapter_activation_requires_the_actual_lore_grant(condition):
    saga, issuer, use, _ = chapter()
    issuer['triggers'][0]['match']['guards'][0]['condition'] = condition
    graph = deck((saga, packet(issuer, use)))
    assert not graph.gaps
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert mana.granted_by == grant.key and mana.cost and mana.cost.tap


@player_recipient
def test_recipient_listener_binds_victim_type_even_when_both_forms_compile(condition):
    data = combat_response().model_dump(by_alias=True)
    data['abilities'][0]['triggers'][0]['match']['guards'][1]['condition'] = condition
    graph = deck((card('Observer', 'Creature', DAMAGE_LINE), Extraction.model_validate(data)))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, DAMAGE))
    assert edge.trigger
    facts = {'actor': 'opponent', 'object': 'first', 'source': 'cause', 'dealer': 'a', 'dealer_controller': 'you'}
    for victim, expected in [('player', True), ('planeswalker', False), (None, None)]:
        hit = Observation(COMBAT, dict(facts, victim_type=victim), {'a': {'role': 'commander'}}, action=edge.source_id)
        assert hit.check(edge.trigger, holder=edge.object_id) is expected


@pytest.mark.parametrize(
    'condition', ['event.object != event.source', 'event.source != event.object'], ids=['original', 'equivalent']
)
def test_another_returned_land_excludes_the_source_and_unrelated_lands(condition):
    clause = 'If another Desert was returned this way'
    text = f"When this land enters, return a land you control to its owner's hand. {clause}, surveil 1."
    issuer = card('Arch', 'Land — Desert', text)
    land = dict(OBJ, fragment='t:land', zone='battlefield', destination='hand', controller='you')
    bounce = dict(RESULT, event='permanent-returned', result_id='returned', subject=land)
    check = {'participant': ref('returned'), 'guard': dict(guard(condition), fragment='t:desert')}
    surveil = dict(
        RESULT,
        event='surveil',
        subject={'kind': 'player', 'player': 'you', 'guards': []},
        after=[ref('returned', 'action')],
        conditions=[clause, 'surveil 1'],
        check=[check],
    )
    action = dict(
        TRIGGER,
        triggers=[trigger('land-enters-battlefield', subject='self')],
        moves_library=True,
        effects=[bounce, surveil],
    )
    for kind, expected in [('Desert', True), ('Mountain', False), ('Desert', True)]:
        graph = deck(
            (issuer, packet(action)),
            watcher('card-enters-graveyard', origin='library'),
            (card('Page', 'Instant'), packet()),
            (card('Extra', 'Land — ' + kind), packet()),
        )
        assert graph.select(Selector(0, 'permanent-returned'))
        result = observe(graph, Selector(0, 'card-enters-graveyard'), Selector(1, 'draw-a-card'), participant=2)
        assert result.status == ('supported' if expected else 'incompatible')
        assert bool(result.witnesses) is expected


def test_inclusive_opponent_ban_changes_only_at_the_cited_limit():
    facts = pp.PermissionFacts(0, 'joined', 'alice', applies=True, result_eligible=True, opponents=('bob',))
    for maximum, expected in [(3, False), (4, True), (3, False)]:
        line = LIMIT.replace('3', str(maximum))
        issuer = card('Limiter', 'Creature', line)
        graph = deck((issuer, face_document(clause=line, maximum=maximum)))
        assert not graph.gaps
        (rule,) = graph.provisions
        for value, banned in [(3, True), (3.5, expected), (4, expected), (5, False), (None, None)]:
            cast = pp.ProposedAction('cast', 'bob', 'spell', mana_value=value)
            assert pp.evaluate(rule, cast, facts).applies is banned
        other = pp.ProposedAction('cast', 'carol', 'spell', mana_value=3)
        assert pp.evaluate(rule, other, facts).applies is False
        forged = deck((issuer, face_document(clause='Unprinted restriction.', maximum=maximum)))
        assert forged.gaps and not forged.provisions


@pytest.mark.parametrize(
    'condition',
    ['event.attack_target == event.trigger_destination', 'event.trigger_destination == event.attack_target'],
    ids=['original', 'equivalent'],
)
def test_reward_requires_an_attacker_against_the_same_player(monkeypatch, condition):
    graph, edges = reward(monkeypatch, condition=condition)
    assert not graph.gaps
    own, other = edges
    assert own.result_index == 0 and other.result_index == 1
    assert check(graph, other, attacker()) is True
    assert check(graph, other, attacker(defender='other')) is False
    assert check(graph, other, attacker(defender=None)) is None


def test_checked_guard_comparison_never_erases_an_additional_filter_or_alternative():
    from pipeline.transforms.strategy.bindings import Guard

    combat = Guard(condition='event.combat')
    assert combat.same_constraints(Guard(condition='event.combat == true'))
    for different in (
        Guard(condition='!event.combat'),
        Guard(condition='event.combat && event.amount > 2'),
        Guard(condition='event.combat || event.amount > 2'),
        Guard(condition='event.combat && (event.amount > 2 || event.amount == 2)'),
        Guard(condition='event.combat', fragment='t:artifact'),
        Guard(condition='event.combat', slot='source'),
        Guard(condition='event.combat', snapshot='resolution'),
        Guard(condition='event.combat', selection='other'),
        Guard(condition='event.combat', any_of=[[Guard(fragment='t:land')]]),
    ):
        assert not combat.same_constraints(different)
        assert not different.same_constraints(combat)
    other = Guard(condition='event.source != event.object')
    assert other.same_constraints(Guard(condition='event.object != event.source'))
    assert not other.same_constraints(Guard(condition='event.object == event.source'))


def test_recipient_proof_does_not_collapse_a_choice_or_an_extra_condition():
    from pipeline.transforms.strategy.bindings import Guard

    player = Guard(condition='event.kind == "player"')
    for condition in (
        'event.kind in ["player", "creature"]',
        '!(event.kind == "player")',
        '!(event.kind != "player" && event.combat)',
        '!(event.kind != "player") && event.combat',
        'event.kind in ["player"] || event.combat',
    ):
        assert not player.same_constraints(Guard(condition=condition))


def test_opponent_only_prohibition_cannot_use_a_controller_citation():
    for actor in ('You', 'Target player', 'Players', 'You and your opponents'):
        line = LIMIT.replace('Your opponents', actor)
        graph = deck((card('Limiter', 'Enchantment', line), face_document(clause=line)))
        assert graph.gaps and not graph.provisions

    # Scope is independent of the spelling of the verb and the claimed upper limit.
    line = LIMIT.replace("can't", 'cannot')
    graph = deck((card('Limiter', 'Enchantment', line), face_document(clause=line, maximum=4)))
    assert not graph.gaps
    (rule,) = graph.provisions
    facts = pp.PermissionFacts(0, 'issuer', 'a', applies=True, result_eligible=True, opponents=('b',))
    for actor, banned in [('a', False), ('b', True), ('a', False)]:
        assert pp.evaluate(rule, pp.ProposedAction('cast', actor, 'spell', mana_value=4), facts).applies is banned


def test_checked_rebinding_preserves_quoted_fields_and_unicode_offsets():
    from pipeline.transforms.strategy.bindings import Guard

    original = Guard(condition='"évent.kind" == event . kind || event.kind == "event.kind"')
    rebound = original.renamed({'kind': 'victim_type'})
    assert rebound.condition == '"évent.kind" == event.victim_type || event.victim_type == "event.kind"'
