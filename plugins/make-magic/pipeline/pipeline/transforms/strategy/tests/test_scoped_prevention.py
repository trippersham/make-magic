"""Resolution supplies a temporary modifier only when the caller includes it."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_damage_prevention import SQUIRE, squire
from pipeline.transforms.strategy.tests.test_damage_rules import counters, damage, proposed, shield, spark, torment
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

FOG = 'Prevent all combat damage that would be dealt this turn.'
ENTRY = 'When this creature enters, prevent all damage that would be dealt to you this turn.'
SELF = trigger('creature-enters-battlefield', subject='self')
COMBAT = trigger('combat-damage-dealt', actor='either')['match']


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def prevention(clause, match, **changes):
    claim = {'kind': 'pending', 'match': match, 'clause': clause, 'disposition': shield()}
    return dict(RESULT, conditions=['this turn'], replace=claim) | changes


def fog():
    return card('Fog', 'Instant', FOG), packet(dict(SPELL, effects=[prevention(FOG, COMBAT)]))


def entry():
    return dict(TRIGGER, triggers=[SELF], effects=[prevention(ENTRY, damage('you', 'player'))])


def test_spell_only_prevents_supplied_combat_damage():
    graph = deck(fog(), torment())
    assert not graph.gaps
    rule = graph.modifiers[0]
    assert rule.kind == 'spell' and not rule.trigger and not rule.output
    assert rule.conditions == ('this turn',)
    for player in (True, False):
        hit = proposed(player=player, combat=True)
        assert graph.external_damage(hit, []).observed
        outcome = graph.external_damage(hit, [rule])
        assert outcome.status == 'prevented' and outcome.prevented == 3
        (receipt,) = outcome.consequences
        assert receipt.cause == rule.source_id and receipt.producer_key == rule.key
        assert graph.external_damage(hit, graph.modifiers).prevented == 0
        assert graph.external_damage(proposed(player=player), [rule]).observed
        assert graph.external_damage(proposed(player=player, combat=None), [rule]).status == 'unknown'
        assert graph.external_damage(hit, []).observed


@pytest.mark.parametrize('clause', [ENTRY, ENTRY.partition(', ')[2]])
def test_entry_keeps_its_trigger_and_only_protects_its_player(clause):
    listener = squire()[1].abilities[0].model_copy(update={'line': 2})
    source = card('Selfless Squire', 'Creature — Human Soldier', ENTRY + '\n' + SQUIRE)
    action = dict(entry(), effects=[prevention(clause, damage('you', 'player'))])
    graph, dealer = spark((source, packet(action, listener)), player=True)
    (rule,) = graph.modifiers
    assert rule.kind == 'triggered' and rule.trigger and not rule.output
    assert rule.trigger.event == 'creature-enters-battlefield' and rule.trigger.subject == 'self'
    assert rule.conditions == ('this turn',) and rule.evidence == ENTRY
    (watcher,) = graph.select(Selector(1, 'counter-placed'))
    hit = proposed(player=True)
    assert graph.replace_pending(dealer, hit, []).observed
    result = graph.replace_pending(dealer, hit, [rule])
    assert result.prevented == 3 and graph.matches_outcome(watcher, result) is True
    (receipt,) = result.consequences
    assert receipt.cause == rule.source_id != watcher.source_id
    assert graph.external_damage(proposed(player=True, actor='opponent'), [rule]).observed
    assert graph.external_damage(proposed(), [rule]).observed


@pytest.mark.parametrize(
    'action',
    [
        dict(entry(), triggers=[trigger('creature-enters-battlefield', subject='other')]),
        dict(entry(), triggers=[trigger('creature-enters-battlefield', subject='self', actor='opponent')]),
        dict(entry(), triggers=[trigger('creature-attacks', subject='self')]),
        dict(entry(), triggers=[SELF, trigger('creature-attacks', subject='self')]),
        dict(entry(), missing_trigger='attacks'),
        dict(entry(), effects=[prevention(ENTRY, damage())]),
        dict(entry(), effects=[prevention(ENTRY, damage('opponent', 'player'))]),
        dict(entry(), effects=[prevention(ENTRY, damage('you', 'player'), conditions=[])]),
        dict(SPELL, effects=entry()['effects']),
        dict(ACTION, kind='static', modifies=None, effects=entry()['effects']),
    ],
)
def test_no_unverified_entry_or_widened_recipient(action):
    graph = deck((card('Guard', 'Creature', ENTRY), packet(action)))
    assert graph.gaps and not graph.modifiers


@pytest.mark.parametrize(
    'text, effect',
    [
        (FOG, prevention(FOG, damage())),
        (FOG, prevention(FOG, COMBAT, conditions=[])),
        (FOG, prevention(FOG, COMBAT, conditions=['this turn', 'if you control a creature'])),
        (FOG + ' Draw a card.', prevention(FOG, COMBAT)),
        ('If you control a creature, ' + FOG, prevention(FOG, COMBAT)),
    ],
)
def test_spell_requires_exact_scope(text, effect):
    graph = deck((card('Mist', 'Instant', text), packet(dict(SPELL, effects=[effect]))))
    assert graph.gaps and not graph.modifiers


def test_prevention_spell_cannot_be_a_static_modifier_or_add_a_free_result():
    source, _ = fog()
    effect = prevention(FOG, COMBAT)
    extra = dict(effect, replace=dict(effect['replace'], disposition=shield(counters('+1/+1'))))
    for action in (dict(ACTION, kind='static', modifies=None, effects=[effect]), dict(SPELL, effects=[extra])):
        graph = deck((source, packet(action)))
        assert graph.gaps and not graph.modifiers


def test_bad_entry_does_not_remove_an_independent_prevention_listener():
    listener = squire()[1].abilities[0].model_copy(update={'line': 2})
    source = card('Guard', 'Creature', ENTRY + '\n' + SQUIRE)
    invalid = dict(entry(), triggers=[trigger('creature-attacks', subject='self')])
    graph = deck((source, packet(invalid, listener)), fog())
    assert graph.gaps and graph.gaps[0].lines == (1,)
    (spell,) = graph.modifiers
    (watcher,) = graph.select(Selector(0, 'counter-placed'))
    result = graph.external_damage(proposed(player=True, combat=True), [spell])
    assert graph.matches_outcome(watcher, result) is True


def test_combat_guard_is_equivalent_to_the_dedicated_combat_selector():
    from pipeline.transforms.strategy.tests.test_damage_prevention import guard

    source, _ = fog()
    for combat in (True, False):
        match = damage(guards=[guard({'fact': 'combat', 'op': 'eq', 'value': combat})])
        graph = deck((source, packet(dict(SPELL, effects=[prevention(FOG, match)]))))
        if not combat:
            assert graph.gaps and not graph.modifiers
            continue
        assert not graph.gaps
        assert graph.external_damage(proposed(combat=True), graph.modifiers).prevented == 3
        assert graph.external_damage(proposed(combat=False), graph.modifiers).prevented == 0


@pytest.mark.parametrize('slot, kind', [('recipient', 'player'), ('source', 'player'), ('recipient', 'creature')])
def test_only_the_protected_players_own_type_is_redundant(slot, kind):
    from pipeline.transforms.strategy.tests.test_damage_prevention import guard

    restriction = guard({'fact': 'kind', 'op': 'eq', 'value': kind}, slot=slot)
    match = damage('you', 'player', guards=[restriction])
    action = dict(entry(), effects=[prevention(ENTRY, match)])
    graph = deck((card('Guard', 'Creature', ENTRY), packet(action)))
    if slot != 'recipient' or kind != 'player':
        assert graph.gaps and not graph.modifiers
        return
    assert not graph.gaps
    (rule,) = graph.modifiers
    assert rule.replacement and rule.replacement.pending and rule.replacement.pending.guards
    assert graph.external_damage(proposed(player=True), [rule]).prevented == 3
    assert graph.external_damage(proposed(player=True, actor='opponent'), [rule]).observed
    assert graph.external_damage(proposed(), [rule]).observed
