"""Damage guards must protect the right player without losing the dealing object."""

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, trigger, watcher
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed
from pipeline.transforms.strategy.tests.test_damage_trigger_source import DAMAGE, EXIT, RETURN, body, directed, response
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_player_exclusions import LINE, PLAYER, document
from pipeline.transforms.strategy.tests.test_scoped_prevention import ENTRY, entry, prevention

PLAYER_KIND = '"player" == event.kind'
VICTIM = guard(PLAYER_KIND, slot='recipient')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def test_only_the_human_that_hit_you_returns_to_hand():
    source, doc = response(RETURN, explicit_player=True)
    listener = watcher(EXIT, actor='opponent', origin='battlefield')
    human = body('Witness', 'Human')
    ogre = body('Other', 'Ogre')
    spell, command = directed()
    change = command.model_dump(by_alias=True)
    change['abilities'][0]['effects'][0]['recipient'] = PLAYER
    wrong = dict(spell, oracle_text='Target creature an opponent controls deals 1 damage to an opponent.')
    other_hit = wrong, Extraction.model_validate(change)

    def departures(condition, *suppliers):
        data = doc.model_dump(by_alias=True)
        data['abilities'][0]['triggers'][0]['match']['guards'][1]['condition'] = condition
        graph = deck((source, Extraction.model_validate(data)), listener, ogre, *suppliers)
        assert not graph.gaps
        walk = graph.traverse()
        steps = [p for p in walk.paths if p.event == EXIT and p.source.position == 0]
        for step in steps:
            (hit,) = [p for p in walk.paths if p.event == DAMAGE and p.target == step.source]
            assert hit.linked and hit.linked.card == step.subject and hit.continues_to(step)
        return [step.subject for step in steps]

    assert departures('event.kind == "player"', human, directed()) == ['Witness']
    assert departures(PLAYER_KIND, human, directed()) == ['Witness']
    assert departures('"player" != event.kind', human, directed()) == []
    assert departures(PLAYER_KIND, human, other_hit) == []
    assert departures(PLAYER_KIND, human) == []
    assert departures(PLAYER_KIND, directed()) == []
    assert departures(PLAYER_KIND, human, directed()) == ['Witness']


@pytest.mark.parametrize(
    'restriction',
    [
        dict(VICTIM, condition='"player" != event.kind'),
        dict(VICTIM, slot='source'),
        dict(VICTIM, snapshot='resolution'),
        dict(VICTIM, fragment='t:creature'),
        dict(VICTIM, condition=PLAYER_KIND + ' && event.amount > 1'),
        dict(VICTIM, condition=PLAYER_KIND + ' || event.combat'),
    ],
)
def test_only_the_exact_recipient_fact_can_prove_player_scope(restriction):
    hit = trigger('combat-damage-dealt', subject='self', actor='either', guards=[restriction])
    dealer = deck((card('Echo', 'Creature', LINE), document(entry=dict(hit, role='source'))))
    assert dealer.gaps and not dealer.select(Selector(0, DAMAGE))

    match = damage('you', 'player', guards=[restriction])
    action = dict(entry(), effects=[prevention(ENTRY, match)])
    shield = deck((card('Guard', 'Creature', ENTRY), packet(action)))
    assert shield.gaps and not shield.modifiers


@pytest.mark.parametrize('guards', [[], [VICTIM, VICTIM], [VICTIM, guard('event.combat')]])
def test_dealer_requires_one_separate_player_guard(guards):
    hit = trigger('combat-damage-dealt', subject='self', actor='either', guards=guards)
    graph = deck((card('Echo', 'Creature', LINE), document(entry=dict(hit, role='source'))))
    assert graph.gaps and not graph.select(Selector(0, DAMAGE))


def test_temporary_prevention_needs_both_combat_and_the_protected_player():
    text = 'When this creature enters, prevent all combat damage that would be dealt to you this turn.'
    match = damage('you', 'player', guards=[VICTIM, guard('true == event.combat')])
    action = dict(entry(), effects=[prevention(text, match)])
    graph = deck((card('Guard', 'Creature', text), packet(action)))
    assert not graph.gaps
    (rule,) = graph.modifiers
    hit = proposed(player=True, combat=True)
    result = graph.external_damage(hit, [rule])
    assert result.prevented == 3
    (receipt,) = result.consequences
    assert receipt.cause == rule.source_id and receipt.producer_key == rule.key
    assert graph.external_damage(proposed(player=True, combat=False), [rule]).observed
    assert graph.external_damage(proposed(player=True, combat=None), [rule]).status == 'unknown'
    assert graph.external_damage(proposed(player=True, combat=True, actor='opponent'), [rule]).observed
    assert graph.external_damage(proposed(combat=True), [rule]).observed
    assert graph.external_damage(hit, []).observed
    assert graph.external_damage(hit, [rule]).prevented == 3
