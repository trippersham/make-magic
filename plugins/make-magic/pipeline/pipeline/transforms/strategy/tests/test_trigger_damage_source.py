"""Follow the triggering dealer independently of the action and both damage recipients."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_damage_trigger_source import DAMAGE, body, directed
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

COMBAT = 'combat-damage-dealt'
PLAYER = {'kind': 'player', 'player': 'opponent', 'guards': []}
LINE = (
    'Whenever a commander you control deals combat damage to an opponent, '
    'it deals that much damage to each other opponent.'
)


@pytest.fixture(params=['reader', 'direct'], autouse=True)
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def combat_response():
    dealer = dict(
        SOURCE,
        fragment='',
        bind=[{'fact': 'controller', 'op': 'eq', 'value': 'you'}, {'fact': 'commander', 'op': 'eq', 'value': True}],
    )
    victim = dict(SOURCE, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])
    hit = trigger(COMBAT, subject='player', actor='opponent', guards=[dealer, victim])
    effect = dict(
        RESULT,
        event=DAMAGE,
        source=ref('trigger', 'source'),
        recipient=PLAYER,
        amount=None,
        conditions=['that much damage', 'to each other opponent'],
    )
    return packet(dict(TRIGGER, moves_library=False, triggers=[hit], effects=[effect]))


def test_combat_dealer_requires_its_own_identity_and_evidence():
    doc = combat_response()
    compiled = compile_abilities(doc, [LINE], source_name='Observer')
    assert not compiled.diagnostics
    graph = deck((card('Observer', 'Creature', LINE), doc))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, DAMAGE))
    assert edge.declaration == doc.abilities[0] and edge.result_index == 0
    assert edge.trigger and edge.trigger.event == COMBAT
    assert edge.output and edge.output.amount is None and not edge.binds_input
    assert edge.conditions == ('that much damage', 'to each other opponent')
    facts = {
        'actor': 'opponent',
        'object': 'first',
        'victim_type': 'player',
        'source': 'cause',
        'dealer': 'a',
        'dealer_controller': 'you',
    }
    objects = {'a': {'role': 'commander'}, 'b': {'role': 'main'}, edge.object_id: {'role': 'commander'}}
    hit = Observation(COMBAT, facts, objects, action=edge.source_id)

    def accepts(**changes):
        assert edge.trigger
        return replace(hit, facts={**facts, **changes}).check(edge.trigger, holder=edge.object_id)

    assert accepts() is True
    assert accepts(dealer='b', commander=True) is False
    assert accepts(dealer_controller='opponent', controller='you') is False
    assert accepts(victim_type='planeswalker') is False
    assert accepts(dealer=None, commander=True, controller='you') is None
    assert accepts(dealer='unknown', commander=True) is None
    assert accepts(dealer='unknown', dealer_commander=True) is True
    assert accepts(dealer_controller=None, controller='you') is None

    def check(dealer, incoming: Observation | None = hit, **changes):
        assert edge.output
        result = {
            'actor': 'opponent',
            'object': 'second',
            'victim_type': 'player',
            'source': edge.object_id,
            'dealer': dealer,
        }
        observed = Observation(DAMAGE, {**result, **changes}, objects, trigger=incoming, action=edge.source_id)
        return observed.check(edge.output, holder=edge.object_id, producer=True)

    assert check('a') is True
    for wrong in ('b', 'first', 'second', 'cause', edge.object_id):
        assert check(wrong) is False
    assert check(edge.object_id, replace(hit, facts=dict(facts, dealer=edge.object_id))) is True
    assert check('a', combat=True) is False
    assert check(None) is None
    assert check('a', None, trigger_dealer='a') is None
    assert check('a', replace(hit, facts=dict(facts, dealer=None))) is None
    assert check('a', replace(hit, event=DAMAGE)) is False
    assert check('a', replace(hit, action=edge.source_id._replace(line=2))) is False


def response(source=None):
    line = 'Whenever a Human deals damage to you, it deals 2 damage to an opponent.'
    hit = trigger(DAMAGE, subject='player', amount=None, guards=[dict(SOURCE, fragment='t:human')])
    effect = dict(RESULT, event=DAMAGE, source=source or ref('trigger', 'source'), recipient=PLAYER, amount=2)
    return card('Echo', 'Enchantment', line), packet(dict(TRIGGER, triggers=[hit], effects=[effect]))


def test_traversal_keeps_each_selected_dealer_on_its_own_follow_up():
    listener = watcher(
        DAMAGE, subject='player', actor='opponent', amount=None, guards=[dict(SOURCE, fragment='t:human')]
    )
    pairs = [response(), listener, body('One', 'Human'), body('Two', 'Human'), body('Other', 'Ogre')]
    graph = deck(*pairs, directed())
    assert not graph.gaps
    routes = graph.traverse()
    hits = [p for p in routes.paths if p.target.position == 0 and p.event == DAMAGE]
    steps = [p for p in routes.paths if p.source.position == 0 and p.event == DAMAGE]
    assert len(hits) == len(steps) == 2
    assert sorted(p.linked.card for p in hits if p.linked) == ['One', 'Two']
    assert sorted(p.linked.card for p in steps if p.linked) == ['One', 'Two']
    for hit in hits:
        (step,) = routes.downstream(hit)
        assert step.linked and step.linked == hit.linked and step.linked.controller == 'opponent'
        assert step.producer.actor == 'opponent' and step.producer.amount == 2
        assert step.trigger_observation and step.trigger_observation.cause == hit.source.source_id
        assert [p for p in steps if hit.continues_to(p)] == [step]
        assert not replace(hit, linked=None).continues_to(step)
        assert not replace(hit, source=replace(hit.source, position=9)).continues_to(step)
    missing = deck(*pairs).traverse()
    assert not any(p.source.position == 0 for p in missing.paths)
    assert any(p.source.position == 0 for p in missing.unresolved)


def test_reusing_the_dealer_still_requires_a_legal_victim():
    hit = trigger(DAMAGE, subject='player', amount=None, guards=[dict(SOURCE, fragment='t:human')])
    effect = dict(RESULT, event=DAMAGE, source=ref('trigger', 'source'), recipient=ref('body'), amount=2)
    target = dict(CREATURE, fragment='t:ogre')
    doc = packet(dict(TRIGGER, triggers=[hit], targets=[target], effects=[effect]))
    line = 'Whenever a Human deals damage to you, it deals 2 damage to target Ogre.'
    listener = watcher(DAMAGE, actor='either', amount=None, guards=[dict(SOURCE, fragment='t:human')])
    pairs = [(card('Echo', 'Enchantment', line), doc), listener, body('First', 'Human'), directed()]
    graph = deck(*pairs, body('Second', 'Ogre'))
    assert not graph.gaps
    routes = graph.traverse()
    (step,) = [p for p in routes.paths if p.source.position == 0 and p.target.position == 1]
    assert step.linked and step.linked.card == 'First' and step.subject == 'Second'
    assert not any(p.source.position == 0 for p in deck(*pairs).traverse().paths)


def test_a_chain_requires_an_independent_hit_and_retains_its_dealer():
    hit = trigger(DAMAGE, subject='player', actor='either', amount=None, guards=[dict(SOURCE, fragment='t:human')])
    effect = dict(RESULT, event=DAMAGE, source=ref('trigger', 'source'), recipient=PLAYER, amount=2)
    doc = packet(dict(TRIGGER, triggers=[hit], effects=[effect]))
    line = 'Whenever a Human deals damage to a player, it deals 2 damage to an opponent.'
    pairs = [(card('Echo', 'Enchantment', line), doc), body('First', 'Human')]
    assert not deck(*pairs).traverse().paths
    routes = deck(*pairs, directed()).traverse()
    (initial,) = [p for p in routes.paths if p.source.card == 'Command']
    (first,) = routes.downstream(initial)
    (second,) = routes.downstream(first)
    assert first.linked and first.linked == second.linked == initial.linked
    assert routes.downstream(second) == (second,)


def test_distinct_recipients_need_independent_player_identities():
    hit = trigger(DAMAGE, subject='player', amount=None, guards=[dict(SOURCE, fragment='t:human')])
    others = named('others', eligible=PLAYER, count={'kind': 'each'})
    others['distinct_from'] = ['trigger']
    effect = dict(RESULT, event=DAMAGE, source=ref('trigger', 'source'), recipient=ref('others'), amount=2)
    doc = packet(dict(TRIGGER, triggers=[hit], effects=[effect], targets=[others]))
    line = 'Whenever a Human deals damage to you, it deals 2 damage to each other opponent.'
    listener = watcher(DAMAGE, subject='player', actor='opponent', amount=None)
    graph = deck((card('Echo', 'Enchantment', line), doc), listener, body('One', 'Human'), directed())
    assert not graph.gaps
    routes = graph.traverse()
    assert not any(p.source.position == 0 for p in routes.paths)
    assert any(p.source.position == 0 and p.linked and p.linked.card == 'One' for p in routes.unresolved)


@pytest.mark.parametrize('source', [ref('trigger'), ref('trigger', 'recipient'), ref('trigger', 'source', 'equipped')])
def test_only_explicit_damage_source_can_supply_the_dealer(source):
    graph = deck(response(source))
    assert graph.gaps and not graph.select(Selector(0, DAMAGE))
