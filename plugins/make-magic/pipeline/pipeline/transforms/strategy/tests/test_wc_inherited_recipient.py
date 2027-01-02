"""An inherited action needs a linked exile and a counter on its own recipient."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_permissions as pp
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_rules import RequiredEvent
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    RESULT,
    card,
    live_reply,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_recovery import CAULDRON, placement
from pipeline.transforms.strategy.tests.test_inherited_activations import draw, relic
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_provision_permissions import facts, proposed
from pipeline.transforms.strategy.tests.test_trigger_links import CLAUSE, OTHER, activation

KIND = 'event.counter_kind == "+1/+1"'
PRESENT = f'event.has_counter && {KIND}'
POSITIVE = f'{KIND} && event.counter_count > 0'
CONDITION = 'with +1/+1 counters on them'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def declarations(condition: str | None = PRESENT, *, clause=None, actor='you'):
    """Use current named targets for both the exile and the separate battlefield selection."""
    _, doc = relic(donors='all creature cards exiled with ' + CAULDRON['name'])
    static, exile, counter = json.loads(live_reply(doc))['abilities']
    static['line'] = 2
    grant = static['effects'][0]
    if condition:
        grant.update(conditions=[CONDITION], requires=[])
        grant['subject']['guards'] = [guard(condition)]
    exile['line'] = 3
    exile['targets'][0]['eligible']['token'] = False
    counter.update(line=3, source_clause=clause, created_by=ref('move', 'action'))
    entry = counter['triggers'][0]
    entry['match'].update(actor=actor, token=False)
    if not clause:
        entry.update(role=None, same_as=ref('gone'))
    rule = {
        'kind': 'activation-mana-any-color',
        'clause': CAULDRON['oracle_text'].splitlines()[0],
        'source_types': ['creature'],
    }
    permission = dict(ACTION, kind='static', modifies=None, moves_library=False, effects=[dict(RESULT, provision=rule)])
    return [permission, static, exile, counter]


def graph_for(actions, *partners, source=CAULDRON):
    doc = Extraction.model_validate_json(packet(*actions).model_dump_json(by_alias=True))
    return deck(
        (source, doc),
        draw('Scribe'),
        draw('Stone', 'Artifact'),
        (card('Ally', 'Creature'), packet()),
        *partners,
    )


@pytest.mark.parametrize(
    ('condition', 'clause', 'actor'),
    [(None, CLAUSE, 'either'), (PRESENT, None, 'you'), (POSITIVE, None, 'either')],
)
def test_linked_activation_uses_one_price_one_exile_and_a_distinct_counter_holder(condition, clause, actor):
    actions = declarations(condition, clause=clause, actor=actor)
    graph = graph_for(actions, watcher('ability-activated', fragment='t:artifact'), (OTHER, packet(activation())))
    assert not graph.gaps
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    (move,) = graph.select(Selector(0, 'card-exiled', origin='graveyard'))
    (target,) = graph.select(Selector(0, 'became-target', trigger='card-exiled'))
    (counter,) = graph.select(Selector(0, 'counter-placed', actor='you', trigger='card-exiled'))
    assert tap.payment_evidence and tap.payment_id == move.payment_id and move.cost and move.cost.tap
    assert counter.action_id == target.action_id != move.action_id and not counter.payment_id
    assert counter.declaration == packet(*actions).abilities[-1]
    assert counter.source_clause == target.source_clause == CLAUSE
    assert counter.trigger and counter.trigger.actor == actor
    assert counter.trigger_from == target.trigger_from == (move.branch,)
    assert graph.dependency_roles(target) == {'trigger': (move,)}
    assert graph.dependency_roles(counter) == {'trigger': (move,), 'subject': (target,)}
    walk = graph.traverse()
    assert [p.source.payment_id for p in walk.paths if p.source.position == 0 and p.target.position == 4] == [
        tap.payment_id
    ]
    assert {p.source.key for p in walk.paths if p.target == counter} == {move.key}
    (route,) = walk.inherited_activations
    assert route.exile == move and route.recipient.source == counter
    assert route.recipient.participant == ('printed', 3)
    assert route.donor.position == 1 and route.donor.cost and route.donor.cost.tap
    assert route.donor.output and route.donor.output.event == 'draw-a-card'
    assert route.grant.declaration == packet(*actions).abilities[1]
    assert route.grant.conditions == tuple(actions[1]['effects'][0]['conditions'])
    (need,) = graph.requires(route.grant)
    assert isinstance(need, RequiredEvent)
    assert need.window == 'on-holder' and need.endpoint.subject == 'self'
    assert need.endpoint.guards[0].requirements == {'counter_kind': '+1/+1'}
    placed = Observation('counter-placed', {'object': 'ally', 'actor': 'you', 'counter_kind': '+1/+1'}, {})
    assert need.compatible(placed, holder='ally') is True
    assert need.compatible(placed, holder='other') is False
    assert need.compatible(placed) is None
    assert need.compatible(replace(placed, facts=dict(placed.facts, counter_kind='charge')), holder='ally') is False
    (permission,) = graph.provisions
    action = proposed('activate', source_types=('creature',), source_zone='battlefield', source_controller='p0')
    assert pp.evaluate(permission, action, facts()).applies is True
    assert pp.evaluate(permission, replace(action, source_controller='p1'), facts()).applies is False


@pytest.mark.parametrize(
    'change',
    [
        {'condition': KIND},
        {'condition': 'event.has_counter'},
        {'condition': f'!event.has_counter && {KIND}'},
        {'condition': f'{KIND} && event.counter_count >= 0'},
        {'condition': f'{KIND} && event.counter_count > 1'},
        {'condition': f'{PRESENT} && event.actor == "you"'},
        {'condition': f'{PRESENT} || event.counter_kind == "charge"'},
        {'condition': POSITIVE.replace('+1/+1', 'charge')},
        {'fragment': 't:artifact'},
        {'slot': 'recipient'},
        {'snapshot': 'resolution'},
    ],
)
def test_recipient_guard_must_prove_exactly_the_cited_positive_counter(change):
    actions = declarations(clause=CLAUSE)
    actions[1]['effects'][0]['subject']['guards'][0].update(change)
    graph = graph_for(actions)
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert not graph.traverse().inherited_activations
    assert graph.select(Selector(0, 'counter-placed'))


@pytest.mark.parametrize('field', ['controller', 'type', 'donor', 'source', 'condition', 'extra', 'mixed'])
def test_guard_cannot_replace_link_or_recipient_evidence(field):
    actions = declarations(POSITIVE, clause=CLAUSE)
    grant = actions[1]['effects'][0]
    if field == 'controller':
        grant['subject']['controller'] = 'either'
    elif field == 'type':
        grant['subject']['fragment'] = 't:artifact'
    elif field == 'donor':
        grant['inherit']['eligible']['fragment'] = 't:artifact'
    elif field == 'source':
        grant['inherit']['source'] = ref('gone')
    elif field == 'condition':
        grant['conditions'] = ['counters on them']
    elif field == 'extra':
        grant['subject']['guards'].append(guard('event.token'))
    else:
        grant['requires'] = declarations(None)[1]['effects'][0]['requires']
    graph = graph_for(actions)
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert not graph.traverse().inherited_activations
    assert graph.select(Selector(0, 'card-exiled'))


@pytest.mark.parametrize('clause', [CLAUSE, None])
@pytest.mark.parametrize('broken', ['creator', 'foreign', 'result', 'selection', 'price', 'recipient'])
def test_reflexive_counter_cannot_borrow_a_price_result_or_target(clause, broken):
    actions = declarations(None, clause=clause)
    move, counter = actions[-2:]
    if broken == 'creator':
        counter['created_by'] = None
    elif broken == 'foreign':
        counter['created_by'] = ref('other', 'action')
    elif broken == 'result':
        counter['triggers'][0]['same_as'] = None
    elif broken == 'selection':
        counter['triggers'][0]['same_as'] = ref('first_card')
    elif broken == 'price':
        move['cost']['mana'] = '{2}'
    else:
        counter['targets'][0]['eligible']['controller'] = 'either'
    graph = graph_for(actions, (OTHER, packet(activation())))
    assert graph.select(Selector(4, 'card-exiled'))
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))
    assert not graph.traverse().inherited_activations
    if broken == 'price':
        assert not graph.select(Selector(0, 'card-exiled'))
        assert not graph.select(Selector(0, 'became-tapped'))


@pytest.mark.parametrize('clause', [None, 'When a creature card is exiled this way'])
def test_ambiguous_or_partial_reflexive_citation_never_supplies_a_free_trigger(clause):
    actions = declarations(None, clause=clause)
    source = CAULDRON if clause else dict(CAULDRON, oracle_text=CAULDRON['oracle_text'] + ' ' + CLAUSE)
    graph = graph_for(actions, source=source)
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))
    assert not graph.traverse().inherited_activations


def test_guarded_grant_needs_the_named_holder_and_an_actual_matching_placement():
    actions = declarations(POSITIVE, clause=CLAUSE)
    foreign = dict(CAULDRON, name='Different artifact')
    wrong = graph_for(actions, source=foreign)
    assert wrong.gaps and not wrong.select(Selector(0, 'ability-granted'))
    graph = graph_for(actions)
    assert not graph.gaps and len(graph.traverse().inherited_activations) == 1
    actions[-1]['triggers'][0]['match']['fragment'] = 't:land'
    blocked = graph_for(actions, (OTHER, packet(activation())))
    assert blocked.select(Selector(0, 'card-exiled')) and blocked.select(Selector(0, 'counter-placed'))
    assert not blocked.traverse().inherited_activations


@pytest.mark.parametrize('clause', [CLAUSE, None])
@pytest.mark.parametrize('broken', ['graveyard', 'untargeted', 'unbound'])
def test_reflexive_counter_requires_its_own_battlefield_target(clause, broken):
    actions = declarations(clause=clause)
    counter = actions[-1]
    target = counter['targets'][0]
    if broken == 'graveyard':
        target['eligible']['zone'] = 'graveyard'
    elif broken == 'untargeted':
        target['targeting'] = False
    else:
        counter['effects'][0]['subject'] = target['eligible']
    graph = graph_for(actions)
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))
    assert not graph.traverse().inherited_activations


def test_other_explicit_trigger_keeps_its_own_result_link():
    clause = 'When you exile a card, put a +1/+1 counter on target creature you control.'
    source = dict(CAULDRON, oracle_text=CAULDRON['oracle_text'].replace(CLAUSE, clause))
    actions = declarations(None, clause=clause)
    actions[-1]['triggers'][0]['match']['fragment'] = ''
    graph = graph_for(actions, source=source)
    assert not graph.gaps
    (counter,) = graph.select(Selector(0, 'counter-placed'))
    assert graph.dependency_roles(counter)['trigger'] == graph.select(Selector(0, 'card-exiled'))
    assert counter.source_clause == clause


def test_reflexive_scope_cannot_bypass_a_printed_payment():
    clause = 'When you do, put a +1/+1 counter on target creature you control.'
    source = dict(CAULDRON, oracle_text=CAULDRON['oracle_text'].replace(CLAUSE, clause))
    graph = graph_for(declarations(None, clause=clause), source=source)
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))
    assert not graph.traverse().inherited_activations


@pytest.mark.parametrize(
    'side, kind, sources', [('you', 'charge', {0}), ('opponent', '+1/+1', {0}), ('you', '+1/+1', {0, 4})]
)
def test_independent_placement_only_helps_the_same_eligible_recipient(side, kind, sources):
    graph = graph_for(declarations(), placement(side, kind))
    assert not graph.gaps
    routes = graph.traverse().inherited_activations
    assert {r.recipient.source.position for r in routes} == sources
    assert {r.recipient.participant for r in routes} == {('printed', 3)}


@pytest.mark.parametrize('broken', ['quoted', 'duplicate', 'occurrence', 'foreign-result', 'missing-activation'])
def test_an_incomplete_activation_cannot_use_a_neighboring_result(broken):
    actions = declarations()
    move, counter = actions[-2:]
    source = CAULDRON
    if broken == 'quoted':
        source = dict(source, oracle_text=source['oracle_text'].replace(CLAUSE, f'"{CLAUSE}"'))
    elif broken == 'duplicate':
        counter['triggers'] *= 2
    elif broken == 'occurrence':
        counter['occurrence'] = 3
    elif broken == 'foreign-result':
        move['effects'][0]['result_id'] = 'different'
    else:
        actions.remove(move)
    graph = graph_for(actions, (OTHER, packet(activation())), source=source)
    assert graph.gaps and graph.select(Selector(4, 'card-exiled'))
    assert not graph.select(Selector(0, 'counter-placed'))
    assert not graph.traverse().inherited_activations


def test_artifact_recipient_and_charge_counter_use_the_same_linked_grant_rules():
    source, doc = relic(name='Archive')
    text = source['oracle_text'].replace('Creatures', 'Artifacts').replace('target creature', 'target artifact')
    source['oracle_text'] = text.replace('+1/+1', 'charge')
    static, exile, trigger = json.loads(live_reply(doc))['abilities']
    grant = static['effects'][0]
    grant.update(conditions=['with charge counters on them'], requires=[])
    guard_test = guard('"charge" == event.counter_kind && event.has_counter')
    grant['subject'].update(fragment='t:artifact', guards=[guard_test])
    trigger['source_clause'] = None
    trigger['targets'][0]['eligible']['fragment'] = 't:artifact'
    trigger['effects'][0]['counter_kind'] = 'charge'
    listener = watcher('ability-granted', granted_keyword=None, grant_amount=None)
    graph = graph_for([static, exile, trigger], listener, source=source)
    assert not graph.gaps
    walk = graph.traverse()
    assert {(r.donor.position, r.recipient.position) for r in walk.inherited_activations} == {(1, 0), (1, 2)}
    assert {p.position for p in walk.paths if p.event == 'ability-granted'} == {0, 2}
