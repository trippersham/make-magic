"""Distinguish schema alternatives, participant binding and shared graph production."""

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.ability_lowering import lower
from pipeline.transforms.strategy.ability_resolution import Supply, route_scope
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    DRAW,
    EMPTY,
    OBJ,
    RESULT,
    SPELL,
    TOKEN,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_ability_contract import SCHEMA, accepted, catalog_results
from pipeline.transforms.strategy.tests.test_combat_entry import placement, scout
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_population_quantities import CHANGE, STATIC
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost

# Synthetic role probes isolate compiler support. They do not certify card text.
JOINT = {
    'creature-fought': 'This creature fights another creature.',
    'creature-exploited': 'This creature exploits another creature.',
    'equipment-unattached': 'Unattach this Equipment from a creature.',
    'combat-damage-dealt': 'This creature deals 1 combat damage to another creature.',
}
CLUE = dict(RESULT, event='token-created', subject=TOKEN, rule='clue', definition=None, quantity=1, tapped=None)
BONUS = dict(CHANGE, subject=ref('self', via='enchanted'), delta={'power': -2, 'toughness': 0, 'per': None})


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def examples():
    """Supply distinct roles even for unsupported pairs. A missing name can mask the real gap."""
    original = dict(OBJ, zone='battlefield', controller='opponent', fragment='t:creature')
    copy = {'kind': 'spell', 'controller': 'you', 'zone': 'stack', 'fragment': '', 'guards': []}
    overrides = {
        'creature-copied': {'original': original, 'copy': ref('self')},
        'spell-copied': {'original': ref('self'), 'copy': copy},
        'creature-exploited': {'exploiter': ref('self'), 'sacrificed': ref('target_1')},
        'creature-fought': {'first': ref('self'), 'second': ref('target_1')},
        'token-created': CLUE,
        'mana-produced': {'subject': ref('self')},
        'card-moved-from-exile': {'subject': ref('exiled')},
        'card-put-into-hand': {'subject': ref('found')},
        'card-played': {'attribute': None, 'additional_plays': None},
        'card-revealed': {'from_top': None},
        'vote': {'choice': None},
    }
    for event, _, result in catalog_results():
        if event == 'became-target':
            continue  # Selection produces this observation.
        value = packet(dict(SPELL, effects=[result])).abilities[0].effects[0]
        if isinstance(value, (ev.CountedResult, ev.PlayerResult, ev.LifeTotalResult, ev.SearchResult, ev.VoteResult)):
            result['subject'] = ref('you')
        elif isinstance(value, (ev.ActivationResult, ev.CounterAbility)):
            result['subject'] = ref('skill')
        elif isinstance(value, (ev.SpellResult, ev.CounterSpell, ev.CounterEither)):
            result['subject'] = ref('action')
        for field, name in [('source', 'self'), ('placer', 'you'), ('library_owner', 'you')]:
            if field in result:
                result[field] = ref(name)
        yield result | overrides.get(event, {})
        if isinstance(value, ev.EntryResult):
            yield dict(result, attacking=ref('trigger', 'destination'))
        if isinstance(value, ev.ReturnToPlay):
            yield dict(result, entry_controller='you')
            yield dict(result, destination='hand', tapped=None)
    yield dict(RESULT, event='library-shuffled', subject=ref('players'), groups=['hands'])
    yield BONUS


def bind(value):
    """Exercise the resolver before source verification, with a real attack trigger for entry."""
    attack = isinstance(value, ev.AttackingEntryResult)
    incoming = Endpoint(event='creature-attacks', subject='self', actor='you', fragment='') if attack else None
    kind = 'triggered' if attack else 'spell'
    scope = route_scope({}, kind, incoming)
    obj = {'subject': 'deck', 'actor': 'either', 'fragment': ''}
    scope.put('target_1', [Supply('object', obj, selection=attack)])
    scope.put('exiled', [Supply('object', dict(obj, origin='exile', destination='hand'))])
    scope.put('skill', [Supply('ability', obj)])
    scope.put('found', [Supply('object', dict(obj, origin='library', destination='hand'), selection=True)])
    scope.put('players', [Supply('player', dict(obj, subject='player'), selection=True)])
    scope.put('hands', [Supply('object', dict(obj, origin='hand', destination='library'), selection=True)])
    return lower(value, scope, {}, {}, {}, text='', kind=kind)[0]


def test_every_event_result_has_a_binding_example():
    """Require coverage of every arm and label, including explicit lowering exclusions."""
    defs = SCHEMA['$defs']
    expected = set()
    for arm in defs['EventResult']['anyOf']:
        name = arm['$ref'].split('/')[-1]
        field = defs[name]['properties']['event']
        expected.update((name, label) for label in field.get('enum', [field.get('const')]))
    seen = set()
    for result in examples():
        doc = accepted(dict(EMPTY, abilities=[dict(SPELL, effects=[result])]))
        value = doc.abilities[0].effects[0]
        event = result['event']
        if event in JOINT:
            with pytest.raises(ValueError, match=f'No joint assignment for {event}'):
                bind(value)
        elif event in ('investigate', 'card-cycled'):
            with pytest.raises(ValueError, match='verified keyword or Clue production'):
                bind(value)
        else:
            effect = bind(value)
            assert effect.output and effect.output.event == event
        seen.add((type(value).__name__, event))
    assert seen == expected


def test_shared_events_belong_only_to_the_verified_producer():
    cycling = dict(BASE, keyword=KeywordUse(name='cycling', mana='{2}').model_dump())
    discard = dict(
        RESULT, event='discard', subject=dict(OBJ, zone='hand', controller='you', fragment='t:creature'), quantity=1
    )
    investigate = dict(RESULT, rule='investigate', participant=ref('you'), quantity=1)
    graph = deck(
        (card('Rider', 'Creature', 'Cycling {2}', keywords=['Cycling']), packet(keywords=[cycling])),
        (card('Forget', 'Sorcery', 'Discard a creature card.'), packet(dict(SPELL, effects=[discard]))),
        (card('Study', 'Sorcery', 'Investigate.'), packet(dict(SPELL, effects=[investigate]))),
        (card('Find', 'Sorcery', 'Create a Clue token.'), packet(dict(SPELL, effects=[CLUE]))),
    )
    assert not graph.gaps
    for position, primary, alias, subject in [
        (0, 'discard', 'card-cycled', 'self'),
        (2, 'token-created', 'investigate', 'player'),
    ]:
        (producer,) = graph.select(Selector(position, primary))
        (ordinary,) = graph.select(Selector(position + 1, primary))
        assert ordinary is not producer
        [(owner, port)] = [(edge, port) for edge, port in graph.supplies if port.event == alias]
        assert owner is producer and port.subject == subject and port.actor == 'you'


@pytest.mark.parametrize(
    'case,event,subject', [('entry', 'creature-copied', 'self'), ('spell', 'spell-copied', 'deck')]
)
def test_copy_needs_a_separate_original_and_copy(case, event, subject):
    graph, _ = candidate_graph(case)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    assert edge.output and edge.output.subject == subject
    alias = dict(RESULT, event=event, original=ref('self'), copy=ref('self'))
    with pytest.raises(ValueError, match='copying requires'):
        bind(packet(dict(SPELL, effects=[alias])).abilities[0].effects[0])


def test_unbound_joint_results_preserve_an_independent_draw():
    for result in examples():
        event = result['event']
        if event not in JOINT:
            continue
        kind = 'Artifact — Equipment' if event == 'equipment-unattached' else 'Creature'
        action = dict(ACT, cost=Cost(mana='{1}').model_dump(), targets=[named('target_1')], effects=[result, DRAW])
        text = '{1}: ' + JOINT[event] + ' Draw a card.'
        report = compile_card(packet(action), [text], card('Study', kind, text), 0)
        (issue,) = report.diagnostics
        assert issue.pointer == '/abilities/0/effects/0'
        assert issue.code == (
            'joint-result-unsupported'
            if event in ('creature-fought', 'equipment-unattached')
            else 'invalid-event-producer'
        )
        assert issue.expected and event in issue.observed
        assert f'No joint assignment for {event}' in issue.reason
        (draw,) = report.abilities
        assert draw.output and draw.output.event == 'draw-a-card' and draw.quantity == 1


def test_clue_needs_a_created_object_and_one_rule():
    for bad in [dict(CLUE, subject=ref('self')), dict(CLUE, rule=None), dict(CLUE, definition='extra')]:
        value = packet(dict(SPELL, effects=[bad])).abilities[0].effects[0]
        with pytest.raises(ValueError, match='one token rule or definition and its created object'):
            bind(value)
    effect = bind(packet(dict(SPELL, effects=[CLUE])).abilities[0].effects[0])
    assert effect.output and effect.rule == 'clue' and effect.output.subject == 'created'


def test_attacking_entry_requires_the_trigger_destination():
    source = scout()
    action = placement()
    wrong = dict(action['effects'][0], attacking=ref('trigger', 'subject'))
    for trial in (action, dict(action, effects=[wrong]), action):
        report = compile_card(packet(trial), [source['oracle_text']], source, 0)
        if trial is action:
            assert not report.diagnostics
            (entry,) = report.abilities
            assert entry.output and entry.trigger
            assert entry.tapped and entry.output.event == 'creature-enters-battlefield'
            assert entry.trigger.event == 'creature-attacks'
        else:
            assert not report.abilities
            (issue,) = report.diagnostics
            assert 'destination of your creature-attacks trigger' in issue.reason


def test_stat_change_keeps_the_signed_delta_on_the_recipient():
    source = card('Frost', 'Enchantment — Aura', 'Enchanted creature gets -2/+0.')
    graph = deck((source, packet(dict(STATIC, effects=[BONUS]))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'power-toughness-changed'))
    proof = graph.population_value(edge)
    assert (proof.power, proof.toughness) == (-2, 0)
    assert edge.output
    assert any(g.condition == 'event.attached_to == event.object' for g in edge.output.guards)


@pytest.mark.parametrize(
    'destination,text',
    [
        ('hand', 'Return target creature card from your graveyard to your hand.'),
        ('library', 'Put target creature card from your graveyard on top of your library.'),
        ('exile', 'Exile target creature card from your graveyard.'),
        ('battlefield', 'Return target creature card from a graveyard to the battlefield under your control.'),
    ],
)
def test_return_destination_and_controller_are_independent(destination, text):
    source = card('Recall', 'Sorcery', text)
    eligible = dict(OBJ, fragment='t:creature', zone='graveyard', destination=destination)
    move: dict = dict(
        RESULT, event='recursion-from-graveyard', subject=ref('chosen'), destination=destination, tapped=None
    )
    if destination == 'battlefield':
        move.update(conditions=['under your control'], entry_controller='you')

    def build(result, selection):
        action = dict(SPELL, targets=[named(targeting=True, eligible=selection)], effects=[result])
        return deck((source, packet(action)))

    query = Selector(0, 'recursion-from-graveyard')
    wrong = build(move, dict(eligible, zone='hand'))
    assert wrong.gaps and not wrong.select(query)
    graph = build(move, eligible)
    assert not graph.gaps
    (edge,) = graph.select(query)
    assert edge.output
    assert (edge.output.origin, edge.output.destination) == ('graveyard', destination)
    assert edge.controller_on_entry('p0') == ('p0' if destination == 'battlefield' else None)
    if destination == 'battlefield':
        plain = {k: v for k, v in move.items() if k != 'entry_controller'}
        (unqualified,) = build(plain, eligible).select(query)
        assert unqualified.controller_on_entry('p0') is None
