"""Exercise corrected declarations against the direct graph with the reader unavailable."""

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    BASE,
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
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_price import PAID, TEXT
from pipeline.transforms.strategy.tests.test_linked_token_controller import (
    ARTIFACT,
    CREATOR,
    LEVELER,
    ROUTES,
    entries,
    leveler,
    listener,
)
from pipeline.transforms.strategy.tests.test_named_reveals import CAST_TRIGGER, REVEAL, SUNBIRD, X_REVEAL
from pipeline.transforms.strategy.tests.test_trigger_links import (
    BODY,
    CLAUSE,
    EXILE,
    OTHER,
    ROCK,
    activation,
    reaction,
    record,
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def snapshot(*pairs):
    cards = [source for source, _ in pairs]
    records = {source['oracle_id']: record(source, doc) for source, doc in pairs}
    return compile_graph(cards, records, set(load_assets().events))


SCALES = card(
    'Hardened Scales',
    'Enchantment',
    'If one or more +1/+1 counters would be put on a creature you control, '
    'that many plus one +1/+1 counters are put on it instead.',
)
KIND = {
    'slot': 'object',
    'snapshot': 'objects',
    'mv_above': None,
    'fragment': '',
    'bind': [{'fact': 'counter_kind', 'op': 'eq', 'value': '+1/+1'}],
}
PLACEMENT = trigger('counter-placed', fragment='t:creature', guards=[KIND])
BONUS = dict(RESULT, event='counter-modified', subject=ref('trigger'), counter_kind='+1/+1', quantity=1, placer=None)


def scales(modifies=PLACEMENT):
    return SCALES, packet(dict(ACTION, kind='static', modifies=modifies, moves_library=False, effects=[BONUS]))


def test_scales_modifies_the_quantity_on_the_same_creature():
    graph = snapshot(scales())
    (bonus,) = graph.select(Selector(0, 'counter-modified', trigger='counter-placed'))
    assert bonus.relation == 'modify'
    assert bonus.quantity == 1


def placement(side='you', kind='+1/+1'):
    """The same placement can reach a creature or a noncreature permanent."""
    target = 'you control' if side == 'you' else 'an opponent controls'
    source = card('Place', 'Sorcery', f'Put two {kind} counters on each permanent {target}.')
    subject = dict(OBJ, zone='battlefield', controller=side)
    effect = dict(RESULT, event='counter-placed', subject=subject, counter_kind=kind, quantity=2, placer=None)
    return source, packet(dict(SPELL, effects=[effect]))


@pytest.mark.parametrize(
    ('side', 'kind', 'recipient', 'expected'),
    [
        ('you', '+1/+1', BODY, 'supported'),
        ('opponent', '+1/+1', BODY, 'incompatible'),
        ('you', 'charge', BODY, 'incompatible'),
        ('you', '+1/+1', ROCK, 'incompatible'),
    ],
)
def test_scales_requires_the_right_placement(side, kind, recipient, expected):
    graph = snapshot(scales(), placement(side, kind), (recipient, packet()))
    answer = observe(graph, Selector(1, 'counter-placed'), Selector(0, 'counter-modified'), participant=2)
    assert answer.status == expected


@pytest.mark.parametrize(
    ('actor', 'fragment', 'side', 'recipient'),
    [
        ('either', 't:creature', 'opponent', BODY),
        ('opponent', 't:creature', 'opponent', BODY),
        ('you', '', 'you', ROCK),
    ],
)
def test_scales_cannot_widen_the_printed_recipient(actor, fragment, side, recipient):
    entry = trigger('counter-placed', actor=actor, fragment=fragment, guards=[KIND])
    graph = snapshot(scales(entry), placement(side), (recipient, packet()))
    assert graph.select(Selector(1, 'counter-placed'))
    assert not observe(graph, Selector(1, 'counter-placed'), Selector(0, 'counter-modified'), participant=2).witnesses


@pytest.mark.parametrize('fragment', ['(type:creature)', 'T:Creature'])
def test_equivalent_type_queries_keep_the_counter_recipient(fragment):
    entry = trigger('counter-placed', fragment=fragment, guards=[KIND])
    graph = snapshot(scales(entry), placement(), (BODY, packet()))
    assert observe(graph, Selector(1, 'counter-placed'), Selector(0, 'counter-modified'), participant=2).witnesses


def test_scales_cannot_modify_an_absent_or_unrelated_event():
    for entry in (None, trigger('extra-turn', subject='player')):
        graph = snapshot(scales(entry), placement(), (BODY, packet()))
        assert graph.gaps and not graph.select(Selector(0, 'counter-modified'))
    restored = snapshot(scales(), placement(), (BODY, packet()))
    assert observe(restored, Selector(1, 'counter-placed'), Selector(0, 'counter-modified'), participant=2).witnesses


CAULDRON = card(
    "Agatha's Soul Cauldron",
    'Legendary Artifact',
    'You may spend mana as though it were mana of any color to activate abilities of creatures you control.\n'
    'Creatures you control with +1/+1 counters on them have all activated abilities of all creature cards '
    "exiled with Agatha's Soul Cauldron.\n"
    f'{EXILE} {CLAUSE}',
)


def cauldron(side='either', *, name: str | None = 'gone', fragment='', actor='either', recipient='you'):
    """Narrow the exile supplier independently of the reflexive trigger and its target."""
    exile: dict = activation(fragment, name)
    exile['targets'][0]['controller'] = side
    counter: dict = reaction()
    counter['triggers'][0]['match']['actor'] = actor
    counter['targets'][0]['controller'] = recipient
    doc = packet(
        dict(exile, line=3),
        dict(counter, line=3),
        unsupported=[{'line': i, 'reason': 'Static ability outside the activation'} for i in (1, 2)],
    )
    return CAULDRON, doc


@pytest.mark.parametrize('side', ['either', 'you', 'opponent'])
def test_cauldron_exiles_from_either_side_but_only_rewards_your_creature(side):
    _, other = watcher('counter-placed', actor='opponent')
    shroud = {'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None}
    graph = snapshot(
        cauldron(side),
        (card('Donor', 'Creature', 'Shroud'), packet(keywords=[dict(BASE, keyword=shroud)])),
        (BODY, packet()),
        (ROCK, packet()),
        watcher('counter-placed'),
        (card('Opponent listener', 'Enchantment', 'Whenever this happens, draw a card.'), other),
    )
    assert graph.select(Selector(5, trigger='counter-placed'))
    (exile,) = graph.select(Selector(0, 'card-exiled', origin='graveyard', actor=side))
    (counter,) = graph.select(Selector(0, 'counter-placed', trigger='card-exiled', actor='you'))
    (choice,) = graph.select(Selector(0, 'became-target', trigger='card-exiled'))
    assert graph.dependency_roles(counter) == {'trigger': (exile,), 'subject': (choice,)}
    assert (counter.counter_kind, counter.quantity) == ('+1/+1', 1)
    walk = graph.traverse()
    incoming = [p for p in walk.paths if p.target == counter]
    assert {p.position for p in incoming} == {1, 2}
    # Shroud excludes the battlefield target while the same card can supply the graveyard exile.
    donor = next(p for p in incoming if p.position == 1)
    assert {(p.position, p.target.position) for p in walk.downstream(donor)} == {(2, 4)}


@pytest.mark.parametrize('recipient', ['opponent', 'either'])
def test_cauldron_cannot_widen_the_printed_counter_recipient(recipient):
    def awards(side, listener_side):
        graph = snapshot(cauldron(recipient=side), (BODY, packet()), watcher('counter-placed', actor=listener_side))
        assert graph.select(Selector(0, 'card-exiled'))
        return observe(graph, Selector(0, 'counter-placed'), Selector(2, trigger='counter-placed'), participant=1)

    assert not awards(recipient, 'opponent').witnesses
    assert awards('you', 'you').witnesses


def test_cauldron_cannot_borrow_another_activations_exile():
    def sources(declaration):
        graph = snapshot(declaration, (OTHER, packet(activation())), (BODY, packet()), watcher('card-exiled'))
        paths = graph.traverse().paths
        assert any(p.source.position == 1 and p.target.position == 3 and p.position == 2 for p in paths)
        return {
            (p.source.position, p.position) for p in paths if p.target in graph.select(Selector(0, 'counter-placed'))
        }

    assert sources(cauldron()) == {(0, 2)}
    assert not sources(cauldron(name=None))
    assert not sources(cauldron(fragment='t:artifact'))
    assert not sources(cauldron('opponent', actor='you'))
    assert sources(cauldron('opponent')) == {(0, 2)}


def invocation(route):
    """Give the same creature a native hand cast and a verified graveyard cast."""
    bird = card("Sunbird's Invocation", 'Enchantment', SUNBIRD)
    reveal = dict(REVEAL, line=1, conditions=[X_REVEAL])
    doc = packet(dict(TRIGGER, triggers=[route], effects=[reveal], moves_library=True))
    return snapshot(
        (bird, doc),
        (BODY, packet()),
        (card('Archive', 'Artifact', TEXT), packet(PAID)),
        watcher('spell-cast', origin='graveyard'),
        (card('Forest', 'Basic Land — Forest'), packet()),
    )


HAND = Selector(1, 'spell-cast', origin='hand')
GRAVEYARD = Selector(2, 'spell-cast', origin='graveyard')
REVEALED = Selector(0, 'card-revealed')


def test_sunbird_only_hears_the_hand_cast_of_the_same_spell():
    graph = invocation(CAST_TRIGGER)
    assert observe(graph, HAND, REVEALED, participant=1).status == 'supported'
    assert observe(graph, GRAVEYARD, REVEALED, participant=1).status == 'incompatible'
    assert observe(graph, GRAVEYARD, Selector(3, trigger='spell-cast'), participant=1).status == 'supported'


@pytest.mark.parametrize(
    'route',
    [trigger('spell-cast'), trigger('spell-cast', origin='graveyard'), trigger('investigate', subject='player')],
)
def test_sunbird_missing_or_wrong_cast_evidence_cannot_unlock_a_graveyard_cast(route):
    graph = invocation(route)
    assert not observe(graph, GRAVEYARD, REVEALED, participant=1).witnesses
    assert not graph.select(REVEALED)
    assert observe(invocation(CAST_TRIGGER), HAND, REVEALED, participant=1).witnesses


def leveler_graph(controller):
    return snapshot(
        (LEVELER, Extraction.model_validate(leveler(controller))),
        listener(ARTIFACT, 'you'),
        listener(ARTIFACT, 'opponent'),
        (ROCK, packet()),
        (card('Forest', 'Basic Land — Forest'), packet()),
    )


def test_leveler_both_self_triggers_keep_the_prior_controller():
    graph = leveler_graph(CREATOR)
    walk = graph.traverse()
    for route in ROUTES:
        (maker,) = graph.select(Selector(0, 'token-created', line=2, trigger=route))
        (choice,) = graph.select(Selector(0, 'became-target', line=2, trigger=route))
        assert graph.dependency_roles(maker)['controller-before-move'] == (choice,)
        (incoming,) = [p for p in walk.paths if p.target == maker]
        assert incoming.position == 0
        # Check independent targets without assuming that Leveler is already on the battlefield when cast.
        assignments = {(p.prior_object, p.listener.actor) for p in walk.downstream(incoming) if p.event == ARTIFACT}
        assert assignments - {(('printed', 0), 'you')} == {(('printed', 3), 'you'), (('printed', 3), 'opponent')}


@pytest.mark.parametrize(
    'controller', [None, 'you', 'opponent', 'either', ref('missing', via='controller-before-move')]
)
def test_leveler_requires_the_reference_even_without_an_unsupported_notice(controller):
    graph = leveler_graph(controller)
    for route in ROUTES:
        assert graph.select(Selector(0, 'permanent-destroyed', trigger=route))
    assert not graph.select(Selector(0, 'token-created'))
    assert not entries(graph)
    restored = leveler_graph(CREATOR)
    assert {p.source.trigger.event for p in entries(restored) if p.source.trigger} == set(ROUTES)
