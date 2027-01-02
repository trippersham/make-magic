"""Counter evidence must stay on its cited holder and only qualify the dependent outcome."""

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, RESULT, card, packet, ref
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_holder_evidence import BONUS, source
from pipeline.transforms.strategy.tests.test_inherited_activations import draw, relic
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def activation(condition, **selector):
    clause = 'If this artifact has a luck counter on it'
    issuer = card('Fount', 'Artifact', f'{{T}}: You gain 1 life. {clause}, draw a card.')
    port = {
        'event': 'counter-placed',
        'actor': 'either',
        'subject': 'self',
        'fragment': '',
        'guards': [dict(guard(condition), **selector)],
    }
    need = {'clause': clause, 'window': 'on-holder', 'endpoint': port}
    life = dict(RESULT, event='lifegain', subject=ref('you'), quantity=1)
    bonus = dict(DRAW, conditions=[clause], requires=[need])
    use = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[life, bonus])
    return deck((issuer, packet(use)))


@pytest.mark.parametrize('condition', ['event.counter_kind == "luck"', '"luck" == event.counter_kind'])
def test_only_the_bonus_draw_depends_on_the_activated_holder(condition):
    graph = activation(condition)
    assert not graph.gaps
    (life,) = graph.select(Selector(0, 'lifegain'))
    (bonus,) = graph.select(Selector(0, 'draw-a-card'))
    assert life.payment_id and life.payment_id == bonus.payment_id
    assert not life.requires
    (need,) = bonus.requires
    assert need.window == 'on-holder' and need.endpoint.subject == 'self'
    (counter,) = need.endpoint.guards
    assert counter.condition == condition
    assert counter.check({'counter_kind': 'luck'}, {}) is True
    assert counter.check({'counter_kind': 'charge'}, {}) is False
    assert counter.check({}, {}) is None


@pytest.mark.parametrize(
    'change',
    [
        {'condition': '"charge" == event.counter_kind'},
        {'condition': '"luck" == event.counter_kind && event.actor == "you"'},
        {'condition': '"luck" == event.counter_kind || event.counter_kind == "charge"'},
        {'condition': '"luck" == event.counter_kind', 'snapshot': 'resolution'},
    ],
)
def test_bad_activation_evidence_spares_the_unconditional_result(change):
    graph = activation(**change)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    (life,) = graph.select(Selector(0, 'lifegain'))
    assert not life.requires and life.cost and life.cost.tap


def test_static_bonus_cannot_add_an_uncited_filter_to_the_placement():
    issuer, doc = source()
    data = doc.model_dump(by_alias=True)
    check = data['abilities'][1]['requires'][0]['endpoint']['guards'][0]
    check.update(condition='"quest" == event.counter_kind', fragment='t:enchantment')
    graph = deck((issuer, Extraction.model_validate(data)), (card('Body', 'Creature'), packet()))
    assert graph.gaps and not graph.select(Selector(0, BONUS))
    assert graph.select(Selector(0, 'counter-placed'))


@pytest.mark.parametrize('change', [{'snapshot': 'resolution'}, {'slot': 'recipient'}, {'fragment': 't:creature'}])
def test_linked_grant_cannot_change_the_counter_binding(change):
    issuer, doc = relic()
    data = doc.model_dump(by_alias=True)
    need = data['abilities'][0]['effects'][0]['requires'][0]
    need['endpoint']['guards'][0].update(condition='"+1/+1" == event.counter_kind', **change)
    graph = deck((issuer, Extraction.model_validate(data)), draw('Archivist'), (card('Ally', 'Creature'), packet()))
    assert graph.gaps and not graph.traverse().inherited_activations
    assert not graph.select(Selector(0, 'ability-granted'))
    assert graph.select(Selector(0, 'card-exiled')) and graph.select(Selector(0, 'counter-placed'))


@pytest.mark.parametrize(
    'change',
    [
        {'subject': 'other'},
        {'actor': 'you'},
        {'snapshot': 'resolution'},
        {'guards': []},
        {'guards': [guard('"lore" == event.counter_kind'), guard('event.actor == "you"')]},
        {'guards': [guard('"lore" == event.counter_kind && event.actor == "you"')]},
        {'guards': [guard('"lore" == event.counter_kind || event.counter_kind == "charge"')]},
        {'guards': [guard('"lore" == event.counter_kind && (event.actor == "you" || event.actor == "opponent")')]},
        {'guards': [dict(guard('"lore" == event.counter_kind'), snapshot='resolution')]},
    ],
)
def test_chapter_cannot_borrow_a_different_placement(change):
    saga, issuer, use, _ = chapter()
    match = issuer['triggers'][0]['match']
    match.update(guards=[guard('"lore" == event.counter_kind')])
    match.update(change)
    graph = deck((saga, packet(issuer, use)))
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert not graph.select(Selector(0, 'became-tapped'))
    assert not graph.select(Selector(0, 'mana-produced'))
