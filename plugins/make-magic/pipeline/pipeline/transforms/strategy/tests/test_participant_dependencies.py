"""A dependent action must keep its own eligible input, even when used indirectly."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_linked_token_controller import ENTER, exchange, listener, removal
from pipeline.transforms.strategy.tests.test_trigger_links import EXILE, activation, reaction, record


def observe_event(event, text, **params):
    source = card('Listener', 'Enchantment', text)
    return source, packet(dict(TRIGGER, triggers=[trigger(event, **params)], effects=[DRAW]))


def snapshot(*pairs):
    cards = [c for c, d in pairs]
    records = {c['oracle_id']: record(c, d) for c, d in pairs}
    return compile_graph(cards, records, set(load_assets().events))


def use(maker, *others, reverse=False):
    spell = card('Use', 'Instant', 'Exile target creature token you control.')
    target = dict(CREATURE, controller='you', token=True)
    exile = dict(RESULT, event='card-exiled', subject=ref('body'))
    pairs = [maker, (spell, packet(dict(SPELL, targets=[target], effects=[exile])))]
    if reverse:
        pairs.reverse()
    snap = snapshot(
        *pairs,
        observe_event(
            'became-target',
            'Whenever a creature token you control becomes the target of a spell or ability, draw a card.',
            fragment='t:creature',
            token=True,
        ),
        listener(ENTER, 'you'),
        *others,
    )
    graph = snap.traverse()
    hits = {(p.source.position, p.target.position, p.event) for p in graph.paths}
    assert not snap.gaps
    return (int(reverse), 3, ENTER) in hits, (int(not reverse), 2, 'became-target') in hits


@pytest.mark.parametrize('reverse', [True, False])
def test_token_use_requires_the_trigger_that_creates_it(reverse):
    clause = 'When a creature card is exiled this way, create a 1/1 colorless Spirit creature token.'
    src = card('Device', 'Artifact', EXILE.replace('target card', 'target artifact card') + ' ' + clause)
    action = reaction(source_clause=clause, targets=[], effects=[dict(MAKE, quantity=1)])
    doc = packet(activation('t:artifact'), action, tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    witness = (card('Construct', 'Artifact Creature'), packet())
    pair = src, doc
    assert [use(pair, *extras, reverse=reverse) for extras in [(witness,), (), (witness,)]] == [
        (True, True),
        (False, False),
        (True, True),
    ]


@pytest.mark.parametrize('reverse', [True, False])
def test_token_use_requires_its_controllers_original_selection(reverse):
    body = card('Body', 'Creature'), packet()
    pair = removal('you'), exchange('you')
    raw = pair[1].model_dump(by_alias=True)
    raw['abilities'][0]['effects'][1]['subject']['controller'] = 'you'
    plain = (
        card(
            'Plain',
            'Instant',
            'Exile target nontoken creature you control. Create a 1/1 colorless Spirit creature token.',
        ),
        packet(*raw['abilities'], tokens=raw['tokens']),
    )
    assert use(plain, body, reverse=reverse) == (True, True)
    assert use((removal('opponent'), exchange('opponent')), body, reverse=reverse) == (False, False)
    assert [use(pair, *extras, reverse=reverse) for extras in [(body,), (), (body,)]] == [
        (True, True),
        (False, False),
        (True, True),
    ]


def test_return_only_the_exiled_object_that_matched_the_trigger():
    clause = 'When a creature card is exiled this way, return that card to the battlefield.'
    src = card('Device', 'Artifact', EXILE.replace('target card', 'target artifact card') + ' ' + clause)
    entry = 'permanent-enters-battlefield'
    result = dict(RESULT, event=entry, subject=ref('gone'), tapped=False)
    action = reaction(source_clause=clause, targets=[], effects=[result])
    doc = packet(activation('t:artifact'), action)
    witness = (card('Construct', 'Artifact Creature'), packet())
    wrong = (card('Rock', 'Artifact'), packet())

    def inspect(*bodies):
        snap = snapshot(
            (src, doc),
            observe_event(
                entry, 'Whenever a permanent enters from exile, draw a card.', origin='exile', actor='either'
            ),
            wrong,
            *bodies,
        )
        assert not snap.gaps
        graph = snap.traverse()
        paths = [p for p in graph.paths if p.source.position == 0]
        incoming = {p.position for p in paths if p.event == 'card-exiled'}
        outgoing = {p.position for p in paths if p.event == entry}
        return incoming, outgoing

    assert [inspect(witness), inspect(), inspect(witness)] == [({3}, {3}), (set(), set()), ({3}, {3})]
