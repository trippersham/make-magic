"""A printed Discover limit controls the eligibility of the spell in exile."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


def actions(monkeypatch, text, *others):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    # Never use free-form conditions as a source for the casting restriction.
    discover = dict(RESULT, event='discover', subject=ref('you'), conditions=['discover 99'])
    spell = dict(SPELL, moves_library=True, effects=[discover])
    return deck((card('Expedition', 'Sorcery', text), packet(spell)), *others)


@pytest.mark.parametrize(
    ('text', 'limit'),
    [
        ('Discover 4.', 4),
        ('Discover 10. (Exile cards until you find a nonland card.)', 10),
        ('If you control a land, discover 3.', 3),
    ],
)
def test_printed_limit_reaches_the_derived_cast(monkeypatch, text, limit):
    graph = actions(monkeypatch, text)
    (discovery,) = graph.select(Selector(0, 'discover'))
    (cast,) = graph.select(Selector(0, 'spell-cast', origin='exile'))
    assert discovery.quantity == limit
    assert cast.output is not None and cast.output.fragment == f'-t:land mv<={limit}'
    assert cast.action_id == discovery.action_id and cast.action_id is not None


@pytest.mark.parametrize(
    'text',
    [
        'Discover X, where X is the number of lands you control.',
        'Discover X. (For example, discover 3.)',
        'Discover 2. Discover 6.',
        'Discover X. Creatures you control have "When this creature dies, discover 4."',
        'Whenever you discover 3, draw a card.',
    ],
)
def test_no_cast_limit_from_an_unrelated_or_ambiguous_source(monkeypatch, text):
    graph = actions(monkeypatch, text)
    assert not graph.select(Selector(0, 'spell-cast'))


def test_only_nonlands_up_to_the_limit_can_trigger_an_exile_cast(monkeypatch):
    def option(name, kind, mana_value):
        return dict(card(name, kind), cmc=mana_value), packet()

    graph = actions(
        monkeypatch,
        'Discover 4.',
        watcher('spell-cast', origin='exile'),
        option('Exact', 'Creature', 4),
        option('Larger', 'Creature', 5),
        option('Land', 'Land', 0),
    )
    cast, draw = Selector(0, 'spell-cast', origin='exile'), Selector(1, 'draw-a-card')
    assert observe(graph, cast, draw, participant=2).status == 'supported'
    assert observe(graph, cast, draw, participant=3).status == 'incompatible'
    assert observe(graph, cast, draw, participant=4).status == 'incompatible'
