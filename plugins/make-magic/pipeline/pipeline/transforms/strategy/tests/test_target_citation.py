"""Test targeting triggers through a real action, with and without a printed citation."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_myriad import keyword


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize('cited', [False, True])
def test_typed_targeting_predicates_determine_the_join(monkeypatch, builder, cited):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    clause = 'Whenever a permanent you control becomes the target of a spell or ability you control'
    holder = card('Witness', 'Creature', clause + ', draw a card.')

    def check(text, kind, rule, condition, *, actor='you', missing=False):
        source = card('Selector', kind, text)
        guard = {'slot': 'object', 'fragment': '', 'snapshot': 'objects', 'condition': condition}
        incoming = trigger('became-target', actor=actor, origin='battlefield', guards=[guard])
        incoming['role'] = 'target'
        ability = dict(TRIGGER, triggers=[incoming], conditions=[clause] if cited else [], effects=[DRAW])
        graph = deck((source, packet(keywords=[keyword(rule, text, 1)])), (holder, packet(ability)))
        assert not graph.gaps
        walk = graph.traverse()
        unresolved = [p.position for p in walk.unresolved if p.event == 'became-target']
        assert unresolved == ([1] if missing else [])
        return [p.position for p in walk.paths if p.event == 'became-target']

    spell = ('Enchant creature', 'Enchantment — Aura', 'enchant')
    ability = ('Equip {1}', 'Artifact — Equipment', 'equip')
    mine = 'event.object_controller == "you"'
    assert check(*spell, mine) == [1]
    assert check(*ability, mine) == [1]
    assert check(*spell, mine, actor='opponent') == []
    assert check(*spell, mine + ' && event.counter_count > 0', missing=True) == []
    assert check(*spell, 'event.object_controller == "opponent"') == []
    assert check(*ability, mine + ' && event.targeting_kind == "spell"') == []
    assert check(*spell, mine + ' && event.targeting_kind == "ability"') == []
    assert check(*spell, mine) == [1]
