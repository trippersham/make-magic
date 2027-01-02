"""A spell can deal excess damage to the same creature that took the hit."""

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    SPELL,
    archived_packet,
    card,
    ref,
)
from pipeline.transforms.strategy.tests.test_damage_rules import proposed
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


def test_flame_slash_excess_uses_the_dealer_and_the_recipient_before_damage(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    spell = card('Flame Slash', 'Sorcery', 'Flame Slash deals 4 damage to target creature.')
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('body'), amount=4, optional=False)
    graph = deck((spell, archived_packet(dict(SPELL, targets=[named('body', targeting=True)], effects=[hit]))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))

    def excess(*, marked: int | None = 1, keywords=(), **facts):
        pending = proposed(amount=4, **facts)
        pending.objects['0'] = dict(spell, keywords=list(keywords) if keywords is not None else None)
        pending.objects['body'].update(toughness='4', marked=marked)
        pending.objects['other'] = {'type_line': 'Creature', 'keywords': ['Deathtouch']}
        result = graph.replace_pending(edge, pending, [])
        assert result.observed
        return result.observed.facts.get('excess_damage')

    assert excess() == 1
    assert excess(marked=0) == 0
    assert excess(keywords=['Deathtouch']) == 3
    assert excess(marked=None) is None
    assert excess(keywords=None) is None
    assert excess(excess_damage=None) is None
