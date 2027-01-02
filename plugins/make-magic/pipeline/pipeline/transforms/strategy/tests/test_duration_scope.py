"""A duration may head an instruction. It must stay on the referenced operation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, OBJ, RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_restrictions import END, facts
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

TURN = dict(END, clause='Until end of turn')


def animate(source, action, creature_type, *, guards=(TURN,)):
    grant = dict(
        RESULT,
        event='type-granted',
        granted_type=creature_type,
        subject=ref('host'),
        requires=list(guards),
        conditions=[TURN['clause']],
        optional=False,
    )
    return deck((source, declaration(dict(action, effects=[grant]))))


@pytest.mark.parametrize('spell', [False, True])
def test_duration_applies_to_the_same_named_type_grant(monkeypatch, spell):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    if spell:
        source = card(
            'Suit Up',
            'Instant',
            'Until end of turn, target creature or Vehicle becomes an artifact '
            'creature with base power and toughness 4/5.',
        )
        slot = named(
            'host',
            eligible=dict(OBJ, fragment='(t:creature or t:vehicle)', controller='either', zone='battlefield'),
            targeting=True,
        )
        action = dict(SPELL, targets=[slot])
    else:
        source = card(
            'The Mechanist, Aerial Artisan',
            'Legendary Creature — Human Artificer Ally',
            '{T}: Until end of turn, target artifact token you control becomes a 3/1 '
            'Construct artifact creature with flying.',
        )
        slot = named(
            'host',
            eligible=dict(OBJ, fragment='t:artifact', zone='battlefield', controller='you', token=True),
            targeting=True,
        )
        action = dict(ACT, cost=price(tap=True).model_dump(), targets=[slot])
    for kind in ('artifact', 'creature'):
        graph = animate(source, action, kind)
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'type-granted'))
        (target,) = graph.select(Selector(0, 'became-target'))
        assert not target.restrictions and graph.dependency_roles(edge) == {'subject': (target,)}
        assert edge.output and edge.output.granted_type == kind
        ctx = facts(edge)
        for cleanup, expected in ((False, True), (True, False), (None, None)):
            assert graph.check_restrictions(edge, replace(ctx, cleanup_reached=cleanup)).possible is expected
    for guards in ((), (dict(TURN, until='while-source-on-battlefield'),)):
        assert animate(source, action, 'creature', guards=guards).gaps
    split = dict(source, oracle_text='Until end of turn, draw an extra card. Target creature becomes an artifact.')
    assert animate(split, action, 'artifact').gaps
