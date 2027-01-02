"""Cast listeners use the cast's own announcement and the listener's own holder."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts, TurnUses
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation, SourceAbilityId
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_incoming_entry import counters
from pipeline.transforms.strategy.typed_guards import AnnouncedValue

CAST = SourceAbilityId(1, None, None, 0, None)
PORT = Endpoint(event='spell-cast', subject='any', actor='you', fragment='t:artifact mv>=4')


def cast(x, mana='{X}{2}'):
    return Observation(
        'spell-cast',
        {'actor': 'you', 'source': '1', 'object': '1', 'zone': 'stack', 'cast_id': 'cast', 'caster': 'you'},
        {'1': {'type_line': 'Artifact', 'mana_cost': mana}},
        cause=CAST,
        action=CAST,
        announcement=AnnouncedValue(CAST, 'cast', x),
        cast_payment=CastPaymentTotal('cast', '1', 'you', 5),
    )


@pytest.mark.parametrize(
    ('cost', 'x', 'expected'),
    [
        ('{X}{2}', 2, True),
        ('{X}{2}', 1, False),
        ('{X}{X}', 2, True),
        ('{X}{U}', 0, False),
        ('{X}{2}', None, None),
        ('{X}{Y}', 2, None),
        ('{X}{broken}', 2, None),
    ],
)
def test_only_the_printed_cost_and_this_announcement_supply_stack_value(cost, x, expected):
    spell = cast(x, cost)
    guarded = PORT.model_copy(update={'fragment': '', 'guards': [Guard(condition='candidate.objects.mana_value >= 4')]})
    for port in (PORT, guarded):
        assert spell.check(port, holder='0') is expected
    assert 'cmc' not in spell.objects['1']


def test_announcement_cannot_move_between_casts_faces_or_snapshots():
    spell = cast(2)
    other = CAST._replace(position=2)
    for candidate in (
        replace(spell, announcement=None),
        replace(spell, announcement=AnnouncedValue(other, 'cast', 2)),
        replace(spell, announcement=AnnouncedValue(CAST, 'another', 2)),
        replace(spell, cause=other),
        replace(spell, facts=dict(spell.facts, source='2')),
        replace(spell, facts=dict(spell.facts, zone='hand')),
        replace(spell, action=other, cause=other, announcement=AnnouncedValue(other, 'cast', 2)),
    ):
        assert candidate.check(PORT, holder='0') is None
    later = PORT.model_copy(update={'snapshot': 'resolution'})
    assert spell.check(later, holder='0') is None
    measured = replace(spell, objects={'1': dict(spell.objects['1'], cmc=3)})
    assert measured.check(PORT, holder='0') is False
    assert spell.check(PORT, holder='0') is True


def test_cast_listener_checks_presence_and_only_its_own_placement_needs_the_same_holder(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    body = card(
        'Observer',
        'Creature',
        'Whenever you cast an artifact spell, put a +1/+1 counter on this creature and draw a card.',
    )
    action = dict(
        TRIGGER, triggers=[trigger('spell-cast', fragment='t:artifact')], effects=[counters('+1/+1', 1), DRAW]
    )
    graph = deck((body, declaration(action)))
    (place,) = graph.select(Selector(0, 'counter-placed'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = RestrictionFacts(place.source_id, '0', turn='t', uses=TurnUses(place.source_id, 't', 2))
    for edge in (place, draw):
        assert graph.check_restrictions(edge, facts).possible is True
        for zone, expected in [('battlefield', True), ('hand', False), ('graveyard', False), (None, None)]:
            check = graph.check_restrictions(edge, replace(facts, zone_at_trigger=zone))
            assert check.possible is expected and check.at_trigger is expected
    active = replace(facts, zone_at_trigger='battlefield', zone_at_resolution='battlefield')
    for remained, expected in [(True, True), (False, False), (None, None), (1, None)]:
        current = replace(active, source_remained=remained)
        check = graph.check_restrictions(place, current)
        assert check.at_trigger is True and check.possible is expected
        assert graph.check_restrictions(draw, current).possible is True
    assert graph.check_restrictions(place, replace(active, zone_at_resolution='exile')).possible is False
    assert graph.check_restrictions(place, replace(active, holder='returned')).possible is False
