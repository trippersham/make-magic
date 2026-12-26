"""A shared non-target choice and the legality of each attachment are separate checks."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


def assembly(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    recipient = named(
        'recipient',
        count={'kind': 'if-possible', 'amount': 1},
        eligible=dict(OBJ, zone='battlefield', fragment='t:dwarf', controller='you'),
    )
    gear = named(
        'gear', count={'kind': 'any'}, eligible=dict(OBJ, zone='battlefield', fragment='t:equipment', controller='you')
    )
    attach = dict(RESULT, event='permanent-attached', source=ref('gear'), recipient=ref('recipient'))
    doc = packet(dict(SPELL, targets=[recipient, gear], effects=[attach]))
    graph = deck(
        (
            card(
                'Assembly',
                'Instant',
                'Choose a Dwarf you control. Choose any number of Equipment you control. Attach them to that Dwarf.',
            ),
            doc,
        ),
        (card('Body', 'Creature — Dwarf'), packet()),
        (card('Gear', 'Artifact — Equipment'), packet()),
        (card('Banner', 'Kindred Enchantment — Dwarf'), packet()),
        (card('Animated', 'Artifact Creature — Equipment'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'permanent-attached'))
    assert not graph.select(Selector(0, 'became-target'))
    return graph, edge


@pytest.mark.parametrize(
    ('recipient_position', 'gear_position', 'expected'), [(1, 2, True), (3, 2, False), (1, 4, False)]
)
def test_shared_choice_checks_each_actual_attachment_pair(monkeypatch, recipient_position, gear_position, expected):
    graph, edge = assembly(monkeypatch)
    recipient = Member('d', 'object', recipient_position, controller='p1', owner='p1', zone='battlefield', token=False)
    gear = Member('e', 'object', gear_position, controller='p1', owner='p1', zone='battlefield', token=False)
    result = graph.participants(
        edge,
        {'recipient': (recipient,), 'gear': (gear,)},
        actor='p1',
        uses={(0, 'source'): ('e',), (0, 'recipient'): ('d',)},
    )
    assert result.participants == {'recipient': True, 'gear': True}
    assert result.possible is expected


def test_noncreature_dwarf_choice_survives_selecting_no_equipment(monkeypatch):
    graph, edge = assembly(monkeypatch)
    recipient = Member('d', 'object', 3, controller='p1', owner='p1', zone='battlefield')
    assert graph.participants(edge, {'recipient': (recipient,), 'gear': ()}, actor='p1').possible is True
