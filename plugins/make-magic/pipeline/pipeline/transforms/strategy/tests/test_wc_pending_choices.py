"""A pending object use must respect an explicit choice even when nothing was targeted."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


@pytest.mark.parametrize(
    ('event', 'text', 'zone', 'fields'),
    [
        ('untap', 'Choose up to one creature. Untap it.', 'battlefield', {}),
        (
            'ability-granted',
            'Choose up to one creature. It gains haste until end of turn.',
            'battlefield',
            {'grant': {'keyword': 'haste'}, 'until': 'end-of-turn'},
        ),
        (
            'permanent-enters-battlefield',
            'You may put a creature card from your hand onto the battlefield.',
            'hand',
            {'tapped': None},
        ),
    ],
)
def test_pending_use_of_an_optional_choice(event, text, zone, fields):
    slot = named(
        count={'kind': 'range', 'minimum': 0, 'maximum': 1}, eligible=dict(OBJ, fragment='t:creature', zone=zone)
    )
    source = packet(spell([slot], effect(event=event, subject=ref('chosen'), **fields)))
    graph = deck(
        (card('Choice', 'Instant', text), source),
        (card('Body', 'Creature'), packet()),
        (card('Other', 'Instant', text), source),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    (other,) = graph.select(Selector(2, event))
    assert not graph.select(Selector(0, 'became-target'))
    body = Member('a', 'object', 1, 'you', 'you', zone)
    choice = ParticipantEvidence(edge, {'chosen': (body,)}, {}, 'you')
    facts = {'object': 'a', 'actor': 'you', 'origin': zone}
    if zone == 'hand':
        facts['destination'] = 'battlefield'
    pending = Observation(event, facts, {'a': graph.cards[1]})

    def use(proof):
        return graph.replace_pending(edge, replace(pending, participants=proof), ()).permitted

    assert use(None) is True
    assert use(choice) is True
    assert use(replace(choice, assignments={'chosen': ()})) is False
    assert use(replace(choice, assignments={'chosen': (replace(body, identity='b'),)})) is False
    assert use(replace(choice, assignments={})) is None
    assert use(replace(choice, edge=other)) is False
    assert use(choice) is True


@pytest.mark.parametrize(
    ('source', 'recipient', 'position', 'expected'),
    [
        ('gear', 'dwarf', 1, True),
        ('other', 'dwarf', 1, False),
        ('gear', 'other', 1, False),
        ('gear', 'dwarf', 3, False),
    ],
)
def test_pending_attachment_checks_both_choices_and_pair_legality(source, recipient, position, expected):
    dwarf = named('body', eligible=dict(OBJ, zone='battlefield', fragment='t:dwarf'))
    equipment = named('items', count={'kind': 'any'}, eligible=dict(OBJ, zone='battlefield', fragment='t:equipment'))
    attach = effect(event='permanent-attached', source=ref('items'), recipient=ref('body'))
    graph = deck(
        (
            card('Fit', 'Instant', 'Choose a Dwarf and any number of Equipment. Attach them to it.'),
            packet(spell([dwarf, equipment], attach)),
        ),
        (card('Body', 'Creature — Dwarf'), packet()),
        (card('Gear', 'Artifact — Equipment'), packet()),
        (card('Banner', 'Kindred Enchantment — Dwarf'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'permanent-attached'))
    body = Member('dwarf', 'object', position, 'you', 'you', 'battlefield', False)
    item = Member('gear', 'object', 2, 'you', 'you', 'battlefield', False)
    picks = {'body': (body,), 'items': (item,)}
    assert graph.participants(edge, picks, actor='you').possible is True
    proof = ParticipantEvidence(edge, picks, {}, 'you')
    facts = {
        'object': recipient,
        'attachment': source,
        'actor': 'you',
        'origin': 'battlefield',
        'attachment_controller': 'you',
    }
    cards = {recipient: graph.cards[position], source: graph.cards[2]}
    pending = Observation('permanent-attached', facts, cards, cards, participants=proof)
    assert graph.replace_pending(edge, pending, ()).permitted is expected
