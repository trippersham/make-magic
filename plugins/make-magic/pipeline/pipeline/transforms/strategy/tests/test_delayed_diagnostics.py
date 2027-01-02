"""A delayed draw uses an earlier spell. Its recipient is a result field on the later ability."""

import json
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.extraction_repair import propose_repair, repair_prompt
from pipeline.transforms.strategy.structured_author import StructuredAuthor
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_delayed_draws import LIMIT, OFFER, WHEN
from pipeline.transforms.strategy.tests.test_extraction_repair import saved, wire
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import RELIC, activation, reaction

OFFERED = f'Its controller {OFFER} {WHEN}.'
OWN = f'You draw three cards {WHEN}.'
DATA = card_input(card('Defer', 'Instant', f'Counter target spell. {OFFERED}\n{OWN}'))


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def actions() -> tuple[dict, dict, dict]:
    """Use different quantities and names for the two recipients and the two suppliers."""
    spell = {'kind': 'spell', 'controller': 'either', 'fragment': '', 'guards': [], 'zone': 'stack'}
    slot = named('pending', targeting=True, eligible=spell)
    counter = dict(RESULT, event='spell-countered', subject=ref('pending'), unrestricted=True, optional=False)
    cast = dict(SPELL, id='interrupt', targets=[slot], effects=[counter])
    later = dict(
        TRIGGER,
        created_by=ref('interrupt', 'action'),
        conditions=[WHEN],
        moves_library=True,
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
    )
    offered = dict(
        DRAW,
        subject=ref('pending', via='controller-before-move'),
        conditions=[f'{OFFER} {WHEN}.'],
        quantity=LIMIT,
        optional=True,
    )
    own = dict(DRAW, subject={'kind': 'player', 'player': 'you', 'guards': []}, quantity=3, optional=False)
    return (
        cast,
        dict(later, occurrence=2, source_clause=OFFERED, effects=[offered]),
        dict(later, line=2, source_clause=OWN, effects=[own]),
    )


@pytest.mark.parametrize(
    'index,changes,field,expected,observed',
    [
        (1, {'subject': ref('pending', via='controller')}, 'subject/via', 'controller-before-move', 'controller'),
        (1, {'subject': ref('pending', via='owner')}, 'subject/via', 'controller-before-move', 'owner'),
        (1, {'subject': ref('you')}, 'subject/via', 'controller-before-move', 'you'),
        (1, {'subject': ref('pending', 'source', 'controller-before-move')}, 'subject/role', 'subject', 'source'),
        (1, {'subject': ref(['pending', 'other'], via='controller-before-move')}, 'subject/from', 'single', 'other'),
        (1, {'subject': {'kind': 'player', 'player': 'you', 'guards': []}}, 'subject', 'target', 'you'),
        (1, {'quantity': 2}, 'quantity', 'up to two cards', '2'),
        (1, {'quantity': dict(LIMIT, amount=3)}, 'quantity', 'up to two cards', '3'),
        (1, {'conditions': ['may draw']}, 'conditions', OFFER, 'may draw'),
        (1, {'optional': False}, 'optional', 'may draw', 'False'),
        (1, {'after': [ref('interrupt', 'action')]}, 'after', 'created_by', 'interrupt'),
        (2, {'subject': ref('trigger')}, 'subject', 'you', 'trigger'),
        (2, {'quantity': 1}, 'quantity', 'three cards', '1'),
    ],
)
def test_delayed_result_identifies_the_rejected_operand(index, changes, field, expected, observed):
    rows = actions()
    rows[index]['effects'][0].update(changes)
    report = compile_card(packet(*rows), DATA['lines'], DATA, 0)
    assert report.gaps == {index}
    (issue,) = report.diagnostics
    assert (issue.line, issue.pointer) == (index, f'/abilities/{index}/effects/0/{field}')
    assert issue.code == 'delayed-draw' and expected in issue.expected and observed in issue.observed
    assert 'same_as' not in issue.expected
    assert [edge.line for edge in report.abilities if edge.next_upkeep_from] == [3 - index]


@pytest.mark.parametrize(
    'changes,field',
    [
        ({'conditions': ['upkeep']}, 'conditions'),
        ({'occurrence': 1}, 'occurrence'),
        ({'created_by': ref('absent', 'action')}, 'created_by/from'),
        ({'triggers': [trigger('upkeep-begins', actor='you', subject='player')]}, 'triggers/0/match'),
        (
            {'triggers': [dict(trigger('upkeep-begins', actor='either', subject='player'), role='subject')]},
            'triggers/0/role',
        ),
    ],
)
def test_delayed_schedule_error_stays_on_the_schedule(changes, field):
    cast, offer, own = actions()
    report = compile_card(packet(cast, offer | changes, own), DATA['lines'], DATA, 0)
    (issue,) = report.diagnostics
    assert issue.pointer == f'/abilities/1/{field}'
    assert issue.code.startswith('delayed-') and issue.expected and issue.observed
    assert report.gaps == {1}


def test_reflexive_event_still_needs_the_creating_result():
    data = card_input(RELIC)
    doc = packet(activation(), reaction(triggers=[trigger('card-exiled')]))
    report = compile_card(doc, data['lines'], data, 0)
    (issue,) = report.diagnostics
    assert (issue.code, issue.pointer) == ('reflexive-result', '/abilities/1/triggers/0')
    assert 'same_as.from' in issue.expected and 'gone' in issue.observed


def test_two_failed_draws_keep_their_own_document_indices_when_reordered():
    cast, offer, own = actions()
    own['effects'][0]['subject'] = ref('trigger')
    offer['effects'][0]['quantity'] = 3
    report = compile_card(packet(cast, own, offer), DATA['lines'], DATA, 0)
    assert [(d.line, d.pointer) for d in report.diagnostics] == [
        (2, '/abilities/1/effects/0/subject'),
        (1, '/abilities/2/effects/0/quantity'),
    ]
    assert report.gaps == {1, 2} and len(report.abilities) == 1


def test_one_repair_preserves_the_submitted_response_and_the_independent_draw():
    cast, offer, own = actions()
    offer['effects'][0]['subject']['via'] = 'controller'
    previous = wire(cast, offer, own)
    record = saved(DATA, previous)
    prompt = repair_prompt(DATA, previous, record=record)
    assert previous in prompt.encode()
    body = json.loads(prompt.split('\nBEGIN REPAIR DATA\n')[1].removesuffix('\nEND REPAIR DATA'))
    assert body['previous'] == json.loads(previous)
    (issue,) = body['diagnostics']
    assert issue['pointer'] == '/abilities/1/effects/0/subject/via'
    assert 'controller-before-move' in issue['expected'] and 'target' in issue['expected']
    assert 'pending' in issue['observed'] and 'interrupt' in issue['observed']

    offer['effects'][0]['subject']['via'] = 'controller-before-move'
    repaired = wire(cast, offer, own)
    backend = Mock(spec=StructuredAuthor)
    backend.generate.return_value = repaired.decode()
    proposal = propose_repair(DATA, previous, backend, record=record)
    backend.generate.assert_called_once_with(prompt, schema=Extraction.model_json_schema())
    assert body['diagnostics'] == [asdict(d) for d in proposal.before.diagnostics]
    assert proposal.original_packet == record.packet == Extraction.model_validate_json(previous)
    assert proposal.raw == repaired
    for index in (0, 2):
        assert proposal.packet.abilities[index] == proposal.original_packet.abilities[index]
    assert not proposal.after.gaps and not proposal.after.diagnostics
    assert not proposal.lost_triggers and not proposal.lost_abilities
    assert [e.line for e in proposal.before.abilities] == [1, 2]
    creator, linked, retained = proposal.after.abilities
    assert linked.next_upkeep_from == retained.next_upkeep_from == creator.branch
    assert linked.unresolved_actor and not retained.unresolved_actor
    assert retained.quantity == 3 and retained.printed_result == proposal.before.abilities[1].printed_result


def test_clean_schedule_never_requests_a_repair():
    previous = wire(*actions())
    backend = Mock(spec=StructuredAuthor)
    with pytest.raises(ValueError, match='compiler finding'):
        propose_repair(DATA, previous, backend, record=saved(DATA, previous))
    backend.generate.assert_not_called()


def test_unsupported_schedule_never_requests_removal_of_a_sibling():
    cast, offer, own = actions()
    offer['effects'].append(DRAW)
    previous = wire(cast, offer, own)
    report = compile_card(packet(cast, offer, own), DATA['lines'], DATA, 0)
    (issue,) = report.diagnostics
    assert issue.code == 'delayed-upkeep-unsupported' and 'effects=2' in issue.observed
    assert report.gaps == {1}
    with pytest.raises(ValueError, match='compiler finding'):
        repair_prompt(DATA, previous, record=saved(DATA, previous))


def proposal_for(*rows):
    cast, offer, own = actions()
    offer['effects'][0]['subject'] = ref('pending', via='owner')
    failed = wire(cast, offer, own)
    backend = Mock(spec=StructuredAuthor)
    backend.generate.return_value = wire(*rows).decode()
    return propose_repair(DATA, failed, backend, record=saved(DATA, failed))


def test_correct_relationship_still_needs_the_creators_target():
    cast, offer, own = actions()
    offer['effects'][0]['subject']['from'] = 'other'
    proposal = proposal_for(cast, offer, own)
    assert proposal.after.gaps == {1}
    (issue,) = compile_card(packet(cast, offer, own), DATA['lines'], DATA, 0).diagnostics
    assert issue.pointer == '/abilities/1/effects/0/subject/from'
    assert issue.code == 'delayed-draw' and cast['targets'][0]['id'] in issue.expected
    assert issue.observed == 'other'
    assert [e.line for e in proposal.after.abilities] == [1, 2]
    assert not proposal.lost_abilities and not proposal.lost_triggers


def test_repair_cannot_hide_a_lost_independent_draw():
    cast, offer, _ = actions()
    proposal = proposal_for(cast, offer)
    assert proposal.after.gaps == proposal.new_gaps == proposal.lost_triggers == {2}
    (lost,) = proposal.lost_abilities
    assert lost.line == 2 and lost.quantity == 3


def test_imperative_delayed_draw_preserves_its_caster_and_reports_the_actual_fault():
    cast, offer, own = actions()
    own['source_clause'] = f'Draw a card {WHEN}.'
    own['effects'][0]['quantity'] = 1
    data = card_input(card('Defer', 'Instant', f'Counter target spell. {OFFERED}\n{own["source_clause"]}'))
    report = compile_card(packet(cast, offer, own), data['lines'], data, 0)
    assert not report.gaps and not report.diagnostics
    (draw,) = [edge for edge in report.abilities if edge.line == 2 and edge.next_upkeep_from]
    assert draw.output and draw.output.actor == 'you' and draw.quantity == 1
    own['effects'][0]['quantity'] = 2
    invalid = compile_card(packet(cast, offer, own), data['lines'], data, 0)
    assert [d.pointer for d in invalid.diagnostics] == ['/abilities/2/effects/0/quantity']
