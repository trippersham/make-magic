"""Selection feedback must keep the guards and evidence on the submitted slot."""

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    card,
    live_reply,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_selection import MODES, PERMANENT, TEXT, burst, choice
from pipeline.transforms.strategy.tests.test_grouped_diagnostics import HEADER, PRICE, report
from pipeline.transforms.strategy.tests.test_player_exclusions import LINE, document
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


def joint_attempt() -> tuple[dict, bytes]:
    """Return current author input and wire bytes with only a joint assignment outstanding."""
    return card_input(card('Burst', 'Instant', TEXT)), live_reply(burst(PERMANENT)).encode()


def test_joint_assignment_keeps_one_advisory_and_the_guard_on_each_use():
    data, raw = joint_attempt()
    doc = Extraction.model_validate_json(checked_document(raw, Extraction.model_json_schema()))
    result = compile_card(doc, data['lines'], data, 0)
    assert result.gaps == {1}
    first, second, hit1, hit2, hit3, hit4, mana = result.abilities
    for edge in (first, hit1, hit2, mana):
        assert edge.output and not any('event.object' in g.names for g in edge.output.guards)
    for edge in (second, hit3, hit4):
        assert edge.output
        guard = edge.output.guards[0]
        assert guard.check({'object': 'a'}, {}) is None
        assert guard.check({'object': 'a', 'selection_first': 'a'}, {}) is False
        assert guard.check({'object': 'a', 'selection_first': 'b'}, {}) is True
    (issue,) = result.diagnostics
    assert issue.reason == 'Selection second requires a distinct assignment to another target'
    assert (issue.code, issue.line, issue.pointer) == ('joint-assignment-required', 1, '/abilities/0/targets/1')
    assert 'preserve' in issue.expected.lower() and 'distinct_from' in issue.expected
    assert 'second' in issue.observed and "distinct_from=['first']" in issue.observed


@pytest.mark.parametrize(
    'other, code, operand',
    [
        ('self', 'selection-self-exclusion', 'player'),
        ('unknown', 'selection-unavailable', 'unknown'),
        ('second', 'selection-unavailable', 'second'),
    ],
)
def test_invalid_exclusion_cannot_become_an_advisory_or_supply_a_target(other, code, operand):
    data, _ = joint_attempt()
    result = compile_card(burst(PERMANENT, other), data['lines'], data, 0)
    assert result.gaps == {1}
    assert [a.output.event for a in result.abilities if a.output] == [
        'became-target',
        'damage-dealt',
        'damage-dealt',
        'mana-produced',
    ]
    issue, downstream = result.diagnostics
    assert downstream.pointer == '/abilities/0/effects/1'
    assert (issue.code, issue.pointer) == (code, '/abilities/0/targets/1')
    assert 'distinct_from' in issue.expected and operand in issue.observed


def test_trigger_exclusion_reports_actual_role_and_event():
    data = card_input(card('Echo', 'Creature', LINE))
    assert not compile_card(document(), [LINE], data, 0).diagnostics
    bad = document(entry=trigger('draw-a-card', subject='player'))
    result = compile_card(bad, [LINE], data, 0)
    assert not result.abilities and result.gaps == {1}
    issue = result.diagnostics[0]
    assert (issue.code, issue.pointer) == ('selection-trigger-exclusion', '/abilities/0/targets/0')
    assert 'recipient' in issue.expected and 'draw-a-card' in issue.observed and 'subject' in issue.observed


def test_duplicate_alternative_keeps_one_selector_and_one_use():
    body = named('body', targeting=True, eligible={'one_of': [PERMANENT, PERMANENT]})
    untap = dict(RESULT, event='untap', subject=ref('body'))
    result = report(['Untap target permanent.'], dict(SPELL, targets=[body], effects=[untap]))
    assert [a.output.event for a in result.abilities if a.output] == ['became-target', 'untap']
    assert result.gaps == {1}
    (issue,) = result.diagnostics
    assert (issue.code, issue.pointer) == ('duplicate-alternative', '/abilities/0/targets/0')
    assert 'one_of' in issue.expected and 'one_of[1]' in issue.observed and 'one_of[0]' in issue.observed


def test_cross_mode_exclusion_keeps_the_original_slot_and_mode_line():
    action = choice().model_dump(by_alias=True)['abilities'][0]
    action['targets'][0]['distinct_from'] = ['other']
    action['targets'].insert(0, named('other', mode='play'))
    result = report(['Choose one —', *MODES], action)
    issue = result.diagnostics[0]
    assert issue.reason == 'Unavailable earlier selection other for rival'
    assert (issue.code, issue.line, issue.pointer) == ('selection-unavailable', 2, '/abilities/0/targets/1')
    assert 'mode' in issue.expected and 'play' in issue.observed and 'mana' in issue.observed


def test_shared_price_rejects_targets_before_combining_declarations():
    first = dict(SPELL, line=2, effects=[DRAW])
    last = dict(SPELL, line=3, effects=[DRAW], additional=PRICE, targets=[dict(named(), distinct_from=['lost'])])
    result = report([HEADER, 'Draw a card.', 'Draw a card.'], first, last)
    assert [(d.code, d.pointer) for d in result.diagnostics if d.line in (2, 3)] == [
        ('shared-price', '/abilities/0'),
        ('shared-price', '/abilities/1'),
    ]
