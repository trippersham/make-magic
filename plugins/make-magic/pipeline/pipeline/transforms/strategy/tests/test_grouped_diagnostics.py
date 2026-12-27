"""Feedback uses the submitted fields even when several paragraphs share one cast."""

import pytest

from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    DRAW,
    HASTE,
    RESULT,
    SPELL,
    TRIGGER,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_contingent_payments import GAIN, fee
from pipeline.transforms.strategy.tests.test_controller_results import SWORDS, spell
from pipeline.transforms.strategy.tests.test_player_exclusions import RECIPIENT
from pipeline.transforms.strategy.token_rules import Cost

HEADER = 'As an additional cost to cast this spell, sacrifice a creature.'
PRICE = fee(Cost(sacrifice='t:creature'), optional=False)


def report(lines, *actions, kind='Sorcery'):
    return compile_card(packet(*actions), lines, {'name': 'Study', 'type_line': kind, 'lines': lines}, 0)


def test_shared_price_points_to_its_declaration_and_keeps_the_route_gap():
    lines = [HEADER, 'Draw a card.', 'Draw a card.']
    first = dict(SPELL, line=2, effects=[DRAW])
    last = dict(SPELL, line=3, effects=[DRAW], additional=PRICE)
    good = report(lines, first, last)
    assert not good.gaps and not good.diagnostics
    assert [(e.line, e.payment_id) for e in good.abilities] == [(1, (0, 1)), (2, (0, 1)), (3, (0, 1))]

    wrong = fee(Cost(sacrifice='t:artifact'), optional=False)
    bad = report(lines, first, dict(last, additional=wrong))
    assert not bad.abilities and bad.gaps == {1, 2, 3}
    (issue,) = [d for d in bad.diagnostics if d.line == 2]
    assert issue.reason == 'Sacrifice filter conflicts with the named permanent type'
    assert issue.pointer == '/abilities/1/additional'


def test_bad_effect_citation_does_not_blame_the_shared_price():
    bad = report(
        [HEADER, 'Draw a card.', 'Draw a card.'],
        dict(SPELL, line=2, effects=[dict(DRAW, line=1)]),
        dict(SPELL, line=3, effects=[DRAW], additional=PRICE),
    )
    (issue,) = [d for d in bad.diagnostics if d.line == 2]
    assert issue.reason == 'Cite the effect line after the casting cost'
    assert issue.pointer == '/abilities/0'


def test_payment_guidance_uses_the_index_in_the_submitted_paragraph():
    bad = report(
        [HEADER, 'Draw a card.', 'Draw a card. Sacrifice a creature. If you do, gain 3 life.'],
        dict(SPELL, line=2, effects=[DRAW], additional=PRICE),
        dict(SPELL, line=3, effects=[DRAW, GAIN]),
    )
    assert [e.line for e in bad.abilities] == [1, 2, 3]
    (issue,) = bad.diagnostics
    assert (issue.line, issue.code, issue.pointer) == (3, 'printed-payment-scope', '/abilities/1/effects/1')
    assert 'effects[1].payment' in issue.expected


@pytest.mark.parametrize('role', ['action', None])
def test_after_suggests_only_local_results(role):
    def read(name):
        return report(
            ['Draw a card.', 'Draw a card, then draw a card.'],
            dict(SPELL, effects=[dict(DRAW, result_id='seen')]),
            dict(SPELL, line=2, effects=[dict(DRAW, result_id='local'), dict(DRAW, after=[ref(name, role)])]),
        )

    good = read('local')
    assert not good.gaps and good.abilities[2].after == (good.abilities[1].branch,)
    (crossed,) = read('seen').diagnostics
    assert crossed.code == 'after-scope'
    (missing,) = read('lost').diagnostics
    assert missing.code == 'reference-unavailable'
    assert "candidate names=['local']" in missing.observed


def test_after_suggestions_respect_the_original_payment_across_paragraphs():
    def read(name, payment):
        return report(
            [HEADER, 'Draw a card.', 'Draw a card.'],
            dict(SPELL, line=2, effects=[dict(DRAW, result_id='seen', payment=payment)]),
            dict(SPELL, line=3, additional=PRICE, effects=[dict(DRAW, after=[ref(name, 'action')])]),
        )

    assert not read('seen', None).gaps
    (eligible,) = read('lost', None).diagnostics
    assert "candidate names=['seen']" in eligible.observed
    (crossed,) = read('seen', 'fee').diagnostics
    assert crossed.reason == 'Effect 2: Ordered prerequisite needs its original payment'
    (missing,) = read('lost', 'fee').diagnostics
    assert (missing.line, missing.pointer) == (3, '/abilities/1/effects/0')
    assert missing.reason == 'Effect 2: Unavailable earlier reference lost'
    assert 'candidate names=[]' in missing.observed


def test_grant_identifies_the_rejected_definition():
    lines = ['Equipped creature has "{T}: Add one mana of any color."']
    grant = dict(
        HASTE,
        subject=ref('self', via='equipped'),
        granted_keyword=None,
        granted_ability='produce',
        until='while-source-applies',
    )
    issuer = dict(ACTION, kind='static', modifies=None, effects=[grant])
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='any-color', spell_filter=None, quantity=1)
    use = dict(ACT, id='produce', occurrence=2, cost=Cost(tap=True).model_dump(), effects=[mana])
    assert not report(lines, issuer, use, kind='Artifact — Equipment').gaps
    bad = report(lines, issuer, dict(use, effects=[mana, DRAW]), kind='Artifact — Equipment')
    (issue,) = [d for d in bad.diagnostics if d.pointer == '/abilities/1']
    assert issue.reason == 'Unsupported granted action'
    assert issue.code == 'granted-action' and 'mana-produced' in issue.expected
    assert "id='produce'" in issue.observed and 'kind=activated' in issue.observed and 'effects=2' in issue.observed


def test_activation_price_shows_the_printed_price_and_the_declared_components():
    def read(cost):
        return report(['{T}: Draw a card.'], dict(ACT, cost=cost.model_dump(), effects=[DRAW]), kind='Artifact')

    assert not read(Cost(tap=True)).gaps
    (issue,) = read(Cost(life=2)).diagnostics
    assert issue.reason == 'Activation price does not match its source'
    assert issue.code == 'activation-price' and 'cost' in issue.expected
    assert '{T}' in issue.observed and "'life': 2" in issue.observed


def test_mode_error_reports_each_option_and_its_bounds():
    lines = ['Choose one —', '• Draw a card.', '• You gain 3 life.']
    effects = [dict(DRAW, line=2, mode='draw'), dict(GAIN, line=3, mode='gain')]

    def read(line):
        options = [{'id': 'draw', 'line': 2, 'cost': None}, {'id': 'gain', 'line': line, 'cost': None}]
        choices = {'minimum': 1, 'maximum': 1, 'repeatable': False, 'options': options}
        return report(lines, dict(SPELL, choices=choices, effects=effects))

    assert not read(3).gaps
    (issue,) = [d for d in read(2).diagnostics if d.line == 1]
    assert issue.reason == 'Ambiguous mode identity or bounds'
    assert issue.code == 'mode-options' and 'distinct' in issue.expected
    assert "('draw', 2)" in issue.observed and "('gain', 2)" in issue.observed
    assert 'minimum=1' in issue.observed and 'maximum=1' in issue.observed and 'repeatable=False' in issue.observed


def test_secondary_role_requires_an_independent_trigger():
    lines = ['Whenever this creature deals combat damage to a player, draw a card.']
    hit = dict(trigger('combat-damage-dealt', subject='self', guards=[RECIPIENT]), role='source')
    good = dict(TRIGGER, triggers=[hit], effects=[DRAW])
    assert not report(lines, good, kind='Creature').gaps
    (issue,) = report(lines, dict(ACTION, kind='static', modifies=hit, effects=[DRAW]), kind='Creature').diagnostics
    assert issue.reason == 'A secondary participant needs an independent creator assignment'
    assert issue.code == 'secondary-participant' and 'created_by=null' in issue.expected
    assert 'kind=static' in issue.observed and "role='source'" in issue.observed


def test_player_link_reports_an_object_with_no_selection():
    lines = [SWORDS['oracle_text']]
    assert not compile_card(spell(), lines, SWORDS, 0).gaps
    bad = compile_card(spell(recipient='self'), lines, SWORDS, 0)
    (issue,) = [d for d in bad.diagnostics if d.pointer == '/abilities/0/effects/1']
    assert issue.reason == 'Effect 2: No selection witness for referenced object'
    assert issue.code == 'selection-witness' and 'selected' in issue.expected
    assert "from='self'" in issue.observed and 'controller-before-move' in issue.observed
