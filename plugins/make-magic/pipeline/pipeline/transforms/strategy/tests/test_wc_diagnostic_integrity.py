"""Resolve findings against the submitted document, including the local source of a token."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Capture
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    HASTE,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    live_reply,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_tokens import TEXT, USE
from pipeline.transforms.strategy.tests.test_grouped_diagnostics import HEADER, PRICE
from pipeline.transforms.strategy.tests.test_wc_admission import OK, report


def after(name):
    return dict(DRAW, after=[ref(name, 'action')])


def source(lines):
    return {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}


def test_grouped_failures_point_to_each_submitted_reference_and_keep_the_price():
    lines = ['Draw a card.', HEADER, 'Draw a card, then draw a card.', 'Draw a card.']

    def read(name):
        doc = packet(
            dict(SPELL, effects=[dict(DRAW, result_id='outside')]),
            dict(SPELL, line=3, effects=[dict(DRAW, result_id='local'), after(name)]),
            dict(SPELL, line=4, effects=[after(name)], additional=dict(PRICE, line=2)),
        )
        return compile_card(doc, lines, source(lines), 0)

    good = read('local')
    assert not good.gaps and not good.diagnostics
    _, price, supplier, first, second = good.abilities
    assert first.after == second.after == (supplier.branch,)
    assert first.payment_id == second.payment_id == supplier.payment_id == price.payment_id
    assert price.payment_id is not None

    crossed = read('outside')
    assert crossed.gaps == {3, 4}
    outside, kept_price, kept_supplier = crossed.abilities
    assert outside == good.abilities[0]
    assert kept_price.output == price.output and kept_price.cost == price.cost
    assert kept_supplier.printed_result == supplier.printed_result
    assert kept_supplier.payment_id == kept_price.payment_id == price.payment_id
    assert [(d.line, d.code, d.pointer) for d in crossed.diagnostics] == [
        (3, 'after-scope', '/abilities/1/effects/1/after/0/from'),
        (4, 'after-scope', '/abilities/2/effects/0/after/0/from'),
    ]
    assert all(d.expected and 'outside' in d.observed for d in crossed.diagnostics)
    assert [d.code for d in read('missing').diagnostics] == ['reference-unavailable', 'reference-unavailable']
    assert read('local') == good


def holder(*effects, quoted=True):
    """The maker is on line three. Its second activation has a separate local citation."""
    commands = [TEXT, '{T}: Draw a card, then draw a card.']
    token = dict(SPIRIT, lines=commands, abilities=[USE, dict(USE, line=2, effects=list(effects))])
    doc = packet(
        dict(SPELL, effects=[DRAW]),
        dict(SPELL, line=2, effects=[DRAW]),
        dict(SPELL, line=3, effects=[MAKE, HASTE]),
        tokens=[{'definition': 'unused', 'token': SPIRIT}, {'definition': 'spirit', 'token': token}],
    )
    quote = ' and '.join(f'"{line}"' for line in commands) if quoted else '"Flying."'
    lines = ['Draw a card.', 'Draw a card.', f'Create two 1/1 colorless Spirit creature tokens with {quote}']
    return doc, source(lines)


def compile_holder(*effects, quoted=True):
    doc, data = holder(*effects, quoted=quoted)
    return compile_card(doc, data['lines'], data, 0)


@pytest.mark.parametrize('quoted', [True, False])
def test_equal_local_failures_keep_both_pointers_without_becoming_card_gaps(quoted):
    named = dict(DRAW, result_id='local')
    good = compile_holder(named, after('local'))
    assert not good.gaps and not good.diagnostics
    assert good.abilities[2].token_card and good.abilities[2].token_card.has_actions

    bad = compile_holder(named, named, quoted=quoted)
    assert bad.gaps == {3} and bad.abilities[:2] == good.abilities[:2]
    children = [d for d in bad.diagnostics if d.code == 'duplicate-result']
    assert [(d.line, d.pointer) for d in children] == [
        (2, '/tokens/1/token/abilities/1/effects/0'),
        (2, '/tokens/1/token/abilities/1/effects/1'),
    ]
    assert all(d.source == 'compiler' and 'local' in d.observed and d.expected for d in children)
    outer = [(d.code, d.pointer) for d in bad.diagnostics if d.line == 3]
    if quoted:
        assert outer == [('token-ability', '/tokens/1/token/abilities')]
        assert bad.abilities[2].token_card and not bad.abilities[2].token_card.has_actions
    else:
        assert outer == [
            ('token-definition', '/abilities/2/effects/0'),
            ('reference-unavailable', '/abilities/2/effects/1'),
        ]
        assert bad.abilities == good.abilities[:2]
    assert compile_holder(named, after('local')) == good


def test_omission_and_independent_holder_failure_survive_intake_once(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    doc, data = holder(after('missing'), dict(RESULT, unavailable='Not supported.'))
    wire = json.loads(live_reply(doc))
    result = report(replace(OK, raw=json.dumps(wire).encode()), data)
    assert result.status == 'compiler' and result.gaps == (3,)
    assert [(d.source, d.code, d.line, d.pointer) for d in result.diagnostics] == [
        ('compiler', 'reference-unavailable', 2, '/tokens/1/token/abilities/1/effects/0'),
        ('author', 'declared-unavailable', 2, '/tokens/1/token/abilities/1/effects/1'),
        ('compiler', 'token-ability', 3, '/tokens/1/token/abilities'),
    ]
    assert 'Not supported.' not in result.model_dump_json()
    wire['tokens'][1]['token']['abilities'][1]['effects'][0]['extra'] = True
    invalid = report(replace(OK, raw=json.dumps(wire).encode()), data)
    assert invalid.status == 'schema-invalid' and invalid.gaps is None and not invalid.retained
    assert invalid.consumer_ns is None


def test_equal_payment_errors_remain_distinct_and_do_not_release_paid_results():
    from pipeline.transforms.strategy.tests.test_contingent_payments import PAID, TEXT, fee, scheduled

    def read(*prices):
        doc = scheduled(DRAW, PAID, dict(PAID, payment='other'), payments=list(prices))
        return compile_card(doc, [TEXT], source([TEXT]), 0)

    disputed = read(fee(id='other'), fee())
    assert disputed.gaps == {1}
    assert [d.pointer for d in disputed.diagnostics] == ['/abilities/0/payments/1', '/abilities/0/payments/0']
    assert [(e.result_index, e.payment_id) for e in disputed.abilities] == [(0, None)]

    partial = read(fee())
    (issue,) = partial.diagnostics
    assert (issue.code, issue.pointer) == ('payment-scope', '/abilities/0/effects/2/payment')
    draw, payment, gain = partial.abilities
    assert draw.payment_id is None and payment.payment_id == gain.payment_id
    assert gain.payment_id is not None and gain.result_index == 1


def test_local_citation_rejection_keeps_both_submitted_lines_and_blocks_the_maker():
    doc, data = holder(DRAW, DRAW)
    actions = doc.tokens[1].token.abilities
    actions[:] = [action.model_copy(update={'line': n}) for action, n in zip(actions, [5, 4], strict=True)]
    bad = compile_card(doc, data['lines'], data, 0)
    assert bad.gaps == {3} and [edge.line for edge in bad.abilities] == [1, 2]
    assert [(d.code, d.line, d.pointer) for d in bad.diagnostics] == [
        ('token-citation', 5, '/tokens/1/token/abilities/0/line'),
        ('token-citation', 4, '/tokens/1/token/abilities/1/line'),
        ('token-definition', 3, '/abilities/2/effects/0'),
        ('reference-unavailable', 3, '/abilities/2/effects/1'),
    ]


def test_uncovered_token_line_points_to_its_source_without_blame_on_another_activation():
    doc, data = holder(DRAW, DRAW)
    doc.tokens[1].token.abilities.pop()
    bad = compile_card(doc, data['lines'], data, 0)
    assert bad.gaps == {3}
    local, maker = bad.diagnostics
    assert (local.code, local.line, local.pointer) == ('uncovered-line', 2, '/tokens/1/token/lines/1')
    assert (maker.code, maker.line) == ('token-ability', 3)


def test_equal_trigger_failures_keep_the_supported_alternative_and_its_supplier():
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
    from pipeline.transforms.strategy.tests.test_trigger_links import RELIC, activation, reaction

    data = card_input(RELIC)
    bad = trigger('card-exiled')
    action: dict = reaction()
    action['triggers'][:0] = [bad, bad]
    result = compile_card(packet(activation(), action), data['lines'], data, 0)
    assert result.gaps == {1}
    assert [(d.code, d.pointer) for d in result.diagnostics] == [
        ('reflexive-result', '/abilities/1/triggers/0'),
        ('reflexive-result', '/abilities/1/triggers/1'),
    ]
    assert all('same_as' in d.expected and 'gone' in d.observed for d in result.diagnostics)
    _, exile, _, counter = result.abilities
    assert counter.trigger_from == (exile.branch,)
    action['triggers'].pop()
    blocked = compile_card(packet(activation(), action), data['lines'], data, 0)
    assert [e.output.event for e in blocked.abilities if e.output] == ['became-tapped', 'card-exiled']


@pytest.mark.parametrize('fault', ['spell', 'capture', 'both'])
def test_illegal_token_shape_does_not_hide_an_independent_missing_reference(fault):
    doc, data = holder(DRAW, after('missing'))
    token = doc.tokens[1].token
    if fault in ('spell', 'both'):
        token.abilities[0] = packet(dict(SPELL, effects=[DRAW])).abilities[0]
    if fault in ('capture', 'both'):
        token.captures.append(Capture.model_validate({'id': 'external', 'binding': ref('other')}))
    report = compile_card(doc, data['lines'], data, 0)
    assert report.gaps == {3}
    assert [edge.line for edge in report.abilities] == [1, 2]
    issues = {(d.code, d.pointer) for d in report.diagnostics}
    assert ('reference-unavailable', '/tokens/1/token/abilities/1/effects/1') in issues
    assert ('token-definition', '/abilities/2/effects/0') in issues
    if fault in ('spell', 'both'):
        assert ('token-spell', '/tokens/1/token/abilities/0/kind') in issues
    if fault in ('capture', 'both'):
        assert ('token-capture', '/tokens/1/token/captures/0') in issues
    assert not compile_holder(DRAW, DRAW).diagnostics


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('other', ['spell', 'missing', 'both'])
def test_bad_local_line_preserves_independent_child_diagnostics(monkeypatch, reverse, other):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    doc, data = holder(DRAW, DRAW)
    actions = doc.tokens[1].token.abilities
    if reverse:
        actions.reverse()
    first, second = (1, 0) if reverse else (0, 1)
    original = actions.copy()

    def read():
        return report(replace(OK, raw=live_reply(doc).encode()), data)

    good = read()
    assert good.status == 'admitted' and not good.gaps and not good.diagnostics
    prefix = '/tokens/1/token/abilities'
    expected = [
        ('token-definition', 3, '/abilities/2/effects/0'),
        ('reference-unavailable', 3, '/abilities/2/effects/1'),
    ]
    if other in ('spell', 'both'):
        actions[first] = packet(dict(SPELL, effects=[DRAW])).abilities[0]
    if other in ('missing', 'both'):
        actions[second] = packet(dict(USE, line=2, effects=[DRAW, after('missing')])).abilities[0]
        expected.append(('reference-unavailable', 2, f'{prefix}/{second}/effects/1'))
    invalid = second if other == 'spell' else first
    actions[invalid] = actions[invalid].model_copy(update={'line': 5})
    expected.append(('token-citation', 5, f'{prefix}/{invalid}/line'))
    if other in ('spell', 'both'):
        expected.append(('token-spell', actions[first].line, f'{prefix}/{first}/kind'))

    bad = read()
    assert bad.status == 'compiler' and bad.gaps == (3,)
    assert [edge.line for edge in bad.retained] == [1, 2]
    assert bad.retained == good.retained[:2]
    assert sorted((d.code, d.line, d.pointer) for d in bad.diagnostics) == sorted(expected)
    actions[:] = original
    restored = read()
    assert restored.status == 'admitted' and restored.retained == good.retained and not restored.diagnostics


@pytest.mark.parametrize('invalid', ['issuer', 'recipient'])
def test_uncited_actions_cannot_supply_or_receive_a_local_grant(invalid):
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION

    grant = dict(
        HASTE,
        subject=ref('self', via='equipped'),
        granted_keyword=None,
        granted_ability='produce',
        until='while-source-applies',
    )
    issuer = dict(ACTION, kind='static', modifies=None, effects=[grant])
    use = dict(USE, line=2, id='produce', effects=[DRAW, after('missing')])
    doc, data = holder(DRAW, DRAW)
    actions = doc.tokens[1].token.abilities
    actions[:] = packet(issuer, use).abilities
    index = 0 if invalid == 'issuer' else 1
    actions[index] = actions[index].model_copy(update={'line': 5})
    bad = compile_card(doc, data['lines'], data, 0)
    assert bad.gaps == {3} and [edge.line for edge in bad.abilities] == [1, 2]
    local = [(d.code, d.pointer) for d in bad.diagnostics if d.pointer and d.pointer.startswith('/tokens/')]
    assert ('token-citation', f'/tokens/1/token/abilities/{index}/line') in local
    if invalid == 'issuer':
        assert ('reference-unavailable', '/tokens/1/token/abilities/1/effects/1') in local
    else:
        assert ('activation-header', '/tokens/1/token/abilities/0') in local


def test_forbidden_spell_does_not_hide_an_unrelated_uncovered_line():
    doc, data = holder(DRAW, DRAW)
    doc.tokens[1].token.abilities[:] = packet(dict(SPELL, effects=[DRAW])).abilities
    bad = compile_card(doc, data['lines'], data, 0)
    assert bad.gaps == {3} and [edge.line for edge in bad.abilities] == [1, 2]
    assert [(d.code, d.pointer) for d in bad.diagnostics if d.pointer and d.pointer.startswith('/tokens/')] == [
        ('token-spell', '/tokens/1/token/abilities/0/kind'),
        ('uncovered-line', '/tokens/1/token/lines/1'),
    ]
