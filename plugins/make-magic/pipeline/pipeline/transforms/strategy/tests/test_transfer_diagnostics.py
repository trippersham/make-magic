"""Retain the rejected operands and verify the accepted sibling on independent declarations."""

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_provisions import timing
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_population_quantities import SIZE, slot
from pipeline.transforms.strategy.tests.test_prior_selection import DAMAGE, destroy
from pipeline.transforms.strategy.tests.test_provision_characteristics import rule
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


def report(text, action, **kwargs):
    item = card_input(card('Fixture', 'Sorcery' if action['kind'] == 'spell' else 'Creature', text))
    return compile_card(packet(action, **kwargs), item['lines'], item, 0)


def issue(result, code, reason, pointer='/abilities/0/effects/0'):
    assert 1 in result.gaps
    (error,) = [d for d in result.diagnostics if d.source == 'compiler' and d.line == 1]
    assert error.reason == reason and error.pointer == pointer
    assert error.code == code
    assert error.expected and error.observed
    return error


def test_characteristic_source_duration_on_spell():
    text = 'Target creature has base power and toughness 2/2 until end of turn.'

    def change(duration):
        value = rule(duration=duration, subject=ref('chosen'), clause=text)
        effect = dict(RESULT, provision=value.model_dump(by_alias=True))
        return report(text, dict(SPELL, targets=[named(targeting=True)], effects=[effect]))

    assert not change('end-of-turn').gaps
    bad = change('while-source-on-battlefield')
    error = issue(
        bad, 'characteristic-duration', 'Effect 1: A source-qualified continuous change requires a static ability'
    )
    assert 'static' in error.expected and 'spell' in error.observed and 'while-source-on-battlefield' in error.observed
    assert [e.output.event for e in bad.abilities if e.output] == ['became-target']


def test_timing_grant_checks_turn_even_on_nonstatic_action():
    text = 'You may cast spells this turn as though they had flash.'
    effect = timing(text)
    assert not report(text, dict(SPELL, effects=[effect])).gaps
    effect['provision']['until'] = 'while-source-applies'
    bad = report(text, dict(SPELL, effects=[effect]))
    error = issue(bad, 'timing-grant', 'Effect 1: A resolved timing grant needs an action and turn duration')
    assert 'end-of-turn' in error.expected and 'while-source-applies' in error.observed
    assert 'spells-you-cast' in error.observed and "kind='spell'" in error.observed


def create(effect, targets=()):
    text = 'Create a Spirit token for each Elf you control.' if targets else 'Create two Spirit tokens.'
    return report(
        text, dict(SPELL, targets=list(targets), effects=[effect]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]
    )


@pytest.mark.parametrize(
    'patch,detail',
    [({'rule': 'gold'}, "rule='gold'"), ({'definition': None}, 'definition=None'), ({'subject': ref('self')}, 'self')],
)
def test_token_definition_and_created_object_are_separate_requirements(patch, detail):
    assert not create(MAKE).gaps
    error = issue(
        create(MAKE | patch), 'token-creation', 'Effect 1: Identify one token rule or definition and its created object'
    )
    assert 'exactly one' in error.expected and 'subject' in error.expected and detail in error.observed


@pytest.mark.parametrize(
    'patch,detail',
    [
        ({'id': 'other'}, 'other'),
        ({'count': {'kind': 'exact', 'amount': 1}}, 'exact'),
        ({'eligible': dict(slot()['eligible'], controller='opponent')}, 'opponent'),
    ],
)
def test_population_reports_the_named_collection_and_its_restrictions(patch, detail):
    effect = dict(MAKE, quantity=SIZE)
    assert not create(effect, [slot()]).gaps
    error = issue(
        create(effect, [slot() | patch]),
        'population-collection',
        'Effect 1: A population needs an exhaustive controlled battlefield collection',
    )
    assert 'each' in error.expected and 'you' in error.expected
    assert 'team' in error.observed and detail in error.observed


def test_dealer_needs_its_own_object_snapshot():
    def strike(snapshot):
        source = named(
            'dealing', targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:creature', snapshot=snapshot)
        )
        hit = dict(RESULT, event='damage-dealt', source=ref('dealing'), recipient=ref('you'), amount=2)
        return report('Target creature deals 2 damage to you.', dict(SPELL, targets=[source], effects=[hit]))

    assert not strike('objects').gaps
    error = issue(strike('resolution'), 'dealer-restriction', 'Effect 1: Unsupported restriction on the dealer role')
    assert 'objects' in error.expected and 'resolution' in error.observed and 'dealing' in error.observed


def test_alternatives_distinguish_missing_receipts_from_different_outputs():
    def untap(fragment, targeting=True):
        targets = [
            named(k, targeting=targeting, eligible=dict(OBJ, zone='battlefield', fragment=f))
            for k, f in [('left', 't:creature'), ('right', fragment)]
        ]
        effect = dict(RESULT, event='untap', subject=ref(['left', 'right']))
        return report('Untap two target creatures.', dict(SPELL, targets=targets, effects=[effect]))

    assert not untap('t:creature').gaps
    reason = 'Effect 1: Alternatives need compatible output roles and a receipt each'
    mismatch = issue(untap('t:land'), 'alternative-outputs', reason)
    assert 'receipt' in mismatch.expected and 't:creature' in mismatch.observed and 't:land' in mismatch.observed
    absent = issue(untap('t:creature', False), 'alternative-outputs', reason)
    assert 'receipts=[None, None]' in absent.observed and 'left' in absent.observed


def test_player_guard_reports_snapshot_and_trigger():
    def listen(snapshot):
        condition = guard(snapshot, 'event.attack_target == event.trigger_destination')
        group = named(
            'rivals', count={'kind': 'each'}, eligible={'kind': 'player', 'player': 'opponent', 'guards': [condition]}
        )
        start = trigger('player-is-attacked', subject='player', actor='either')
        action = dict(
            TRIGGER, triggers=[start], targets=[group], effects=[dict(DRAW, subject=ref('rivals'))], moves_library=True
        )
        return report('Whenever a player is attacked, each opponent attacking that player draws a card.', action)

    assert not listen('resolution').gaps
    error = issue(listen('objects'), 'guarded-player-selection', 'Unsupported player selection guards', '/abilities/0')
    assert 'resolution' in error.expected and 'objects' in error.observed and 'player-is-attacked' in error.observed


def test_partial_header_requires_the_actual_alternative():
    def listen(missing):
        modes = {
            'minimum': 1,
            'maximum': 1,
            'repeatable': False,
            'options': [{'id': 'draw', 'line': 2, 'cost': None}],
        }
        action = dict(
            TRIGGER,
            triggers=[trigger('creature-attacks', subject='self')],
            choices=modes,
            missing_trigger=missing,
            effects=[dict(DRAW, line=2, mode='draw')],
        )
        return report(
            'Whenever this creature attacks or dies, choose one —\n• Draw a card.',
            action,
            unsupported=[{'line': 1, 'reason': 'alternative unknown'}],
        )

    assert [d.source for d in listen('dies').diagnostics] == ['author']
    error = issue(
        listen('untaps'),
        'missing-trigger-scope',
        'A missing trigger must cite a separate alternative on a partial modal header',
        '/abilities/0',
    )
    assert 'missing_trigger' in error.expected and 'alternative matches=False' in error.observed


def test_prior_event_reports_actual_and_required_controller():
    text = f'Destroy target creature {DAMAGE}.\nDraw a card.'
    action = destroy()
    assert not report(text, action).gaps
    action['targets'][0]['controller'] = 'you'
    bad = report(text, action)
    error = issue(bad, 'prior-selection', 'The prior Event must qualify the selected object')
    assert 'either' in error.expected and 'you' in error.observed and 'body' in error.observed
    assert any(e.line == 2 and e.output and e.output.event == 'draw-a-card' for e in bad.abilities)


def test_quote_does_not_echo_the_source_or_accept_a_substring():
    clause = 'Whenever this creature attacks, draw a card.'
    text = f'Equipped creature has "{clause}"'
    action = dict(TRIGGER, triggers=[trigger('creature-attacks', subject='self')], source_clause=clause, effects=[DRAW])
    assert not report(text, action).gaps
    bad = report(text, dict(action, source_clause=clause[:-1]))
    error = issue(bad, 'quoted-ability', 'Cite the complete quoted ability', '/abilities/0')
    assert 'source_clause' in error.expected and 'quoted=False' in error.observed
    assert 'triggered' in error.observed and 'Whenever' not in error.observed


def test_optional_choice_must_name_an_earlier_offer():
    from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER, SHARED, TEXT

    assert not report(TEXT, dict(SPELL, effects=[DRAW_OFFER, SHARED])).gaps
    missing = report(TEXT, dict(SPELL, effects=[SHARED]))
    detail = issue(missing, 'optional-supplier', 'Effect 1: Missing earlier optional result')
    assert 'offer' in detail.observed and 'available=[]' in detail.observed


def test_a_player_target_needs_its_own_printed_evidence():
    from pipeline.transforms.strategy.tests.test_ability_compiler import SLOT

    rival = dict(SLOT, id='rival', kind='player', player='opponent', guards=[])
    action = dict(SPELL, targets=[rival], effects=[DRAW])
    assert not report('Target opponent draws a card.', action).gaps
    missing = report('Tap target land. Draw a card.', action)
    detail = issue(missing, 'player-target-citation', 'Effect 1: Cite the player target of this action')
    assert 'opponent' in detail.observed and 'target land' in detail.observed


def test_pregame_rule_reports_the_owning_ability_kind():
    from pipeline.transforms.strategy.tests.test_provision_windows import pregame_doc

    pregame = pregame_doc()
    missing = report(pregame['clause'], dict(SPELL, effects=[dict(RESULT, provision=pregame)]))
    detail = issue(missing, 'pregame-owner', 'Effect 1: Pregame window requires an ordinary static declaration')
    assert 'static' in detail.expected and 'spell' in detail.observed


def test_property_diagnostic_reports_the_unsupported_operand():
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION

    prop = dict(RESULT, property='double-damage', result_id='extra')
    missing = report('Double damage.', dict(ACTION, kind='static', modifies=None, effects=[prop]))
    detail = issue(missing, 'property-restriction', 'Effect 1: Unsupported property restriction')
    assert 'extra' in detail.observed and 'result_id' in detail.expected
