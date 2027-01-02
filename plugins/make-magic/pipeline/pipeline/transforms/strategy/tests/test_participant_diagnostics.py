"""Exercise compiler predicates on public examples and retain their accepted counterparts."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import TriggeredAbility
from pipeline.transforms.strategy.ability_events import RequiredEvent
from pipeline.transforms.strategy.ability_participants import ObjectRef
from pipeline.transforms.strategy.ability_proof import check_requirements
from pipeline.transforms.strategy.ability_resolution import Scope, qualified_trigger
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.contingent_payments import verify_link
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_contingent_payments import GAIN, PAID, TEXT, fee, scheduled
from pipeline.transforms.strategy.tests.test_holder_evidence import CLAUSE, source
from pipeline.transforms.strategy.tests.test_prior_selection import MILLED, restore
from pipeline.transforms.strategy.tests.test_trigger_links import SUPPLY, resolve
from pipeline.transforms.strategy.trigger_links import resolve_trigger


def test_reference_names_and_roles_come_from_admitted_supplies():
    scope = Scope({'gone': [SUPPLY], 'empty': [], 'hit': [replace(SUPPLY, role='recipient')]})
    assert scope.resolve(ObjectRef.model_validate(ref('hit', 'recipient')), {'object'}) == scope.names['hit']
    with pytest.raises(RuleViolation) as missing:
        scope.resolve(ObjectRef.model_validate(ref(['gone', 'lost'])), {'object'})
    assert str(missing.value) == 'Unavailable earlier reference lost'
    assert missing.value.code == 'reference-unavailable'
    assert 'from' in missing.value.expected and "from='lost'" in missing.value.observed
    assert "['gone']" in missing.value.observed
    with pytest.raises(RuleViolation) as wrong:
        scope.resolve(ObjectRef.model_validate(ref('hit')), {'object'})
    assert wrong.value.code == 'reference-role'
    assert "role='subject'" in wrong.value.observed and 'recipient' in wrong.value.observed


def attached(event, subject):
    entry = dict(trigger(event, subject=subject), same_as=ref('self', via='enchanted'))
    action = packet(dict(TRIGGER, triggers=[entry], effects=[DRAW])).abilities[0]
    assert isinstance(action, TriggeredAbility)
    return action


def test_attachment_needs_an_object_and_its_own_witness():
    player = attached('player-is-attacked', 'player')
    with pytest.raises(RuleViolation) as error:
        qualified_trigger(player.triggers[0], player)
    assert error.value.code == 'attachment-participant'
    assert 'match.subject' in error.value.expected and 'any' in error.value.expected
    assert "match.subject='player'" in error.value.observed and 'enchanted' in error.value.observed

    action = attached('creature-attacks', 'any')
    entry = action.triggers[0]
    doc = packet(action)
    port = qualified_trigger(entry, action)
    assert port and resolve_trigger(entry, 0, doc, {}, {}, port=port) == ()
    with pytest.raises(RuleViolation) as witness:
        resolve_trigger(entry, 0, doc, {}, {}, port=port.model_copy(update={'guards': []}))
    assert witness.value.code == 'attachment-witness'
    assert (
        'event.attached_to == event.object' in witness.value.expected and 'attached_to=None' in witness.value.observed
    )


def test_reflexive_trigger_names_the_creating_action_and_result_separately():
    assert resolve() == ('exile',)
    with pytest.raises(RuleViolation) as error:
        resolve(triggers=[trigger('card-exiled')])
    assert error.value.code == 'reflexive-result'
    assert 'same_as.from' in error.value.expected and 'result_id' in error.value.expected
    assert "created_by.from='move'" in error.value.observed and 'same_as=None' in error.value.observed
    assert 'gone' in error.value.observed and 'card-exiled' in error.value.observed
    with pytest.raises(RuleViolation) as mismatch:
        resolve(created_by=ref('other_action'))
    assert mismatch.value.code == 'reflexive-creator'
    assert 'other_action' in mismatch.value.observed and 'move' in mismatch.value.observed


def test_static_counter_requirement_belongs_to_the_holder():
    requirement = source()[1].abilities[1].requires[0]
    assert isinstance(requirement, RequiredEvent)
    need = requirement.as_required()
    lines = [f'{CLAUSE}, creatures you control get +5/+5.']
    check_requirements(1, None, None, None, [], need, [], lines)
    effect = Effect(output=need.endpoint, requires=need)
    with pytest.raises(RuleViolation) as error:
        check_requirements(1, None, None, None, [], None, [effect], lines)
    assert error.value.code == 'holder-counter-condition'
    assert 'ability.requires' in error.value.expected and 'effect.requires' in error.value.observed
    assert 'quest' in error.value.observed and CLAUSE in error.value.observed


def test_target_prior_event_needs_an_unqualified_token_field():
    text, action = restore('creature')
    requirement = packet(action).abilities[0].requires[0]
    assert isinstance(requirement, RequiredEvent)
    need = requirement.as_required()
    check_requirements(1, None, 'activated', None, [MILLED], need, [], [text], direct_target=True)
    need = need.model_copy(update={'endpoint': need.endpoint.model_copy(update={'token': False})})
    with pytest.raises(RuleViolation) as error:
        check_requirements(1, None, 'activated', None, [MILLED], need, [], [text], direct_target=True)
    assert error.value.code == 'prior-event-condition'
    assert 'endpoint.token=null' in error.value.expected
    assert 'token=False' in error.value.observed and 'card-milled' in error.value.observed


@pytest.mark.parametrize('index,wrong', [(0, dict(DRAW, payment='fee')), (1, GAIN)])
def test_payment_scope_distinguishes_independent_and_dependent_effects(index, wrong):
    effects = [DRAW, PAID]
    verify_link(scheduled(*effects, payments=[fee()]).abilities[0], index, TEXT)
    effects[index] = wrong
    with pytest.raises(RuleViolation) as error:
        verify_link(scheduled(*effects, payments=[fee()]).abilities[0], index, TEXT)
    assert str(error.value) == 'Result conflicts with the printed payment scope'
    assert error.value.code == 'printed-payment-scope'
    assert f'effects[{index}].payment' in error.value.expected
    assert f'payment={wrong["payment"]!r}' in error.value.observed
    if index == 0:
        assert 'payment=null' in error.value.expected
    else:
        assert 'payments[].id' in error.value.expected and 'fee' in error.value.observed


def test_sacrifice_reference_explains_both_rejected_effects_without_releasing_the_draw():
    data = card_input(card('Offering', 'Sorcery', 'Sacrifice a creature. If you do, draw a card.'))

    def compile_offer(subject):
        price = dict(RESULT, event='permanent-sacrificed', subject=subject, result_id='paid')
        draw = dict(DRAW, after=[ref('paid')])
        return compile_card(packet(dict(SPELL, effects=[price, draw])), data['lines'], data, 0)

    obj = dict(OBJ, fragment='t:creature', controller='you', zone='battlefield')
    good = compile_offer(obj)
    assert not good.gaps and not good.diagnostics
    assert [e.output.event for e in good.abilities if e.output] == ['permanent-sacrificed', 'draw-a-card']
    bad = compile_offer(ref('body'))
    assert not bad.abilities and bad.gaps == {1}
    assert [d.pointer for d in bad.diagnostics] == ['/abilities/0/effects/0', '/abilities/0/effects/1']
    for diagnostic in bad.diagnostics:
        assert diagnostic.code == 'printed-payment-scope'
        assert 'subject.kind=object' in diagnostic.expected
        assert 'body' in diagnostic.observed and 'paid' in diagnostic.observed
