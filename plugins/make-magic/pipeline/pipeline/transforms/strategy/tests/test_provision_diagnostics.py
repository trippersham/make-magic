"""A rejected declaration keeps its reason and identifies the conflicting wire operands."""

import pytest

from pipeline.transforms.strategy import provision_auras as auras
from pipeline.transforms.strategy.ability_events import GrantResult, ProvisionResult
from pipeline.transforms.strategy.ability_inheritance import admit_grant, check_grant
from pipeline.transforms.strategy.ability_lowering import requirements
from pipeline.transforms.strategy.ability_provisions import admit
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    HASTE,
    OBJ,
    RESULT,
    TRIGGER,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_inherited_activations import DONORS, RECIPIENTS, relic
from pipeline.transforms.strategy.tests.test_provision_foundry import setup


def admit_provision(owner):
    result = owner.effects[1]
    assert isinstance(result, ProvisionResult)
    return admit(owner, 1, [result.provision.clause], {})


def test_cleanup_distinguishes_actual_cast_from_permission():
    clause = "If you cast it any time a sorcery couldn't have been cast, sacrifice it at the next cleanup step."
    rule = {
        'kind': 'aura-off-timing-cleanup',
        'clause': clause,
        'sacrifice': ref('loss', 'action'),
        'baseline': 'sorcery',
        'schedule': 'next-cleanup',
        'identifies': 'permanent-that-spell-became',
    }
    action = dict(
        TRIGGER,
        triggers=[{'step': 'cleanup', 'player': 'either'}],
        source_clause=clause,
        effects=[
            dict(RESULT, event='permanent-sacrificed', subject=ref('self'), result_id='loss'),
            dict(RESULT, provision=rule),
        ],
    )
    text = 'You may cast this spell as though it had flash. ' + clause
    assert auras.cleanup_clause(packet(action).abilities[0], text) == clause
    linked = packet(dict(action, created_by=ref('permission', 'action'))).abilities[0]
    with pytest.raises(RuleViolation) as exc:
        auras.cleanup_clause(linked, text)
    assert str(exc.value) == 'Cleanup depends on actual casting, not a permission action'
    assert exc.value.code == 'cleanup-cast-dependency'
    assert 'created_by=null' in exc.value.expected
    assert 'created_by={"from":"permission","role":"action"' in exc.value.observed


@pytest.mark.parametrize('role', [None, 'subject', 'action', 'source'])
def test_receipt_is_distinct_from_the_after_action(role, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    _, bound, *_ = setup()
    data = bound.declaration.model_dump()
    data['effects'][1]['provision']['mana']['role'] = role
    owner = packet(data).abilities[0]
    if role in (None, 'subject'):
        admit_provision(owner)
        return
    with pytest.raises(RuleViolation) as exc:
        admit_provision(owner)
    assert str(exc.value) == 'The mana receipt must identify one direct result'
    assert exc.value.code == 'mana-receipt-reference'
    assert 'provision.mana.role=null or subject' in exc.value.expected
    assert 'after[0].role=action' in exc.value.expected
    assert f'"from":"blue","role":"{role}"' in exc.value.observed


def test_paid_spell_reports_unsupported_controller(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    _, bound, *_ = setup()
    data = bound.declaration.model_dump()
    data['effects'][1]['provision']['spell']['controller'] = 'either'
    owner = packet(data).abilities[0]
    with pytest.raises(RuleViolation) as exc:
        admit_provision(owner)
    assert str(exc.value) == 'The paid spell needs its caster and stack snapshot without unsupported guards'
    assert exc.value.code == 'paid-spell-snapshot'
    assert 'provision.spell.guards=[]' in exc.value.expected
    assert 'controller=either' in exc.value.observed


def test_price_cites_the_grant_without_an_action_role():
    grant = dict(HASTE, result_id='grant', granted_keyword='blitz', subject=ref('spell'), until=None)
    rule = {'kind': 'granted-keyword-price', 'clause': 'equal to its mana cost', 'basis': 'spell-mana-cost'}
    for role in (None, 'action'):
        price = dict(RESULT, provision=dict(rule, grant=ref('grant', role)))
        owner = packet(dict(ACTION, kind='static', modifies=None, effects=[grant, price])).abilities[0]
        if role is None:
            admit_provision(owner)
            continue
        with pytest.raises(RuleViolation) as exc:
            admit_provision(owner)
        assert str(exc.value) == 'Starting price must reference its granted keyword result'
        assert exc.value.code == 'granted-price-reference'
        assert 'provision.grant.role=null' in exc.value.expected
        assert 'granted_keyword=blitz' in exc.value.expected
        assert '"from":"grant","role":"action"' in exc.value.observed


def test_shared_name_requires_an_object_selector_on_the_referenced_result():
    rule = {
        'kind': 'shared-name',
        'clause': 'same name',
        'result': 'goaded',
        'relative_to': ref('self'),
        'exclude_self': True,
    }
    result = dict(RESULT, event='creature-goaded', result_id='goaded', subject=ref('others'))
    owner = packet(
        dict(ACTION, kind='static', modifies=None, effects=[result, dict(RESULT, provision=rule)])
    ).abilities[0]
    with pytest.raises(RuleViolation) as exc:
        admit_provision(owner)
    assert str(exc.value) == 'Shared names must narrow an existing object result'
    assert exc.value.code == 'shared-name-object'
    assert 'subject.kind=object' in exc.value.expected
    assert 'provision.result=goaded' in exc.value.observed
    assert 'subject={"from":"others"' in exc.value.observed


def test_inherited_grant_cannot_use_the_exiled_result_as_its_source():
    _, doc = relic(source='exiled')
    owner = doc.abilities[0]
    effect = owner.effects[0]
    assert isinstance(effect, GrantResult)
    with pytest.raises(RuleViolation) as exc:
        admit_grant(owner, effect, {})
    assert str(exc.value) == 'Require a continuous grant of linked activated abilities'
    assert exc.value.code == 'inherited-grant-source'
    assert 'inherit.source.from=self' in exc.value.expected
    assert 'inherit.source={"from":"exiled"' in exc.value.observed


@pytest.mark.parametrize(
    ('change', 'observed'),
    [
        ({'requires': []}, 'requires=[]'),
        ({'eligible': {'token': True}}, '"token":true'),
        ({'subject': ref('recipients')}, 'subject={"from":"recipients"'),
        ({'subject': dict(OBJ, zone='battlefield', controller='opponent')}, '"controller":"opponent"'),
    ],
)
def test_inherited_grant_distinguishes_donor_and_counter_holder(change, observed):
    _, doc = relic()
    data = doc.abilities[0].model_dump()
    if 'eligible' in change:
        data['effects'][0]['inherit']['eligible'].update(change['eligible'])
    else:
        data['effects'][0].update(change)
    owner = packet(data).abilities[0]
    effect = owner.effects[0]
    assert isinstance(effect, GrantResult)
    with pytest.raises(RuleViolation) as exc:
        admit_grant(owner, effect, {})
    assert str(exc.value) == 'Require an exiled card and a counter on the recipient'
    assert exc.value.code == 'inherited-grant-recipient'
    assert 'inherit.eligible.zone=exile' in exc.value.expected
    assert 'subject.controller=you' in exc.value.expected
    assert 'requires[0].window=on-holder' in exc.value.expected
    assert observed in exc.value.observed


def test_counter_clause_must_cover_the_recipient_and_its_condition():
    card, doc = relic()
    data = doc.abilities[0].model_dump()
    text = card['oracle_text'].splitlines()[0].casefold()
    for clause in (RECIPIENTS, 'with +1/+1 counters on them'):
        grant = data['effects'][0]
        grant['requires'][0]['clause'] = clause
        grant['conditions'] = [clause, DONORS]
        owner = packet(data).abilities[0]
        effect = owner.effects[0]
        assert isinstance(effect, GrantResult)
        lowered = admit_grant(owner, effect, requirements(effect))
        if clause == RECIPIENTS:
            check_grant(lowered, text, card)
            continue
        with pytest.raises(RuleViolation) as exc:
            check_grant(lowered, text, card)
        assert str(exc.value) == 'The recipient condition must qualify this grant'
        assert exc.value.code == 'inherited-grant-condition'
        assert 'requires[0].clause' in exc.value.expected
        assert 'complete recipient=False' in exc.value.observed
