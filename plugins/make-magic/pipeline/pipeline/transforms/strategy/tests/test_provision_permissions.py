"""Behavioral controls for source-bound action permissions, independent of play."""

from dataclasses import replace
from typing import Literal

import pytest
from pydantic import TypeAdapter, ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import provision_permissions as pp
from pipeline.transforms.strategy.ability_provisions import bound as bind_provisions
from pipeline.transforms.strategy.event_evidence import Ability as Edge
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, ACTION, RESULT, trigger
from pipeline.transforms.strategy.token_rules import Cost


def binding(rule, kind='static', targets=()):
    fields: dict = dict(ACTION, effects=[dict(RESULT, provision=rule.model_dump(by_alias=True))], kind=kind)
    if kind == 'static':
        ability = ac.StaticAbility.model_validate(dict(fields, modifies=None))
    elif kind == 'activated':
        ability = ac.ActivatedAbility.model_validate(
            dict(
                fields,
                moves_library=False,
                targets=list(targets),
                cost=Cost(mana='{1}', tap=True, sacrifice_self=True).model_dump(),
                sacrifice_guards=[],
            )
        )
    elif kind == 'spell':
        ability = ac.SpellAbility.model_validate(dict(fields, targets=list(targets), additional=None))
    else:
        ability = ac.TriggeredAbility.model_validate(
            dict(
                fields,
                targets=list(targets),
                triggers=[trigger('creature-enters-battlefield', subject='self')],
                missing_trigger=None,
                created_by=None,
            )
        )
    pp.validate(rule, ability, 0, (rule.clause,))
    edge = Edge('Source', 0, 1, 'change', rule.clause, None, declaration=ability, result_index=0)
    return bind_provisions((edge,))[0]


def timing():
    return binding(
        pp.CastingAsFlash(
            kind='casting-as-flash',
            clause='You may cast spells this turn as though they had flash.',
            scope='spells-you-cast',
            until='end-of-turn',
        ),
        'activated',
    )


def facts(**changes):
    return replace(
        pp.PermissionFacts(
            0,
            'source-A',
            'p0',
            applies=True,
            resolved=True,
            result_eligible=True,
            current_turn='turn-1',
            effect_turn='turn-1',
            turn_player='p1',
            uninterrupted_control=True,
            opponents=('p0', 'p1'),
        ),
        **changes,
    )


def changed(**changes):
    return replace(facts(), **changes)


def proposed(kind: Literal['cast', 'activate', 'block', 'attack', 'play-land'] = 'cast', **changes):
    return replace(pp.ProposedAction(kind, 'p0', 'spell-A'), **changes)


def test_paid_timing_is_conditional_survives_source_loss_and_expires():
    bound = timing()
    assert pp.evaluate(bound, proposed(), changed(applies=False)).applies is True
    assert pp.evaluate(bound, proposed(), changed(resolved=False)).applies is False
    assert pp.evaluate(bound, proposed(), changed(resolved=None)).applies is None
    assert pp.evaluate(bound, proposed(), changed(current_turn='turn-2')).applies is False
    assert pp.evaluate(bound, proposed(), changed(effect_turn=None)).applies is None
    assert pp.evaluate(bound, proposed('play-land'), facts()).applies is False
    assert pp.evaluate(bound, replace(proposed(), actor='p1'), facts()).applies is False


def test_self_cast_timing_is_reusable_and_does_not_expand_other_spells():
    bound = binding(
        pp.CastingAsFlash(
            kind='casting-as-flash',
            clause='You may cast this spell as though it had flash.',
            scope='self',
            until='while-source-applies',
        )
    )
    assert pp.evaluate(bound, proposed(subject='source-A'), facts()).applies is True
    assert pp.evaluate(bound, proposed(), facts()).applies is False
    assert pp.evaluate(bound, proposed(subject=None), facts()).applies is None
    assert pp.evaluate(bound, proposed(subject='source-A'), changed(applies=False)).applies is False


def ban(kind='cast-prohibition'):
    data: dict = {'kind': kind, 'clause': 'During your turn, your opponents cannot act.', 'during': 'controller-turn'}
    if kind == 'activation-prohibition':
        data['source_types'] = ['artifact', 'creature', 'enchantment']
    return binding(TypeAdapter(pp.Rule).validate_python(data))


def test_same_cast_retains_timing_and_prohibition_as_independent_reasons():
    proposal = proposed()
    grant = pp.evaluate(timing(), proposal, facts())
    prohibit = pp.evaluate(ban(), proposal, changed(controller='p1'))
    assert grant.applies is prohibit.applies is True
    assert grant.effect == 'timing-permission' and prohibit.effect == 'prohibition'
    assert grant.bound.rule.kind == 'casting-as-flash'
    assert prohibit.bound.rule.kind == 'cast-prohibition'
    assert pp.evaluate(ban(), proposal, changed(controller='p1', turn_player=None)).applies is None
    assert pp.evaluate(ban(), proposal, facts()).applies is False
    assert pp.evaluate(ban(), proposal, changed(controller='p1', turn_player='p2')).applies is False


@pytest.mark.parametrize(
    ('types', 'zone', 'expected'),
    [
        (('land',), 'battlefield', False),
        (('artifact', 'land'), 'battlefield', True),
        (('creature',), 'battlefield', True),
        (('enchantment',), 'battlefield', True),
        (('artifact',), 'graveyard', False),
        (None, 'battlefield', None),
    ],
)
def test_activation_ban_covers_mana_abilities_and_only_restricted_permanents(types, zone, expected):
    action = proposed('activate', source_types=types, source_zone=zone, mana_ability=True)
    assert pp.evaluate(ban('activation-prohibition'), action, changed(controller='p1')).applies is expected
    assert pp.evaluate(ban('activation-prohibition'), proposed('attack'), changed(controller='p1')).applies is False


def test_any_color_only_pays_own_creature_activation_without_counter_dependency():
    bound = binding(
        pp.ActivationManaAnyColor(
            kind='activation-mana-any-color',
            clause='Spend mana as any color for creature activations.',
            source_types=['creature'],
        )
    )
    action = proposed('activate', source_types=('creature',), source_zone='battlefield', source_controller='p0')
    assert pp.evaluate(bound, action, facts()).applies is True
    assert pp.evaluate(bound, replace(action, kind='cast'), facts()).applies is False
    assert pp.evaluate(bound, replace(action, source_controller='p1'), facts()).applies is False
    assert pp.evaluate(bound, replace(action, source_types=('artifact',)), facts()).applies is False
    assert pp.evaluate(bound, replace(action, source_controller=None), facts()).applies is None


def blocker():
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    slot = named('chosen')
    from pipeline.transforms.strategy import ability_participants as p

    target = p.NamedParticipant.model_validate(slot)
    return binding(
        pp.BlockingProhibition(
            kind='blocking-prohibition',
            clause='Chosen creature cannot block while control is uninterrupted.',
            subject=p.DirectRef.model_validate({'from': 'chosen', 'role': None, 'via': None}),
            until='uninterrupted-control',
        ),
        'triggered',
        [target],
    )


def test_continuous_control_never_restarts_and_keeps_selected_identity():
    bound = blocker()
    action = proposed('block', subject='chosen-A')
    assert pp.evaluate(bound, action, facts(), assignments={'chosen': ('chosen-A',)}).applies is True
    assert (
        pp.evaluate(bound, action, changed(uninterrupted_control=False), assignments={'chosen': ('chosen-A',)}).applies
        is False
    )
    assert (
        pp.evaluate(bound, action, changed(uninterrupted_control=None), assignments={'chosen': ('chosen-A',)}).applies
        is None
    )
    assert pp.evaluate(bound, action, facts()).applies is None
    assert pp.evaluate(bound, action, facts(), assignments={'chosen': ()}).applies is False
    assert pp.evaluate(bound, action, facts(), assignments={'chosen': ('other',)}).applies is False
    assert (
        pp.evaluate(bound, replace(action, kind='attack'), facts(), assignments={'chosen': ('chosen-A',)}).applies
        is False
    )


def test_missing_identity_wrong_holder_or_forged_binding_cannot_supply_permission():
    bound = timing()
    assert pp.evaluate(bound, proposed(), changed(source=None)).applies is None
    with pytest.raises(ValueError, match='source position'):
        pp.evaluate(bound, proposed(), changed(position=9))
    with pytest.raises(ValueError, match='owning effect'):
        pp.evaluate(replace(bound, rule=ban().rule), proposed(), facts())
    assert pp.evaluate(bound, proposed(), changed(result_eligible=None)).applies is None
    assert pp.evaluate(bound, proposed(), changed(result_eligible=False)).applies is False


def test_invalid_static_turn_grant_and_resolution_self_grant_are_rejected():
    rule = timing().rule
    with pytest.raises(ValueError):
        binding(rule)
    rule = pp.CastingAsFlash(kind='casting-as-flash', clause='Self.', scope='self', until='end-of-turn')
    with pytest.raises(ValueError):
        binding(rule, 'activated')
    with pytest.raises(ValidationError):
        pp.CastingAsFlash.model_validate(
            {'kind': 'casting-as-flash', 'clause': 'Self.', 'scope': 'all', 'until': 'end-of-turn'}
        )
    with pytest.raises(ValidationError):
        pp.ActivationProhibition.model_validate(
            {'kind': 'activation-prohibition', 'clause': 'Ban.', 'during': 'controller-turn', 'source_types': ['land']}
        )


def test_team_membership_is_not_inferred_from_unequal_player_identity():
    proposal = replace(proposed(), actor='teammate')
    assert pp.evaluate(ban(), proposal, changed(controller='p1')).applies is False
    assert pp.evaluate(ban(), proposed(), changed(controller='p1', opponents=None)).applies is None


def test_any_color_does_not_relax_colorless_snow_or_spending_restrictions():
    bound = binding(
        pp.ActivationManaAnyColor(
            kind='activation-mana-any-color', clause='Spend mana as any color.', source_types=['creature']
        )
    )
    action = proposed('activate', source_types=('creature',), source_zone='battlefield', source_controller='p0')
    assert pp.mana_color_payment(bound, action, facts(), spent='C', required='R', spending_allowed=True) is True
    assert pp.mana_color_payment(bound, action, facts(), spent='W', required='C', spending_allowed=True) is False
    assert pp.mana_color_payment(bound, action, facts(), spent='W', required='snow', spending_allowed=True) is False
    assert pp.mana_color_payment(bound, action, facts(), spent='C', required='R', spending_allowed=False) is False
    assert pp.mana_color_payment(bound, action, facts(), spent='C', required='R', spending_allowed=None) is None


def test_real_compiled_graph_exposes_grant_and_ban_without_a_cast_event(monkeypatch):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    grant_text = 'You may cast spells this turn as though they had flash.'
    ban_text = "During your turn, your opponents can't cast spells."
    source = card('Timing land', 'Land', '{1}, {T}, Sacrifice this land: ' + grant_text)
    constraint = card('Casting constraint', 'Creature', ban_text)
    grant = dict(
        ACT,
        cost=Cost(mana='{1}', tap=True, sacrifice_self=True).model_dump(),
        effects=[
            dict(
                RESULT,
                provision={
                    'kind': 'casting-as-flash',
                    'clause': grant_text,
                    'scope': 'spells-you-cast',
                    'until': 'end-of-turn',
                },
            )
        ],
    )
    prohibition = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[dict(RESULT, provision={'kind': 'cast-prohibition', 'clause': ban_text, 'during': 'controller-turn'})],
    )
    graph = deck((source, packet(grant)), (constraint, packet(prohibition)))
    assert not graph.gaps
    assert len(graph.provisions) == 2
    assert not graph.select(Selector(0, 'spell-cast'))
    assert not graph.select(Selector(1, 'spell-cast'))
    timing_bound, ban_bound = graph.provisions
    proposal = proposed()
    assert pp.evaluate(timing_bound, proposal, facts()).applies is True
    assert pp.evaluate(ban_bound, proposal, changed(position=1, source='constraint', controller='p1')).applies is True
    assert isinstance(timing_bound.declaration, ac.ActivatedAbility)
    assert timing_bound.edge.cost
    assert timing_bound.declaration.cost.sacrifice_self is True
    assert timing_bound.edge.cost.mana == '{1}'
    assert pp.evaluate(timing_bound, proposal, changed(result_eligible=None)).applies is None


def test_real_compiled_self_permission_keeps_exact_source_identity(monkeypatch):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'You may cast this spell as though it had flash.'
    raw = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[
            dict(
                RESULT,
                provision={
                    'kind': 'casting-as-flash',
                    'clause': text,
                    'scope': 'self',
                    'until': 'while-source-applies',
                },
            )
        ],
    )
    graph = deck((card('Self timing', 'Enchantment', text), packet(raw)))
    assert not graph.gaps
    (bound,) = graph.provisions
    assert pp.evaluate(bound, proposed(subject='source-A'), facts()).applies is True
    assert pp.evaluate(bound, proposed(subject='different-copy'), facts()).applies is False
    assert not graph.select(Selector(0, 'ability-granted'))
    assert not graph.select(Selector(0, 'spell-cast'))
