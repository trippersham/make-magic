"""Copy provisions preserve identity and reuse the owning selection."""

from typing import Literal

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    OBJ,
    RESULT,
    SPELL,
    packet,
    ref,
    trigger,
)


def entry_action():
    original = dict(OBJ, controller='opponent', fragment='t:creature', zone='battlefield')
    text = 'You may have this creature enter as a copy, except it has "Other namesakes are goaded."'
    entry = dict(
        RESULT,
        replace={
            'kind': 'copy-entry',
            'match': trigger('creature-enters-battlefield', subject='self')['match'],
            'original': original,
            'optional': True,
            'added_ability': 'Other namesakes are goaded.',
            'clause': text,
        },
    )
    copy = dict(RESULT, event='creature-copied', original=original, copy=ref('self'), result_id='copied')
    grant = dict(
        RESULT,
        event='ability-granted',
        subject=ref('copied', 'copy'),
        granted_keyword=None,
        grant_amount=None,
        granted_ability='namesakes',
        inherit=None,
        until=None,
        after=[ref('copied', 'action')],
        result_id='grant',
    )
    return packet(
        dict(
            ACTION,
            kind='static',
            modifies=trigger('creature-enters-battlefield', subject='self'),
            effects=[entry, copy, grant],
        )
    ).abilities[0]


def test_entry_values_require_exact_copy_and_grant():
    from pipeline.transforms.strategy import provision_copies as c

    ability = entry_action()
    rule = c.EntryCopyValues(
        kind='copy-values',
        clause='except it has',
        optional=True,
        copied=c.p.DirectRef.model_validate(ref('copied', 'copy')),
        grant='grant',
    )
    c.validate(rule, ability, 3, ('text',))
    for key, value in [('copied', ref('copied', 'original')), ('grant', 'missing')]:
        with pytest.raises(ValueError):
            c.validate(c.EntryCopyValues.model_validate(rule.model_dump() | {key: value}), ability, 3, ('text',))
    bad_copy = ability.effects[1].model_copy(update={'copy_result': c.p.DirectRef.model_validate(ref('other'))})
    with pytest.raises(ValueError):
        c.validate(
            rule,
            ability.model_copy(update={'effects': [ability.effects[0], bad_copy, ability.effects[2]]}),
            3,
            ('text',),
        )


def test_copy_targets_reuses_original_target_restriction():
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    target = named(
        'target', targeting=True, eligible=dict(OBJ, zone='graveyard', controller='you', fragment='t:creature mv<=3')
    )
    duplicate = dict(
        RESULT,
        event='spell-copied',
        original=ref('self'),
        copy={'kind': 'spell', 'controller': 'you', 'zone': 'stack', 'fragment': '', 'guards': []},
        result_id='duplicate',
    )
    ability = packet(dict(SPELL, targets=[target], effects=[duplicate])).abilities[0]
    rule = c.CopyTargets(
        kind='copy-targets',
        clause='choose new targets',
        copied=c.p.DirectRole[Literal['copy', 'action']].model_validate(ref('duplicate', 'action')),
        targets=['target'],
        optional=True,
    )
    c.validate(rule, ability, 1, ('text',))
    for key, value in [
        ('copied', ref('duplicate', 'copy')),
        ('targets', ['missing']),
        ('targets', ['target', 'target']),
    ]:
        with pytest.raises(ValueError):
            c.validate(c.CopyTargets.model_validate(rule.model_dump() | {key: value}), ability, 1, ('text',))


@pytest.mark.parametrize(
    ('left', 'right', 'expected'),
    [
        (('A',), ('A',), True),
        (('A', 'B'), ('B', 'C'), True),
        (('A',), ('B',), False),
        ((), ('A',), False),
        (None, ('A',), None),
        (('A',), None, None),
    ],
)
def test_shared_current_names_use_intersection_and_missing_stays_unknown(left, right, expected):
    from pipeline.transforms.strategy import provision_copies as c

    assert c.shared_names(left, right) is expected


def test_shared_name_rule_is_bound_to_one_existing_object_result():
    from pipeline.transforms.strategy import provision_copies as c

    ability = packet(
        dict(
            ACTION,
            kind='static',
            id='namesakes',
            modifies=None,
            effects=[
                dict(
                    RESULT,
                    event='creature-goaded',
                    subject=dict(OBJ, fragment='t:creature', zone='battlefield'),
                    result_id='goaded',
                )
            ],
        )
    ).abilities[0]
    rule = c.SharedName(
        kind='shared-name',
        clause='same name',
        result='goaded',
        relative_to=c.p.DirectRef.model_validate(ref('self')),
        exclude_self=True,
    )
    c.validate(rule, ability, 1, ('text',))
    with pytest.raises(ValueError):
        c.validate(
            rule.model_copy(update={'relative_to': c.p.DirectRef.model_validate(ref('other'))}), ability, 1, ('text',)
        )


def candidate_graph(case, *, named_original=False, copy_role='action'):
    """Compile portable source-backed fixtures without private files."""
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    if case == 'entry':
        text = (
            'You may have this creature enter as a copy of a creature an opponent controls, except it '
            'has "Other creatures with the same name as this creature are goaded."'
        )
        quoted = 'Other creatures with the same name as this creature are goaded.'
        original = dict(OBJ, zone='battlefield', controller='opponent', fragment='t:creature')
        copy = dict(
            RESULT,
            event='creature-copied',
            original=original,
            copy=ref('self'),
            result_id='copied',
            conditions=['You may have this creature enter as a copy of a creature an opponent controls'],
        )
        grant = dict(
            RESULT,
            event='ability-granted',
            subject=ref('copied', 'copy'),
            granted_ability='namesakes',
            granted_keyword=None,
            grant_amount=None,
            inherit=None,
            until=None,
            result_id='grant',
            after=[ref('copied', 'action')],
        )
        values = dict(
            RESULT,
            provision={
                'kind': 'copy-values',
                'clause': text,
                'optional': True,
                'copied': ref('copied', 'copy'),
                'grant': 'grant',
            },
        )
        ability = dict(
            ACTION,
            kind='static',
            modifies=trigger('permanent-enters-battlefield', subject='self'),
            effects=[copy, grant, values],
        )
        if named_original:
            ability['targets'] = [named('model', eligible=original)]
            copy['original'] = ref('model')
        exclusion = {
            'fragment': '',
            'condition': 'event.object != event.source',
            'slot': 'object',
            'snapshot': 'objects',
        }
        target = dict(OBJ, zone='battlefield', fragment='t:creature', guards=[exclusion])
        goad = dict(RESULT, event='creature-goaded', subject=target, result_id='goaded')
        same = dict(
            RESULT,
            provision={
                'kind': 'shared-name',
                'clause': 'Other creatures with the same name as this creature',
                'result': 'goaded',
                'relative_to': ref('self'),
                'exclude_self': True,
            },
        )
        definition = dict(
            ACTION,
            kind='static',
            id='namesakes',
            source_clause=quoted,
            occurrence=2,
            modifies=None,
            effects=[goad, same],
        )
        from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

        document = declaration(ability, definition)
        source = card('Mirror', 'Creature — Shapeshifter', text)
    else:
        text = (
            'Return target permanent card with mana value 3 or less from your graveyard to the '
            'battlefield. If this spell was cast from a graveyard, you may copy this spell and may '
            'choose a new target for the copy.'
        )
        target = named(
            'target_1',
            targeting=True,
            eligible=dict(
                OBJ,
                zone='graveyard',
                controller='you',
                token=False,
                fragment='(t:artifact or t:battle or t:creature or t:enchantment or t:land or t:planeswalker) mv<=3',
            ),
        )
        returned = dict(
            RESULT, event='recursion-from-graveyard', subject=ref('target_1'), destination='battlefield', tapped=None
        )
        copied = dict(
            RESULT,
            event='spell-copied',
            original=ref('self'),
            copy={'kind': 'spell', 'zone': 'stack', 'controller': 'you', 'fragment': 't:sorcery', 'guards': []},
            result_id='duplicate',
            check=[
                {
                    'participant': ref('self'),
                    'guard': {
                        'fragment': '',
                        'condition': 'event.cast && event.cast_origin == "graveyard"',
                        'slot': 'object',
                        'snapshot': 'objects',
                    },
                }
            ],
            conditions=['If this spell was cast from a graveyard', 'you may copy this spell'],
        )
        choice = dict(
            RESULT,
            after=[ref('duplicate', 'action')],
            conditions=['If this spell was cast from a graveyard', 'may choose a new target for the copy'],
            provision={
                'kind': 'copy-targets',
                'clause': 'may choose a new target for the copy',
                'copied': ref('duplicate', copy_role),
                'targets': ['target_1'],
                'optional': True,
            },
        )
        document = packet(dict(SPELL, targets=[target], effects=[returned, copied, choice]))
        source = card('Recall', 'Sorcery', text)
    small = card('Small', 'Creature — Bear')
    small['cmc'] = 2
    large = card('Large', 'Creature — Bear')
    large['cmc'] = 6
    graph = deck((source, document), (small, packet()), (large, packet()), (card('Sorcery', 'Sorcery'), packet()))
    return graph, document


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('role', ['action', 'copy'])
def test_copy_target_choices_compile_and_use_original_selector(role):
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _document = candidate_graph('spell', copy_role=role)
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    assert isinstance(bound.rule, c.CopyTargets)
    c.validate(bound.rule, bound.declaration, bound.result_index, ())
    (copied,) = graph.select(Selector(0, 'spell-copied'))
    assert bound.rule.copied.role == role
    assert graph.dependency_roles(bound.edge)['after'] == (copied,)
    old = {'target_1': (Member('old', 'object', position=1, controller='p0', zone='graveyard', token=False),)}
    new = {'target_1': (Member('new', 'object', position=1, controller='p0', zone='graveyard', token=False),)}
    assert (
        c.retarget(
            bound, graph, copied, original_identity='original', copy_identity='copy', old=old, new=None, actor='p0'
        ).possible
        is True
    )
    assert (
        c.retarget(
            bound, graph, copied, original_identity='original', copy_identity='copy', old=old, new=new, actor='p0'
        ).possible
        is True
    )
    new['target_1'] = (Member('wrong', 'object', position=3, controller='p0', zone='graveyard', token=False),)
    assert (
        c.retarget(
            bound, graph, copied, original_identity='original', copy_identity='copy', old=old, new=new, actor='p0'
        ).possible
        is False
    )


@pytest.mark.parametrize('named_original', [False, True])
def test_entry_copy_accept_decline_and_shared_current_names(named_original):
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _document = candidate_graph('entry', named_original=named_original)
    assert not graph.gaps, graph.gaps
    values = next(bound for bound in graph.provisions if isinstance(bound.rule, c.EntryCopyValues))
    names = next(bound for bound in graph.provisions if isinstance(bound.rule, c.SharedName))
    (copied,) = graph.select(Selector(0, 'creature-copied'))
    entrant = Member('0', 'object', position=0, controller='p0', zone='battlefield')
    original = Member('opponent-creature', 'object', position=1, controller='p1', zone='battlefield')
    accepted = c.copy_values(values, graph, copied, entrant=entrant, original=original, accept=True, actor='p0')
    assert accepted.possible is True and accepted.identity == '0' and accepted.ability == 'namesakes'
    candidate = Member('other', 'object', position=1, controller='you', zone='battlefield')
    assert (
        c.namesake(names, graph, accepted, candidate, holder_names=('Small',), candidate_names=('Small',), active=True)
        is True
    )
    assert (
        c.namesake(
            names, graph, accepted, candidate, holder_names=('Changed',), candidate_names=('Small',), active=True
        )
        is False
    )
    assert (
        c.namesake(names, graph, accepted, candidate, holder_names=None, candidate_names=('Small',), active=True)
        is None
    )
    assert (
        c.namesake(names, graph, accepted, candidate, holder_names=('Small',), candidate_names=('Small',), active=False)
        is False
    )
    declined = c.copy_values(values, graph, copied, entrant=entrant, original=None, accept=False, actor='p0')
    assert declined.possible is True and declined.identity == '0' and declined.ability is None
    assert (
        c.namesake(names, graph, declined, candidate, holder_names=('Small',), candidate_names=('Small',), active=True)
        is False
    )


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'position': 2}, False),
        ({'zone': 'hand'}, False),
        ({'controller': 'p1'}, False),
        ({'controller': None}, None),
        ({'identity': None}, None),
        ({'position': 3}, False),
    ],
)
def test_retarget_hostile_and_missing_facts(change, expected):
    from dataclasses import replace

    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('spell')
    (bound,) = graph.provisions
    (copy,) = graph.select(Selector(0, 'spell-copied'))
    old = {'target_1': (Member('old', 'object', position=1, controller='p0', zone='graveyard', token=False),)}
    proposed = (
        replace(old['target_1'][0], identity='new', **change)
        if 'identity' not in change
        else replace(old['target_1'][0], **change)
    )
    result = c.retarget(
        bound,
        graph,
        copy,
        original_identity='spell',
        copy_identity='copy',
        old=old,
        new={'target_1': (proposed,)},
        actor='p0',
    )
    assert result.possible is expected
    assert result.bound is bound and result.copied is copy


def test_kept_target_does_not_need_current_eligibility_but_needs_original_count():
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('spell')
    (bound,) = graph.provisions
    (copy,) = graph.select(Selector(0, 'spell-copied'))
    moved = {'target_1': (Member('old', 'object', position=1, controller='p1', zone='battlefield', token=False),)}
    assert (
        c.retarget(
            bound, graph, copy, original_identity='spell', copy_identity='copy', old=moved, new=None, actor='p0'
        ).possible
        is True
    )
    assert (
        c.retarget(
            bound, graph, copy, original_identity='spell', copy_identity='spell', old=moved, new=None, actor='p0'
        ).possible
        is False
    )
    assert (
        c.retarget(
            bound,
            graph,
            copy,
            original_identity='spell',
            copy_identity='copy',
            old={'target_1': ()},
            new=None,
            actor='p0',
        ).possible
        is False
    )


def test_forged_bound_rule_and_unrelated_copy_are_rejected():
    from dataclasses import replace

    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('spell')
    (bound,) = graph.provisions
    (copy,) = graph.select(Selector(0, 'spell-copied'))
    old = {'target_1': (Member('old', 'object', position=1, controller='p0', zone='graveyard', token=False),)}
    with pytest.raises(ValueError):
        c.retarget(
            replace(bound, rule=bound.rule.model_copy(update={'optional': False})),
            graph,
            copy,
            original_identity='spell',
            copy_identity='copy',
            old=old,
            new=None,
        )
    with pytest.raises(ValueError):
        c.retarget(
            bound, graph, replace(copy, position=2), original_identity='spell', copy_identity='copy', old=old, new=None
        )


def test_copy_source_cast_condition_is_executable_and_distinct_from_copy_cast():
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.graph_observation import Selector

    graph, _ = candidate_graph('spell')
    (copy,) = graph.select(Selector(0, 'spell-copied'))
    port = copy.output
    assert port
    facts = {
        'object': 'duplicate',
        'origin': 'stack',
        'source': '0',
        'actor': 'you',
        'cast': False,
        'source_cast': True,
        'source_cast_origin': 'graveyard',
    }
    objects = {'duplicate': {'type_line': 'Sorcery'}, '0': graph.cards[0]}
    assert Observation('spell-copied', facts, objects).check(port, holder='0', producer=True) is True
    facts['source_cast_origin'] = 'hand'
    assert Observation('spell-copied', facts, objects).check(port, holder='0', producer=True) is False
    del facts['source_cast_origin']
    assert Observation('spell-copied', facts, objects).check(port, holder='0', producer=True) is None


def test_missing_original_identity_stays_unknown_for_active_namesake():
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('entry')
    values = next(x for x in graph.provisions if isinstance(x.rule, c.EntryCopyValues))
    names = next(x for x in graph.provisions if isinstance(x.rule, c.SharedName))
    (edge,) = graph.select(Selector(0, 'creature-copied'))
    copied = c.copy_values(
        values,
        graph,
        edge,
        entrant=Member('entrant', 'object', position=0),
        original=Member(None, 'object', position=1, controller='p1', zone='battlefield'),
        accept=True,
        actor='p0',
    )
    assert copied.possible is None
    assert (
        c.namesake(
            names,
            graph,
            copied,
            Member('other', 'object', position=1, zone='battlefield'),
            holder_names=('A',),
            candidate_names=('A',),
            active=True,
        )
        is None
    )


def test_copy_lowering_rejects_aliasing_original_and_copy():
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_lowering import lower
    from pipeline.transforms.strategy.ability_resolution import Supply, route_scope

    scope = route_scope({}, 'spell', None)
    scope.put('pick', [Supply('object', {'subject': 'deck', 'actor': 'you', 'fragment': ''})])
    value = ev.CreatureCopy.model_validate(
        dict(RESULT, event='creature-copied', original=ref('pick'), copy=ref('pick'))
    )
    with pytest.raises(ValueError):
        lower(value, scope, {}, {}, {}, text='', kind='spell')


def test_other_creature_guard_uses_the_copied_holder_identity():
    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('entry')
    values = next(x for x in graph.provisions if isinstance(x.rule, c.EntryCopyValues))
    names = next(x for x in graph.provisions if isinstance(x.rule, c.SharedName))
    (edge,) = graph.select(Selector(0, 'creature-copied'))
    copied = c.copy_values(
        values,
        graph,
        edge,
        entrant=Member('clone-instance', 'object', position=0),
        original=Member('original', 'object', position=1, controller='p1', zone='battlefield'),
        accept=True,
        actor='p0',
    )
    target = Member('0', 'object', position=1, zone='battlefield')
    assert c.namesake(names, graph, copied, target, holder_names=('A',), candidate_names=('A',), active=True) is True
    target = Member('clone-instance', 'object', position=1, zone='battlefield')
    assert c.namesake(names, graph, copied, target, holder_names=('A',), candidate_names=('A',), active=True) is False


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'controller': 'p0'}, False),
        ({'controller': None}, None),
        ({'position': 3}, False),
        ({'zone': 'hand'}, False),
        ({'identity': 'entrant'}, False),
    ],
)
@pytest.mark.parametrize('named_original', [False, True])
def test_entry_original_eligibility_uses_the_existing_copy_selector(change, expected, named_original):
    from dataclasses import replace

    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('entry', named_original=named_original)
    bound = next(x for x in graph.provisions if isinstance(x.rule, c.EntryCopyValues))
    (edge,) = graph.select(Selector(0, 'creature-copied'))
    original = replace(Member('original', 'object', position=1, controller='p1', zone='battlefield'), **change)
    result = c.copy_values(
        bound, graph, edge, entrant=Member('entrant', 'object', position=0), original=original, accept=True, actor='p0'
    )
    assert result.possible is expected


@pytest.mark.parametrize('missing', ['copy-values', 'shared-name'])
def test_removing_a_copy_relationship_cannot_leave_an_unconditional_goad(missing):
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    graph, document = candidate_graph('entry')
    abilities = []
    for ability in document.abilities:
        effects = [
            effect
            for effect in ability.effects
            if not isinstance(effect, ev.ProvisionResult) or effect.provision.kind != missing
        ]
        abilities.append(ability.model_copy(update={'effects': effects}))
    changed = ac.Extraction.model_validate(document.model_copy(update={'abilities': abilities}).model_dump())
    rebuilt = deck((graph.cards[0], changed))
    assert rebuilt.gaps
    assert not rebuilt.select(Selector(0, 'creature-goaded'))


@pytest.mark.parametrize('after', [[], [ref('other', 'action')], [ref('duplicate', 'original')]])
def test_copy_port_requires_its_own_action(after):
    from pipeline.transforms.strategy import provision_copies as c

    _, document = candidate_graph('spell', copy_role='copy')
    raw = document.model_dump(by_alias=True)['abilities'][0]
    raw['effects'][2]['after'] = after
    ability = packet(raw).abilities[0]
    with pytest.raises(ValueError):
        c.validate(c.CopyTargets.model_validate(raw['effects'][2]['provision']), ability, 2, ())


@pytest.mark.parametrize(
    'change',
    [
        {'id': 'unrelated'},
        {'count': {'kind': 'exact', 'amount': 2}},
        {'count': {'kind': 'up-to', 'amount': 1}},
        {'group_by': 'controller'},
        {'distinct_from': ['other']},
        {'eligible': dict(OBJ, zone='graveyard', fragment='t:creature')},
    ],
)
def test_named_original_requires_a_single_direct_battlefield_choice(change):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    graph, document = candidate_graph('entry', named_original=True)
    raw = document.model_dump(by_alias=True)['abilities']
    raw[0]['targets'][0].update(change)
    rebuilt = deck((graph.cards[0], packet(*raw)))
    assert rebuilt.gaps
    assert not rebuilt.select(Selector(0, 'creature-copied'))
    assert not rebuilt.select(Selector(0, 'creature-goaded'))


def test_named_original_retains_nontoken_and_mana_value_restrictions():
    from dataclasses import replace

    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    graph, document = candidate_graph('entry', named_original=True)
    source, small, large, _ = graph.cards
    text = source['oracle_text'].replace(
        'a creature an opponent controls', 'a nontoken creature you control with mana value 2 or less'
    )
    raw = document.model_dump(by_alias=True)['abilities']
    slot = raw[0]['targets'][0]
    slot.update(
        id='template',
        eligible=dict(OBJ, zone='battlefield', token=False, controller='you', fragment='t:creature mv<=2'),
    )
    copy, _, values = raw[0]['effects']
    copy.update(original=ref('template', 'subject'), conditions=[text.split(',')[0]])
    values['provision']['clause'] = text
    graph = deck((dict(source, oracle_text=text), packet(*raw)), (small, packet()), (large, packet()))
    assert not graph.gaps
    bound = next(x for x in graph.provisions if isinstance(x.rule, c.EntryCopyValues))
    (edge,) = graph.select(Selector(0, 'creature-copied'))
    assert edge.printed_result
    assert edge.printed_result.model_dump(by_alias=True)['original'] == ref('template', 'subject')
    entrant = Member('entrant', 'object', position=0)
    model = Member('model', 'object', position=1, controller='p0', zone='battlefield', token=False)
    for change, expected in [({}, True), ({'position': 2}, False), ({'token': True}, False), ({'token': None}, None)]:
        result = c.copy_values(
            bound, graph, edge, entrant=entrant, original=replace(model, **change), accept=True, actor='p0'
        )
        assert result.possible is expected


def test_copied_exception_loses_proof_when_its_grant_is_removed():
    from dataclasses import replace

    from pipeline.transforms.strategy import provision_copies as c
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import Member

    graph, _ = candidate_graph('entry')
    values, names = graph.provisions
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (copied,) = graph.select(Selector(0, 'creature-copied'))
    reduced = replace(graph, abilities=tuple(e for e in graph.abilities if e is not grant))
    entrant = Member('holder', 'object', position=0, controller='p0', zone='battlefield')
    original = Member('other', 'object', position=1, controller='p1', zone='battlefield')

    def proof(view):
        return c.copy_values(values, view, copied, entrant=entrant, original=original, accept=True, actor='p0')

    def check(view, receipt):
        return c.namesake(
            names, view, receipt, original, holder_names=('Small',), candidate_names=('Small',), active=True
        )

    saved = proof(graph)
    assert check(graph, saved) is True
    assert check(reduced, saved) is None
    assert proof(reduced).ability is None
    assert check(reduced, proof(reduced)) is None
    assert check(graph, proof(graph)) is True
