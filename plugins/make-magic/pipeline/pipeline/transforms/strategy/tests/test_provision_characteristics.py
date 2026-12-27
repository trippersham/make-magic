"""Characteristic provisions preserve exact participants and layer boundaries."""

from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import provision_characteristics as c
from pipeline.transforms.strategy.ability_participants import EligibleAlternatives, Ref
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.typed_guards import PredicateContext


def rule(**changes):
    return c.Rule.model_validate(
        {
            'kind': 'characteristics',
            'clause': 'have base power and toughness 2/2',
            'subject': dict(OBJ, fragment='t:creature -t:horror', zone='battlefield'),
            'duration': 'while-source-on-battlefield',
            'changes': [{'kind': 'base-power-toughness', 'power': 2, 'toughness': 2}],
        }
        | changes
    )


def test_closed_rule_keeps_base_setting_distinct_from_modification():
    value = rule()
    assert isinstance(value.changes[0], c.CharacteristicsBase)
    assert value.changes[0].power == 2
    assert value.changes[0].kind == 'base-power-toughness'
    assert c.Rule.model_validate_json(value.model_dump_json()) == value
    for patch in ({'layer': '7c'}, {'changes': []}, {'changes': [{'kind': 'add-power', 'power': 2}]}):
        with pytest.raises(ValidationError):
            rule(**patch)


def test_setters_are_explicit_and_cannot_conflict():
    for changes in (
        [{'kind': 'colors', 'colors': ['G', 'G']}],
        [{'kind': 'creature-types', 'types': ['Mutant', 'mutant']}],
        [{'kind': 'colors', 'colors': ['G']}, {'kind': 'colors', 'colors': ['U']}],
    ):
        with pytest.raises(ValidationError):
            rule(changes=changes)
    change = rule(changes=[{'kind': 'colors', 'colors': []}]).changes[0]
    assert isinstance(change, c.CharacteristicsColors)
    assert change.colors == []


def test_existing_named_union_accepts_two_object_predicates_without_combining_facts():
    def branch(fact):
        return dict(
            OBJ,
            fragment='t:creature',
            controller='either',
            zone='battlefield',
            snapshot='resolution',
            guards=[
                {
                    'fragment': '',
                    'bind': [{'fact': fact, 'op': 'eq', 'value': True}],
                    'slot': 'object',
                    'snapshot': 'resolution',
                    'mv_above': None,
                }
            ],
        )

    union = EligibleAlternatives.model_validate({'one_of': [branch('goaded'), branch('suspected')]})
    assert len(union.options) == 2


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def build(kind='static', **patch):
    if kind == 'static':
        text = (
            'Non-Horror creatures with slime counters on them lose all abilities and have base power and toughness 2/2.'
        )
        guard = {
            'fragment': '',
            'bind': [
                {'fact': 'counter_kind', 'op': 'eq', 'value': 'slime'},
                {'fact': 'counters', 'op': 'min', 'value': 1},
            ],
            'slot': 'object',
            'snapshot': 'resolution',
            'mv_above': None,
        }
        value = rule(
            clause='lose all abilities and have base power and toughness 2/2',
            subject=dict(
                OBJ, fragment='t:creature -t:horror', zone='battlefield', snapshot='resolution', guards=[guard]
            ),
            changes=[{'kind': 'lose-all-abilities'}, {'kind': 'base-power-toughness', 'power': 2, 'toughness': 2}],
            **patch,
        )
        action = dict(
            BASE,
            kind='static',
            modifies=None,
            moves_library=False,
            payments=[],
            choices=None,
            effects=[dict(RESULT, provision=value.model_dump(by_alias=True))],
        )
    else:
        text = (
            'At the beginning of combat on your turn, gain control of all goaded and/or suspected creatures '
            'until end of turn. Untap those creatures. They gain haste until end of turn.'
        )

        def option(fact):
            guard = {
                'fragment': '',
                'bind': [{'fact': fact, 'op': 'eq', 'value': True}],
                'slot': 'object',
                'snapshot': 'resolution',
                'mv_above': None,
            }
            return dict(
                OBJ,
                fragment='t:creature',
                controller='either',
                zone='battlefield',
                snapshot='resolution',
                guards=[guard],
            )

        slot = named('chosen', count={'kind': 'each'}, eligible={'one_of': [option('goaded'), option('suspected')]})
        value = rule(
            subject=ref('chosen'),
            duration='end-of-turn',
            clause='gain control of all goaded and/or suspected creatures until end of turn',
            changes=[{'kind': 'control', 'controller': 'you'}],
            **patch,
        )
        action = dict(
            TRIGGER,
            targets=[slot],
            triggers=[{'step': 'beginning-of-combat', 'player': 'you'}],
            effects=[
                dict(RESULT, provision=value.model_dump(by_alias=True)),
                dict(RESULT, event='untap', subject=ref('chosen')),
                dict(HASTE, subject=ref('chosen')),
            ],
        )
    source = card('Source fixture', 'Enchantment Creature — Horror', text)
    document = packet(action)
    c.validate(value, document.abilities[0], 0, (text,))
    graph = deck((source, document), (card('Candidate fixture', 'Artifact Creature — Elf Construct'), packet()))
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    return graph, bound


def creature(identity='body', **changes):
    data = {
        'identity': identity,
        'kind': 'object',
        'position': 1,
        'controller': 'p1',
        'zone': 'battlefield',
        'facts': {'counter_kind': 'slime', 'counters': 1, 'goaded': True, 'suspected': False},
        'resolution': {
            'type_line': 'Artifact Creature — Elf Construct',
            'colors': ['R', 'U'],
            'power': '7',
            'toughness': '8',
        },
    }
    return Member(**(data | changes))


def source(**changes):
    return Member(
        **({'identity': '0', 'kind': 'object', 'position': 0, 'controller': 'p0', 'zone': 'battlefield'} | changes)
    )


def query(graph, bound, member=None, **kwargs):
    return c.project(graph, bound, member or creature(), source=source(), actor='p0', **kwargs)


def test_static_loss_and_base_setter_leave_source_and_later_modifiers_untouched():
    graph, bound = build()
    before = deepcopy(graph.cards)
    member = creature()
    original = deepcopy(member.resolution)
    result = query(graph, bound, member)
    assert result.possible is True
    assert result.delta is not None
    assert result.delta.base_power == result.delta.base_toughness == 2
    assert result.delta.abilities_removed is True
    assert result.delta.colors is None and result.delta.creature_types is None
    assert member.resolution == original and graph.cards == before
    assert member.resolution is not None
    assert member.resolution['power'] == '7'
    assert result.bound is bound and result.source == '0'


@pytest.mark.parametrize(
    'patch,expected',
    [
        ({'resolution': {'type_line': 'Creature — Horror'}}, False),
        ({'facts': {'counter_kind': 'slime', 'counters': 0}}, False),
        ({'facts': {'counter_kind': 'oil', 'counters': 1}}, False),
        ({'facts': {}}, None),
        ({'resolution': None}, None),
        ({'identity': None}, None),
        ({'zone': 'graveyard'}, False),
    ],
)
def test_static_eligibility_is_three_valued(patch, expected):
    graph, bound = build()
    result = query(graph, bound, creature(**patch))
    assert result.possible is expected
    assert (result.delta is not None) == (expected is True)


def test_source_is_immutable_and_static_duration_requires_its_presence():
    graph, bound = build()
    for invalid in (source(identity='other'), source(position=1), source(kind='player')):
        with pytest.raises(ValueError):
            c.project(graph, bound, creature(), source=invalid, actor='p0')
    assert c.project(graph, bound, creature(), source=source(zone='graveyard'), actor='p0').possible is False
    assert c.project(graph, bound, creature(), source=source(zone=None), actor='p0').possible is None
    with pytest.raises(ValueError):
        query(graph, replace(bound, rule=bound.rule.model_copy()))
    forged = replace(bound, position=1)
    with pytest.raises(ValueError):
        c.project(graph, forged, creature(), source=source(position=1, identity='1'), actor='p0')


@pytest.mark.parametrize(
    'goaded,suspected,expected',
    [
        (True, False, True),
        (False, True, True),
        (True, True, True),
        (False, False, False),
        (None, False, None),
        (True, None, True),
    ],
)
def test_one_union_identity_drives_control_untap_and_haste(goaded, suspected, expected):
    graph, bound = build('group')
    facts = {k: v for k, v in {'goaded': goaded, 'suspected': suspected}.items() if v is not None}
    member = creature(facts=facts)
    pool = CandidatePool((member,), complete=True)
    result = query(graph, bound, member, assignments={'chosen': (member,)}, pools={'chosen': pool}, window='same-turn')
    assert result.possible is expected
    if expected is True:
        assert result.delta is not None
        assert result.delta.controller == 'p0'
        assert result.members == ('body',)
    ordinary = [e for e in graph.abilities if e.output and e.output.event in ('untap', 'ability-granted')]
    assert len(ordinary) == 2
    for edge in ordinary:
        subject = getattr(edge.printed_result, 'subject', None)
        assert isinstance(subject, Ref)
        assert subject.origin == 'chosen'
        status = graph.participants(edge, {'chosen': (member,)}, pools={'chosen': pool}, actor='p0')
        assert status.possible is expected


def test_group_requires_whole_complete_union_and_deduplicates_overlap():
    graph, bound = build('group')
    one = creature()
    two = creature('second', facts={'goaded': False, 'suspected': True})
    pool = CandidatePool((one, two), complete=True)
    assert (
        query(graph, bound, one, assignments={'chosen': (one,)}, pools={'chosen': pool}, window='same-turn').possible
        is False
    )
    assert (
        query(
            graph, bound, one, assignments={'chosen': (one, two)}, pools={'chosen': pool}, window='same-turn'
        ).possible
        is True
    )
    assert (
        query(
            graph, bound, one, assignments={'chosen': (one, one)}, pools={'chosen': pool}, window='same-turn'
        ).possible
        is False
    )
    assert query(graph, bound, one, assignments={'chosen': (one,)}, window='same-turn').possible is None
    assert (
        query(
            graph,
            bound,
            one,
            assignments={'chosen': (two,)},
            pools={'chosen': CandidatePool((two,), complete=True)},
            window='same-turn',
        ).possible
        is False
    )


def test_turn_duration_and_missing_actor_do_not_apply_unproven_changes():
    graph, bound = build('group')
    member = creature()
    kwargs = {'assignments': {'chosen': (member,)}, 'pools': {'chosen': CandidatePool((member,), complete=True)}}
    assert query(graph, bound, member, window='later-turn', **kwargs).possible is False
    assert query(graph, bound, member, **kwargs).possible is None
    assert c.project(graph, bound, member, source=source(), actor=None, window='same-turn', **kwargs).possible is None


def returned():
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT
    from pipeline.transforms.strategy.token_rules import Cost

    text = (
        '{T}: Return target creature card from a graveyard to the battlefield under your control. '
        'It is a green Mutant with base power and toughness 3/3. It loses its other colors and creature types.'
    )
    change = rule(
        subject=ref('returned'),
        duration='indefinite',
        clause=text.split(': ', 1)[1],
        changes=[
            {'kind': 'colors', 'colors': ['G']},
            {'kind': 'creature-types', 'types': ['Mutant']},
            {'kind': 'base-power-toughness', 'power': 3, 'toughness': 3},
        ],
    )
    slot = named(
        'chosen', targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='graveyard', destination='battlefield')
    )
    action = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        targets=[slot],
        effects=[
            dict(
                RESULT,
                event='recursion-from-graveyard',
                subject=ref('chosen'),
                destination='battlefield',
                tapped=None,
                result_id='returned',
                entry_controller='you',
                conditions=['under your control'],
            ),
            dict(RESULT, after=[ref('returned', 'action')], provision=change.model_dump(by_alias=True)),
        ],
    )
    document = packet(action)
    c.validate(change, document.abilities[0], 1, (text,))
    graph = deck(
        (card('Returning source', 'Creature — Human', text), document),
        (card('Other', 'Artifact Creature — Elf Construct'), packet()),
    )
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    (move,) = [e for e in graph.abilities if e.output and e.output.event == 'recursion-from-graveyard']
    original = creature(zone='graveyard', resolution=None)
    changed = creature()
    return graph, bound, move, original, changed


def test_returned_object_replaces_only_requested_dimensions_with_exact_success_dependency():
    graph, bound, move, original, member = returned()
    witness = c.CharacteristicWitness(move, (member,), True)
    result = query(graph, bound, member, assignments={'chosen': (original,)}, witnesses=(witness,))
    assert result.possible is True
    assert result.delta is not None
    assert result.delta.colors == ('G',)
    assert result.delta.creature_types == ('Mutant',)
    assert result.delta.base_power == result.delta.base_toughness == 3
    assert move.controller_on_entry('p0') == 'p0'
    assert move.controller_on_entry(None) is None
    assert result.delta.controller is None
    assert member.controller == 'p1'
    assert result.dependencies == (move,)
    assert result.conditional is True
    assert graph.cards[1]['type_line'] == 'Artifact Creature — Elf Construct'
    assert member.resolution is not None
    assert member.resolution['colors'] == ['R', 'U']


def test_result_identity_and_success_are_executable_not_shared_prose():
    graph, bound, move, original, member = returned()
    kwargs = {'assignments': {'chosen': (original,)}}
    assert query(graph, bound, member, **kwargs).possible is None
    for satisfied, expected in ((False, False), (None, None)):
        witness = c.CharacteristicWitness(move, (member,), satisfied)
        assert query(graph, bound, member, witnesses=(witness,), **kwargs).possible is expected
    wrong = c.CharacteristicWitness(move, (creature('other'),), True)
    assert query(graph, bound, member, witnesses=(wrong,), **kwargs).possible is False
    forged = c.CharacteristicWitness(replace(move, position=1), (member,), True)
    with pytest.raises(ValueError):
        query(graph, bound, member, witnesses=(forged,), **kwargs)
    with pytest.raises(ValueError):
        query(graph, bound, member, witnesses=(c.CharacteristicWitness(move, (member,), True),) * 2, **kwargs)


def test_validation_rejects_missing_forward_foreign_and_unordered_subjects():
    graph, bound, _move, _original, _member = returned()
    assert isinstance(bound.rule, c.Rule)
    ability = bound.declaration
    lines = (graph.cards[0]['oracle_text'],)
    for subject in (
        ref('absent'),
        ref('returned', role='source'),
        {'from': ['returned', 'chosen'], 'role': None, 'via': None},
    ):
        with pytest.raises((ValueError, ValidationError)):
            bad = bound.rule.model_copy(
                update={
                    'subject': c.Rule.model_validate(
                        bound.rule.model_dump(by_alias=True) | {'subject': subject}
                    ).subject
                }
            )
            effect = ability.effects[1].model_copy(update={'provision': bad})
            owning = ability.model_copy(update={'effects': [ability.effects[0], effect]})
            c.validate(bad, owning, 1, lines)
    no_after = ability.model_copy(
        update={'effects': [ability.effects[0], ability.effects[1].model_copy(update={'after': []})]}
    )
    with pytest.raises(ValueError):
        c.validate(bound.rule, no_after, 1, lines)
    with pytest.raises(ValueError):
        c.validate(bound.rule, ability, 0, lines)
    with pytest.raises(ValueError):
        c.validate(bound.rule, ability, 99, lines)
    with pytest.raises(ValueError):
        c.validate(bound.rule, ability, 1, ('Unrelated text.',))


def test_context_cannot_replace_the_source_characteristics():
    graph, bound = build()
    original = deepcopy(graph.cards)
    context = PredicateContext(
        {'source': 'body'}, {'0': {'type_line': 'Creature — Elf'}, 'body': {'type_line': 'Creature — Horror'}}
    )
    result = query(graph, bound, context=context)
    assert result.possible is True
    assert result.delta is not None
    assert graph.cards == original


def test_compiled_homogeneous_or_keeps_whole_branches_and_roundtrips_native_guards():
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.graph_observation import Selector

    def option(fragment, fact):
        return dict(
            OBJ,
            fragment=fragment,
            controller='either',
            zone='battlefield',
            snapshot='resolution',
            guards=[
                {
                    'fragment': '',
                    'bind': [{'fact': fact, 'op': 'eq', 'value': True}],
                    'slot': 'object',
                    'snapshot': 'resolution',
                    'mv_above': None,
                }
            ],
        )

    slot = named(
        'chosen',
        count={'kind': 'each'},
        eligible={'one_of': [option('t:artifact', 'goaded'), option('t:enchantment', 'suspected')]},
    )
    text = 'Untap each goaded artifact or suspected enchantment.'
    doc = packet(dict(SPELL, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref('chosen'))]))
    graph = deck((card('Union fixture', 'Sorcery', text), doc))
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, 'untap'))
    assert edge.output is not None
    (guard,) = edge.output.guards
    assert len(guard.any_of) == 2
    assert Guard.model_validate_json(guard.model_dump_json()) == guard
    for type_line, goaded, suspected, expected in (
        ('Artifact', True, False, True),
        ('Enchantment', False, True, True),
        ('Artifact', False, True, False),
        ('Enchantment', True, False, False),
        ('Artifact Enchantment', True, True, True),
        ('Creature', True, True, False),
    ):
        facts = {'object': 'body', 'goaded': goaded, 'suspected': suspected}
        assert guard.check(facts, {}, {'body': {'type_line': type_line}}) is expected
    assert guard.check({'object': 'body', 'suspected': False}, {}, {'body': {'type_line': 'Artifact'}}) is None
    with pytest.raises(ValidationError):
        Guard(any_of=[[]])


def test_homogeneous_or_does_not_merge_conflicting_occurrence_qualifiers():
    first = dict(OBJ, fragment='t:artifact', controller='you', zone='battlefield')
    second = dict(OBJ, fragment='t:enchantment', controller='opponent', zone='battlefield')
    slot = named('chosen', count={'kind': 'each'}, eligible={'one_of': [first, second]})
    graph = deck(
        (
            card('Conflicting union', 'Sorcery', 'Untap each chosen permanent.'),
            packet(dict(SPELL, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref('chosen'))])),
        )
    )
    assert graph.gaps
    assert not any(e.output and e.output.event == 'untap' for e in graph.abilities)


def test_named_identity_cannot_borrow_a_different_printed_object_or_zone():
    graph, bound = build('group')
    selected = creature()
    kwargs = {
        'assignments': {'chosen': (selected,)},
        'pools': {'chosen': CandidatePool((selected,), complete=True)},
        'window': 'same-turn',
    }
    assert query(graph, bound, creature(position=0), **kwargs).possible is False
    assert query(graph, bound, creature(zone='graveyard'), **kwargs).possible is False


def test_returned_characteristics_require_the_same_battlefield_occurrence():
    graph, bound, move, original, member = returned()
    witness = c.CharacteristicWitness(move, (member,), True)
    kwargs = {'assignments': {'chosen': (original,)}, 'witnesses': (witness,)}
    assert query(graph, bound, creature(position=0), **kwargs).possible is False
    assert query(graph, bound, creature(zone='graveyard'), **kwargs).possible is False
    assert query(graph, bound, creature(zone=None), **kwargs).possible is None


def test_resolved_setters_survive_source_departure_but_not_returned_object_departure():
    graph, bound, move, original, member = returned()
    witness = c.CharacteristicWitness(move, (member,), True)
    result = c.project(
        graph,
        bound,
        member,
        source=source(zone='graveyard'),
        actor='p0',
        assignments={'chosen': (original,)},
        witnesses=(witness,),
    )
    assert result.possible is True
    assert result.delta is not None
    assert result.delta.colors == ('G',)


def test_inference_guard_contract_does_not_admit_native_disjunction_fields():
    from pipeline.transforms.strategy import ability_participants as p

    assert 'any_of' not in p.Guard.model_json_schema()['properties']
    with pytest.raises(ValidationError):
        p.Guard.model_validate(
            {'fragment': '', 'bind': [], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None, 'any_of': []}
        )


def test_non_event_provision_cannot_pass_through_ordinary_event_lowering():
    from pipeline.transforms.strategy.ability_lowering import lower
    from pipeline.transforms.strategy.ability_resolution import Scope

    _graph, bound = build()
    effect = bound.edge.printed_result
    assert effect is not None
    with pytest.raises(ValueError, match='Non-Event'):
        lower(effect, Scope(), {}, {}, {}, text='', kind='static')


def test_homogeneous_or_retains_nested_typed_trigger_dependencies():
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.conditional_edges import Path, _reads_trigger
    from pipeline.transforms.strategy.typed_guards import ObjectComparison

    graph, _bound = build('group')
    (edge,) = [e for e in graph.abilities if e.output and e.output.event == 'untap']
    assert edge.output is not None
    comparison = ObjectComparison.model_validate(
        {
            'left': {'from': 'candidate', 'property': 'identity'},
            'op': 'eq',
            'right': {'from': 'trigger', 'property': 'identity'},
        }
    )
    guard = Guard(any_of=[[Guard(predicates=[comparison])], [Guard(bind={'suspected': True})]])
    producer = edge.output.model_copy(update={'guards': [guard]})
    path = Path(edge, edge, 'untap', 'deck', 1, producer, edge.output)
    assert _reads_trigger(path) is True
    plain = replace(path, producer=edge.output)
    assert _reads_trigger(plain) is False


def test_an_entry_controller_cannot_become_an_indefinite_control_effect():
    graph, bound, _, _, _ = returned()
    assert isinstance(bound.rule, c.Rule)
    effect = bound.declaration.effects[1]
    altered = bound.rule.model_copy(
        update={'changes': [c.CharacteristicsControl(kind='control', controller='you'), *bound.rule.changes]}
    )
    owning = bound.declaration.model_copy(
        update={'effects': [bound.declaration.effects[0], effect.model_copy(update={'provision': altered})]}
    )
    with pytest.raises(ValueError, match='entry controller'):
        c.validate(altered, owning, 1, (graph.cards[0]['oracle_text'],))
