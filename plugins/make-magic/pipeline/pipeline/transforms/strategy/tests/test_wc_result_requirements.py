"""Result prerequisites preserve scope, exact success and participant identity through lowering."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_lowering import prerequisite, requirements
from pipeline.transforms.strategy.ability_resolution import Scope
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_copies import copy_supplies
from pipeline.transforms.strategy.result_references import ReferenceLabels
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, RESULT, ref
from pipeline.transforms.strategy.tests.test_ability_contract import PRIOR

canonical = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author and direct builder')
EARLIER = {'event': 'permanent-leaves-battlefield', **PRIOR}
PRIOR_EVENT = {'endpoint': EARLIER, 'window': 'this-turn', 'clause': 'if a permanent left this turn'}
DURATION = {'kind': 'duration', 'until': 'end-of-turn', 'clause': 'until end of turn'}
GUARD = {'slot': 'object', 'fragment': 't:land', 'snapshot': 'resolution', 'condition': None}
LOCAL = {'participant': ref('returned'), 'guard': GUARD}
OTHER = {'participant': ref('another'), 'guard': GUARD}
SUCCESS = {'succeeded': 'returned'}
MIXED = [LOCAL, PRIOR_EVENT, OTHER, SUCCESS, DURATION]


def outcome(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if k not in ('after', 'check')}


@canonical
def test_one_wire_collection_preserves_prior_scope_checks_and_result_labels() -> None:
    raw = dict(outcome(DRAW), requires=MIXED)
    schema = Draft202012Validator(ev.CountedResult.model_json_schema())
    assert schema.is_valid(raw)
    draw = ev.CountedResult.model_validate_json(json.dumps(raw))
    assert draw == ev.CountedResult.model_validate(raw)
    assert draw.model_dump(mode='json') == raw
    assert draw.model_dump(mode='json', by_alias=True, context=ReferenceLabels({'returned': 'r1'}))['requires'] == [
        dict(LOCAL, participant=ref('r1')),
        PRIOR_EVENT,
        OTHER,
        {'succeeded': 'r1'},
        DURATION,
    ]
    assert [test.participant.origin for test in draw.check] == ['returned', 'another']
    assert [op.model_dump() for op in draw.after] == [ref('returned', 'action')]
    assert [r.model_dump() for r in draw.restrictions] == [DURATION]
    lowered = requirements(draw)
    assert lowered['conditions'] == [PRIOR_EVENT['clause'], DURATION['clause']]
    assert lowered['requires'].endpoint.event == 'permanent-leaves-battlefield'
    assert lowered['requires'].window == 'this-turn'


@canonical
@pytest.mark.parametrize(
    'extra',
    [
        {'after': [], 'check': []},
        {'after': [ref('returned')]},
        {'check': [LOCAL]},
        {'requirements': MIXED},
        {'requires': [dict(SUCCESS, role='action')]},
        {'requires': [dict(SUCCESS, **LOCAL)]},
        {'requires': [ref('returned', 'action')]},
        {'requires': [{'succeeded': ['returned']}]},
    ],
)
def test_retired_or_mixed_operands_fail_at_both_boundaries(extra: dict) -> None:
    raw = dict(outcome(DRAW), requires=[]) | extra
    assert not Draft202012Validator(ev.CountedResult.model_json_schema()).is_valid(raw)
    with pytest.raises(ValidationError):
        ev.CountedResult.model_validate(raw)
    with pytest.raises(ValidationError):
        ev.CountedResult.model_validate_json(json.dumps(raw))


@canonical
@pytest.mark.parametrize('name', ['returned', 'different'])
def test_second_success_reports_the_conflicting_operand(name: str) -> None:
    with pytest.raises(ValidationError, match=r'requires\[3\]\.succeeded'):
        ev.CountedResult.model_validate(dict(outcome(DRAW), requires=[SUCCESS, LOCAL, OTHER, {'succeeded': name}]))


def test_derived_edits_preserve_other_requirements_and_locate_their_operands() -> None:
    raw = (
        dict(outcome(DRAW), requires=MIXED)
        if CANONICAL
        else dict(DRAW, requires=[PRIOR_EVENT, DURATION], check=[LOCAL, OTHER], after=[ref('returned', 'action')])
    )
    draw = ev.CountedResult.model_validate(raw)
    assert draw.requirement_path('after') == ('/requires/3/succeeded' if CANONICAL else '/after/0')
    assert draw.requirement_path('check', 1) == ('/requires/2' if CANONICAL else '/check/1')
    assert draw.requirement_path('requires', 1) == ('/requires/4' if CANONICAL else '/requires/1')
    assert draw.requirement_path('after', 1) == ('/requires' if CANONICAL else '/after')
    reduced = draw.without_checks([draw.check[0]])
    assert draw.model_dump() == raw
    assert reduced.model_dump() == (dict(raw, requires=MIXED[1:]) if CANONICAL else dict(raw, check=[OTHER]))
    assert reduced.without_checks([draw.check[0]]) == reduced
    with pytest.raises(ValueError):
        reduced.with_success('duplicate')
    first = ev.CountedResult.model_validate(
        dict(outcome(DRAW), requires=[LOCAL, PRIOR_EVENT, OTHER])
        if CANONICAL
        else dict(DRAW, requires=[PRIOR_EVENT], check=[LOCAL, OTHER])
    )
    assert first.requirement_path('after') == ('/requires' if CANONICAL else '/after')
    added = first.with_success('returned')
    assert not first.after and added.check == first.check and added.requires == first.requires
    assert [op.model_dump() for op in added.after] == [ref('returned', 'action')]
    assert ev.CountedResult.model_validate_json(added.model_dump_json()) == added


@canonical
def test_success_is_the_same_copy_receipt_in_scope_only() -> None:
    copy = ev.CreatureCopy.model_validate(
        dict(outcome(RESULT), event='creature-copied', original=OBJ, copy=dict(OBJ, token=True), result_id='made')
    )
    scope = Scope()
    ports = copy_supplies(copy, scope, 'receipt')
    scope.put('made', ports)
    assert [s.role for s in ports] == ['copy', 'original']
    draw = ev.CountedResult.model_validate(dict(outcome(DRAW), requires=[{'succeeded': 'made'}]))
    assert prerequisite(draw, scope, independent=True) == ('receipt',)
    with pytest.raises(ValueError, match='Unavailable earlier reference'):
        prerequisite(draw, Scope(), independent=True)
    assert prerequisite(draw, scope, independent=True) == ('receipt',)


@canonical
def test_ability_cannot_take_result_only_operands() -> None:
    for operand in (SUCCESS, LOCAL):
        with pytest.raises(ValidationError):
            ev.Evidence.model_validate({'conditions': [], 'requires': [operand]})
    schema = Extraction.model_json_schema()
    for node in schema['$defs'].values():
        assert {'after', 'check', 'requirements'}.isdisjoint(node.get('properties', {}))


@canonical
@pytest.mark.parametrize('supplier', [None, 'copy', 'insect', 'absent'])
def test_local_copy_can_corroborate_its_creation_but_cannot_consume_the_displaced_result(supplier):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.replacement_rules import enabled
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, card, packet, trigger
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

    clause = "If you control six or more lands, create a token that's a copy of this creature instead."
    source = card(
        'Scute Swarm',
        'Creature — Insect',
        'Landfall — Whenever a land you control enters, create a 1/1 green Insect creature token. ' + clause,
    )
    source['cmc'] = 3
    insect = dict(SPIRIT, type_line='Creature — Insect', colors=['G'])
    products = [
        effect(MAKE, definition='insect', result_id='insect', quantity=1),
        effect(MAKE, subject=ref('self'), rule='copy', definition=None, result_id='copy', quantity=1),
        effect(
            guards=[dict(GUARD, slot='player', fragment='', condition='event.lands_controlled >= 6')],
            replace={
                'kind': 'local',
                'pending': ref('insect', 'action'),
                'displaced': 'result',
                'outcome': 'copy',
                'optional': False,
                'clause': clause,
            },
        ),
        effect(
            event='creature-copied',
            original=ref('self'),
            copy=ref('copy'),
            requires=[{'succeeded': supplier}] if supplier else [],
        ),
    ]
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        missing_trigger=None,
        created_by=None,
        triggers=[trigger('land-enters-battlefield')],
        effects=products,
    )
    graph = deck((source, packet(action, tokens=[{'definition': 'insect', 'token': insect}])))
    copied = graph.select(Selector(0, 'creature-copied'))
    if supplier not in (None, 'copy'):
        assert graph.gaps and not copied
        return
    assert not graph.gaps
    (copy,) = copied
    made, alternative = graph.select(Selector(0, 'token-created'))
    assert copy.after == (alternative.branch,) and copy.action_id == alternative.action_id
    for count, want in [(5, False), (6, True), (None, None), (6, True)]:
        facts = {'actor': 'you', 'lands_controlled': count}
        witness = Observation('token-created', facts, {}, {})
        assert enabled(copy, witness) is enabled(alternative, witness) is want
        assert enabled(made, witness) is (None if want is None else not want)
