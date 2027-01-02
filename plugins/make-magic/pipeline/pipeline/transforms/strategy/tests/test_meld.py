"""A meld instruction has two exile receipts and one non-token entry (CR 701.42, 713)."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_permissions as pp
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, OBJ, RESULT, TRIGGER, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

SELF = 'Gisela, the Broken Blade'
OTHER = 'Bruna, the Fading Light'
FACE = 'Brisela, Voice of Nightmares'
LIMIT = "Your opponents can't cast spells with mana value 3 or less."
CONDITION = f'if you both own and control Gisela and a creature named {OTHER}'
MELD = {
    'kind': 'meld',
    'clause': f'meld them into {FACE}.',
    'source_exile': ref('first', 'action'),
    'partner_exile': ref('second', 'action'),
    'condition': 'trigger-and-resolution',
}
BAN = {'kind': 'cast-mana-value-prohibition', 'clause': LIMIT, 'maximum': 3}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def instruction() -> dict:
    target = named(
        'chosen',
        eligible=dict(
            OBJ, zone='battlefield', controller='you', snapshot='resolution', fragment=f't:creature !"{OTHER}"'
        ),
    )
    target['distinct_from'] = ['self']
    return dict(
        TRIGGER,
        conditions=[CONDITION],
        targets=[target],
        triggers=[{'step': 'end-step', 'player': 'you'}],
        effects=[
            dict(RESULT, event='card-exiled', subject=ref('self'), result_id='first', optional=False),
            dict(RESULT, event='card-exiled', subject=ref('chosen'), result_id='second', optional=False),
            dict(RESULT, provision=MELD.copy()),
        ],
    )


def face_document(**changes):
    return packet(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, provision=BAN | changes)]))


def source():
    text = f'At the beginning of your end step, {CONDITION}, exile them, then {MELD["clause"]}'
    return card(SELF, 'Legendary Creature — Angel Horror', text)


@pytest.mark.parametrize('rule', [MELD, BAN])
def test_meld_provider_accepts_two_action_references_and_a_static_limit(rule):
    schema = Extraction.model_json_schema()
    from jsonschema import Draft202012Validator

    doc = (
        {'abilities': [instruction()], 'keywords': [], 'tokens': [], 'ignored': [], 'unsupported': []}
        if rule is MELD
        else {
            'abilities': [dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, provision=rule)])],
            'keywords': [],
            'tokens': [],
            'ignored': [],
            'unsupported': [],
        }
    )
    assert Draft202012Validator(schema).is_valid(doc)
    checked_document(Extraction.model_validate(doc).model_dump_json(by_alias=True).encode(), schema)
    model = schema['$defs']['Meld' if rule is MELD else 'CastManaValueProhibition']
    assert model['additionalProperties'] is False
    assert set(model['required']) == set(rule)
    assert all(field['description'] for field in model['properties'].values())
    assert model['description']


def test_meld_exiles_require_distinct_earlier_results_on_this_source():
    graph = deck((source(), packet(instruction())))
    assert not graph.gaps
    first, second = graph.select(Selector(0, 'card-exiled'))
    (bound,) = graph.provisions
    assert graph.dependency_roles(bound.edge) == {'source-exile': (first,), 'partner-exile': (second,)}
    assert first.output and first.output.origin == 'battlefield'
    assert first.action_id == second.action_id == bound.edge.action_id
    assert not graph.select(Selector(0, 'permanent-enters-battlefield'))
    for change in (
        {'source_exile': ref('second', 'action')},
        {'partner_exile': ref('absent', 'action')},
        {'source_exile': ref('first')},
        {'condition': 'resolution'},
        {'clause': 'exile them'},
    ):
        a = instruction()
        a['effects'][-1]['provision'].update(change)
        invalid = deck((source(), packet(a)))
        assert invalid.gaps and not invalid.provisions
        assert len(invalid.select(Selector(0, 'card-exiled'))) == 2


def test_meld_face_cast_limit_checks_real_opponents_and_proposed_spell_value():
    face = card(FACE, 'Legendary Creature — Eldrazi Angel', LIMIT)
    graph = deck((face, face_document()))
    assert not graph.gaps
    (bound,) = graph.provisions
    facts = pp.PermissionFacts(0, 'joined', 'alice', applies=True, result_eligible=True, opponents=('bob',))
    action = pp.ProposedAction('cast', 'bob', 'spell', mana_value=3)
    for change, expected in [
        ({}, True),
        ({'mana_value': 0}, True),
        ({'mana_value': 3.5}, False),
        ({'mana_value': None}, None),
        ({'actor': 'alice'}, False),
        ({'actor': 'teammate'}, False),
        ({'actor': None}, None),
        ({'kind': 'activate'}, False),
        ({'subject': None}, None),
    ]:
        result = pp.evaluate(bound, replace(action, **change), facts)
        assert result.effect == 'prohibition' and result.applies is expected
    for change, expected in [({'opponents': None}, None), ({'controller': None}, None), ({'applies': False}, False)]:
        assert pp.evaluate(bound, action, replace(facts, **change)).applies is expected
    # An unrelated or truncated citation must never supply this restriction.
    for clause in [LIMIT[:-1], 'Unprinted restriction.']:
        invalid = deck((face, face_document(clause=clause)))
        assert invalid.gaps and not invalid.provisions


def test_permission_threshold_is_scored_on_the_actual_proposed_cast():
    from tools.whole_card_grading import verify_replays

    facts = pp.PermissionFacts(0, 'joined', 'alice', applies=True, result_eligible=True, opponents=('bob',))
    probes = [('at', 3, 'compatible'), ('above', 4, 'incompatible')]
    checks = [
        {'id': key, 'source': FACE, 'expect': expected, 'witness': f'prohibit/{mv}'} for key, mv, expected in probes
    ]

    def observe(maximum, clause=LIMIT):
        face = card(FACE, 'Legendary Creature — Eldrazi Angel', clause)
        graph = deck((face, face_document(maximum=maximum, clause=clause)))
        assert not graph.gaps
        (bound,) = graph.provisions
        rows = []
        for key, mv, _ in probes:
            action = pp.ProposedAction('cast', 'bob', 'spell', mana_value=mv)
            banned = pp.evaluate(bound, action, facts).applies
            assert banned is not None
            rows.append(
                {
                    'id': key,
                    'source': FACE,
                    'status': 'compatible' if banned else 'incompatible',
                    'proof': f'prohibit/{mv}',
                }
            )
        return {'version': 'observations-v1', 'layer': 'graph', 'delivered': [FACE], 'observations': rows, 'extras': []}

    spec = {'version': 'expectations-v1', 'layer': 'graph', 'subjects': [FACE], 'checks': checks}
    scored = verify_replays(
        {'spec': spec, 'lost': ['at'], 'invented': ['above']},
        {
            'original': observe(3),
            'equivalent': observe(3, LIMIT.replace("can't", 'cannot')),
            'narrowed': observe(2),
            'broadened': observe(4),
            'restored': observe(3),
        },
    )
    assert scored['narrowed']['missed'] == ['at']
    assert scored['broadened']['failed_exclusions'] == ['above']


def catalog() -> list[dict]:
    """Abridged public Oracle rows. Short printing IDs keep the mismatch controls legible."""
    cards = [
        source(),
        card(OTHER, 'Legendary Creature — Angel Horror'),
        card(FACE, 'Legendary Creature — Eldrazi Angel', LIMIT),
    ]
    parts = [
        {'name': c['name'], 'id': f'print-{i}', 'component': 'meld_result' if i == 2 else 'meld_part'}
        for i, c in enumerate(cards)
    ]
    return [dict(c, id=f'print-{i}', layout='meld', all_parts=[dict(p) for p in parts]) for i, c in enumerate(cards)]


def setup():
    from pipeline.transforms.strategy import meld_rules as m
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
    from pipeline.transforms.strategy.tests.test_trigger_links import record

    a, b, face = catalog()
    graph = deck(
        (a, packet(instruction())),
        (b, packet()),
        watcher('creature-enters-battlefield', fragment='t:eldrazi', token=False, origin='exile'),
        (card('Impostor', 'Creature — Shapeshifter'), packet()),
    )
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    first, second = graph.select(Selector(0, 'card-exiled'))

    def member(i):
        return Member(
            f'permanent-{i}',
            'object',
            i,
            controller='alice',
            owner='alice',
            zone='battlefield',
            token=False,
            resolution=graph.cards[i],
        )

    pair = m.Pair(member(0), member(1))

    def move(edge, obj):
        return m.Exile(
            edge,
            'action',
            obj.identity,
            replace(obj, identity=f'exile-{obj.position}', zone='exile', controller=None, resolution=None),
            True,
        )

    facts = m.MeldFacts(
        actor='alice',
        action='action',
        step='end-step',
        step_player='alice',
        trigger=pair,
        resolution=pair,
        source_exile=move(first, pair.source),
        partner_exile=move(second, pair.partner),
    )
    inputs: dict = {'catalog': (a, b, face), 'records': {FACE: record(face, face_document())}}

    return graph, bound, facts, inputs


def test_meld_one_entry_projects_to_nontoken_listener_and_keeps_both_suppliers():
    from pipeline.transforms.strategy import meld_rules as m
    from pipeline.transforms.strategy.graph_observation import observe

    graph, bound, facts, inputs = setup()
    result = m.resolve_meld(graph, bound, facts, **inputs)
    assert result.possible is True and result.exiles == (True, True)
    entry = result.entry
    assert entry and entry.output and entry.output.origin == 'exile' and entry.output.token is False
    assert entry.source_id == bound.edge.source_id and entry.action_id == bound.edge.action_id
    out = result.graph
    assert out is not graph and out.cards == graph.cards and out.sources == graph.sources
    assert not out.gaps and not out.tokens
    assert out.derived_from(entry) is bound.edge
    assert out.dependencies(entry) == graph.select(Selector(0, 'card-exiled'))
    assert not any(e.card == FACE for e, _ in out.native)
    assert not any(p.event == 'meld' for _, p in out.supplies)
    assert len(out.select(Selector(0, 'permanent-enters-battlefield'))) == 1
    (ban,) = [b for b in out.provisions if b.edge.holder == entry.key]
    assert ban.edge.oracle_id == FACE and ban.edge.object_id != entry.object_id
    action = pp.ProposedAction('cast', 'bob', 'proposal', mana_value=2)
    permission = pp.PermissionFacts(
        0, ban.edge.object_id, 'alice', applies=True, result_eligible=True, opponents=('bob',)
    )
    assert pp.evaluate(ban, action, permission).applies is True
    assert pp.evaluate(ban, action, replace(permission, source=entry.object_id)).applies is False
    seen = observe(
        out, Selector(0, 'permanent-enters-battlefield'), Selector(2, 'draw-a-card'), participant=('linked', entry.key)
    )
    assert seen.status == 'supported'
    assert [p.subject for p in seen.witnesses] == [FACE]
    seen.verify()
    assert not any(p.source == entry for p in graph.traverse().paths)


@pytest.mark.parametrize('boundary', ['trigger', 'resolution'])
@pytest.mark.parametrize('member', ['source', 'partner'])
@pytest.mark.parametrize(
    'change,expected',
    [
        ({'controller': 'bob'}, False),
        ({'owner': 'bob'}, False),
        ({'owner': None}, None),
        ({'controller': None}, None),
        ({'zone': 'graveyard'}, False),
        ({'zone': None}, None),
    ],
)
def test_meld_both_boundaries_need_ownership_control_and_presence(boundary, member, change, expected):
    from pipeline.transforms.strategy import meld_rules as m

    graph, bound, facts, inputs = setup()
    pair = getattr(facts, boundary)
    altered = replace(pair, **{member: replace(getattr(pair, member), **change)})
    result = m.resolve_meld(graph, bound, replace(facts, **{boundary: altered}), **inputs)
    assert result.possible is expected and result.entry is None
    assert result.exiles == (expected, expected)


def test_meld_receipts_require_the_actual_moves_and_new_zone_identities():
    from pipeline.transforms.strategy import meld_rules as m

    graph, bound, facts, inputs = setup()
    a, b = facts.source_exile, facts.partner_exile
    other = setup()[2].partner_exile
    assert a and b and other and facts.trigger and facts.resolution
    for move, expected in [
        (None, None),
        (replace(b, succeeded=None), None),
        (replace(b, succeeded=False), False),
        (replace(b, action='foreign'), False),
        (replace(b, edge=a.edge), False),
        (replace(b, edge=other.edge), False),
        (replace(b, before=a.before), False),
        (replace(b, after=replace(b.after, zone='graveyard')), False),
        (replace(b, after=replace(b.after, position=3)), False),
        (replace(b, after=replace(b.after, identity=b.before)), False),
        (replace(b, after=replace(b.after, identity=None)), None),
    ]:
        result = m.resolve_meld(graph, bound, replace(facts, partner_exile=move), **inputs)
        assert result.exiles == (True, expected)
        assert result.possible is expected and result.entry is None
    for changes, expected in [
        ({'source_exile': None}, None),
        ({'trigger': None}, None),
        ({'step': 'draw-step'}, False),
        ({'step_player': 'bob'}, False),
        ({'step_player': None}, None),
        ({'trigger': replace(facts.trigger, source=replace(facts.trigger.source, identity='other'))}, False),
        ({'resolution': replace(facts.resolution, partner=replace(facts.resolution.partner, resolution=None))}, None),
    ]:
        result = m.resolve_meld(graph, bound, replace(facts, **changes), **inputs)
        assert result.possible is expected and result.entry is None
    with pytest.raises(ValueError):
        m.resolve_meld(graph, setup()[1], facts, **inputs)


def test_meld_copies_and_tokens_can_be_exiled_without_supplying_the_physical_pair():
    from pipeline.transforms.strategy import meld_rules as m

    graph, bound, facts, inputs = setup()
    assert facts.resolution and facts.partner_exile
    for changes, expected in [({'position': 3}, False), ({'token': True}, False), ({'token': None}, None)]:
        pair = replace(facts.resolution, partner=replace(facts.resolution.partner, **changes))
        move = replace(facts.partner_exile, after=replace(facts.partner_exile.after, **changes))
        result = m.resolve_meld(
            graph, bound, replace(facts, trigger=pair, resolution=pair, partner_exile=move), **inputs
        )
        assert result.exiles == (True, True)
        assert result.possible is expected and result.entry is None


def test_meld_missing_catalog_and_stale_face_preserve_distinct_evidence():
    from pipeline.transforms.strategy import meld_rules as m

    graph, bound, facts, inputs = setup()
    a, b, c = inputs['catalog']
    for rows, expected in [([a, b], None), ([a, b, dict(c, all_parts=[])], None)]:
        result = m.resolve_meld(graph, bound, facts, catalog=rows, records=inputs['records'])
        assert result.exiles == (True, True) and result.possible is expected and result.entry is None
    for records in [{}, {FACE: inputs['records'][FACE].model_copy(update={'fingerprint': 'stale'})}]:
        result = m.resolve_meld(graph, bound, facts, catalog=inputs['catalog'], records=records)
        assert result.entry is not None and result.graph.gaps
        assert not [b for b in result.graph.provisions if b.edge.holder]


def test_meld_unconfirmed_exiles_are_not_successful_listener_evidence():
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    graph = deck((source(), packet(instruction())), watcher('card-exiled', origin='battlefield'))
    assert len(graph.select(Selector(0, 'card-exiled'))) == 2
    assert not [p for p in graph.traverse().paths if p.source.position == 0 and p.event == 'card-exiled']


def test_meld_confirmed_exile_keeps_its_exact_listener_and_partial_success():
    from pipeline.transforms.strategy import meld_rules as m
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    _, _, facts, inputs = setup()
    a, b, _ = inputs['catalog']
    doc = instruction()
    doc['targets'][0]['eligible']['guards'] = [
        {
            'condition': 'candidate.owner == candidate.controller',
            'slot': 'object',
            'fragment': '',
            'snapshot': 'resolution',
        }
    ]
    g = deck((a, packet(doc)), (b, packet()), watcher('card-exiled', origin='battlefield'))
    (bound,) = g.provisions
    left, right = g.select(Selector(0, 'card-exiled'))
    assert facts.source_exile and facts.partner_exile
    evidence = replace(
        facts,
        source_exile=replace(facts.source_exile, edge=left),
        partner_exile=replace(facts.partner_exile, edge=right),
    )
    for success, expected in [(True, {0, 1}), (False, {1}), (None, {1})]:
        assert evidence.source_exile
        partial = replace(evidence, source_exile=replace(evidence.source_exile, succeeded=success))
        result = m.resolve_meld(g, bound, partial, **inputs)
        assert result.exiles == (success, True)
        assert {p.position for p in result.graph.traverse().paths if p.event == 'card-exiled'} == expected


def test_meld_cannot_erase_an_exile_restriction_or_use_a_partial_partner_name():
    for change in ('partial', 'guard', 'extra'):
        doc = instruction()
        if change == 'partial':
            doc['targets'][0]['eligible']['fragment'] = 't:creature !"Bruna"'
        elif change == 'guard':
            doc['effects'][0]['guards'] = [
                {'slot': 'object', 'fragment': 't:land', 'snapshot': 'resolution', 'condition': None}
            ]
        else:
            doc['effects'].append(doc['effects'][-1].copy())
        graph = deck((source(), packet(doc)))
        assert graph.gaps and not graph.provisions


def test_meld_printing_aliases_need_reciprocal_oracle_identity():
    from pipeline.transforms.strategy import meld_rules as m

    a, b, c = catalog()
    different = dict(b, id='representative')
    assert m.meld_pair(a, different, [a, different, c]) == (True, c)
    # A same-name impostor has the listed ally's characteristics, never its Oracle identity.
    impostor = dict(b, id='other', oracle_id='clone')
    assert m.meld_pair(a, impostor, [a, b, c]) == (False, None)
    conflict = dict(c, all_parts=[*c['all_parts'][:-1], dict(c['all_parts'][-1], id=a['id'])])
    assert m.meld_pair(a, b, [a, b, conflict]) == (False, None)
    assert m.meld_pair(a, b, []) == (None, None)


def test_meld_linked_holder_is_a_card_for_the_selection_consumer():
    from pipeline.transforms.strategy import meld_rules as m
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPELL

    _, _, facts, inputs = setup()
    a, b, _ = inputs['catalog']
    chosen = named('creature', eligible=dict(OBJ, zone='battlefield', token=False, fragment='t:creature t:eldrazi'))
    spell = dict(SPELL, targets=[chosen], effects=[dict(RESULT, event='untap', subject=ref('creature'))])
    graph = deck(
        (a, packet(instruction())), (b, packet()), (card('Spell', 'Instant', 'Untap a creature.'), packet(spell))
    )
    (bound,) = graph.provisions
    left, right = graph.select(Selector(0, 'card-exiled'))
    assert facts.source_exile and facts.partner_exile
    evidence = replace(
        facts,
        source_exile=replace(facts.source_exile, edge=left),
        partner_exile=replace(facts.partner_exile, edge=right),
    )
    result = m.resolve_meld(graph, bound, evidence, **inputs)
    assert result.entry
    (ban,) = [b for b in result.graph.provisions if b.edge.holder]
    obj = Member(ban.edge.object_id, 'object', zone='battlefield', token=False)
    (untap,) = result.graph.select(Selector(2, 'untap'))
    assert result.graph.participants(untap, {'creature': (obj,)}).possible is True
    token = replace(obj, identity=f'token:{result.entry.key}')
    assert result.graph.participants(untap, {'creature': (token,)}).possible is None


def test_meld_resolved_entry_cannot_survive_an_unconfirmed_requery():
    from pipeline.transforms.strategy import meld_rules as m

    graph, bound, facts, inputs = setup()
    resolved = m.resolve_meld(graph, bound, facts, **inputs)
    assert resolved.entry
    with pytest.raises(ValueError, match='already'):
        m.resolve_meld(resolved.graph, bound, replace(facts, source_exile=None), **inputs)


def test_meld_known_foreign_print_id_does_not_supply_the_other_part():
    from pipeline.transforms.strategy import meld_rules as m

    a, b, c = catalog()
    assert m.meld_pair(a, dict(b, id=a['id']), [a, b, c]) == (False, None)
