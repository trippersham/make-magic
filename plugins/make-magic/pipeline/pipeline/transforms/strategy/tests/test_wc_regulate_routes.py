"""Exercise synthetic cast grants and split second through the direct graph."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.regulations import Regulation
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, RESULT, card, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

GRANT = 'During each of your turns, you may cast one permanent spell with mana value 2 or less from your graveyard.'
ELIGIBLE = (
    'actor == controller && actor == origin_player && origin == "graveyard" && permanent_spell && mana_value <= 2'
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def issuer(name, clause, *rules, type_line='Enchantment'):
    effects = [dict(RESULT, provision=dict(rule, kind='regulate', clause=clause)) for rule in rules]
    from pipeline.transforms.strategy.tests.test_ability_compiler import archived_packet

    return card(name, type_line, clause), archived_packet(dict(ACTION, kind='static', modifies=None, effects=effects))


def grant(name, *, scope: str | None = 'grant', clause=GRANT, timing: str | None = 'actor == turn_player'):
    return issuer(
        name,
        clause,
        {
            'operation': 'cast',
            'eligibility': ELIGIBLE,
            'timing': timing,
            'duration': 'while-source-applies',
            'consequence': {'kind': 'allow-origin', 'origin': 'graveyard'},
            'limit': {'maximum': 1, 'scope': scope, 'reset': 'turn'} if scope else None,
        },
    )


def split_second():
    text = (
        "As long as this spell is on the stack, players can't cast spells "
        "or activate abilities that aren't mana abilities."
    )
    ban = {'timing': None, 'duration': 'while-on-stack', 'consequence': {'kind': 'prohibit'}, 'limit': None}
    return issuer(
        'Interruption',
        text,
        dict(ban, operation='cast', eligibility=None),
        dict(ban, operation='activate', eligibility='!mana_ability'),
        type_line='Instant',
    )


def cast(**changes):
    from pipeline.transforms.strategy.regulations import Cast

    fields = {
        'kind': 'cast',
        'actor': 'a',
        'subject': 'obj',
        'origin': 'graveyard',
        'origin_player': 'a',
        'mana_value': 2,
        'permanent_spell': True,
    }
    return Cast(**(fields | changes))


def source(regulation, **changes):
    from pipeline.transforms.strategy.regulations import Source

    fields = {'holder': regulation.edge.object_id, 'controller': 'a', 'active': True, 'turn_player': 'a'}
    return Source(**(fields | changes))


@pytest.mark.parametrize('names', [('A', 'B'), ('B',), ('B', 'A')])
def test_grant_lookup_does_not_supply_a_cast_or_a_reverse_requirement(names):
    candidate = dict(card('Candidate', 'Creature', mana_cost='{2}'), cmc=2)
    graph = deck(
        (candidate, packet()),
        watcher('spell-cast', origin='graveyard'),
        *(grant(name) for name in names),
    )
    assert not graph.gaps
    (listener,) = graph.select(Selector(1, 'draw-a-card', trigger='spell-cast'))
    action = cast(subject='0')
    routes = graph.regulations_for(action)
    assert len(graph.regulations) == len(routes) == len(names)
    for name in names:
        (issued,) = [r for r in graph.regulations if r.edge.oracle_id == name]
        (route,) = [r for r in routes if r.edge is issued.edge]
        assert route.rule.clause == GRANT
        assert not route.edge.requires
        assert not graph.dependencies(route.edge)
        decision = route.bind(graph, action, source(route))
        assert decision.regulation.edge is issued.edge
        assert decision.permits(prior=0) is True
        assert decision.permits(prior=1) is False
    (hand,) = [
        e for e, port in graph.supplies if port.event == 'spell-cast' and e.position == 0 and port.origin == 'hand'
    ]
    assert not hand.requires and not graph.dependencies(hand)
    assert not any(port.event == 'spell-cast' and port.origin == 'graveyard' for _, port in graph.supplies)
    assert not any(path.target == listener for path in graph.traverse().paths)


@pytest.mark.parametrize(
    'proposal, facts, expected',
    [
        ({}, {}, True),
        ({'mana_value': 0}, {}, True),
        ({'mana_value': 3}, {}, False),
        ({'permanent_spell': False}, {}, False),
        ({'origin_player': 'b'}, {}, False),
        ({'origin': 'hand'}, {}, False),
        ({}, {'controller': 'b'}, False),
        ({}, {'turn_player': 'b'}, False),
        ({}, {'active': False}, False),
        ({'mana_value': None}, {}, None),
        ({}, {'turn_player': None}, None),
        ({'mana_value': None}, {'turn_player': 'b'}, False),
    ],
)
def test_grant_checks_the_spell_and_own_turn_before_usage(proposal, facts, expected):
    graph = deck(grant('A'))
    assert not graph.gaps
    action = cast(**proposal)
    (rule,) = graph.regulations_for(action)
    decision = rule.bind(graph, action, source(rule, **facts))
    assert decision.applicable is expected
    assert decision.permits(prior=0) is expected
    if expected is True:
        assert decision.permits(prior=None) is None
        assert decision.permits(prior=1) is False
        assert decision.permits(prior=0) is True


def test_same_turn_limit_follows_the_grant_across_subjects_but_not_another_holder():
    graph = deck(grant('A'), grant('B'))
    assert not graph.gaps
    from pipeline.transforms.strategy.regulations import compatible_uses

    action = cast()
    other = cast(subject='another')
    a, b = graph.regulations_for(action)
    first = a.bind(graph, action, source(a))
    again = a.bind(graph, other, source(a))
    alternative = b.bind(graph, other, source(b))
    assert first.applicable is again.applicable is alternative.applicable is True
    assert compatible_uses(graph, [first, again]) is False
    assert compatible_uses(graph, [first, alternative]) is True
    assert compatible_uses(graph, [again, first]) is False
    assert first.permits(prior=0) is True


@pytest.mark.parametrize('scope, other_source, new_controller', [('grant', True, False), ('player', False, True)])
def test_control_change_separates_player_limits_from_grant_limits(scope, other_source, new_controller):
    # This grant works on any turn so both players can use it in the same window.
    clause = 'Once each turn, you may cast a permanent spell with mana value 2 or less from your graveyard.'
    if scope == 'player':
        clause += ' This limit applies across all sources for each player.'
    graph = deck(*(grant(name, scope=scope, clause=clause, timing=None) for name in ('A', 'B')))
    assert not graph.gaps
    from pipeline.transforms.strategy.regulations import compatible_uses

    first = cast()
    second = cast(subject='another')
    transferred = cast(subject='another', actor='b', origin_player='b')
    a, b = graph.regulations_for(first)
    original = a.bind(graph, first, source(a))
    sibling = b.bind(graph, second, source(b))
    changed = a.bind(graph, transferred, source(a, controller='b'))
    assert original.applicable is sibling.applicable is changed.applicable is True
    assert compatible_uses(graph, [original, sibling]) is other_source
    assert compatible_uses(graph, [original, changed]) is new_controller


def test_equal_foreign_edge_and_crossed_holder_cannot_supply_a_grant():
    graph = deck(grant('A'), grant('B'))
    copy = deck(grant('A'), grant('B'))
    assert not graph.gaps and not copy.gaps
    action = cast()
    a, b = graph.regulations_for(action)
    (foreign,) = [r for r in copy.regulations if r.edge.oracle_id == a.edge.oracle_id]
    assert a.bind(graph, action, source(a)).applicable is True
    assert foreign.bind(copy, action, source(foreign)).applicable is True
    with pytest.raises(ValueError):
        a.bind(graph, action, source(b))
    with pytest.raises(ValueError):
        foreign.bind(graph, action, source(foreign))


def test_split_second_blocks_both_grants_and_the_ordinary_hand_route_only_while_active():
    # Isolate the ban from any need for prior-use evidence.
    text = 'During your turn, you may cast permanent spells with mana value 2 or less from your graveyard.'
    graph = deck(grant('A', scope=None, clause=text), grant('B', scope=None, clause=text), split_second())
    assert not graph.gaps
    from pipeline.transforms.strategy.regulations import resolve

    for origin in ('graveyard', 'hand'):
        action = cast(origin=origin)
        rules = graph.regulations_for(action)
        assert sorted(r.edge.oracle_id or '' for r in rules) == ['A', 'B', 'Interruption']
        active = [r.bind(graph, action, source(r)) for r in rules]
        assert resolve(graph, action, active, ordinary=origin == 'hand') is False
        assert resolve(graph, action, active[::-1], ordinary=origin == 'hand') is False
        gone = [r.bind(graph, action, source(r, active=r.edge.oracle_id != 'Interruption')) for r in rules]
        assert resolve(graph, action, gone, ordinary=origin == 'hand') is True
        with pytest.raises(ValueError):
            resolve(graph, cast(subject='unrelated', origin=origin), gone, ordinary=False)


@pytest.mark.parametrize(
    'mana, active, allowed', [(False, True, False), (True, True, True), (False, False, True), (None, True, None)]
)
def test_split_second_spares_mana_abilities(mana, active, allowed):
    graph = deck(grant('A'), split_second())
    assert not graph.gaps
    from pipeline.transforms.strategy.regulations import Activate, resolve

    action = Activate(kind='activate', actor='b', subject='perm', mana_ability=mana)
    (ban,) = graph.regulations_for(action)
    assert ban.edge.oracle_id == 'Interruption'
    decision = ban.bind(graph, action, source(ban, active=active))
    assert resolve(graph, action, [decision], ordinary=True) is allowed


def restriction():
    from pipeline.transforms.strategy.tests.test_meld import LIMIT, face_document

    return card('Restriction', 'Creature', LIMIT), face_document()


def ban_facts(route, **changes):
    from dataclasses import replace

    from pipeline.transforms.strategy.provision_permissions import PermissionFacts

    return replace(
        PermissionFacts(
            route.edge.position,
            route.edge.object_id,
            'b',
            applies=True,
            result_eligible=True,
            opponents=('a',),
            turn_player='a',
        ),
        **changes,
    )


def test_missing_ban_evidence_only_leaves_material_proposals_unknown():
    from pipeline.transforms.strategy.regulations import resolve

    graph = deck(restriction())
    assert not graph.gaps
    for value, expected in [(3, None), (None, None), (4, True)]:
        action = cast(origin='hand', mana_value=value)
        assert resolve(graph, action, [], ordinary=True) is expected
        assert resolve(graph, action, [], ordinary=False) is False


@pytest.mark.parametrize(
    'changes, expected',
    [
        ({}, False),
        ({'applies': False}, True),
        ({'result_eligible': None}, None),
        ({'source': None}, None),
        ({'opponents': ('c',)}, True),
        ({'opponents': None}, None),
        ({'turn_player': 'b', 'applies': False}, False),
    ],
)
def test_existing_ban_governs_both_grants_and_ordinary_casts(changes, expected):
    from pipeline.transforms.strategy.regulations import compatible_uses, resolve

    graph = deck(grant('A'), grant('B'), restriction())
    assert not graph.gaps
    for origin in ('hand', 'graveyard'):
        action = cast(origin=origin)
        a, b, ban = graph.discover_regulations(action)
        assert isinstance(a, Regulation) and isinstance(b, Regulation) and isinstance(ban, ProvisionRegulation)
        first, second = [r.bind(graph, action, source(r)) for r in (a, b)]
        evidence = [(action, ban.edge, ban_facts(ban, **changes))]
        for order in ([first, second], [second, first]):
            assert (
                resolve(graph, action, order, ordinary=origin == 'hand', prior=[(first, 1), (second, 0)], bans=evidence)
                is expected
            )
            if origin == 'graveyard':
                assert compatible_uses(graph, order, bans=evidence) is expected


def test_ban_evidence_cannot_cross_proposals_edges_or_holders():
    from dataclasses import replace

    from pipeline.transforms.strategy.regulations import compatible_uses, resolve

    graph = deck(grant('A'), grant('B'), restriction())
    one, two = cast(), cast()
    a, b, ban = graph.discover_regulations(one)
    assert isinstance(a, Regulation) and isinstance(b, Regulation) and isinstance(ban, ProvisionRegulation)
    first, second = a.bind(graph, one, source(a)), b.bind(graph, two, source(b))
    inactive = ban_facts(ban, applies=False)
    proof = (one, ban.edge, inactive)
    assert compatible_uses(graph, [first, second], bans=[proof]) is None
    for active, expected in [(True, False), (False, True)]:
        proofs = [proof, (two, ban.edge, ban_facts(ban, applies=active))]
        assert compatible_uses(graph, [second, first], bans=proofs[::-1]) is expected
    foreign = deck(grant('A'), grant('B'), restriction()).discover_regulations(one)[-1]
    for crossed in (
        [(two, ban.edge, inactive)],
        [(one, foreign.edge, inactive)],
        [(one, a.edge, inactive)],
        [(one, ban.edge, replace(inactive, source=a.edge.object_id))],
        [(one, ban.edge, replace(inactive, position=a.edge.position))],
        [proof, proof],
    ):
        with pytest.raises(ValueError):
            resolve(graph, one, [first, b.bind(graph, one, source(b))], ordinary=True, bans=crossed)
        with pytest.raises(ValueError):
            compatible_uses(graph, [first], bans=crossed)


def test_independent_controllers_must_agree_on_one_turn_for_one_proposal():
    from pipeline.transforms.strategy.regulations import compatible_uses, resolve

    graph = deck(grant('A'), grant('B'))
    action = cast()
    a, b = graph.regulations
    first = a.bind(graph, action, source(a))
    for turn, expected in [('a', True), ('b', False)]:
        other = b.bind(graph, action, source(b, controller='b', turn_player=turn))
        for order in ([first, other], [other, first]):
            assert resolve(graph, action, order, ordinary=False, prior=[(first, 0)]) is expected
            assert compatible_uses(graph, order) is expected


@pytest.mark.parametrize('operation', ['cast', 'activate'])
def test_turn_prohibitions_check_the_actual_operation_and_activation_source(operation):
    from pipeline.transforms.strategy.regulations import Activate, compatible_uses, resolve

    clause = "During your turn, your opponents can't cast spells or activate abilities of creatures."
    rule = {'kind': 'cast-prohibition', 'clause': clause, 'during': 'controller-turn'}
    if operation == 'activate':
        rule = dict(rule, kind='activation-prohibition', source_types=['creature'])
    ban = dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, provision=rule)])
    graph = deck(split_second(), (card('Restriction', 'Creature', clause), packet(ban)))
    assert not graph.gaps
    proposals = [(cast(origin='hand'), False)]
    if operation == 'activate':
        action = Activate(kind='activate', actor='a', subject='obj', mana_ability=False)
        proposals = [
            (action, None),
            (
                Activate(
                    kind='activate',
                    actor='a',
                    subject='obj',
                    mana_ability=False,
                    source_zone='battlefield',
                    source_types=('creature',),
                ),
                False,
            ),
            (action.model_copy(update={'source_zone': 'hand', 'source_types': ('creature',)}), True),
            (action.model_copy(update={'source_zone': 'battlefield', 'source_types': ('land',)}), True),
        ]
    for proposal, expected in proposals:
        other, route = graph.discover_regulations(proposal)
        assert isinstance(other, Regulation) and isinstance(route, ProvisionRegulation)
        for turn, result in [('b', expected), ('a', True)]:
            decisions = [other.bind(graph, proposal, source(other, active=False, turn_player=turn))]
            evidence = [(proposal, route.edge, ban_facts(route, turn_player=turn))]
            assert resolve(graph, proposal, decisions, ordinary=True, bans=evidence) is result
            assert compatible_uses(graph, decisions, bans=evidence) is result


@pytest.mark.parametrize('operation', ['cast', 'activate'])
def test_opponent_requires_relationship_evidence_for_another_controller(operation):
    from pipeline.transforms.strategy.regulations import Activate, compatible_uses, resolve

    clause = "Your opponents can't cast spells from outside their hands or activate nonmana abilities."
    rule = {
        'operation': operation,
        'duration': 'while-source-applies',
        'timing': None,
        'limit': None,
        'consequence': {'kind': 'prohibit'},
        'eligibility': 'opponent && (origin != "hand" || actor != origin_player)'
        if operation == 'cast'
        else 'opponent && !mana_ability',
    }
    graph = deck(issuer('Restriction', clause, rule))
    assert not graph.gaps
    (route,) = graph.regulations
    if operation == 'cast':
        action, exempt = cast(), cast(origin='hand')
    else:
        action = Activate(kind='activate', actor='a', subject='obj', mana_ability=False)
        exempt = action.model_copy(update={'mana_ability': True})
    for proposal, controller, opponents, expected in [
        (action, 'b', ('a',), False),
        (action, 'b', ('c',), True),
        (action, 'b', None, None),
        (action, 'b', ('either',), None),
        (action, None, ('a',), None),
        (action, 'a', None, True),
        (exempt, 'b', None, True),
    ]:
        decision = route.bind(graph, proposal, source(route, controller=controller, opponents=opponents))
        assert resolve(graph, proposal, [decision], ordinary=True) is expected
        assert compatible_uses(graph, [decision]) is expected


def test_active_ban_wins_over_an_unknown_identical_sibling():
    from pipeline.transforms.strategy.regulations import compatible_uses, resolve

    graph = deck(grant('A', scope=None), restriction(), restriction())
    assert not graph.gaps
    proposal = cast()
    grant_rule, left, right = graph.discover_regulations(proposal)
    assert isinstance(grant_rule, Regulation)
    assert left.edge.object_id != right.edge.object_id
    decision = grant_rule.bind(graph, proposal, source(grant_rule))
    for route in (left, right):
        for active, expected in [(True, False), (False, None)]:
            evidence = [(proposal, route.edge, ban_facts(route, applies=active))]
            assert resolve(graph, proposal, [decision], ordinary=False, bans=evidence) is expected
            assert compatible_uses(graph, [decision], bans=evidence) is expected
    both = [(proposal, route.edge, ban_facts(route, applies=False)) for route in (left, right)]
    assert resolve(graph, proposal, [decision], ordinary=False, bans=both) is True
    assert compatible_uses(graph, [decision], bans=both[::-1]) is True


def test_independent_sources_cannot_supply_two_turns_of_the_same_player():
    from pipeline.transforms.strategy.regulations import compatible_uses, resolve

    graph = deck(grant('A', scope=None), restriction(), restriction())
    proposal = cast()
    grant_rule, left, right = graph.discover_regulations(proposal)
    assert isinstance(grant_rule, Regulation)
    decision = grant_rule.bind(graph, proposal, source(grant_rule))
    for turn, expected in [('turn-1', True), ('turn-2', False)]:
        evidence = [
            (proposal, left.edge, ban_facts(left, applies=False, current_turn='turn-1')),
            (proposal, right.edge, ban_facts(right, applies=False, current_turn=turn)),
        ]
        assert resolve(graph, proposal, [decision], ordinary=False, bans=evidence) is expected
        assert compatible_uses(graph, [decision], bans=evidence[::-1]) is expected
