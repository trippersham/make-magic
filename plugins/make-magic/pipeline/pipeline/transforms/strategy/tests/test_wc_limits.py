"""Count proposals through the direct graph, independently of the number of proofs."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulations import Activate, compatible_uses, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, archived_packet, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA
from pipeline.transforms.strategy.tests.test_restrictions import activation
from pipeline.transforms.strategy.tests.test_wc_regulate import CAP, TEXT
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, issuer, source
from pipeline.transforms.strategy.tests.test_wc_split_second import printed


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def cap(*, operation='cast', eligibility='permanent_spell', maximum=1):
    return issuer(
        'Restriction',
        f'Each player may perform the specified operation at most {maximum} times each turn.',
        {
            'operation': operation,
            'eligibility': eligibility,
            'timing': None,
            'duration': 'while-source-applies',
            'consequence': {'kind': 'prohibit'},
            'limit': {'scope': 'player', 'maximum': maximum, 'reset': 'turn'},
        },
    )


def bind(graph, rule, action, **facts):
    return rule.bind(graph, action, source(rule, **facts))


def test_prior_belongs_to_one_offered_route_and_does_not_consume_it():
    graph = deck(grant('A'), grant('B'))
    action = cast()
    a, b = [bind(graph, r, action) for r in graph.regulations_for(action)]
    assert resolve(graph, action, [a, b], ordinary=False) is None
    assert resolve(graph, action, [a, b], ordinary=True) is True
    assert resolve(graph, action, [a, b], ordinary=False, prior=[(a, 1)]) is None
    for n, expected in [(0, True), (1, False), (0, True)]:
        assert resolve(graph, action, [b, a], ordinary=False, prior=[(a, 1), (b, n)]) is expected
    foreign = deck(grant('A'), grant('B'))
    other = bind(foreign, foreign.regulations[0], action)
    for wrong in [other, bind(graph, a.regulation, cast())]:
        with pytest.raises(ValueError):
            resolve(graph, action, [a, b], ordinary=False, prior=[(wrong, 0)])
    with pytest.raises(ValueError):
        resolve(graph, action, [a, b], ordinary=False, prior=[(a, 1), (a, 0)])


@pytest.mark.parametrize('ordinary', [False, True])
def test_player_limit_on_a_permission_also_binds_other_routes(ordinary):
    graph = deck(grant('A', scope='player'), grant('B', scope=None))
    action = cast()
    a, b = [bind(graph, r, action) for r in graph.regulations_for(action)]
    assert resolve(graph, action, [a, b], ordinary=ordinary) is None
    assert resolve(graph, action, [a, b], ordinary=ordinary, prior=[(a, 1)]) is False
    assert resolve(graph, action, [a, b], ordinary=ordinary, prior=[(a, 0)]) is True
    inactive = bind(graph, a.regulation, action, active=False)
    assert resolve(graph, action, [inactive, b], ordinary=ordinary, prior=[(inactive, 1)]) is True


@pytest.mark.parametrize('permanent, expected', [(True, False), (False, True), (None, None)])
def test_limited_prohibition_only_denies_excess_matching_casts(permanent, expected):
    graph = deck(cap(maximum=2))
    action = cast(origin='hand', permanent_spell=permanent)
    (rule,) = graph.regulations_for(action)
    d = bind(graph, rule, action)
    assert d.permits(prior=1) is True
    assert d.permits(prior=2) is expected
    assert resolve(graph, action, [d], ordinary=True, prior=[(d, 2)]) is expected
    assert resolve(graph, action, [d], ordinary=False, prior=[(d, 0)]) is False
    assert resolve(graph, action, [d], ordinary=True) is (True if permanent is False else None)


@pytest.mark.parametrize('mana, expected', [(True, True), (False, False), (None, None)])
def test_nonmana_limit_counts_matching_activations_across_holders(mana, expected):
    graph = deck(cap(operation='activate', eligibility='!mana_ability'))
    (rule,) = graph.regulations
    a = Activate(kind='activate', actor='a', subject='one', mana_ability=False)
    b = a.model_copy(update={'subject': 'two', 'mana_ability': mana})
    one, two = (bind(graph, rule, proposal) for proposal in (a, b))
    assert compatible_uses(graph, [one, one]) is True
    assert compatible_uses(graph, [one, two]) is expected
    assert compatible_uses(graph, [two, one]) is expected
    assert compatible_uses(graph, [one, bind(graph, rule, b.model_copy(update={'actor': 'b'}))]) is True


@pytest.mark.parametrize(
    'changes, expected',
    [({'mana_value': 3}, True), ({'mana_value': None}, None), ({'origin': 'hand'}, True), ({}, False)],
)
def test_player_cap_rechecks_its_own_eligibility_on_the_other_grant(changes, expected):
    other = issuer(
        'B',
        'You may cast spells as though they had flash.',
        {
            'operation': 'cast',
            'eligibility': None,
            'timing': None,
            'duration': 'while-source-applies',
            'consequence': {'kind': 'allow-timing'},
            'limit': None,
        },
    )
    graph = deck(grant('A', scope='player'), other)
    a, b = graph.regulations
    one = bind(graph, a, cast())
    two = bind(graph, b, cast(**changes))
    assert compatible_uses(graph, [one, two]) is expected
    assert compatible_uses(graph, [two, one]) is expected


def test_alternatives_for_one_proposal_do_not_spend_both_grants():
    graph = deck(grant('A'), grant('B'))
    a, b = graph.regulations
    first = cast()
    either = [bind(graph, r, first) for r in (a, b)]
    second = bind(graph, a, cast())
    assert compatible_uses(graph, [*either, second]) is True
    assert compatible_uses(graph, [*either, second, bind(graph, b, cast())]) is False
    assert compatible_uses(graph, [bind(graph, a, first, active=False), either[1]]) is True
    with pytest.raises(ValueError):
        compatible_uses(graph, [replace(second, regulation=replace(a, rule=b.rule))])


def test_intrinsic_activation_limit_survives_control_change():
    graph = activation(CAP, text=TEXT)
    (rule,) = graph.regulations
    a = Activate(
        kind='activate', actor='a', subject=rule.edge.object_id, ability=rule.edge.source_id, mana_ability=False
    )
    one = bind(graph, rule, a)
    two = bind(graph, rule, a.model_copy(update={'actor': 'b'}), controller='b')
    for active in (True, None, False):
        assert compatible_uses(graph, [bind(graph, rule, a, active=active)]) is active
    assert compatible_uses(graph, [one, two]) is False
    assert resolve(graph, a, [one], ordinary=True) is None
    assert resolve(graph, a, [one], ordinary=True, prior=[(one, 0)]) is True
    assert resolve(graph, a, [one], ordinary=True, prior=[(one, 1)]) is False


@pytest.mark.parametrize('proofs', [(), ('a',), ('b',), ('a', 'b')])
def test_intrinsic_limit_counts_activations_even_when_only_another_rule_is_supplied(proofs):
    bell = card('Bell', 'Artifact', '{T}: Draw a card. ' + TEXT)
    draw = dict(ACTIVATE, moves_library=True, requires=[CAP], effects=[DRAW])
    graph = deck((bell, packet(draw)), printed())
    assert not graph.gaps
    (limit,) = [r for r in graph.regulations if r.rule.kind == 'activation-limit']
    a = Activate(
        kind='activate', actor='a', subject=limit.edge.object_id, ability=limit.edge.source_id, mana_ability=False
    )
    b = a.model_copy(update={'actor': 'b'})
    (ban,) = [r for r in graph.regulations_for(a) if r != limit]
    uses = []
    for action in (a, b):
        decisions = [bind(graph, ban, action, active=False)]
        if action.actor in proofs:
            decisions.append(bind(graph, limit, action, controller=action.actor))
        assert compatible_uses(graph, decisions * 2) is True
        uses.extend(decisions)
    assert [compatible_uses(graph, order) for order in (uses, uses[::-1])] == [False, False]
    assert compatible_uses(graph, [bind(graph, ban, a, active=False)]) is True


def test_missing_ability_matters_only_when_it_could_exceed_the_holders_limit():
    bell = card('Bell', 'Artifact', f'{{T}}: Draw a card. {TEXT}\n{{T}}: Draw a card.')
    draw = dict(ACTIVATE, moves_library=True, effects=[DRAW])
    graph = deck((bell, packet(dict(draw, requires=[CAP]), dict(draw, line=2))), printed())
    assert not graph.gaps
    (limit,) = [r for r in graph.regulations if r.rule.kind == 'activation-limit']
    (sibling,) = graph.select(Selector(0, 'draw-a-card', line=2))
    action = Activate(
        kind='activate', actor='a', subject=limit.edge.object_id, ability=limit.edge.source_id, mana_ability=False
    )
    (ban,) = [r for r in graph.regulations_for(action) if r != limit]
    first = bind(graph, ban, action, active=False)
    proof = bind(graph, limit, action)
    repeat = bind(graph, ban, action.model_copy(), active=False)
    other = bind(graph, ban, action.model_copy(update={'ability': sibling.source_id}), active=False)
    unknown = bind(graph, ban, action.model_copy(update={'ability': None}), active=False)
    assert compatible_uses(graph, [first, proof]) is True
    assert compatible_uses(graph, [first, repeat]) is False
    assert compatible_uses(graph, [first, other]) is True
    assert compatible_uses(graph, [unknown, unknown]) is True
    assert compatible_uses(graph, [first, repeat, unknown]) is False
    assert compatible_uses(graph, [first, unknown]) is None
    assert compatible_uses(graph, [unknown, proof]) is None


def test_intrinsic_limit_keeps_sibling_abilities_and_other_holders_independent():
    twice = dict(CAP, maximum=2, clause='Activate only twice each turn.')
    text = f'{{T}}: Draw a card. {twice["clause"]}\n{ADD} {twice["clause"]}'
    draw = dict(ACTIVATE, moves_library=True, requires=[twice], effects=[DRAW])
    mana = dict(ACTIVATE, line=2, requires=[twice], effects=[MANA])
    bells = [(card(name, 'Artifact', text), packet(draw, mana)) for name in ('Bell', 'Chime')]
    graph = deck(*bells, printed())
    assert not graph.gaps
    limits = [r for r in graph.regulations if r.rule.kind == 'activation-limit']
    assert len(limits) == 4
    uses = []
    for limit in limits:
        edge = limit.edge
        action = Activate(
            kind='activate',
            actor='a',
            subject=edge.object_id,
            ability=edge.source_id,
            mana_ability=edge.is_mana_ability,
        )
        (ban,) = [r for r in graph.regulations_for(action) if r != limit]
        uses.extend(bind(graph, ban, action.model_copy(), active=False) for _ in range(2))
    assert compatible_uses(graph, uses) is True
    repeat = bind(graph, uses[0].regulation, uses[0].action.model_copy(), active=False)
    assert compatible_uses(graph, [*uses, repeat]) is False


def test_omitting_a_player_restriction_cannot_license_an_excess_use():
    graph = deck(cap(), grant('B', scope=None))
    limit, other = graph.regulations
    first, second = cast(), cast()
    uses = [bind(graph, other, action) for action in (first, second)]
    assert compatible_uses(graph, uses[:1]) is True
    assert compatible_uses(graph, uses) is None
    active = bind(graph, limit, first)
    assert compatible_uses(graph, [*uses, active]) is False
    assert compatible_uses(graph, [*uses, bind(graph, limit, first, active=False)]) is True
    changed = bind(graph, limit, cast(), active=False)
    assert compatible_uses(graph, [active, changed, *uses]) is None
    assert compatible_uses(graph, [*uses, changed, active]) is None


def test_single_activation_cannot_evade_a_spent_limit_by_omitting_the_ability():
    from pipeline.transforms.strategy.ability_migration import cost_declaration

    bell = card('Bell', 'Artifact', f'{{T}}: Draw a card. {TEXT}\n{{T}}: Draw a card.')
    cost = ACTIVATE['cost']
    assert isinstance(cost, dict)
    draw = dict(ACTIVATE, cost=cost_declaration(cost), moves_library=True, effects=[DRAW])
    graph = deck((bell, archived_packet(dict(draw, requires=[CAP]), dict(draw, line=2))))
    (limit,) = graph.regulations
    (sibling,) = graph.select(Selector(0, 'draw-a-card', line=2))

    def check(ability, holder=limit.edge.object_id, count=1):
        action = Activate(kind='activate', actor='a', subject=holder, ability=ability, mana_ability=False)
        decisions = [bind(graph, rule, action) for rule in graph.regulations_for(action)]
        return resolve(graph, action, decisions, ordinary=True, prior=[(d, count) for d in decisions])

    assert check(limit.edge.source_id) is False
    assert check(sibling.source_id) is True
    assert check(None, holder='other') is True
    assert check(None, count=0) is True
    assert check(None) is None


def test_single_activation_missing_an_ability_and_limit_decision_is_unresolved():
    graph = activation(CAP, text=TEXT)
    (limit,) = graph.regulations
    action = Activate(kind='activate', actor='a', subject=limit.edge.object_id, mana_ability=False)
    assert resolve(graph, action, (), ordinary=False) is False
    assert resolve(graph, action, (), ordinary=True) is None
