"""An immediate offer fixes only the destination of its own mandatory fallback."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import immediate_exile
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_entry_projection import listener
from pipeline.transforms.strategy.tests.test_wc_immediate_exile import issuer, route, use

HAND = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.destination == "hand"'}
RETURN = Selector(0, 'card-moved-from-exile')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def draft(*guards):
    owner, original = issuer()
    doc = original.model_dump(mode='json', by_alias=True)
    hand = doc['abilities'][0]['effects'][-1]
    hand.update(conditions=['if it was not cast this way'], guards=list(guards))
    return owner, doc


def build(*guards):
    owner, doc = draft(*guards)
    return deck(
        (owner, Extraction.model_validate(doc)),
        (dict(card('Candidate', 'Creature', mana_cost='{3}'), cmc=3), packet()),
        listener('card-moved-from-exile', origin='exile', destination='hand'),
    )


@pytest.mark.parametrize(
    'condition', [HAND['condition'], '"hand" == event.destination', 'event.destination in ["hand"]']
)
def test_destination_has_one_relationship_and_retains_its_declared_proof(condition):
    guard = dict(HAND, condition=condition)
    plain, guarded = build(), build(guard)
    assert not plain.gaps and not guarded.gaps
    (hand,) = guarded.select(RETURN)
    (exile,) = guarded.select(Selector(0, 'card-exiled'))
    assert guarded.dependency_roles(hand) == {'subject': (exile,), 'after': (exile,)}
    assert hand.output and hand.output.destination == 'hand'
    result = hand.printed_result
    assert result and result.optional is False and result.conditions == ['if it was not cast this way']
    assert [g.model_dump() for g in result.guards] == [guard]
    proof = result.guards[0].as_guard()
    assert proof.check({'destination': 'hand'}, {}) is True
    assert proof.check({'destination': 'library'}, {}) is False
    assert proof.check({}, {}) is None
    before, after = plain.traverse(), guarded.traverse()
    delta = compare_graphs(before, after)
    assert not delta.abilities.lost and not delta.abilities.gained
    assert len(delta.abilities.matched) == len(plain.abilities)
    assert snapshot(before) == snapshot(after) == snapshot(build(guard).traverse())


@pytest.mark.parametrize(
    'guard',
    [
        dict(HAND, condition='event.destination == "library"'),
        dict(HAND, condition='event.actor == "opponent"'),
        dict(HAND, condition='event.destination == "hand" && event.token'),
        dict(HAND, condition='event.destination == "hand" || event.token'),
        dict(HAND, condition='event.destination == "hand" && (event.token || !event.token)'),
        dict(HAND, slot='source'),
        dict(HAND, snapshot='resolution'),
        dict(HAND, fragment='t:creature'),
    ],
)
def test_an_extra_restriction_or_different_scope_cannot_disappear(guard):
    graph = build(HAND, guard)
    assert graph.gaps and not graph.regulations
    assert not build(HAND).gaps


def test_invalid_cel_cannot_reach_projection():
    _, doc = draft(dict(HAND, condition='event.destination == "hand" && event.unknown'))
    with pytest.raises(ValidationError, match='unknown'):
        Extraction.model_validate(doc)


@pytest.mark.parametrize(
    'index,change',
    [
        (0, {'subject': ref('opponent')}),
        (0, {'library_owner': ref('opponent')}),
        (1, {'guards': [HAND]}),
        (4, {'optional': None}),
        (4, {'optional': True}),
        (4, {'subject': ref('find', 'found')}),
        (4, {'after': [ref('find', 'action')]}),
        (4, {'check': [{'participant': ref('away'), 'guard': HAND}]}),
    ],
)
def test_the_destination_cannot_prove_a_different_action_or_participant(index, change):
    owner, doc = draft(HAND)
    doc['abilities'][0]['effects'][index].update(change)
    graph = deck((owner, Extraction.model_validate(doc)))
    assert graph.gaps and not graph.regulations
    assert not build(HAND).gaps


def test_two_offers_cannot_claim_one_guarded_return():
    owner, doc = draft(HAND)
    effects = doc['abilities'][0]['effects']
    effects.insert(3, effects[3])
    graph = deck((owner, Extraction.model_validate(doc)))
    assert graph.gaps and not graph.regulations
    assert not build(HAND).gaps


@pytest.mark.parametrize('guards', [(), (HAND,)])
def test_only_the_bound_occurrence_can_return_and_missing_facts_stay_unknown(guards):
    graph = build(*guards)
    assert not graph.gaps
    window, member, price = route(graph)
    decision = window.decision
    (hand,) = graph.select(RETURN)

    def fallback(view, proposal):
        decline = use(view, window, proposal, None, False)
        return immediate_exile.fallback(view, decision, proposal, decline)

    receipt = fallback(graph, member)
    assert receipt and receipt.completed and receipt.facts['destination'] == 'hand'
    for elected in (True, None):
        result = use(graph, window, member, price, elected)
        assert immediate_exile.fallback(graph, decision, member, result) is None
    for event in ('search-library', 'card-exiled', 'card-moved-from-exile'):
        (edge,) = graph.select(Selector(0, event))
        missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not edge))
        assert fallback(missing, member) is None
        assert fallback(graph, member) == receipt
    for changed in (
        replace(member, occurrence=None),
        replace(member, occurrence='other'),
        replace(member, exiled=None),
    ):
        assert fallback(graph, changed) is None
    scoped = immediate_exile.project(graph, decision, member, use(graph, window, member, None, False))
    target = Selector(2, 'draw-a-card')
    assert observe(graph, RETURN, target, participant=1).status == 'unknown'
    assert observe(scoped, RETURN, target, participant=1).status == 'supported'
    pending = replace(receipt, completed=False)
    for key, wrong in [('destination', 'library'), ('actor', 'opponent'), ('occurrence', 'other'), ('cast_id', 'late')]:
        incomplete = {k: v for k, v in pending.facts.items() if k != key}
        assert scoped.bind_pending(hand, replace(pending, facts=incomplete))[0] is None
        assert scoped.bind_pending(hand, replace(pending, facts=pending.facts | {key: wrong}))[0] is False
        assert scoped.bind_pending(hand, pending)[0] is True
    assert fallback(graph, member) == receipt


def test_a_foreign_or_ambiguous_return_cannot_supply_the_decline():
    graph = build(HAND)
    window, member, price = route(graph)
    (hand,) = graph.select(RETURN)
    (foreign,) = build().select(RETURN)
    other = replace(hand, branch=hand.branch + '-other')
    siblings = tuple(edge for edge in graph.abilities if edge is not hand)

    def declined(view):
        result = use(view, window, member, None, False)
        return immediate_exile.fallback(view, window.decision, member, result)

    assert declined(graph)
    for candidates in [(foreign,), (hand, other), (other, hand)]:
        ambiguous = replace(graph, abilities=(*siblings, *candidates))
        assert use(ambiguous, window, member, price).possible is True
        assert declined(ambiguous) is None
        assert declined(graph)


@pytest.mark.parametrize('role', ['search-library', 'card-exiled', 'offer', 'card-moved-from-exile'])
def test_each_supplier_must_share_the_offer_route_even_after_projection(role):
    graph = build(HAND)
    (grant,) = graph.regulations
    edge = grant.edge if role == 'offer' else graph.select(Selector(0, role))[0]
    window, member, _ = route(graph)
    decline = use(graph, window, member, None, False)
    returned = immediate_exile.project(graph, window.decision, member, decline)

    def check(view, possible, expected):
        # Rediscover on this graph so the exile receipt belongs to its own supplier.
        window, member, price = route(view)
        decision = window.decision
        paid = use(view, window, member, price)
        assert paid.possible is possible
        assert paid.cast is (price.receipt if possible else None)
        declined = use(view, window, member, None, False)
        receipt = immediate_exile.fallback(view, decision, member, declined)
        assert (receipt is not None) is (expected == 'supported')
        scoped = immediate_exile.project(view, decision, member, declined)
        heard = observe(scoped, RETURN, Selector(2, 'draw-a-card'), participant=1)
        assert heard.status == expected
        assert len(heard.witnesses) == int(expected == 'supported')

    check(graph, True, 'supported')
    assert edge.declaration
    changes = [
        replace(edge, payment_id=(0, 123)),
        replace(edge, route_index=17),
        replace(edge, route_index=None),
        replace(edge, mode='other'),
        replace(edge, action_id=None),
        replace(edge, occurrence=2),
        replace(edge, holder=(0, 1, 'other')),
        replace(edge, declaration=edge.declaration.model_copy()),
    ]
    if edge.after:
        changes.append(replace(edge, after=()))
    if role == RETURN.event:
        changes.append(replace(edge, branch='missing-port'))
    for altered in changes:
        changed = tuple(altered if e is edge else e for e in graph.abilities)
        for base in (graph, returned):
            check(replace(base, abilities=changed), True if role == RETURN.event else None, 'unknown')
    check(graph, True, 'supported')


@pytest.mark.parametrize('field', ['action_id', 'route_index'])
def test_missing_action_or_route_on_every_result_is_not_a_match(field):
    graph = build(HAND)
    (grant,) = graph.regulations
    view = replace(
        graph,
        abilities=tuple(
            replace(e, **{field: None}) if e.declaration is grant.edge.declaration else e for e in graph.abilities
        ),
    )
    window, member, price = route(view)
    assert use(view, window, member, price).possible is None
    declined = use(view, window, member, None, False)
    assert immediate_exile.fallback(view, window.decision, member, declined) is None


@pytest.mark.parametrize('event', ['search-library', 'card-exiled'])
def test_an_ambiguous_supplier_cannot_supply_a_new_exile(event):
    graph = build(HAND)
    (edge,) = graph.select(Selector(0, event))
    other = replace(edge, branch=edge.branch + '-other')

    def can_cast(*extras):
        view = replace(graph, abilities=(*graph.abilities, *extras))
        window, member, price = route(view)
        return use(view, window, member, price).possible

    assert can_cast() is True
    assert can_cast(other) is None
    assert can_cast(replace(other, route_index=17)) is True
    assert can_cast() is True


@pytest.mark.parametrize('role', ['spell-cast', 'permanent-sacrificed'])
@pytest.mark.parametrize(
    'change',
    [{'payment_id': None}, {'action_id': (0, 123)}, {'mode': 'foreign'}, {'route_index': 17}, {'cost': None}],
)
def test_the_keyword_payment_must_survive_on_its_own_cast_route(role, change):
    graph = build(HAND)
    window, member, price = route(graph)
    (edge,) = graph.select(Selector(0, role))
    altered = replace(edge, **change)
    view = replace(
        graph,
        abilities=tuple(altered if e is edge else e for e in graph.abilities),
        payments=tuple(altered if e is edge else e for e in graph.payments),
    )
    assert use(graph, window, member, price).cast is price.receipt
    uncertain = use(view, window, member, price)
    assert uncertain.possible is None and uncertain.cast is None
    assert immediate_exile.fallback(view, window.decision, member, uncertain) is None
    declined = use(view, window, member, None, False)
    assert immediate_exile.fallback(view, window.decision, member, declined)
    assert use(graph, window, member, price).cast is price.receipt


@pytest.mark.parametrize(
    'change',
    [{'holder': (0, 9, 'other')}, {'mode': 'other'}, {'route_index': 9}, {'action_id': (0, 66)}],
)
def test_losing_one_offer_does_not_clear_another_routes_movement(change):
    graph = build(HAND)
    window, member, _ = route(graph)
    decline = use(graph, window, member, None, False)
    returned = immediate_exile.project(graph, window.decision, member, decline)
    (hand,) = graph.select(RETURN)
    assert hand.output
    original = returned._movements[hand.key]
    assert original[0] is True
    sibling = replace(hand, branch='sibling', after=('other',), from_results=('other',), **change)
    conflict = replace(hand, mode='damaged')
    damaged = replace(
        returned,
        abilities=(*(conflict if e is hand else e for e in graph.abilities), sibling),
        _ordinary=(*graph._ordinary, (sibling, hand.output)),
        _movements={**returned._movements, sibling.key: original},
    )
    reprojected = immediate_exile.project(damaged, window.decision, member, decline)
    assert reprojected._movements[hand.key] == (None, None)
    assert reprojected._movements[sibling.key] == original
    assert returned._movements[hand.key] == original
    assert immediate_exile.project(graph, window.decision, member, decline)._movements[hand.key] == original


@pytest.mark.parametrize('movement', ['search-library', 'card-exiled', 'card-moved-from-exile'])
def test_two_active_offers_keep_separate_movement_witnesses_on_reprojection(movement):
    from pipeline.transforms.strategy.tests.test_wc_immediate_exile import evaluate, source

    owner, doc = draft(HAND)
    other = card('Another offer', 'Sorcery', owner['oracle_text'], mana_cost=owner.get('mana_cost'))
    graph = deck(
        (owner, Extraction.model_validate(doc)),
        (dict(card('Candidate', 'Creature', mana_cost='{3}'), cmc=3), packet()),
        listener('card-moved-from-exile', origin='exile', destination='hand'),
        (other, Extraction.model_validate(doc)),
    )
    assert not graph.gaps
    window, candidate, _ = route(graph)
    action = window.decision.action

    def project(view, position):
        decisions = [offer.bind(view, action, source(offer)) for offer in view.regulations_for(action)]
        (decision,) = [d for d in decisions if d.regulation.edge.position == position]
        occurrence = f'use-{position}'
        exile = immediate_exile.exile(
            view, decision, candidate.found, nonempty=True, window='first', occurrence=occurrence
        )
        proposed = replace(candidate, exiled=exile, occurrence=occurrence, spell=None, bargained=None, payments=())
        offered = replace(window, decision=decision)
        decline = evaluate(view, offered, decisions, proposed, None, elected=False, legal_spell=True)
        return immediate_exile.project(view, decision, proposed, decline)

    def statuses(view):
        draw = Selector(2, 'draw-a-card')
        return tuple(observe(view, Selector(i, 'card-moved-from-exile'), draw, participant=1).status for i in (0, 3))

    both = project(project(graph, 3), 0)
    assert statuses(both) == ('supported', 'supported')
    (hand,) = both.select(RETURN)
    damaged = replace(both, abilities=tuple(e if e is not hand else replace(e, mode='other') for e in both.abilities))
    assert statuses(project(damaged, 0)) == ('unknown', 'supported')
    assert statuses(project(both, 0)) == ('supported', 'supported')

    # Retaining a previous decision on the other offer needs the same proof
    # as evaluating it again. Its movement cannot switch to another route.
    (supplier,) = both.select(Selector(0, movement))
    crossed = replace(supplier, route_index=77)
    split = replace(
        both,
        abilities=tuple(crossed if e is supplier else e for e in both.abilities),
        _ordinary=tuple((crossed if e is supplier else e, port) for e, port in both._ordinary),
    )
    for last in (0, 3):
        view = project(split, last)
        assert statuses(view) == ('unknown', 'supported')
        assert statuses(project(both, last)) == ('supported', 'supported')
