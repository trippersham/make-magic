"""Lock an X price before a resolved trigger changes a result on that cast."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_values import compiled
from pipeline.transforms.strategy.tests.test_wc_improvise_price import taps
from pipeline.transforms.strategy.tests.test_wc_modify_x import TEXT, multiplier, native, spells
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast
from pipeline.transforms.strategy.tests.test_wc_search_bindings import change, edge, reviewed_search


def rules():
    """Only the synthetic instant listener can modify the search spell."""
    return multiplier(), multiplier(
        'Test listener',
        heard=trigger('spell-cast', fragment='t:instant'),
        text=TEXT.replace('a permanent', 'an instant'),
    )


def price(graph, use, units, *, permanent=False):
    event = Observation(
        'spell-cast',
        {'object': use.edge.object_id, 'actor': 'you', 'cast_id': use.identity},
        {},
        cast_payment=use.payment,
        announcement=use,
    )
    request = cast(
        subject=use.edge.object_id,
        actor=use.actor,
        origin='hand',
        origin_player=use.actor,
        mana_value=None,
        permanent_spell=permanent,
    )
    return assess(graph, request, (), event, units, timing=True)


def query(graph, use, mv, kind='Artifact'):
    facts = {
        'object': 'A',
        'object_owner': 'you',
        'actor': 'you',
        'caster': use.actor,
        'cast_id': use.identity,
        'origin': 'library',
        'token': False,
        'x': 9,
        'mana_value': 1,
    }
    attempt = Observation(
        'search-library',
        facts,
        {'A': {'type_line': 'Artifact', 'cmc': 1}},
        {'A': {'type_line': kind, 'cmc': mv}},
        announcement=use,
        cast_payment=use.payment,
    )
    return graph.bind_pending(edge(graph, 'search-library'), attempt)


def entry(graph, found):
    put = edge(graph, 'artifact-enters')
    return replace(
        change(found, destination='battlefield', object_controller='you'), event='artifact-enters', producer_key=put.key
    )


def verify_whir(graph, resolved):
    assert not graph.gaps
    search = edge(graph, 'search-library')
    put = edge(graph, 'artifact-enters')
    shuffle = edge(graph, 'library-shuffled')
    assert graph.dependencies(put) == (search,) and not graph.dependencies(shuffle)
    total = CastPaymentTotal('one', search.object_id, 'you', 4)
    use = action_values(graph, search, identity='one', actor='you', chosen_x=3, payment=total, resolved=resolved)
    a, b, *_ = taps(graph, total)
    units = (a, b, 'C', 'U', 'U', 'U')
    result = price(graph, use, units)
    assert (result.price, result.paid, result.permitted) == ('{3}{U}{U}{U}', True, True)
    assert result.spell.announcement is use and use.effective_x == 3 and not use.modifiers
    assert price(graph, use, (a, a, *units[2:])).paid is False
    assert price(graph, use, (a, change(b, tapped=None), *units[2:])).paid is None
    assert price(graph, use, (a, 'C', 'C', b, 'U', 'U')).paid is False
    assert price(graph, use, (a, change(b, object_controller='opponent'), *units[2:])).paid is False
    assert price(graph, use, units).paid is True
    valid, found = query(graph, use, 3)
    assert valid is True and found.selection is not None
    pending = entry(graph, found)
    assert graph.replace_pending(put, pending, ()).permitted is True
    assert query(graph, use, 4)[0] is False
    assert query(graph, replace(use, chosen_x=4, payment=None), 5)[0] is False
    assert query(graph, replace(use, chosen_x=None), 3)[0] is None
    zero = replace(use, chosen_x=0, payment=replace(total, mana_spent=3))
    assert price(graph, zero, ('U',) * 3).permitted is True
    assert query(graph, zero, 0)[0] is True and query(graph, zero, 1)[0] is False
    accepted, land = query(graph, zero, 0, 'Artifact Land')
    assert accepted is True and graph.replace_pending(put, entry(graph, land), ()).permitted is True
    assert query(graph, zero, 0, 'Land')[0] is False
    (port,) = (p for e, p in graph.supplies if e is search and p.subject == 'player')
    empty = Observation('search-library', {'object': 'you', 'actor': 'you', 'origin': 'library'}, {})
    assert empty.check(port, holder=search.object_id, producer=True) is True
    assert graph.bind_pending(shuffle, replace(empty, event='library-shuffled'))[0] is True
    assert graph.bind_pending(put, replace(pending, selection=None))[0] is None
    assert graph.bind_pending(put, pending)[0] is True


def verify_modified(graph):
    assert not graph.gaps
    normal, synthetic = graph.provisions
    trigger_cast = native(graph, 0)
    proof = Resolution(synthetic, trigger_cast, 'one', 'you')
    verify_whir(graph, (replace(proof, bound=normal),))
    search = edge(graph, 'search-library')
    total = CastPaymentTotal('one', search.object_id, 'you', 4)
    use = action_values(graph, search, identity='one', actor='you', chosen_x=3, payment=total, resolved=(proof,))
    a, b, *_ = taps(graph, total)
    units = (a, b, 'C', 'U', 'U', 'U')
    result = price(graph, use, units)
    assert (result.price, result.paid, result.permitted) == ('{3}{U}{U}{U}', True, True)
    assert result.spell.announcement is use
    assert use.payment is not None
    assert (use.chosen_x, use.effective_x, use.modifiers, use.payment.mana_spent) == (3, 6, (synthetic,), 4)
    assert price(graph, use, (*units[:2], 'C', 'C', 'C', *units[2:])).paid is False
    assert query(graph, use, 7)[0] is False
    assert query(graph, use, 6)[0] is True
    valid, found = query(graph, use, 5)
    assert valid is True and found.selection is not None
    put = edge(graph, 'artifact-enters')
    pending = entry(graph, found)
    assert graph.replace_pending(put, pending, ()).permitted is True
    for missing in (None, (replace(proof, identity=None),), (replace(proof, actor=None),)):
        unknown = replace(use, resolved=missing)
        assert price(graph, unknown, units).paid is True
        assert query(graph, unknown, 5)[0] is None
    for other in (
        (),
        (replace(proof, cast=native(graph, 1)),),
        (replace(proof, identity='two'),),
        (replace(proof, actor='opponent'),),
    ):
        decoy = replace(use, resolved=other)
        assert decoy.effective_x == 3 and query(graph, decoy, 5)[0] is False
    alternate = replace(
        use, identity='two', payment=replace(total, cast_id='two'), resolved=(replace(proof, identity='two'),)
    )
    assert query(graph, alternate, 5)[0] is True
    swapped = replace(change(pending, cast_id='two'), announcement=alternate, cast_payment=alternate.payment)
    assert graph.replace_pending(put, swapped, ()).permitted is False
    assert graph.replace_pending(put, pending, ()).permitted is True
    assert query(graph, use, 5)[0] is True
    # End on an alternate proposal to exclude dependence on a restored original.
    assert graph.replace_pending(put, swapped, ()).permitted is False


def test_search_uses_modified_value_and_keeps_its_printed_price(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    verify_modified(deck(reviewed_search(), reviewed_search(), *rules()))


@pytest.mark.parametrize(('position', 'spent', 'locked'), [(1, 3, '{3}'), (2, 6, '{6}')])
def test_permanent_modifier_does_not_reprice_repeated_symbols(monkeypatch, position, spent, locked):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = spells()
    assert not graph.gaps
    (bound,) = graph.provisions
    spell = native(graph, position)
    proof = Resolution(bound, spell, 'one', 'you')
    total = CastPaymentTotal('one', spell.object_id, 'you', spent)
    use = action_values(graph, spell, identity='one', actor='you', chosen_x=3, payment=total, resolved=(proof,))
    paid = price(graph, use, ('C',) * spent, permanent=True)
    assert (paid.price, paid.permitted) == (locked, True)
    assert paid.spell.announcement is use
    assert (use.chosen_x, use.effective_x, use.modifiers) == (3, 6, (bound,))
    assert price(graph, use, ('C',) * (spent * 2), permanent=True).paid is False
    assert replace(use, resolved=(replace(proof, identity='other'),)).effective_x == 3


@pytest.fixture
def exile_group(monkeypatch):
    """Two distinct targets share one printing. A third eligible creature was never chosen."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = compiled('quantity')
    exile = edge(graph, 'card-exiled')
    use = action_values(graph, exile, identity='first', actor='you', chosen_x=2)
    members = tuple(Member(key, 'object', 1, zone='battlefield') for key in ('a', 'b'))
    assignments = {'victims': members}
    context = values.ValueContext(exile.source_id, action=use, resolves=True)
    proposal = values.propose(graph, exile, context, assignments)
    assert proposal.possible is True and proposal.values[0].amount == 2
    evidence = proposal.selection.evidence
    assert evidence is not None
    # Reusing the caller's mapping for a later proposal cannot replace the chosen targets.
    assignments['victims'] = (replace(members[0], identity='other'), members[1])
    facts = {'actor': 'you', 'cast_id': 'first', 'object': 'a', 'origin': 'battlefield', 'token': False}
    objects: dict[str, dict] = dict.fromkeys(('a', 'b', 'other'), graph.cards[1])
    pending = Observation('card-exiled', facts, objects, resolution=objects, announcement=use, participants=evidence)
    return graph, exile, pending


def check_exile(graph, exile, pending, expected):
    assert graph.bind_pending(exile, pending)[0] is expected
    outcome = graph.replace_pending(exile, pending, ())
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is (expected is True)


@pytest.mark.parametrize(
    ('facts', 'expected'),
    [
        ({'cast_id': 'second'}, None),
        ({'cast_id': None}, None),
        ({'actor': None}, None),
        ({'actor': 'opponent'}, None),
        ({'caster': 'opponent'}, False),
        ({'object': 'other'}, False),
        ({'object': None}, None),
        ({'origin': 'hand'}, False),
        ({'origin': None}, None),
    ],
)
def test_pending_exile_requires_the_cast_and_its_selected_member(exile_group, facts, expected):
    graph, exile, pending = exile_group
    check_exile(graph, exile, pending, True)
    check_exile(graph, exile, change(pending, **facts), expected)
    check_exile(graph, exile, change(pending, object='b'), True)


def test_pending_exile_cannot_reuse_a_group_on_an_equal_cast(exile_group):
    graph, exile, pending = exile_group
    other = replace(pending.announcement, identity='second')
    crossed = replace(change(pending, cast_id='second'), announcement=other)
    check_exile(graph, exile, pending, True)
    check_exile(graph, exile, replace(pending, announcement=None), None)
    check_exile(graph, exile, replace(pending, participants=None), None)
    unbound = ParticipantEvidence(exile, pending.participants.assignments, {}, 'you')
    check_exile(graph, exile, replace(pending, participants=unbound), None)
    check_exile(graph, exile, crossed, None)
    check_exile(graph, exile, pending, True)
    check_exile(graph, exile, crossed, None)


def test_replacing_a_selected_member_cannot_authorize_a_different_exile(exile_group):
    graph, exile, pending = exile_group
    evidence = pending.participants
    a, b = evidence.assignments['victims']
    changed = replace(evidence, assignments={'victims': (replace(a, identity='other'), b)})
    check_exile(graph, exile, pending, True)
    check_exile(graph, exile, replace(change(pending, object='other'), participants=changed), None)
    check_exile(graph, exile, pending, True)


def test_only_the_still_legal_member_can_move(exile_group):
    graph, exile, pending = exile_group
    current = {'a': {'type_line': 'Creature'}, 'b': {'type_line': 'Land'}}
    partial = replace(pending, resolution=current)
    check_exile(graph, exile, partial, True)
    check_exile(graph, exile, change(partial, object='b'), False)
    check_exile(graph, exile, replace(partial, resolution={'b': current['b']}), None)
    check_exile(graph, exile, replace(partial, resolution={'a': {}}), None)
    check_exile(graph, exile, replace(partial, resolution=None), None)
    check_exile(graph, exile, pending, True)


@pytest.mark.parametrize(
    ('choice', 'names', 'expected'),
    [(2, 'aa', False), (2, 'a', False), (None, 'ab', None), (0, '', True), (2, 'ab', True)],
)
def test_only_a_valid_selection_can_supply_a_pending_exile(exile_group, choice, names, expected):
    graph, exile, pending = exile_group
    use = replace(pending.announcement, chosen_x=choice)
    members = tuple(Member(name, 'object', 1, zone='battlefield') for name in names)
    selection = graph.participants(exile, {'victims': members}, actor='you', context=use.context())
    assert selection.possible is expected
    move = replace(pending, announcement=use, participants=selection.evidence)
    if expected is not True:
        assert selection.evidence is None
        check_exile(graph, exile, move, None)
    else:
        check_exile(graph, exile, move, choice == 2)
