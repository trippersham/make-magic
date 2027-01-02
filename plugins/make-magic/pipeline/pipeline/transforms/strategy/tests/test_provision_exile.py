"""A spell offer is restricted to the selected exile and the relevant face of the card."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_exile import CastRequest, offers
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def permission(*, spell=False, immediate=False):
    if immediate:
        text = 'You may cast a nonland card exiled this way without paying its mana cost.'
    elif spell:
        text = 'You may cast red spells from among them this turn.'
    else:
        text = "If it's red, you may cast it this turn."
    source = card('Aperture', 'Sorcery', 'Exile the top card of your library. ' + text)
    slot = named(
        'top',
        count={'kind': 'library', 'owner': 'you', 'top': 1},
        eligible=dict(OBJ, zone='library', destination='exile', token=False),
    )
    move = dict(RESULT, event='card-exiled', subject=ref('top'), result_id='group')
    rule = {
        'kind': 'cast-from-exile',
        'clause': text,
        'exiled': 'group',
        'window': 'resolution' if immediate else 'turn',
        'mana_cost': 'waived' if immediate else 'ordinary',
        'card_filter': '-t:land' if immediate else '' if spell else 'c:r',
        'spell_filter': 'c:r' if spell else '',
    }
    grant = dict(RESULT, provision=rule, after=[ref('group', 'action')])
    route: dict = dict(SPELL, targets=[slot], moves_library=True, effects=[move, grant])
    return source, route


def build(**kwargs):
    source, route = permission(**kwargs)
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

    doc = declaration(route)
    graph = deck((source, doc))
    assert not graph.gaps
    (bound,) = graph.provisions
    (moved,) = [e for e in graph.abilities if e.output and e.output.event == 'card-exiled']
    assert moved.branch in bound.edge.after
    assert not any(port.event == 'spell-cast' and e.line for e, port in graph.supplies)
    return graph, bound, moved


@pytest.mark.parametrize('spell,expected', [(False, True), (True, False)])
def test_resolution_card_and_proposed_spell_are_independent(spell, expected):
    graph, bound, moved = build(spell=spell)
    selected = Member(
        'card',
        'object',
        owner='p0',
        zone='library',
        token=False,
        resolution={'type_line': 'Creature', 'colors': ['R']},
        facts={'library_rank': 1},
    )
    choice = CastRequest('card', moved, 'p0', 'exile', {'colors': ['U']})

    def check(*choices, same: bool | None = True):
        return offers(graph, bound, (selected,), choices, actor='p0', during_resolution=False, same_turn=same)

    assert check().possible
    assert check(choice).possible is expected
    valid = replace(choice, spell={'colors': ['R']})
    assert check(valid).possible
    assert not check(valid).mana_cost_waived
    assert not check(valid, same=False).possible
    assert check(valid, same=None).possible is None
    assert not check(valid, valid).possible
    assert not check(replace(valid, caster='p1')).possible
    assert not check(replace(valid, zone='hand')).possible
    assert not check(replace(valid, identity='foreign')).possible
    assert not check(replace(valid, exiled_by=build(spell=spell)[2])).possible


@pytest.mark.parametrize('card_type,expected', [('Land', False), ('Creature', True), (None, None)])
def test_waiver_never_pays_additional_costs(card_type, expected):
    graph, bound, moved = build(immediate=True)
    selected = Member(
        'x',
        'object',
        owner='p0',
        zone='library',
        token=False,
        facts={'library_rank': 1},
        resolution={'type_line': card_type} if card_type else {},
    )

    def check(resolving):
        return offers(
            graph,
            bound,
            (selected,),
            (CastRequest('x', moved, 'p0', 'exile', {}),),
            actor='p0',
            during_resolution=resolving,
            same_turn=True,
        )

    assert check(True).possible is expected
    assert check(True).mana_cost_waived
    assert not check(True).additional_costs_waived
    assert check(False).possible is False


def test_removed_or_incompatible_exile_cannot_supply_an_offer():
    source, route = permission()
    for name in (None, 'different'):
        route['effects'][0]['result_id'] = name
        graph = deck((source, packet(route)))
        assert graph.gaps and not graph.provisions


def emblem(name='sigil', amount=1):
    clause = 'Whenever you cast a red spell, this emblem deals 1 damage to each opponent.'
    parent = card('Beacon', 'Sorcery', f'You get an emblem with "{clause}"')
    rule = {'kind': 'emblem', 'clause': 'You get an emblem', 'zone': 'command', 'owner': 'you', 'controller': 'you'}
    maker = dict(SPELL, id='make', effects=[dict(RESULT, provision=rule, result_id=name)])
    burn = dict(
        RESULT,
        event='damage-dealt',
        amount=amount,
        recipient={'kind': 'player', 'player': 'opponent', 'guards': []},
        source=ref(name),
    )
    child = dict(
        TRIGGER,
        created_by=ref('make', 'action'),
        source_clause=clause,
        occurrence=2,
        triggers=[trigger('spell-cast', subject='any', fragment='c:r', actor='you')],
        effects=[burn],
    )
    return parent, maker, child


def test_emblem_damage_proof_follows_the_issuing_ability(tmp_path):
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.tests.test_wc_payment_names import check_refresh

    source, maker, child = emblem()
    original = packet(maker, child)
    renamed = packet(*emblem('other')[1:])
    changed = packet(*emblem('other', amount=2)[1:])
    data = card_input(source)
    review = review_evidence(data, original, renamed)
    assert not review.before.gaps and not review.after.gaps
    assert not review.review_required
    assert review_evidence(data, renamed, changed).review_required
    assert not review_evidence(data, renamed, original).review_required
    check_refresh(tmp_path, source, original, renamed, changed)


def test_command_zone_creation_is_independent_of_the_permanent(monkeypatch):
    parent, maker, child = emblem()
    graph = deck((parent, packet(maker, child)))
    (damage,) = [e for e in graph.abilities if e.output and e.output.event == 'damage-dealt']
    (bound,) = graph.provisions
    assert damage.command_source == bound.edge.key
    assert damage.object_id != bound.edge.object_id
    assert damage.subject([parent], {}) == {}
    assert bound.edge.branch in damage.after
    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs

    assert graph.dependency_roles(damage)['after'] == (bound.edge,)
    walk = graph.traverse()
    assert not compare_graphs(walk, walk).abilities.lost
    assert graph.dependency_roles(replace(damage, command_source=None))['after'] == (None,)
    assert graph.dependency_roles(replace(damage, after=('missing',)))['after'] == (None,)
    for link in ('other', None):
        broken = deck((parent, packet(dict(maker, id=link), child)))
        assert not any(e.output and e.output.event == 'damage-dealt' for e in broken.abilities)


def test_reject_a_relabelled_permission_and_an_unrelated_ability():
    graph, bound, _ = build()
    for forged in (
        replace(bound, position=12),
        replace(bound, line=3),
        replace(bound, result_index=0),
        replace(bound, declaration=build()[1].declaration),
    ):
        with pytest.raises(ValueError, match='from this graph'):
            offers(graph, forged, (), (), actor='p0', same_turn=True, during_resolution=False)


def test_missing_exile_evidence_cannot_be_replaced_by_a_sibling():
    graph, bound, moved = build()
    selected = Member(
        'card',
        'object',
        owner='p0',
        zone='library',
        token=False,
        resolution={'type_line': 'Creature', 'colors': ['R']},
        facts={'library_rank': 1},
    )
    request = CastRequest('card', moved, 'p0', 'exile', selected.resolution)
    remaining = tuple(e for e in graph.abilities if e is not moved)
    for extra, expected in [((moved,), True), ((), None), ((replace(moved, route_index=1),), None), ((moved,), True)]:
        view = replace(graph, abilities=remaining + extra)
        offer = offers(view, bound, (selected,), (request,), actor='p0', during_resolution=False, same_turn=True)
        assert offer.possible is expected


def test_a_spell_face_cannot_borrow_an_unrelated_exile():
    graph, bound, moved = build(spell=True)
    original = {'type_line': 'Creature', 'colors': ['B', 'G'], 'oracle_id': 'one'}
    selected = Member(
        'card', 'object', owner='p0', zone='library', token=False, resolution=original, facts={'library_rank': 1}
    )
    for face, expected in [
        ({'oracle_id': 'two', 'colors': ['R']}, False),
        ({'colors': ['R']}, None),
        ({'oracle_id': 'one', 'colors': ['R']}, True),
    ]:
        choice = CastRequest('card', moved, 'p0', 'exile', face)
        assert (
            offers(graph, bound, (selected,), (choice,), actor='p0', during_resolution=False, same_turn=True).possible
            is expected
        )


def test_emblem_walk_needs_its_own_issuer_on_both_joins():
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    parent, maker, child = emblem()
    doc = packet(maker, child)
    graph = deck(
        (parent, doc),
        (card('Red', 'Instant', colors=['R']), packet()),
        (card('Blue', 'Instant', colors=['U']), packet()),
        watcher('damage-dealt', subject='player', actor='opponent', amount=None),
        (dict(parent, name='Other', oracle_id='Other'), doc),
    )
    assert not graph.gaps
    issuer, other = graph.provisions
    remaining = replace(graph, abilities=tuple(e for e in graph.abilities if e is not issuer.edge))
    for view in (graph, remaining):
        walk = view.traverse()
        for creator in (issuer.edge, other.edge):
            supported = view is graph or creator is other.edge
            paths = walk.paths if supported else walk.unresolved
            (cast,) = [p for p in paths if p.target.command_source == creator.key and p.source.position in (1, 2)]
            assert cast.source.position == 1
            (hit,) = [p for p in paths if p.source.command_source == creator.key and p.target.position == 3]
            if supported:
                assert walk.downstream(cast) == (hit,)
            else:
                assert not any(creator.key in (p.source.command_source, p.target.command_source) for p in walk.paths)
