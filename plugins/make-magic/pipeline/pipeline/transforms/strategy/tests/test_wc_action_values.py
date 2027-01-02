"""Action values must survive a real cast, a price and a dependent selection."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.cel_program import compile_condition
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_values import quantity_case
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.typed_guards import AnnouncedValue, PredicateContext


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def ceiling(field='action.effective_x'):
    return {
        'slot': 'object',
        'snapshot': 'resolution',
        'fragment': '',
        'condition': f'candidate.resolution.mana_value <= {field}',
    }


def whir():
    text = (
        "Improvise (Your artifacts can help cast this spell. Each artifact you tap after you're done activating "
        'mana abilities pays for {1}.)\nSearch your library for an artifact card with mana value X or less, '
        'put it onto the battlefield, then shuffle.'
    )
    source = card('Whir of Invention', 'Instant', text, mana_cost='{X}{U}{U}{U}') | {'cmc': 3}
    you = {'kind': 'player', 'player': 'you', 'guards': []}
    found = dict(
        OBJ,
        fragment='t:artifact',
        zone='library',
        destination='battlefield',
        token=False,
        controller='you',
        snapshot='resolution',
        guards=[ceiling()],
    )
    search = dict(
        RESULT,
        event='search-library',
        result_id='search',
        subject=you,
        found=found,
        library_owner=you,
        maximum=1,
        optional=False,
        conditions=['with mana value X or less'],
    )
    entry = dict(RESULT, event='artifact-enters', subject=ref('search', 'found'), optional=False, tapped=None)
    shuffle = dict(RESULT, event='library-shuffled', subject=you, optional=False)
    spell = dict(SPELL, line=2, moves_library=True, effects=[search, entry, shuffle])
    method = dict(BASE, keyword=KeywordUse(name='improvise', clause='Improvise').model_dump())
    return source, packet(spell, keywords=[method])


@pytest.fixture
def library():
    graph = deck(
        whir(),
        (card('A', 'Artifact') | {'cmc': 5}, packet()),
        (card('B', 'Artifact') | {'cmc': 5}, packet()),
        watcher('artifact-enters', fragment='t:artifact'),
    )
    assert not graph.gaps
    return graph


def selection(graph, search, choice, *, cast='cast-a', member='1', mv=5):
    facts = {
        'object': member,
        'actor': 'you',
        'origin': 'library',
        'token': False,
        'cast_id': 'cast-a',
        'mana_value': 1,
        'announced_x': 99,
        'x': 9,
        'amount': 8,
    }
    printed = {member: {'type_line': 'Artifact', 'cmc': 1}}
    snapshot = {member: {'type_line': 'Artifact', 'cmc': mv}}
    from pipeline.transforms.strategy.action_values import action_values

    payment = CastPaymentTotal(cast, search.object_id, 'you', 7)
    use = action_values(graph, search, identity=cast, actor='you', chosen_x=choice, payment=payment)
    return Observation(
        'search-library',
        facts,
        printed,
        snapshot,
        action=search.source_id,
        announcement=use,
        cast_payment=payment,
    )


def test_whir_checks_the_resolution_member_and_the_cast_before_entry(library):
    (search,) = library.select(Selector(0, 'search-library'))
    (entry,) = library.select(Selector(0, 'artifact-enters'))
    (shuffle,) = library.select(Selector(0, 'library-shuffled'))
    (tap,) = library.select(Selector(0, 'became-tapped'))
    (cast,) = library.select(Selector(0, 'spell-cast'))
    assert tap.cost and tap.cost.tap_permanent == 't:artifact'
    assert tap.payment_id and tap.payment_id == cast.payment_id
    assert library.dependencies(entry) == (search,)
    assert not library.dependencies(shuffle)
    assert search.action_id == entry.action_id == shuffle.action_id
    static = observe(library, Selector(0, 'artifact-enters'), Selector(3, 'draw-a-card'), participant=1)
    assert static.status == 'unknown'
    good = selection(library, search, 5)
    for pending, expected in (
        (good, True),
        (selection(library, search, 4), False),
        (selection(library, search, None), None),
        (selection(library, search, 5, cast='cast-b'), None),
        (replace(good, resolution=None), None),
        (selection(library, search, 0, mv=0), True),
        (selection(library, search, 0, mv=1), False),
        (replace(good, announcement=AnnouncedValue(tap.source_id, 'cast-a', 5)), None),
        (good, True),
    ):
        assert library.bind_pending(search, pending)[0] is expected
    (player_port,) = (port for edge, port in library.supplies if edge is search and port.subject == 'player')
    no_find = Observation('search-library', {'object': 'you', 'actor': 'you', 'origin': 'library'}, {})
    assert no_find.check(player_port, holder=search.object_id, producer=True) is True
    assert (
        library.bind_pending(shuffle, Observation('library-shuffled', {'object': 'you', 'actor': 'you'}, {}))[0] is True
    )


def test_whir_cannot_admit_an_entry_from_another_cast(library):
    (search,) = library.select(Selector(0, 'search-library'))
    (entry,) = library.select(Selector(0, 'artifact-enters'))
    valid, found = library.bind_pending(search, selection(library, search, 5))
    assert valid is True
    facts = dict(found.facts, object_controller='you', destination='battlefield')
    pending = replace(found, event='artifact-enters', facts=facts, producer_key=entry.key)
    assert library.bind_pending(entry, pending)[0] is True
    crossed = replace(pending, facts=dict(facts, cast_id='cast-b'))
    verdict = library.bind_pending(entry, crossed)[0]
    assert (verdict, library.bind_pending(entry, pending)[0]) == (False, True)
    other = replace(pending, facts=dict(facts, object='2'), resolution={'2': pending.resolution['1']})
    assert library.bind_pending(entry, other)[0] is False
    assert library.bind_pending(entry, replace(pending, selection=None))[0] is None
    assert library.bind_pending(entry, replace(pending, resolution=None))[0] is None
    assert library.bind_pending(entry, pending)[0] is True
    (listener,) = library.select(Selector(3, 'draw-a-card'))
    assert pending.check(listener.trigger, holder=listener.object_id) is True


@pytest.mark.parametrize('ceiling_x', [2, 5, None])
def test_one_action_cannot_choose_two_targets_and_borrow_a_larger_ceiling(ceiling_x):
    """A second number must never qualify an MV 5 creature on the X=2 use."""
    owner, quantity = quantity_case()
    slot = named(
        'victims',
        targeting=True,
        count={'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}},
        eligible=dict(OBJ, zone='battlefield', fragment='t:creature', guards=[ceiling('action.chosen_x')]),
    )
    exile = dict(RESULT, event='card-exiled', subject=ref('victims'))
    annotation = dict(RESULT, provision=quantity.model_copy(update={'result_index': 1}).model_dump())
    spell = dict(owner.model_dump(mode='json'), targets=[slot], effects=[exile, *owner.effects, annotation])
    source = card(
        'Inquiry',
        'Sorcery',
        'Exile X target creatures with mana value X or less, then investigate X times.',
        mana_cost='{X}{U}',
    )
    graph = deck((source, packet(spell)), (card('Target', 'Creature'), packet()))
    assert not graph.gaps
    (bound,) = graph.provisions
    edge = bound.edge
    from pipeline.transforms.strategy.action_values import action_values

    receipt = action_values(graph, edge, actor='you', identity='a', chosen_x=2)
    use = values.ValueContext(edge.source_id, action=receipt, resolves=True)
    context = PredicateContext(
        {'cast_id': 'a'}, {}, action=edge.source_id, announcement=AnnouncedValue(edge.source_id, 'a', ceiling_x)
    )

    def check(mv, evidence):
        members = tuple(
            Member(name, 'object', position=1, zone='battlefield', resolution={'cmc': mv, 'type_line': 'Creature'})
            for name in ('a1', 'a2')
        )
        return values.propose(graph, edge, use, {'victims': members}, context=evidence)

    matching = receipt.context()
    assert check(2, matching).possible is True and check(5, matching).possible is False
    with pytest.raises(ValueError, match='same action occurrence'):
        check(5, context)
    verdict = check(5, PredicateContext({'announced_x': ceiling_x}, {})).possible
    restored = check(2, matching)
    assert restored.values[0].amount == 2 and restored.possible is True
    assert verdict is False


def test_activation_zero_and_two_uses_of_the_same_holder():
    from pipeline.transforms.strategy.tests.test_provision_values import compiled
    from pipeline.transforms.strategy.typed_guards import supply

    graph = compiled('stat')
    price, stat = graph.provisions
    names = frozenset(('action.chosen_x', 'action.effective_x'))
    from pipeline.transforms.strategy.typed_guards import types

    assert names <= types().keys()
    from pipeline.transforms.strategy.action_values import action_values

    use = action_values(graph, price.edge, identity='first', actor='you', chosen_x=0)
    ctx = use.context()
    assert supply(names, ctx) == {'action.chosen_x': 0, 'action.effective_x': 0}
    for change in ({'activation_id': 'second'}, {'actor': 'opponent'}, {'activation_id': None, 'cast_id': 'first'}):
        assert not supply(names, replace(ctx, facts={**ctx.facts, **change}))
    assert not supply(names, replace(ctx, action=use.source._replace(occurrence=2)))
    member = Member('t', 'object', position=1, zone='battlefield')
    proposal = values.ValueContext(stat.edge.source_id, sacrificed=0, resolves=True, action=use)
    proof = values.propose(graph, stat.edge, proposal, {'victim': (member,)})
    assert proof.possible is True and proof.values[1].power == 0
    with pytest.raises(ValueError):
        action_values(graph, compiled('stat').provisions[0].edge, identity='first', actor='you', chosen_x=0)


def test_migration_rebinds_only_checked_names_and_preserves_quoted_text():
    from pipeline.transforms.strategy.typed_guards import types

    assert 'action.chosen_x' in types()
    from pipeline.transforms.strategy.action_values import migrate_condition

    original = 'event.choice == "announcement.X" && announcement.X == 0'
    current = migrate_condition(original, property='chosen_x')
    assert current == 'event.choice == "announcement.X" && action.chosen_x == 0'
    assert migrate_condition(current, property='chosen_x') == current
    assert compile_condition(current).names == {'action.chosen_x', 'event.choice'}


def test_selected_extra_cost_attaches_to_the_cast_before_and_after_traversal():
    from pipeline.transforms.strategy.action_values import action_values
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW
    from pipeline.transforms.strategy.token_rules import Cost

    payment = {
        'id': 'price',
        'line': 1,
        'cost': Cost(sacrifice='t:land').model_dump(),
        'optional': False,
        'sacrifice_guards': [],
    }
    source = card(
        'Study',
        'Sorcery',
        'As an additional cost to cast this spell, sacrifice a land.\nDraw a card.',
        mana_cost='{X}{U}',
    )
    spell = dict(SPELL, line=2, additional=payment, effects=[dict(DRAW, payment='price')])
    graph = deck((source, packet(spell)), (card('Island', 'Basic Land — Island'), packet()))
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert draw.casting is not None
    use = action_values(graph, draw, identity='first', actor='you', chosen_x=2)
    assert use.price == graph.traverse().casting_cost(0)
    (cast,) = [a for a, port in graph.supplies if a.position == 0 and port.event == 'spell-cast' and a.line == 0]
    start = action_values(graph, cast, identity='first', actor='you', chosen_x=2)
    assert start.price == use.price
    assert use.price.additional[0].sacrifice == 't:land'
    assert use.effective_x == 2
    with pytest.raises(ValueError):
        action_values(graph, draw, identity='first', actor='you', chosen_x=2, additional_index=0)


def test_spell_burst_uses_the_announced_cast_for_stack_distinctness():
    from pipeline.transforms.strategy.action_values import action_values

    guard = dict(ceiling(), snapshot='objects', condition='candidate.objects.mana_value == action.chosen_x')
    spell = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '', 'guards': [guard]}
    target = named('prey', targeting=True, eligible=spell)
    counter = dict(RESULT, event='spell-countered', subject=ref('prey'), unrestricted=True, optional=False)
    source = card('Spell Burst', 'Instant', 'Counter target spell with mana value X.', mana_cost='{X}{U}')
    graph = deck(
        (source, archived_packet(dict(SPELL, targets=[target], effects=[counter]))),
        (card('Other', 'Instant', mana_cost='{1}{U}') | {'cmc': 2}, packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'spell-countered'))
    receipt = action_values(graph, edge, actor='you', identity='cast', chosen_x=2)
    use = values.ValueContext(edge.source_id, action=receipt)

    def check(identity, proposal=use):
        prey = Member(identity, 'spell', 1, zone='stack')
        result = values.propose(graph, edge, proposal, {'prey': (prey,)})
        assert result.selection.possible is result.possible
        return result.possible

    assert check('other', values.ValueContext(edge.source_id)) is None
    assert check(None) is None
    assert check('other') is True
    assert check('cast') is False
