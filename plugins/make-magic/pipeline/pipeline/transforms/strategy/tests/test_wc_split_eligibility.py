"""Selected split spells need the same evidence at every pending Event and delayed result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.delayed_draws import Upkeep
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_delayed_draws import WHEN
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_aftermath import LAND, PAID, build, source


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def pending(graph, edge, member: Member | None = LAND, *, payment: CastPaymentTotal | None = PAID):
    """Propose the selected occurrence, the cast itself or a separate created object."""
    event = edge.output.event
    obj = {'spell-cast': '0', 'became-target': 'buried', 'token-created': 'token'}[event]
    facts = {'object': obj, 'actor': 'you', 'token': event == 'token-created', 'cast_id': 'cast'}
    if event != 'token-created':
        facts['origin'] = 'graveyard'
    objects = {
        obj: {'type_line': 'Token Creature — Spirit'}
        if event == 'token-created'
        else graph.cards[0 if event == 'spell-cast' else 1]
    }
    evidence = ParticipantEvidence(edge, {'pick': (member,)}, {}, 'Ada') if member else None
    return Observation(event, facts, objects, cast_payment=payment, participants=evidence)


def heard(graph, edge, proposal):
    (listener,) = graph.select(Selector(4, trigger=proposal.event))
    outcome = graph.replace_pending(edge, proposal, ())
    return (
        graph.bind_pending(edge, proposal)[0],
        outcome.observed is not None,
        graph.matches_outcome(listener, outcome) is True,
    )


@pytest.mark.parametrize('event', ['became-target', 'spell-cast', 'token-created'])
def test_one_legal_selection_for_the_same_cast_before_listeners(event):
    listen = (
        watcher(event, fragment='t:spirit')
        if event == 'token-created'
        else watcher(event, origin='graveyard', actor='either')
    )
    graph = build('Echo', listen)
    (edge,) = graph.select(Selector(0, event))
    legal = pending(graph, edge)
    assert heard(graph, edge, legal) == (True, True, True)
    assert heard(graph, edge, pending(graph, edge, None)) == (None, False, False)
    for member in (replace(LAND, zone='battlefield'), replace(LAND, identity='cast', position=0)):
        assert heard(graph, edge, pending(graph, edge, member)) == (False, False, False)
    for change in ({'cast_id': 'other'}, {'spell': '1'}, {'caster': 'Ben'}):
        assert heard(graph, edge, pending(graph, edge, payment=replace(PAID, **change))) == (False, False, False)
    assert heard(graph, edge, legal) == (True, True, True)


def test_target_choice_precedes_payment_but_needs_the_acting_occurrence():
    graph = build('Echo', watcher('became-target', origin='graveyard', actor='either'))
    (edge,) = graph.select(Selector(0, 'became-target'))
    selection = pending(graph, edge, payment=None)
    assert heard(graph, edge, selection) == (True, True, True)
    del selection.facts['cast_id']
    assert heard(graph, edge, selection) == (None, False, False)
    selection.facts['cast_id'] = LAND.identity
    assert heard(graph, edge, selection) == (False, False, False)


def test_selection_cannot_report_a_different_legal_object():
    graph = build('Echo', watcher('became-target', origin='graveyard', actor='either'))
    (edge,) = graph.select(Selector(0, 'became-target'))
    assert heard(graph, edge, pending(graph, edge, replace(LAND, identity='another'))) == (False, False, False)


def test_direct_cast_requires_its_own_price_and_selection_port():
    graph = build('Echo', watcher('spell-cast', origin='graveyard', actor='either'))
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (selection,) = graph.select(Selector(0, 'became-target'))
    legal = pending(graph, cast)
    assert heard(graph, cast, legal) == (True, True, True)
    for receipt, expected in (
        (None, None),
        (replace(PAID, mana_spent=None), None),
        (replace(PAID, mana_spent=1), False),
    ):
        assert heard(graph, cast, replace(legal, cast_payment=receipt)) == (expected, False, False)
    for change in ({'caster': 'Ben'}, {'origin': 'hand'}, {'stack_identity': 'other'}, {'origin_player': 'Ben'}):
        assert heard(graph, cast, replace(legal, facts=legal.facts | change)) == (False, False, False)
    other = build()
    (foreign_cast,) = other.select(Selector(0, 'spell-cast'))
    foreign = pending(other, foreign_cast)
    assert heard(graph, cast, foreign) == (False, False, False)
    wrong = replace(legal, participants=ParticipantEvidence(cast, {'other': (LAND,)}, {}, 'Ada'))
    assert heard(graph, cast, wrong) == (False, False, False)
    partial = replace(graph, abilities=tuple(e for e in graph.abilities if e is not selection))
    assert heard(partial, cast, legal) == (None, False, False)
    assert heard(graph, cast, legal) == (True, True, True)


@pytest.mark.parametrize('defect', ['keyword', 'untargeted', 'missing'])
def test_incomplete_instruction_keeps_evidence_without_an_observed_spell(defect):
    face, doc = source(missing=defect == 'missing')
    raw = doc.model_dump(mode='json', by_alias=True)
    if defect == 'keyword':
        raw['keywords'] = []
    elif defect == 'untargeted':
        raw['abilities'][1]['targets'][0]['targeting'] = False
    changed = Extraction.model_validate(raw)
    graph = deck((face, changed), (card('Ground', 'Land'), packet()))
    (maker,) = graph.select(Selector(0, 'token-created'))
    assert any(t.maker == maker.key for t in graph.tokens)
    for edge in (maker, *graph.select(Selector(0, 'spell-cast'))):
        for member in (LAND, replace(LAND, zone='battlefield'), None):
            assert graph.replace_pending(edge, pending(graph, edge, member), ()).observed is None
    sibling = deck((dict(face, selected_face='Break'), changed))
    assert not sibling.gaps and sibling.select(Selector(0, 'permanent-destroyed'))


def scheduled(gap, missing=False):
    """The delayed draw needs its creator, independently of the other half."""
    face, doc = source(missing=missing)
    clause = f'You draw three cards {WHEN}.'
    face['card_faces'][1]['oracle_text'] = (
        'Aftermath (Reminder.)\nChoose target card from a graveyard. Create a 1/1 Spirit creature token.\n' + clause
    )
    raw = doc.model_dump(mode='json', by_alias=True)
    parent = raw['abilities'][1]
    parent['id'] = 'parent'
    parent['effects'] = parent['effects'][1:]
    draw = dict(DRAW, subject={'kind': 'player', 'player': 'you', 'guards': []}, quantity=3, optional=False)
    raw['abilities'].append(
        dict(
            TRIGGER,
            created_by=ref('parent', 'action'),
            conditions=[WHEN],
            moves_library=True,
            triggers=[trigger('upkeep-begins', actor='either', subject='player')],
            line=4,
            source_clause=clause,
            effects=[draw],
        )
    )
    if gap:
        raw['unsupported'] = [{'line': gap, 'reason': 'Partial instruction.'}]
    return deck(
        (face, Extraction.model_validate(raw)),
        (card('Ground', 'Land'), packet()),
        watcher('draw-a-card', subject='player', actor='you'),
    )


@pytest.mark.parametrize('gap, missing', [(None, False), (1, False), (3, False), (3, True), (4, False)])
def test_delayed_draw_requires_both_supported_lines(gap, missing):
    graph = scheduled(gap, missing)
    (maker,) = graph.select(Selector(0, 'token-created'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.dependency_roles(draw) == {'created-by': (maker,)}
    upkeep = Upkeep(maker, 1, 1, True, None if missing else LAND, True, 'cast')
    from pipeline.transforms.strategy.delayed_draws import delayed_draws

    (receipt,) = graph.delayed_draws(upkeep)
    assert delayed_draws(graph, upkeep) == (receipt,)
    paths = [p for p in graph.traverse(upkeep=upkeep).paths if p.source is draw and p.target.position == 2]
    if gap in (3, 4):
        assert receipt.possible is None and not paths
        assert not any(a is draw for a, _ in graph.supplies)
    else:
        assert receipt.possible is True and len(paths) == 1
        for change in ({'legal': False}, {'resolved': False}, {'turn_offset': 2}, {'number': 2}):
            (failed,) = graph.delayed_draws(replace(upkeep, **change))
            assert failed.possible is False
    assert graph.bind_pending(maker, pending(graph, maker))[0] is (None if gap == 3 else True)


def test_ordinary_untargeted_half_has_no_selection_or_exile_dependency():
    face, _ = source('Break')
    face['card_faces'][0]['oracle_text'] = 'Draw a card.'

    graph = deck((face, packet(dict(SPELL, moves_library=True, effects=[dict(DRAW, optional=False)]))))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    proposal = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {})
    assert not graph.gaps and graph.replace_pending(draw, proposal, ()).observed


@pytest.mark.parametrize('zone, expected', [('graveyard', True), ('exile', False), (None, None)])
def test_only_resolution_depends_on_the_current_zone_of_the_sole_target(zone, expected):
    for event in ('became-target', 'spell-cast', 'token-created'):
        listen = (
            watcher(event, fragment='t:spirit')
            if event == 'token-created'
            else watcher(event, origin='graveyard', actor='either')
        )
        graph = build('Echo', listen)
        (edge,) = graph.select(Selector(0, event))
        proposal = replace(pending(graph, edge), resolution={'buried': {'zone': zone}})
        allowed = expected if event == 'token-created' else True
        assert heard(graph, edge, proposal) == (allowed, allowed is True, allowed is True)


def test_selected_target_cannot_hide_a_move_with_a_conflicting_snapshot():
    graph = build('Echo', watcher('token-created', fragment='t:spirit'))
    (maker,) = graph.select(Selector(0, 'token-created'))
    moved = pending(graph, maker, replace(LAND, resolution={'zone': 'exile'}))
    assert heard(graph, maker, moved) == (False, False, False)
    conflict = replace(moved, resolution={'buried': {'zone': 'graveyard'}})
    assert heard(graph, maker, conflict) == (False, False, False)
