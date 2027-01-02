"""Role defaults belong to the supplier and to the binding site that asks for it."""

from dataclasses import replace
from typing import Any

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import (
    cost_declaration,
    migrate_evidence,
    migrate_operations,
    migrate_requirements,
)
from pipeline.transforms.strategy.conditional_edges import CompiledGraph
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    EMPTY,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_delayed_diagnostics import OFFERED, OWN, actions
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import BODY, RELIC, activation, reaction

type Row = dict[str, Any]


@pytest.fixture(autouse=True)
def direct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def declaration(*actions: Row) -> Extraction:
    raw = dict(EMPTY, abilities=list(actions))
    doc = Extraction.model_validate(
        migrate_evidence(migrate_operations(migrate_requirements(raw)))[0] if CANONICAL else raw
    )
    return Extraction.model_validate_json(doc.model_dump_json())


def guarded(subject: str | None, checked: Row, *, targeting: bool = True) -> CompiledGraph:
    first = 'Tap target creature.' if targeting else 'Choose a creature. Tap it.'
    source = card('Test', 'Instant', first + " If it's an artifact, destroy it.")
    tap = dict(RESULT, event='became-tapped', subject=ref('body'))
    guard = {'slot': 'object', 'fragment': 't:artifact', 'snapshot': 'resolution', 'condition': None}
    destroy = dict(
        RESULT,
        event='permanent-destroyed',
        subject=ref('body', subject),
        check=[{'participant': checked, 'guard': guard}],
    )
    action = dict(SPELL, targets=[named('body', targeting=targeting)], effects=[tap, destroy])
    return deck((source, declaration(action)), (BODY, packet()))


@pytest.mark.parametrize(
    ('subject', 'check'),
    [(None, None), ('subject', 'subject')] + ([(None, 'subject'), ('subject', None)] if CANONICAL else []),
)
def test_same_target_keeps_its_result_local_guard(subject: str | None, check: str | None) -> None:
    graph = guarded(subject, ref('body', check))
    assert not graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    (destroy,) = graph.select(Selector(0, 'permanent-destroyed'))
    assert graph.dependency_roles(destroy) == {'subject': (target,)}
    for kind, expected in [('Artifact Creature', True), ('Creature', False), (None, None)]:
        for edge, verdict in [(tap, True), (destroy, expected)]:
            assert edge.output
            obs = Observation(
                edge.output.event,
                {'object': 'body', 'origin': 'battlefield'},
                {'body': {'type_line': 'Creature'}},
                resolution={'body': {'type_line': kind}} if kind else None,
            )
            assert obs.check(edge.output, holder='spell', producer=True) is verdict


@pytest.mark.parametrize(
    'checked', [ref('other'), ref('body', 'copy'), ref('body', 'original'), ref('body', via='equipped')]
)
def test_unbound_guard_cannot_restrict_the_target(checked: Row) -> None:
    graph = guarded(None, checked)
    assert graph.gaps and not graph.select(Selector(0, 'permanent-destroyed'))
    assert graph.select(Selector(0, 'became-tapped'))


@pytest.mark.parametrize('role', [None, 'subject'])
def test_choice_is_not_a_target_for_local_guard_lowering(role: str | None) -> None:
    graph = guarded(None, ref('body', role), targeting=False)
    assert not graph.select(Selector(0, 'became-target'))
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    assert not tap.targets
    assert graph.gaps and not graph.select(Selector(0, 'permanent-destroyed'))


def test_attached_guard_requires_same_holder_and_relationship() -> None:
    text = 'Whenever a creature dies, if equipped creature is a Vampire, put a +1/+1 counter on it.'
    source = card('Blade', 'Artifact — Equipment', text)
    entry = trigger('permanent-dies', actor='either', fragment='t:creature')
    guard = {'slot': 'object', 'fragment': 't:vampire', 'snapshot': 'objects', 'condition': None}
    role = 'subject' if CANONICAL else None
    same = ref('self', role, via='equipped')
    for checked in (same, ref('self', role, via='enchanted'), ref('other', role, via='equipped'), same):
        counter = dict(
            RESULT,
            event='counter-placed',
            counter_kind='+1/+1',
            placer=None,
            quantity=1,
            subject=ref('self', via='equipped'),
            check=[{'participant': checked, 'guard': guard}],
        )
        graph = deck((source, declaration(dict(TRIGGER, triggers=[entry], effects=[counter]))))
        edges = graph.select(Selector(0, 'counter-placed'))
        if checked != same:
            assert graph.gaps and not edges
            continue
        (edge,) = edges
        assert edge.output
        for holder, expected in [('v', True), ('other', False)]:
            obs = Observation(
                'counter-placed',
                {'object': 'v', 'origin': 'battlefield', 'attached_to': holder, 'counter_kind': '+1/+1'},
                {'v': {'type_line': 'Creature — Vampire'}},
            )
            assert obs.check(edge.output, holder='equip', producer=True) is expected


@pytest.mark.parametrize('role', [None, 'action'])
def test_success_uses_the_operation_but_entry_still_needs_found(role: str | None) -> None:
    source = card(
        'Find',
        'Land',
        'When this land dies, you may search your library for a Plains card, '
        'put it onto the battlefield tapped, then shuffle.',
    )
    find = dict(
        RESULT,
        event='search-library',
        result_id='search',
        subject=ref('you'),
        library_owner=ref('you'),
        found=dict(OBJ, fragment='t:plains', zone='library', destination='battlefield'),
        maximum=1,
    )
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('you'), after=[ref('search', role)])
    for port in ('found', None, 'subject', 'found'):
        place = dict(RESULT, event='land-enters-battlefield', subject=ref('search', port), tapped=True)
        action = dict(
            TRIGGER,
            moves_library=True,
            triggers=[trigger('permanent-dies', subject='self', origin='battlefield')],
            effects=[find, place, shuffle],
        )
        graph = deck((source, declaration(action)), (card('Plains', 'Basic Land — Plains'), packet()))
        (search,) = graph.select(Selector(0, 'search-library'))
        (mix,) = graph.select(Selector(0, 'library-shuffled'))
        assert graph.dependency_roles(mix) == {'after': (search,)}
        assert graph.requires(mix) == (search,)
        entry = graph.select(Selector(0, 'land-enters-battlefield'))
        if port != 'found':
            assert graph.gaps and not entry
            continue
        assert not graph.gaps
        assert graph.dependency_roles(entry[0]) == {'subject': (search,)}
        missing = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not search))
        assert missing.requires(mix) == (None,)
        assert graph.requires(mix) == (search,)


@pytest.mark.parametrize(('subject', 'creator'), [(None, 'action'), ('subject', None)])
def test_prior_export_and_creator_never_supply_local_success(subject: str | None, creator: str | None) -> None:
    move: Row = activation()
    move['cost'] = cost_declaration(move['cost'])
    move['targets'] = [
        named(
            'first_card', targeting=True, eligible=dict(OBJ, zone='graveyard', destination='exile', controller='either')
        )
    ]
    for change in ('valid', 'wrong-creator', 'wrong-port', 'cross-action', 'valid'):
        link = ref('other' if change == 'wrong-creator' else 'move', creator)
        response: Row = reaction(
            created_by=link,
            targets=[
                named(
                    'body',
                    targeting=True,
                    eligible=dict(OBJ, zone='battlefield', fragment='t:creature', controller='you'),
                )
            ],
        )
        response['triggers'][0].update(
            role=subject, same_as=ref('gone', 'recipient' if change == 'wrong-port' else subject)
        )
        if change == 'cross-action':
            response['effects'][0]['after'] = [ref('gone', creator)]
        graph = deck((RELIC, declaration(move, response)), (BODY, packet()))
        (exile,) = graph.select(Selector(0, 'card-exiled'))
        counters = graph.select(Selector(0, 'counter-placed'))
        if change != 'valid':
            assert graph.gaps and not counters
            continue
        assert not graph.gaps
        (target,) = graph.select(Selector(0, 'became-target', trigger='card-exiled'))
        (counter,) = counters
        assert graph.dependency_roles(counter) == {'trigger': (exile,), 'subject': (target,)}
        assert not graph.requires(counter)
        assert any(p.source == exile and p.target == counter and p.position == 1 for p in graph.traverse().paths)
        facts = {
            'object': 'a',
            'source': '0',
            'origin': 'graveyard',
            'destination': 'exile',
            'actor': 'you',
            'token': False,
        }
        objects = {'a': graph.cards[1]}
        assert exile.output
        # None is a selector wildcard. A proposed occurrence needs a concrete Event.
        for invalid in (None, 'card-revealed'):
            malformed: Row = {'event': invalid}
            proposed = Observation(facts=facts, objects=objects, resolution=objects, **malformed)
            rejected = graph.replace_pending(exile, proposed, ())
            assert rejected.permitted is False
            assert graph.matches_outcome(counter, rejected) is False
        for event in (exile.output.event, 'card-exiled'):
            move_event = Observation(event, facts, objects, resolution=objects)
            completed = graph.replace_pending(exile, move_event, ())
            assert completed.observed and completed.observed.completed
            assert graph.matches_outcome(counter, completed) is True
            wrong = replace(move_event, facts=facts | {'origin': 'hand'})
            assert graph.replace_pending(exile, wrong, ()).permitted is False
            other = replace(completed.observed, producer_key=counter.key)
            assert graph.matches_outcome(counter, replace(completed, observed=other)) is False


@pytest.mark.parametrize('role', [None, 'action'])
def test_creation_is_not_a_success_requirement(role: str | None) -> None:
    source = card('Defer', 'Instant', f'Counter target spell. {OFFERED}\n{OWN}')
    cast, offer, own = actions()
    for name in ('interrupt', 'wrong', 'interrupt'):
        offer['created_by'] = ref(name, role)
        graph = deck((source, declaration(cast, offer, own)))
        (creator,) = graph.select(Selector(0, 'spell-countered'))
        draws = graph.select(Selector(0, 'draw-a-card'))
        assert len(draws) == (2 if name == 'interrupt' else 1)
        assert bool(graph.gaps) is (name == 'wrong')
        for draw in draws:
            assert graph.dependency_roles(draw) == {'created-by': (creator,)}
            assert not graph.requires(draw)
        assert any(not draw.optional for draw in draws)
