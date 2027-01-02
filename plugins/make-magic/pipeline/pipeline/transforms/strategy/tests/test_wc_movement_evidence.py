"""Movement belongs to the whole activation, including the price and every possible result."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulations import Activate, resolve
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, EMPTY, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE as PRICE
from pipeline.transforms.strategy.tests.test_cost_events import PUT, TAP, UNTAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import MANA, MISSING
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source

type Row = dict[str, Any]


def activation(*results: Row, **changes: Any) -> Row:
    return (
        dict(
            BASE,
            kind='activated',
            payments=[],
            choices=None,
            participants=[],
            cost=dict(PRICE, events=[TAP]),
            effects=[effect(item) for item in results],
        )
        | changes
    )


GREEN = dict(MANA, symbol='G')


def test_authority() -> None:
    schema = Extraction.model_json_schema()
    action = activation(GREEN)
    if not CANONICAL:
        action['sacrifice_guards'] = []
        action['targets'] = action.pop('participants')
        for flag in (True, False):
            raw = json.dumps(dict(EMPTY, abilities=[dict(action, moves_library=flag)]))
            control = Extraction.model_validate_json(checked_document(raw.encode(), schema))
            assert control.abilities[0].moves_library is flag
        return

    assert all('moves_library' not in node.get('properties', {}) for node in schema['$defs'].values())
    doc = dict(EMPTY, abilities=[action])
    wire = checked_document(json.dumps(doc).encode(), schema)
    assert Extraction.model_validate_json(wire) == Extraction.model_validate(doc)
    assert json.loads(Extraction.model_validate_json(wire).model_dump_json(by_alias=True)) == doc
    for flag in (True, False, None):
        old = dict(EMPTY, abilities=[dict(action, moves_library=flag)])
        raw = json.dumps(old)
        with pytest.raises(GenerationError):
            checked_document(raw.encode(), schema)
        with pytest.raises(ValidationError):
            Extraction.model_validate_json(raw)
        with pytest.raises(ValidationError):
            Extraction.model_validate(old)


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_whole_activation_controls_split_second() -> None:
    split = dict(BASE, keyword={'name': 'split-second', 'clause': 'Split second'})
    interruption = card('Interruption', 'Instant', 'Split second'), packet(keywords=[split])
    price = dict(PRICE, events=[PUT])
    second = activation(UNTAP, cost=price, line=2)
    for extra, expected in [([], True), ([DRAW], False), ([MISSING], None), ([], True)]:
        text = '{T}: Add {G}.' + (' Draw a card.' if extra else '')
        text += '\nPut a -1/-1 counter on this creature: Untap this creature.'
        holder = card('Devoted Druid' if not extra else 'Engine', 'Creature — Elf Druid', text)
        doc = packet(activation(GREEN, *extra), second)
        graph = deck((holder, doc), interruption)
        assert bool(graph.gaps) is (expected is None)
        (mana,) = graph.select(Selector(0, 'mana-produced'))
        (tap,) = graph.select(Selector(0, 'became-tapped'))
        (untap,) = graph.select(Selector(0, 'untap'))
        assert mana.is_mana_ability is tap.is_mana_ability is expected
        assert mana.payment_id == tap.payment_id != untap.payment_id
        assert untap.is_mana_ability is False and untap.cost and untap.cost.put_counter == '-1/-1'
        action = Activate(
            kind='activate',
            actor='b',
            subject=mana.object_id,
            ability=mana.source_id,
            mana_ability=mana.is_mana_ability,
        )
        (ban,) = graph.regulations_for(action)
        bound = ban.bind(graph, action, source(ban))
        assert resolve(graph, action, [bound], ordinary=True) is expected


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_only_a_transfer_uses_the_selected_library() -> None:
    for name in ('selected', 'renamed'):
        slot = library_slot(id=name, top=1)
        reveal = effect(event='card-revealed', subject=ref(name), from_top=True)
        exile = effect(event='card-exiled', subject=ref(name))
        for results, expected in [([reveal, exile], True), ([reveal], False), ([exile], True)]:
            doc = packet(activation(GREEN, *results, participants=[slot]))
            assert doc.abilities[0].moves_library is expected
            assert Extraction.model_validate_json(doc.model_dump_json(by_alias=True)) == doc


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_unknown_origin_cannot_prove_a_mana_ability() -> None:
    for zone, expected in [('library', True), (None, None), ('graveyard', False), ('library', True)]:
        exile = effect(event='card-exiled', subject=dict(OBJ, zone=zone, destination='exile'))
        assert packet(activation(GREEN, exile)).abilities[0].moves_library is expected


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_a_search_only_moves_the_card_on_its_bound_route() -> None:
    for name in ('found_card', 'chosen'):
        search = effect(
            event='search-library',
            subject=ref('you'),
            found=dict(OBJ, zone='library'),
            library_owner=None,
            maximum=1,
            result_id=name,
        )
        exile = effect(event='card-exiled', subject=ref(name, 'found'))
        for moves in (True, False, True):
            text = '{T}: Add {G}. Search your library for a card' + (', then exile it.' if moves else '.')
            holder = card('Engine', 'Artifact', text)
            doc = packet(activation(GREEN, search, *([exile] if moves else [])))
            graph = deck((holder, doc))
            assert not graph.gaps
            (mana,) = graph.select(Selector(0, 'mana-produced'))
            (found,) = graph.select(Selector(0, 'search-library', origin='library'))
            assert mana.is_mana_ability is found.is_mana_ability is (not moves)
            if moves:
                (moved,) = graph.select(Selector(0, 'card-exiled', origin='library'))
                assert graph.dependencies(moved) == (found,)


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_moving_into_the_library_and_milling_are_also_disqualifying() -> None:
    put = effect(
        event='recursion-from-graveyard', subject=dict(OBJ, zone='graveyard'), destination='library', tapped=None
    )
    for command, operation in [
        ('Return a card from your graveyard to your library.', put),
        ('Mill a card.', dict(DRAW, event='mill')),
        ('You may draw a card.', dict(DRAW, optional=True, conditions=['You may draw a card.'])),
    ]:
        doc = packet(activation(GREEN, operation))
        graph = deck((card('Engine', 'Artifact', '{T}: Add {G}. ' + command), doc))
        assert not graph.gaps
        (mana,) = graph.select(Selector(0, 'mana-produced'))
        assert mana.is_mana_ability is False


@pytest.mark.skipif(not CANONICAL, reason='Requires the canonical author')
def test_author_never_guesses_classification():
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
    from pipeline.transforms.strategy.direct_graph import compile_card

    source = card('Engine', 'Artifact', '{2}, {T}: Add {G}.')
    prompt = ability_prompt(card_input(source))
    assert 'moves_library' not in prompt and 'sacrifice_guards' not in prompt
    (issue,) = compile_card(packet(activation(GREEN)), [source['oracle_text']], source, 0).diagnostics
    assert issue.code == 'activation-price'
    assert 'sacrifice_guards' not in issue.expected + issue.observed
    assert issue.pointer == '/abilities/0/cost'
    assert 'events' in issue.observed


def exile_offer():
    from pipeline.transforms.strategy.ability_migration import (
        migrate_evidence,
        migrate_operations,
        migrate_requirements,
    )
    from pipeline.transforms.strategy.tests.test_wc_bargain import KEYWORD
    from pipeline.transforms.strategy.tests.test_wc_immediate_exile import search_action

    owner, search = search_action()
    raw = dict(EMPTY, abilities=[search], keywords=[KEYWORD])
    data, _ = migrate_evidence(migrate_operations(migrate_requirements(raw)))
    return owner, data


@pytest.mark.skipif(not CANONICAL, reason='Canonical destination proof')
def test_destination_only_guard_uses_event_facts_without_a_card_snapshot():
    from pipeline.transforms.strategy.benchmark_continuity import snapshot
    from pipeline.transforms.strategy.tests.test_wc_immediate_destination import HAND, RETURN

    owner, data = exile_offer()

    def compile_with(*guards):
        data['abilities'][0]['effects'][-1]['guards'] = list(guards)
        return deck((owner, Extraction.model_validate(data)))

    initial = compile_with(HAND)
    assert not initial.gaps
    at_resolution = dict(HAND, snapshot='resolution')
    for guards in [[at_resolution], [at_resolution, HAND], [HAND, at_resolution]]:
        graph = compile_with(*guards)
        assert not graph.gaps and len(graph.regulations) == 1
        assert snapshot(graph.traverse()) == snapshot(initial.traverse())
        (fallback,) = graph.select(RETURN)
        assert fallback.printed_result is not None
        assert [g.model_dump() for g in fallback.printed_result.guards] == guards
        for g in fallback.printed_result.guards:
            proof = g.as_guard()
            assert proof.check({'destination': 'hand'}, {}) is True
            assert proof.check({'destination': 'library'}, {}) is False
            assert proof.check({}, {}) is None
    for change in [
        {'fragment': 't:creature'},
        {'slot': 'source'},
        {'condition': 'event.destination == "library"'},
        {'condition': 'event.destination == "hand" && event.token'},
    ]:
        blocked = compile_with(HAND, at_resolution | change)
        assert blocked.gaps and not blocked.regulations
    assert not compile_with(at_resolution).gaps


@pytest.mark.skipif(not CANONICAL, reason='Canonical casting offer')
@pytest.mark.parametrize(
    'eligibility, supported',
    [
        ('actor == controller && mana_value <= 4', True),
        ('actor == controller', False),
        ('actor == controller || mana_value <= 4', False),
    ],
)
def test_complete_offer_citation_still_requires_the_cast_operands(eligibility, supported):
    from pipeline.transforms.strategy.provision_regulation import CastRule

    owner, data = exile_offer()
    grant = data['abilities'][0]['effects'][3]
    rule = grant['regulate']
    source = rule['clause']
    clause = source.replace('its mana value is 3', "that spell's mana value is 4")
    owner['oracle_text'] = owner['oracle_text'].replace(source, clause)
    rule.update(clause=clause, eligibility=eligibility)
    payment, command = clause.split(', ')
    grant['conditions'] = [payment, command]
    graph = deck((owner, Extraction.model_validate(data)))
    if not supported:
        assert graph.gaps and not graph.regulations
        return
    assert not graph.gaps
    (offer,) = graph.regulations
    assert offer.edge.conditions == (payment, command)
    assert isinstance(offer.rule, CastRule) and offer.rule.eligibility == eligibility
    assert graph.requires(offer.edge) == graph.select(Selector(0, 'card-exiled'))
