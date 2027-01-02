"""A search binds one cast, one player and at most one found card."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_action_values import ceiling, whir
from pipeline.transforms.strategy.tests.test_wc_improvise import proposal


def reviewed_search():
    source, doc = whir()
    body = doc.model_dump(by_alias=True, mode='json')
    search, entry, _ = body['abilities'][0]['effects']
    search['found']['guards'].append(dict(ceiling(), condition='candidate.owner == "you"'))
    entry['guards'] = [
        dict(
            ceiling(),
            condition='candidate.owner == actor.identity && candidate.controller == actor.identity '
            '&& !event.token && event.destination == "battlefield"',
        )
    ]
    return source, type(doc).model_validate(body)


@pytest.fixture
def library(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(reviewed_search(), *((card(n, 'Artifact') | {'cmc': 3}, packet()) for n in ('A', 'B')))
    assert not graph.gaps
    return graph


def edge(graph, event):
    (result,) = graph.select(Selector(0, event))
    return result


def change(event, **facts):
    return replace(event, facts=event.facts | facts)


@pytest.mark.parametrize('caster', ['Ada', 'you'])
def test_search_uses_the_cast_identity_without_replacing_relative_card_facts(library, caster):
    search = edge(library, 'search-library')
    entry = edge(library, 'artifact-enters')
    total = CastPaymentTotal('first', search.object_id, caster, 4)
    use = action_values(library, search, identity='first', actor=caster, chosen_x=3, payment=total)
    facts = {
        'actor': 'you',
        'cast_id': 'first',
        'caster': caster,
        'object': 'A',
        'object_owner': 'you',
        'origin': 'library',
        'token': False,
    }
    current = {'type_line': 'Artifact', 'cmc': 3}
    pending = Observation(
        'search-library', facts, {'A': dict(current, cmc=1)}, {'A': current}, announcement=use, cast_payment=total
    )
    valid, found = library.bind_pending(search, pending)
    assert valid is True and found.selection is not None
    for attempt, expected in (
        (change(pending, object_owner='opponent'), False),
        (change(pending, object_owner=None), None),
        (change(pending, actor='opponent'), False),
        (change(pending, actor=None), None),
        (change(pending, cast_id='second'), None),
        (change(pending, caster='Ben'), None),
        (replace(pending, announcement=None), None),
        (replace(pending, cast_payment=replace(total, cast_id='second')), None),
        (replace(pending, resolution={'B': current}), None),
        (replace(pending, resolution={'A': dict(current, cmc=4), 'B': current}), False),
        (pending, True),
    ):
        assert library.replace_pending(search, attempt, ()).permitted is expected
    put = replace(found, event='artifact-enters', producer_key=entry.key)
    put = change(put, destination='battlefield', object_controller='you')
    for attempt, expected in (
        (put, True),
        (change(put, caster='Ben'), None),
        (change(put, cast_id='second'), False),
        (change(put, object_controller='opponent'), False),
        (change(put, object_owner=None), None),
        (replace(change(put, object='B'), resolution={'B': current}), False),
        (change(put, cast=True), False),
        (change(put, cast=False), True),
        (replace(put, selection=None), None),
        (put, True),
    ):
        assert library.replace_pending(entry, attempt, ()).permitted is expected
    if caster == 'Ada':
        for producer, observation in ((search, pending), (entry, put)):
            assert library.bind_pending(producer, change(observation, caster=None))[0] is None


@pytest.mark.parametrize(
    'player, controller, expected',
    [('you', None, True), ('opponent', 'Ada', False), ('Ada', 'Ada', True), ('Ben', 'Ada', False), ('Ada', None, None)],
)
def test_no_find_and_shuffle_need_the_same_side_even_without_a_card(library, player, controller, expected):
    search = edge(library, 'search-library')
    shuffle = edge(library, 'library-shuffled')
    assert not library.dependencies(shuffle)
    (port,) = (p for e, p in library.supplies if e is search and p.subject == 'player')
    facts = {'actor': 'you', 'object': player, 'source_controller': controller, 'origin': 'library'}
    no_find = Observation('search-library', facts, {})
    assert no_find.check(port, holder=search.object_id, producer=True) is expected
    assert library.bind_pending(shuffle, replace(no_find, event='library-shuffled'))[0] is expected


@pytest.mark.parametrize('field', ['caster', 'cast_id', 'spell', 'mana_spent'])
def test_improvise_rejects_foreign_receipts_and_named_payers(library, field):
    cast = edge(library, 'spell-cast')
    tap = edge(library, 'became-tapped')
    total = CastPaymentTotal('first', cast.object_id, 'Ada', 4)
    spell = Observation('spell-cast', {'actor': 'you', 'object': cast.object_id}, {}, cast_payment=total)
    first, second = [proposal(tap, n, tapped=False, cast_id='first', caster='Ada') for n in ('a', 'b')]

    def permitted(*payments):
        return library.replace_pending(cast, spell, (), payments=payments).permitted

    assert permitted(first, second) is True
    wrong = replace(total, **{field: 5 if field == 'mana_spent' else 'other'})
    assert permitted(first, replace(second, cast_payment=wrong)) is False
    assert permitted(first, change(second, caster='Ben')) is False
    assert permitted(first, change(second, cast_id='other')) is False
    assert permitted(first, change(second, tapped=None)) is None
    assert permitted(first, change(second, object_controller='opponent')) is False
    assert permitted(first, second) is True
