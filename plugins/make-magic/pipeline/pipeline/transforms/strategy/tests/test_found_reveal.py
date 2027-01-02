"""A reveal during a search must use the selected card and the searching player."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import PERMANENT
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


def _search(actor) -> dict:
    player = {'kind': 'player', 'player': actor, 'guards': []}
    return dict(
        RESULT,
        event='search-library',
        subject=player,
        library_owner=player,
        found=dict(OBJ, zone='library', fragment='t:land', destination='hand'),
        maximum=1,
        result_id='pick',
    )


REVEAL = dict(RESULT, event='card-revealed', subject=ref('pick', 'found'), from_top=None)
COMMAND = 'Search your library for a land card, reveal it, put it into your hand, then shuffle.'


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize(
    'actor,text',
    [
        ('you', COMMAND),
        ('you', 'You gain 1 life. ' + COMMAND),
        (
            'opponent',
            'An opponent searches their library for a land card, reveals it, puts it into their hand, then shuffles.',
        ),
    ],
)
def test_only_the_searcher_reveals_the_found_card_before_it_moves(monkeypatch, builder, actor, text):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    find = _search(actor)
    shuffle = dict(RESULT, event='library-shuffled', subject=find['subject'])
    doc = packet(dict(SPELL, moves_library=True, effects=[find, REVEAL, shuffle]))
    source = card('Seek', 'Sorcery', text)
    for side in ('you', 'opponent'):
        view = deck(
            (source, doc),
            watcher('card-revealed', actor=side, origin='library'),
            (card('Field', 'Land'), packet()),
            (card('Stone', 'Artifact'), packet()),
        )
        assert not view.gaps
        (selection,) = view.select(Selector(0, 'search-library', subject='deck'))
        reveal = Selector(0, 'card-revealed', origin='library')
        (shown,) = view.select(reveal)
        assert view.dependencies(shown) == (selection,)
        draw = Selector(1, 'draw-a-card')
        assert observe(view, reveal, draw, participant=3).status == 'incompatible'
        expected = 'supported' if actor == side else 'incompatible'
        assert observe(view, reveal, draw, participant=2).status == expected
        assert shown.output and shown.output.actor == actor


@pytest.mark.parametrize('subject', [ref('missing', 'found'), ref('pick'), ref('pick', 'action')])
def test_reveal_needs_the_named_found_role(monkeypatch, subject):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    effects = [_search('you'), dict(REVEAL, subject=subject)]
    view = deck((card('Seek', 'Sorcery', COMMAND), packet(dict(SPELL, moves_library=True, effects=effects))))
    assert view.gaps and view.select(Selector(0, 'search-library'))
    assert not view.select(Selector(0, 'card-revealed'))


def test_an_independent_reveal_keeps_its_own_actor_and_the_search_filter(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'Search your library for a land card. An opponent reveals it. Put it into your hand.'
    guard = {
        'slot': 'object',
        'fragment': '',
        'condition': 'event.actor == "opponent"',
        'snapshot': 'objects',
    }
    effects = [_search('you'), dict(REVEAL, guards=[guard])]
    source = card('Seek', 'Sorcery', text), packet(dict(SPELL, moves_library=True, effects=effects))
    for side in ('you', 'opponent'):
        view = deck(source, watcher('card-revealed', actor=side), (card('Field', 'Land'), packet()))
        assert not view.gaps
        result = observe(view, Selector(0, 'card-revealed'), Selector(1, 'draw-a-card'), participant=2)
        assert result.status == ('supported' if side == 'opponent' else 'incompatible')


@pytest.mark.parametrize(
    'header',
    [
        'When this creature enters',
        'Whenever this creature enters',
        'When this creature enters the battlefield',
        'When this artifact creature enters',
        'When this creature enters or attacks',
    ],
)
@pytest.mark.parametrize(
    'event,subject,confirmed',
    [
        ('creature-enters-battlefield', 'self', True),
        ('permanent-enters-battlefield', 'self', True),
        ('permanent-returned', 'self', False),
        ('creature-enters-battlefield', 'other', False),
    ],
)
def test_entry_search_only_corroborates_the_revealer_on_its_own_route(monkeypatch, header, event, subject, confirmed):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = (
        f'{header}, you may search your library for up to two land cards, '
        'reveal them, put them into your hand, then shuffle.'
    )
    find = dict(_search('you'), maximum=2)
    effects = [find, REVEAL, dict(RESULT, event='library-shuffled', subject=ref('you'))]
    route = trigger(event, subject=subject)
    if event == 'permanent-returned':
        route['match']['destination'] = None
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[route], effects=effects))
    view = deck((card('Guide', 'Creature', text), doc))
    assert view.select(Selector(0, 'search-library'))
    (shown,) = view.select(Selector(0, 'card-revealed'))
    assert shown.output and shown.output.actor == ('you' if confirmed else 'either')


@pytest.mark.parametrize(
    'text',
    [
        'Search your library for a land card and have an opponent look at it and reveal it.',
        'Search your library for a land card. An opponent reveals it.',
        'Search your library for a land card, reveal it, then reveal a card from your hand.',
        'Creatures have "{T}: Search your library for a land card, reveal it, then shuffle."',
    ],
)
def test_a_found_card_alone_does_not_establish_who_reveals_it(monkeypatch, text):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Study', 'Sorcery', text)
    doc = packet(dict(SPELL, moves_library=True, effects=[_search('you'), REVEAL]))
    view = deck((source, doc))
    assert not view.select(Selector(0, 'card-revealed', actor='you'))


@pytest.mark.parametrize(
    'route,header,confirmed',
    [
        (trigger('upkeep-begins', subject='player'), 'At the beginning of your upkeep, if you control a land', True),
        (
            trigger('upkeep-begins', subject='player', actor='opponent'),
            'At the beginning of your upkeep, if you control a land',
            False,
        ),
        (trigger('creature-enters-battlefield', subject='self'), 'When this creature enters, draw a card. Then', False),
        (
            trigger('creature-enters-battlefield', subject='self'),
            'When this creature enters, draw a card. When it dies',
            False,
        ),
    ],
)
def test_search_must_belong_to_the_same_triggered_instruction(monkeypatch, route, header, confirmed):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = f'{header}, you may {COMMAND.lower()}'
    effects = [_search('you'), REVEAL, dict(RESULT, event='library-shuffled', subject=ref('you'))]
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[route], effects=effects))
    view = deck((card('Guide', 'Creature', text), doc))
    (search,) = view.select(Selector(0, 'search-library'))
    (shown,) = view.select(Selector(0, 'card-revealed'))
    assert view.dependencies(shown) == (search,)
    assert shown.output and shown.output.actor == ('you' if confirmed else 'either')


SNOW = 'a snow permanent card, a legendary card, or a Saga card'


def _list_selection(criteria, fragment):
    text = f'Search your library for {criteria}, reveal it, put it into your hand, then shuffle.'
    find = _search('you')
    find['found']['fragment'] = fragment
    return card('Find', 'Sorcery', text), packet(dict(SPELL, moves_library=True, effects=[find, REVEAL]))


@pytest.mark.parametrize(
    'criteria,fragment',
    [
        (SNOW, '((t:snow is:permanent) or t:legendary or t:saga)'),
        (SNOW, f'((t:snow {PERMANENT}) or t:legendary or t:saga)'),
        ('a land card, an artifact card, or a creature card', '(t:creature or t:land or t:artifact)'),
    ],
)
def test_search_alternatives_still_identify_who_reveals(monkeypatch, criteria, fragment):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    pick = _list_selection(criteria, fragment)
    for side in ('you', 'opponent'):
        view = deck(
            pick,
            watcher('card-revealed', actor=side),
            (card('Match', 'Snow Artifact'), packet()),
            (card('Other', 'Snow Instant'), packet()),
        )
        reveal = Selector(0, 'card-revealed', actor='you')
        draw = Selector(1, 'draw-a-card')
        assert bool(observe(view, reveal, draw, participant=2).witnesses) == (side == 'you')
        assert not observe(view, reveal, draw, participant=3).witnesses


@pytest.mark.parametrize(
    'fragment', ['', '(t:snow or t:legendary or t:saga)', f'((t:snow {PERMANENT}) or t:legendary or t:saga or t:land)']
)
def test_incomplete_library_criteria_cannot_supply_a_reveal(monkeypatch, fragment):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(
        _list_selection(SNOW, fragment),
        watcher('card-revealed', actor='you'),
        (card('Other', 'Snow Instant'), packet()),
    )
    assert view.gaps and not view.select(Selector(0, 'card-revealed'))


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize(
    'conditions,expected',
    [
        (['event.actor == "you"', 'candidate.resolution.power <= 2'], 'supported'),
        (['event.actor == "you" && candidate.resolution.power <= 2'], 'supported'),
        (['candidate.resolution.power <= 2 && ("you" == event . actor && event.origin == "library")'], 'supported'),
        (['event.actor == "opponent" && candidate.resolution.power <= 2'], 'incompatible'),
        (['event.paid && candidate.resolution.power <= 2'], 'unknown'),
        (['candidate.resolution.power <= 2 && action.effective_x > 0'], 'unknown'),
        (['event.actor == "opponent" || candidate.resolution.power <= 2'], 'unknown'),
    ],
)
def test_searcher_does_not_need_a_qualifying_find(monkeypatch, builder, conditions, expected):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    find = _search('you')
    guards = [{'slot': 'object', 'fragment': '', 'snapshot': 'resolution', 'condition': c} for c in conditions]
    find['found'].update(fragment='t:creature', snapshot='resolution', guards=guards)
    text = 'Search your library for a creature card with power 2 or less and put it into your hand.'
    doc = packet(dict(SPELL, moves_library=True, effects=[find]))
    graph = deck((card('Seek', 'Sorcery', text), doc), watcher('search-library', subject='player', destination=None))
    assert not graph.gaps
    search = Selector(0, 'search-library', subject='player')
    result = observe(graph, search, Selector(1, 'draw-a-card'), participant='you')
    result.verify()
    assert result.status == expected
    if expected == 'supported':
        (edge,) = graph.select(Selector(0, 'search-library', subject='deck'))
        assert edge.output
        facts = {'actor': 'you', 'object': 'C', 'origin': 'library', 'destination': 'hand', 'object_owner': 'you'}
        for power, valid in [(None, None), (3, False), (2, True)]:
            current = {'C': {'type_line': 'Creature', 'power': power}}
            found = Observation('search-library', facts, {}, current)
            assert found.check(edge.output, holder=edge.object_id, producer=True) is valid
