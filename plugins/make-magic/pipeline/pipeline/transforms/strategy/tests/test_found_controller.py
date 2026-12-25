"""A found permanent gets its controller at entry, before any listener is matched."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    graph,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card

LAND = 'land-enters-battlefield'


def _search(name, actor, fragment, maximum=1):
    player = {'kind': 'player', 'player': actor, 'guards': []}
    return dict(
        RESULT,
        event='search-library',
        subject=player,
        library_owner=player,
        found=dict(OBJ, zone='library', destination='battlefield', fragment=fragment),
        maximum=maximum,
        result_id=name,
    )


def _entry(name, **fields):
    return dict(RESULT, event=LAND, subject=ref(name, 'found'), tapped=None, **fields)


def _listener(actor):
    port = trigger(LAND, actor=actor, fragment='t:land', origin='library')
    text = (
        'Whenever a land enters from a library under '
        + ('your control' if actor == 'you' else "an opponent's control")
        + ', draw a card.'
    )
    return card(actor, 'Enchantment', text), packet(dict(TRIGGER, triggers=[port], effects=[DRAW]))


def _paths(text, effects, *lands):
    source = card('Journey', 'Sorcery', text)
    doc = packet(dict(SPELL, effects=effects, moves_library=True))
    result = graph(
        (source, doc),
        *((land, packet()) for land in lands),
        _listener('you'),
        _listener('opponent'),
    )
    assert not result.incomplete
    return sorted((p.subject, p.target.card) for p in result.paths if p.source.position == 0 and p.event == LAND)


@pytest.mark.parametrize(
    'actor,command',
    [('you', 'Search your library'), ('opponent', 'An opponent searches their library')],
)
def test_both_found_lands_enter_for_the_putting_player(actor, command):
    verb = 'put' if actor == 'you' else 'puts'
    text = f'{command} for up to two basic land cards and {verb} them onto the battlefield.'
    effects = [_search('lands', actor, 't:basic t:land', 2), _entry('lands')]
    first = card('Coast', 'Basic Land — Island')
    second = card('Cliffs', 'Basic Land — Mountain')
    other = card('Oasis', 'Land — Desert')
    assert _paths(text, effects, first, second, other) == [('Cliffs', actor), ('Coast', actor)]
    assert _paths(text, effects, second, other) == [('Cliffs', actor)]
    assert _paths(text, effects, other, second, first) == [('Cliffs', actor), ('Coast', actor)]


def test_entries_keep_their_own_search_even_in_reverse_order():
    text = (
        'Search your library for a Forest card. An opponent searches their library for a Plains card. '
        'That player puts the Plains onto the battlefield. Put the Forest onto the battlefield.'
    )
    effects = [
        _search('woods', 'you', 't:forest'),
        _search('fields', 'opponent', 't:plains'),
        _entry('fields'),
        _entry('woods'),
    ]
    doc = packet(dict(SPELL, effects=effects, moves_library=True))
    raw = compile_abilities(doc, [text], source_name='Journey')
    woods, fields, first, second = raw.compile().branches
    assert first.from_results == (fields.branch,)
    assert second.from_results == (woods.branch,)
    forest = card('Wood', 'Land — Forest')
    plains = card('Field', 'Land — Plains')
    assert _paths(text, effects, forest, plains) == [('Field', 'opponent'), ('Wood', 'you')]
    assert _paths(text, effects, forest) == [('Wood', 'you')]


@pytest.mark.parametrize(
    'searcher,controller,fact,value,expected',
    [
        ('you', "an opponent's", 'actor', 'opponent', 'opponent'),
        ('you', "an opponent's", 'object_controller', 'opponent', 'opponent'),
        ('opponent', 'your', 'object_controller', 'you', 'you'),
        ('opponent', "its owner's", 'object_controller', '$object_owner', 'you'),
        ('opponent', "its owner's", 'object_owner', '$actor', 'you'),
    ],
)
def test_explicit_entry_assignment_overrides_the_searcher(searcher, controller, fact, value, expected):
    command = (
        'Search your library for a land card and put'
        if searcher == 'you'
        else 'An opponent searches their library for a land card and puts'
    )
    text = f'{command} it onto the battlefield under {controller} control.'
    guard = {
        'slot': 'object',
        'fragment': '',
        'snapshot': 'objects',
        'mv_above': None,
        'bind': [{'fact': fact, 'op': 'eq', 'value': value}],
    }
    effects = [_search('land', searcher, 't:land'), _entry('land', guards=[guard])]
    assert _paths(text, effects, card('Field', 'Land')) == [('Field', expected)]


def test_control_in_the_trigger_does_not_assign_control_of_the_found_land():
    text = (
        'Whenever a creature enters under your control, an opponent searches their library '
        'for a land card and puts it onto the battlefield.'
    )
    effects = [_search('land', 'opponent', 't:land'), _entry('land')]
    ability = dict(TRIGGER, triggers=[trigger('creature-enters-battlefield')], effects=effects, moves_library=True)
    raw = compile_abilities(packet(ability), [text], source_name='Bargain')
    assert not raw.diagnostics
    _, entry = raw.compile().branches
    assert entry.output and entry.output.actor == 'opponent'


@pytest.mark.parametrize(
    'placement',
    [
        "put it onto the battlefield under that player's control",
        'another player puts it onto the battlefield',
    ],
)
def test_unassigned_controller_is_a_gap_and_keeps_the_search(placement):
    text = f'Search your library for a land card, then {placement}.'
    effects = [_search('land', 'you', 't:land'), _entry('land')]
    doc = packet(dict(SPELL, effects=effects, moves_library=True))
    raw = compile_abilities(doc, [text], source_name='Journey')
    assert raw.diagnostics
    assert [b.output.event for b in raw.compile().branches if b.output] == ['search-library']


def test_found_creature_controller_persists_on_the_follow_up_result():
    text = (
        'An opponent searches their library for a creature card and puts it onto the battlefield. '
        'Put a +1/+1 counter on that creature.'
    )
    search = _search('body', 'opponent', 't:creature')
    entry = dict(_entry('body'), event='creature-enters-battlefield', result_id='entrant')
    counter = dict(
        RESULT, event='counter-placed', subject=ref('entrant'), counter_kind='+1/+1', quantity=1, placer=None
    )
    doc = packet(dict(SPELL, effects=[search, entry, counter], moves_library=True))
    raw = compile_abilities(doc, [text], source_name='Summon')
    assert not raw.diagnostics
    selection, entrant, placement = raw.compile().branches
    assert entrant.from_results == (selection.branch,)
    assert placement.from_results == (entrant.branch,)
    assert entrant.output and (entrant.output.origin, entrant.output.actor) == ('library', 'opponent')
    assert placement.output and (placement.output.origin, placement.output.actor) == ('battlefield', 'opponent')
