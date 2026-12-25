"""A required earlier result can act on a different participant of the same action."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    CREATURE,
    DRAW,
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def deck(*pairs):
    return compile_graph(
        [c for c, _ in pairs],
        {c['oracle_id']: record(c, doc) for c, doc in pairs},
        set(load_assets().events),
    )


def search(after, subtype='Plains'):
    source = card(
        'Find ' + subtype,
        'Land',
        f'When this land dies, you may search your library for a {subtype} card, '
        'put it onto the battlefield tapped, then shuffle.',
    )
    find = dict(
        RESULT,
        event='search-library',
        result_id='search',
        subject=ref('you'),
        library_owner=ref('you'),
        found=dict(OBJ, fragment='t:' + subtype.lower(), zone='library', destination='battlefield'),
        maximum=1,
    )
    place = dict(RESULT, event='land-enters-battlefield', subject=ref('search', 'found'), tapped=True)
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('you'), after=after)
    return source, packet(
        dict(
            TRIGGER,
            moves_library=True,
            triggers=[trigger('permanent-dies', subject='self', origin='battlefield')],
            effects=[find, place, shuffle],
        )
    )


@pytest.mark.parametrize('role', ['subject', 'action', 'found', None])
def test_shuffle_requires_a_search_witness_without_reusing_the_land(role):
    source = search([ref('search', role)])
    listener = watcher('library-shuffled', subject='player')
    for subtype in ('Forest', 'Plains'):
        graph = deck(source, listener, (card(subtype, 'Basic Land — ' + subtype), packet()))
        (find,) = graph.select(Selector(0, 'search-library'))
        (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
        assert graph.dependency_roles(shuffle) == {'after': (find,)}
        result = observe(graph, Selector(0, 'library-shuffled'), Selector(1, 'draw-a-card'), participant='you')
        assert bool(result.witnesses) == (subtype == 'Plains')
        assert not shuffle.from_results


@pytest.mark.parametrize('typed_selection,linked', [(True, True), (False, True), (False, False)])
def test_counter_depends_on_exile_for_both_entry_and_downstream(typed_selection, linked):
    source = card(
        'Host',
        'Creature',
        "When this creature enters, exile target player's graveyard. "
        'Put a number of +1/+1 counters on this creature equal to the number of creature cards exiled this way.',
    )
    exile = dict(
        RESULT,
        event='card-exiled',
        result_id='gone',
        subject=dict(OBJ, zone='graveyard', destination='exile', fragment='t:creature' if typed_selection else ''),
    )
    counter = dict(
        RESULT,
        event='counter-placed',
        subject=ref('self'),
        counter_kind='+1/+1',
        quantity=None,
        placer=None,
        after=[ref('gone')] if linked else [],
    )
    doc = packet(
        dict(
            TRIGGER,
            targets=[dict(SLOT, kind='player', id='who', player='either', guards=[])],
            triggers=[trigger('creature-enters-battlefield', subject='self')],
            effects=[exile, counter],
        )
    )
    for kind in ('Land', 'Creature'):
        graph = deck((source, doc), watcher('counter-placed'), (card('Other', kind), packet()))
        (effect,) = graph.select(Selector(0, 'counter-placed'))
        walk = graph.traverse()
        incoming = [p for p in walk.paths if p.target == effect]
        outgoing = [p for p in walk.paths if p.source == effect]
        if not typed_selection:
            # Every card can leave the graveyard. Only the qualifying subset can provide counters.
            exile_view = deck((source, doc), watcher('card-exiled', actor='either'), (card('Other', kind), packet()))
            assert observe(exile_view, Selector(0, 'card-exiled'), Selector(1, 'draw-a-card'), participant=2).witnesses
        if not linked:
            assert graph.gaps and any(p.source == effect for p in walk.unresolved)
        if kind == 'Creature' and linked:
            assert incoming and outgoing and walk.downstream(incoming[0]) == tuple(outgoing)
            assert {p.position for p in outgoing} == {0}
        else:
            assert not incoming and not outgoing


def test_exile_and_later_play_require_a_legal_damage_recipient():
    source = card(
        'Burn',
        'Sorcery',
        'Burn deals 5 damage to target creature. '
        'Look at the top X cards of your library, where X is the excess damage dealt this way. '
        'You may exile one of those cards. You may play the exiled card this turn.',
    )
    damage = dict(RESULT, event='damage-dealt', recipient=ref('body'), source=ref('self'), result_id='hit', amount=5)
    exile = dict(
        RESULT,
        event='card-exiled',
        subject=dict(OBJ, zone='library', destination='exile'),
        after=[ref('hit')],
        result_id='gone',
    )
    play = dict(
        RESULT,
        event='card-played',
        subject=ref('gone'),
        actor='you',
        attribute=None,
        additional_plays=None,
        until='end-of-turn',
        from_top=None,
    )
    doc = packet(dict(SPELL, moves_library=True, targets=[CREATURE], effects=[damage, exile, play]))
    shroud = dict(BASE, keyword={'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None})
    for candidate, eligible in (
        ((card('Stone', 'Artifact'), packet()), False),
        ((card('Hidden', 'Creature', 'Shroud'), packet(keywords=[shroud])), False),
        ((card('Other', 'Creature'), packet()), True),
    ):
        for event in ('card-exiled', 'card-played', 'spell-cast'):
            graph = deck((source, doc), watcher(event, actor='either'), candidate)
            assert graph.select(Selector(0, event))
            result = observe(graph, Selector(0, event, line=1), Selector(1, 'draw-a-card'), participant=1)
            assert bool(result.witnesses) == eligible, event


@pytest.mark.parametrize('bad', [ref('absent'), ref('self'), ref('search', 'recipient'), ref('self', 'action')])
def test_invalid_prerequisite_cannot_be_dropped(bad):
    graph = deck(search([bad]))
    assert graph.gaps
    assert not graph.select(Selector(0, 'library-shuffled'))
    assert graph.select(Selector(0, 'search-library'))


@pytest.mark.parametrize('order', [('Plains', 'Forest'), ('Forest', 'Plains')])
def test_identical_local_receipts_cannot_cross_card_positions(order):
    first, second = (search([ref('search')], kind) for kind in order)
    graph = deck(
        first,
        second,
        first,
        watcher('library-shuffled', subject='player'),
        (card('Plains', 'Basic Land — Plains'), packet()),
    )
    positions = (*order, order[0])
    for i, kind in enumerate(positions):
        (find,) = graph.select(Selector(i, 'search-library'))
        (shuffle,) = graph.select(Selector(i, 'library-shuffled'))
        assert graph.dependencies(shuffle) == (find,)
        assert bool(
            observe(graph, Selector(i, 'library-shuffled'), Selector(3, 'draw-a-card'), participant='you').witnesses
        ) == (kind == 'Plains')
    assert {p.source.position for p in graph.traverse().paths if p.event == 'library-shuffled'} == {
        i for i, kind in enumerate(positions) if kind == 'Plains'
    }


def test_an_eligible_exile_in_another_mode_cannot_authorize_a_draw():
    modes = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'move', 'line': 2, 'cost': None}, {'id': 'benefit', 'line': 3, 'cost': None}],
    }
    exile = dict(RESULT, event='card-exiled', result_id='gone', subject=ref('body'), mode='move', line=2)
    for same in (True, False):
        line = 2 if same else 3
        text = 'Choose one —\n• Exile target creature.' + (' Draw a card.\n• Scry 1.' if same else '\n• Draw a card.')
        draw = dict(DRAW, mode='move' if same else 'benefit', line=line, after=[ref('gone')])
        effects = [exile, draw]
        if same:
            effects.append(dict(DRAW, event='scry', mode='benefit', line=3))
        doc = packet(dict(SPELL, targets=[dict(CREATURE, mode='move')], choices=modes, effects=effects))
        graph = deck(
            (card('Choice', 'Sorcery', text), doc),
            (card('Body', 'Creature'), packet()),
            watcher('draw-a-card', subject='player'),
        )
        supplier = deck(
            (card('Choice', 'Sorcery', text), doc),
            (card('Body', 'Creature'), packet()),
            watcher('card-exiled', actor='either'),
        )
        assert observe(supplier, Selector(0, 'card-exiled'), Selector(2, 'draw-a-card'), participant=1).witnesses
        (move,) = graph.select(Selector(0, 'card-exiled'))
        assert move.mode == 'move'
        assert bool(graph.select(Selector(0, 'draw-a-card'))) == same
        assert (
            bool(observe(graph, Selector(0, 'draw-a-card'), Selector(2, 'draw-a-card'), participant='you').witnesses)
            == same
        )
        if not same:
            assert graph.gaps


def test_a_successful_exported_result_cannot_supply_a_second_action():
    source = card('Actions', 'Sorcery', 'Exile target creature.\nDraw a card.')
    exile = dict(RESULT, event='card-exiled', result_id='gone', subject=ref('body'))
    doc = packet(
        dict(SPELL, targets=[CREATURE], effects=[exile]), dict(SPELL, line=2, effects=[dict(DRAW, after=[ref('gone')])])
    )
    graph = deck((source, doc), (card('Body', 'Creature'), packet()), watcher('card-exiled', actor='either'))
    assert observe(graph, Selector(0, 'card-exiled'), Selector(2, 'draw-a-card'), participant=1).witnesses
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


@pytest.mark.parametrize('role', [None, 'action'])
def test_a_paid_exile_cannot_authorize_an_unpriced_draw(role):
    from pipeline.transforms.strategy.token_rules import Cost

    text = (
        'As an additional cost to cast this spell, you may pay 2 life.\n'
        'If you paid the additional cost, exile target creature'
    )
    payment = {'id': 'price', 'line': 1, 'cost': Cost(life=2).model_dump(), 'optional': True, 'sacrifice_guards': []}
    exile = dict(RESULT, event='card-exiled', result_id='gone', subject=ref('body'), payment='price')
    for paid in (True, False):
        source = card('Price', 'Sorcery', text + (' and draw a card.' if paid else '. Draw a card.'))
        draw = dict(DRAW, payment='price' if paid else None, after=[ref('gone', role)])
        doc = packet(dict(SPELL, line=2, targets=[CREATURE], additional=payment, effects=[exile, draw]))
        graph = deck((source, doc), (card('Body', 'Creature'), packet()), watcher('draw-a-card', subject='player'))
        assert graph.select(Selector(0, 'card-exiled'))
        result = observe(graph, Selector(0, 'draw-a-card'), Selector(2, 'draw-a-card'), participant='you')
        assert bool(result.witnesses) == paid


@pytest.mark.parametrize('role', [None, 'action'])
def test_player_result_supplies_success_without_becoming_the_discarded_card(role):
    from pipeline.transforms.strategy import benchmark_contract as grade

    source = card(
        'Riddlesmith',
        'Creature — Human Artificer',
        'Whenever you cast an artifact spell, you may draw a card. If you do, discard a card.',
    )
    draw = dict(DRAW, result_id='draw_1', conditions=['you may draw a card'])
    discard = dict(
        RESULT,
        event='discard',
        quantity=1,
        subject=dict(OBJ, zone='hand', destination='graveyard', controller='you'),
        after=[ref('draw_1', role)],
        conditions=['If you do'],
    )

    def read(*effects):
        action = dict(TRIGGER, triggers=[trigger('spell-cast', fragment='t:artifact')], effects=list(effects))
        return deck((source, packet(action)), watcher('discard', actor='you'), (card('Other', 'Creature'), packet()))

    graph = read(draw, discard)
    result = Selector(0, 'discard')
    prior = Selector(0, 'draw-a-card')
    assert grade.dependency(graph, result, prior) == 'supported'
    assert observe(graph, result, Selector(1, 'draw-a-card'), participant=2).witnesses
    assert not read(discard).select(result)
    assert not read(draw, dict(discard, after=[ref('draw_1', 'recipient')])).select(result)
    assert grade.dependency(read(draw, dict(discard, after=[])), result, prior) == 'mismatch'


def test_prerequisite_checks_the_land_that_entered_without_restricting_the_entry():
    from pipeline.transforms.strategy import benchmark_contract as grade

    source = card(
        'Spelunking',
        'Enchantment',
        'When this enchantment enters, draw a card. '
        'You may put a land card from your hand onto the battlefield. '
        'If you put a Cave onto the battlefield this way, you gain 4 life.',
    )
    land: dict = dict(
        RESULT,
        result_id='land_entry',
        event='land-enters-battlefield',
        subject=dict(OBJ, fragment='t:land', zone='hand', destination='battlefield', controller='you'),
        tapped=None,
    )
    guard = {'fragment': 't:cave', 'bind': [], 'slot': 'object', 'snapshot': 'resolution', 'mv_above': None}
    gain = dict(RESULT, event='lifegain', quantity=4, subject=ref('you'), after=[ref('land_entry')])

    def read(kind, check, entry=land):
        act = dict(
            TRIGGER,
            triggers=[trigger('permanent-enters-battlefield', subject='self')],
            effects=[DRAW, entry, dict(gain, check=check)],
        )
        return deck((source, packet(act)), watcher('lifegain', subject='player'), (card('Candidate', kind), packet()))

    prior = Selector(0, 'land-enters-battlefield')
    result = Selector(0, 'lifegain')
    listener = Selector(1, 'draw-a-card')
    checks = [{'participant': ref('land_entry'), 'guard': guard}]
    for kind, expected in [('Land — Cave', True), ('Basic Land — Forest', False)]:
        graph = read(kind, checks)
        assert grade.dependency(graph, result, prior) == 'supported'
        (entered,) = graph.select(prior)
        assert entered.output and entered.output.fragment == 't:land'
        assert bool(observe(graph, result, listener, participant='you').witnesses) == expected
    assert not read('Land — Cave', [{'participant': ref('unknown'), 'guard': guard}]).select(result)
    no_entry = read('Land — Cave', checks, dict(land, subject=dict(land['subject'], fragment='t:forest')))
    assert not observe(no_entry, result, listener, participant='you').witnesses


@pytest.mark.parametrize('side', ['you', 'opponent', 'either'])
def test_same_player_reference_is_stronger_than_ordered_success(side):
    """Winds of Change keeps each drawing player tied to their own shuffle."""
    source = card(
        'Wind',
        'Sorcery',
        'Each player shuffles the cards from their hand into their library, then draws that many cards.',
    )
    shuffle = dict(
        RESULT, event='library-shuffled', result_id='mixed', subject={'kind': 'player', 'player': side, 'guards': []}
    )
    draw = dict(DRAW, subject=ref('mixed', 'subject'), quantity=None)
    act = dict(SPELL, moves_library=True, effects=[shuffle, draw])
    listener = watcher('draw-a-card', subject='player', actor='either')
    graph = deck((source, packet(act)), listener)
    (result,) = graph.select(Selector(0, 'draw-a-card'))
    assert result.from_results and not result.after
    for player in ('you', 'opponent'):
        answer = observe(graph, Selector(0, 'draw-a-card'), Selector(1, 'draw-a-card'), participant=player)
        assert bool(answer.witnesses) == (side in (player, 'either'))
