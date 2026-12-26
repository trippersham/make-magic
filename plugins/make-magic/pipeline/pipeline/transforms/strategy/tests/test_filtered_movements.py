"""Keep the filter on the exact earlier movement, even with several eligible cards."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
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
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def _check(name, fragment, snapshot='objects'):
    guard = {'fragment': fragment, 'slot': 'object', 'snapshot': snapshot, 'bind': [], 'mv_above': None}
    return {'participant': ref(name), 'guard': guard}


def _return(
    destination='battlefield',
    check='returned',
    subject='returned',
    selection='(t:artifact or t:creature) mv<=3',
    fragment='t:creature',
    cited=True,
):
    text = (
        'Return target artifact or creature card with mana value 3 or less from your graveyard to '
        'the battlefield. If a creature enters this way, it enters with an additional +1/+1 '
        'counter on it.'
    )
    source = card('Recommission', 'Sorcery', text)
    target = dict(OBJ, **SLOT, id='picked', fragment=selection, zone='graveyard', controller='you')
    returned = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=ref('picked'),
        destination=destination,
        tapped=None,
        result_id='returned',
    )
    counter = dict(
        RESULT,
        event='counter-placed',
        subject=ref(subject) if isinstance(subject, str) else subject,
        counter_kind='+1/+1',
        quantity=1,
        placer=None,
        after=[ref('returned', 'action')],
        conditions=['If a creature enters this way'] if cited else [],
        check=[_check(check, fragment, 'resolution')] if fragment else [],
    )
    action = dict(SPELL, targets=[target], effects=[returned, counter])
    return deck(
        (source, packet(action)),
        watcher('counter-placed'),
        (card('Body', 'Creature'), packet()),
        (card('Rock', 'Artifact'), packet()),
        (card('Expensive', 'Creature') | {'cmc': 4}, packet()),
    )


@pytest.mark.parametrize('cited', [True, False])
def test_entry_check_cannot_borrow_a_different_returned_card(cited):
    graph = _return(cited=cited)
    gain = Selector(0, 'counter-placed')
    draw = Selector(1, 'draw-a-card')
    assert not graph.gaps
    (move,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (counter,) = graph.select(gain)
    assert counter.after == counter.from_results == (move.branch,)
    assert bool(observe(graph, gain, draw, participant=2).witnesses)
    for who in [3, 4]:
        assert not observe(graph, gain, draw, participant=who).witnesses
    assert not observe(_return(selection='t:artifact'), gain, draw, participant=3).witnesses


@pytest.mark.parametrize(
    'changes',
    [
        {'check': 'picked'},
        {'fragment': 't:artifact'},
        {'fragment': 't:artifact', 'cited': False},
        {'fragment': '', 'cited': False},
        {'fragment': ''},
        {'check': 'other'},
        {'subject': 'picked'},
        {'subject': dict(OBJ, zone='battlefield', controller='you')},
        {'destination': 'hand'},
        {'destination': 'library'},
    ],
)
def test_entry_condition_needs_the_earlier_entry(changes):
    graph = _return(**changes)
    assert graph.gaps and not graph.select(Selector(0, 'counter-placed'))


def _bounce(
    *types, what='t:land', check='returned', other=True, active=False, extra=False, fragment='t:desert', explicit=False
):
    text = (
        "When this land enters, return a land you control to its owner's hand. If another Desert "
        'was returned this way, surveil 1. (Look at the top card of your library. You may put it '
        'into your graveyard.)'
    )
    if not other:
        text = text.replace('another Desert', 'a Desert')
    if active:
        text = text.replace('another Desert was returned', 'you returned another Desert')
    if extra:
        text = text.replace('surveil 1.', 'surveil 1. If another creature entered this turn, gain 1 life.')
    test = _check(check, fragment)
    if explicit:
        test['guard']['bind'] = [{'fact': 'object', 'op': 'ne', 'value': '$source'}]
    source = card('Arid Archway', 'Land — Desert', text)
    land = dict(OBJ, fragment=what, zone='battlefield', destination='hand', controller='you')
    bounce = dict(RESULT, event='permanent-returned', result_id='returned', subject=land)
    surveil = dict(
        RESULT,
        event='surveil',
        subject={'kind': 'player', 'player': 'you', 'guards': []},
        after=[ref('returned', 'action')],
        conditions=[text.split('. ')[1].partition(',')[0], 'surveil 1'],
        check=[test] if fragment else [],
    )
    action = dict(
        TRIGGER,
        triggers=[trigger('land-enters-battlefield', subject='self')],
        moves_library=True,
        effects=[bounce, surveil],
    )
    return deck(
        (source, packet(action)),
        watcher('card-enters-graveyard', origin='library'),
        (card('Page', 'Instant'), packet()),
        *((card(str(i), t), packet()) for i, t in enumerate(types)),
    )


def test_a_filtered_return_needs_another_eligible_land():
    draw = Selector(1, 'draw-a-card')
    result = Selector(0, 'card-enters-graveyard')
    assert observe(_bounce(other=False), result, draw, participant=2).witnesses
    assert observe(_bounce(other=False, extra=True), result, draw, participant=2).witnesses
    assert observe(_bounce('Land — Desert', explicit=True), result, draw, participant=2).witnesses
    for view in (
        _bounce('Land — Mountain', active=True),
        _bounce('Land — Mountain', fragment='t:land'),
        _bounce('Land — Mountain', fragment=''),
    ):
        assert view.select(Selector(0, 'permanent-returned'))
        assert not observe(view, result, draw, participant=2).witnesses
    for kinds in [('Land — Desert',), ('Land — Mountain', 'Land — Desert')]:
        graph = _bounce(*kinds)
        assert not graph.gaps
        (move,) = graph.select(Selector(0, 'permanent-returned'))
        assert move.output and move.output.fragment == 't:land'
        assert observe(graph, result, draw, participant=2).witnesses
    for graph in (
        _bounce(),
        _bounce('Land — Mountain'),
        _bounce('Land — Desert', 'Land — Mountain', what='t:mountain'),
        _bounce('Land — Desert', check='missing'),
    ):
        assert not observe(graph, result, draw, participant=2).witnesses


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('kind,label', [('Land', 'luck'), ('Artifact', 'charge')])
def test_named_self_entry_preserves_the_holder_and_its_receipt(monkeypatch, builder, kind, label):
    from pipeline.transforms.strategy.tests.test_ability_permissions import STATIC

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card('Host', kind, f'This {kind.lower()} enters with a {label} counter on it.')
    event = 'land-enters-battlefield' if kind == 'Land' else 'artifact-enters'
    entry = dict(
        RESULT,
        event=event,
        subject=ref('self'),
        result_id='arrival',
        tapped=None,
    )
    mark = dict(RESULT, event='counter-placed', subject=ref('arrival'), counter_kind=label, quantity=1, placer=None)

    def read(*effects):
        return deck(
            (source, packet(dict(STATIC, effects=list(effects)))),
            watcher('counter-placed'),
            (card('Twin', kind), packet()),
        )

    graph = read(entry, mark)
    result = Selector(0, 'counter-placed', subject='self')
    (placed,) = graph.select(result)
    (origin,) = graph.select(Selector(0, event))
    assert graph.dependencies(placed) == (origin,)
    draw = Selector(1, 'draw-a-card')
    # Only direct construction carries arbitrary declared counter kinds.
    if builder == 'direct' or label == 'charge':
        assert observe(graph, result, draw, participant=0).witnesses
    assert not observe(graph, result, draw, participant=2).witnesses
    assert not read(mark).select(Selector(0, 'counter-placed'))
