"""Executable library evidence and restrictions after exile, using typed inputs only."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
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
from pipeline.transforms.strategy.tests.test_ability_permissions import STATIC, TOP
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_named_reveals import CAST_TRIGGER, REVEAL, SUNBIRD, X_REVEAL
from pipeline.transforms.strategy.tests.test_trigger_links import record

SELECTION = dict(OBJ, zone='library', destination='exile')
EXILE = dict(RESULT, event='card-exiled', subject=SELECTION)
TOP_CARD = 'Exile the top card of your library.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def deck(*pairs):
    cards = [c for c, _ in pairs]
    return compile_graph(cards, {c['oracle_id']: record(c, d) for c, d in pairs}, set(load_assets().events))


def test_named_reveal_checks_zone_owner_separately_from_control():
    action = dict(TRIGGER, triggers=[CAST_TRIGGER], effects=[dict(REVEAL, conditions=[X_REVEAL])])
    source = card('Invocation', 'Enchantment', SUNBIRD)
    view = deck((source, packet(action)))
    (revealed,) = view.select(Selector(0, 'card-revealed', origin='library'))
    assert revealed.output
    assert revealed.output.actor == 'you'
    for owner, expected in [('you', True), ('opponent', False), (None, None)]:
        facts = {
            'object': 'picked',
            'origin': 'library',
            'actor': 'you',
            'object_controller': 'opponent',
            'object_owner': owner,
        }
        observed = Observation('card-revealed', facts, {'picked': {'type_line': 'Forest'}})
        assert observed.check(revealed.output, holder='source', producer=True) is expected


@pytest.mark.parametrize('side,expected', [('you', 'supported'), ('opponent', 'incompatible')])
@pytest.mark.parametrize(
    'command',
    [
        TOP_CARD,
        'Exile the top three cards of your library.',
        'Look at the top X cards of your library, where X is '
        'the number of creatures you control. You may exile one of those cards.',
    ],
)
def test_top_exile_reaches_only_the_right_observer(command, side, expected):
    action = dict(SPELL, moves_library=True, effects=[EXILE])
    library = (card('Book', 'Sorcery', command), packet(action))
    view = deck(library, watcher('card-exiled', origin='library', actor=side), (card('Page', 'Artifact'), packet()))
    verdict = observe(view, Selector(0, 'card-exiled'), Selector(1, 'draw-a-card'), participant=2)
    verdict.verify()
    assert verdict.status == expected


def test_conflicting_library_evidence_never_grants_an_opponent_the_exile():
    source = card('Book', 'Sorcery', TOP_CARD)
    for changed in [
        dict(SELECTION, controller='opponent'),
        dict(
            SELECTION,
            guards=[
                {
                    'slot': 'object',
                    'fragment': '',
                    'bind': [{'fact': 'object_owner', 'op': 'eq', 'value': 'opponent'}],
                    'snapshot': 'objects',
                    'mv_above': None,
                }
            ],
        ),
    ]:
        action = dict(SPELL, moves_library=True, effects=[dict(EXILE, subject=changed)])
        view = deck((source, packet(action)))
        assert view.gaps and not view.select(Selector(0, 'card-exiled'))


def test_distinct_exile_is_not_a_supplier_for_play_permission():
    text = (
        'At the beginning of your upkeep, exile the top card of your library.\n'
        'You may play lands from among cards exiled with this enchantment.'
    )
    holder = card('Vault', 'Enchantment', text)
    other = (card('Another', 'Sorcery', TOP_CARD), packet(dict(SPELL, moves_library=True, effects=[EXILE])))
    selection = dict(
        TRIGGER, moves_library=True, triggers=[trigger('upkeep-begins', subject='player')], effects=[EXILE]
    )
    play = dict(TOP, subject=dict(OBJ, fragment='t:land', zone='exile'), from_top=None)
    permission = dict(STATIC, line=2, effects=[play])

    def build(acts):
        return deck(
            (holder, packet(*acts)), other, watcher('land-enters-battlefield'), (card('Field', 'Land'), packet())
        )

    nonland = dict(EXILE, subject=dict(SELECTION, fragment='-t:land'))
    restricted = dict(selection, effects=[nonland])
    ambiguous = dict(selection, effects=[EXILE, nonland])
    for acts, want in [
        ([selection, permission], True),
        ([permission], False),
        ([restricted, permission], False),
        ([ambiguous, permission], False),
        ([selection, permission], True),
    ]:
        view = build(acts)
        verdict = observe(
            view, Selector(0, 'land-enters-battlefield', line=2), Selector(2, 'draw-a-card'), participant=3
        )
        verdict.verify()
        assert (verdict.status == 'supported') is want
        if want:
            (exile,) = view.select(Selector(0, 'card-exiled'))
            (use,) = view.select(Selector(0, 'card-played'))
            assert view.dependencies(use) == (exile,)
        elif acts[0] == restricted:
            assert view.select(Selector(0, 'card-exiled'))
        else:
            assert view.gaps


def test_named_play_keeps_the_exile_as_its_only_supplier():
    source = card('Study', 'Sorcery', TOP_CARD + ' You may play the exiled card this turn.')
    play = dict(TOP, subject=ref('choice'), from_top=None, until='end-of-turn')
    action = dict(SPELL, moves_library=True, effects=[dict(EXILE, result_id='choice'), play])
    view = deck((source, packet(action)))
    (exiled,) = view.select(Selector(0, 'card-exiled', actor='you'))
    (use,) = view.select(Selector(0, 'card-played', origin='exile'))
    assert view.dependencies(use) == (exiled,)
