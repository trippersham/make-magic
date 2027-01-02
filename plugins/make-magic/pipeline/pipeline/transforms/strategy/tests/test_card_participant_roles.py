"""Keep the printed quantity and actor on a named top reveal."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_reveals import CAST, CAST_TRIGGER, REST, REVEAL, SUNBIRD, X_REVEAL


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


PARTS = X_REVEAL.removesuffix('.').split(', ')


def _invocation(parts, actor='you', **changes):
    show = dict(REVEAL, subject=dict(OBJ, zone='library', controller=actor), conditions=parts) | changes
    use = dict(RESULT, event='spell-cast', subject=ref('seen', 'subject'), conditions=[CAST, PARTS[1]])
    effects = [show, use, dict(RESULT, unavailable=REST)]
    doc = packet(dict(TRIGGER, triggers=[CAST_TRIGGER], effects=effects, moves_library=True))
    return deck((card('Invocation', 'Enchantment', SUNBIRD), doc), (card('Body', 'Creature'), packet()))


@pytest.mark.parametrize('actor,parts', [('you', PARTS), (None, PARTS), ('you', [X_REVEAL])])
def test_named_reveal_keeps_the_full_quantity_citation_and_its_trigger(actor, parts):
    view = _invocation(parts, actor)
    reveal = Selector(0, 'card-revealed', actor='you', origin='library')
    (shown,) = view.select(reveal)
    assert shown.conditions == tuple(parts)
    assert observe(view, Selector(1, 'spell-cast', origin='hand'), reveal, participant=1).status == 'supported'
    assert view.gaps and not view.select(Selector(0, 'spell-cast', origin='library'))


@pytest.mark.parametrize(
    'parts,actor,changes',
    [
        (PARTS[:1], 'you', {}),
        (PARTS[::-1], 'you', {}),
        ([PARTS[0], 'where X is your life total'], 'you', {}),
        (PARTS, 'opponent', {}),
        (PARTS, 'either', {}),
        (PARTS, 'you', {'from_top': None}),
        (PARTS, 'you', {'result_id': None}),
    ],
)
def test_incomplete_or_conflicting_reveal_cannot_supply_a_card(parts, actor, changes):
    view = _invocation(parts, actor, **changes)
    assert view.gaps and not view.select(Selector(0, 'card-revealed'))


def test_a_partial_citation_cannot_authorize_a_new_explicit_library_actor():
    text = 'Reveal the top six cards of your library.'
    show = dict(
        REVEAL, subject=dict(OBJ, zone='library', controller='you'), conditions=['the top six cards of your library']
    )
    view = deck((card('Study', 'Sorcery', text), packet(dict(SPELL, effects=[show]))))
    assert not view.select(Selector(0, 'card-revealed'))
