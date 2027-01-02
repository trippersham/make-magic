"""A stack exit uses the selected price of that occurrence, even on identical cards."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_copies as copies
from pipeline.transforms.strategy.casting_payments import Unit, assess
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_sacrifice_graveyard import _listener
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_keyword_cast import keyword, propose
from pipeline.transforms.strategy.tests.test_wc_pending_contract import counterspell, document
from pipeline.transforms.strategy.tests.test_wc_reversal import TEXT, source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical keyword prices')


@pytest.fixture
def board():
    face, rule = keyword('Think Twice', 'Instant', 'Flashback {2}{U}', '{1}{U}')
    face['oracle_text'] = 'Draw a card.\nFlashback {2}{U}'
    ability = declaration(dict(SPELL, effects=[DRAW]))
    printed = rule.keywords[0].model_copy(update={'line': 2})
    action = counterspell()
    action['effects'] = action['effects'][:1]
    return deck(
        (face, ability.model_copy(update={'keywords': [printed]})),
        (card('Negate', 'Instant', 'Counter target noncreature spell.'), document(action)),
        (card("Narset's Reversal", 'Instant', TEXT), source()),
        (
            card('Exile', 'Enchantment', 'Whenever a card is exiled, draw a card.'),
            _listener('card-exiled', actor='either'),
        ),
        (
            card('Grave', 'Enchantment', 'Whenever a card is put into a graveyard from anywhere, draw a card.'),
            _listener('card-enters-graveyard', actor='either'),
        ),
    )


def payment(board, via=True, units: tuple[Unit, ...] | None = None):
    (cast,) = board.select(Selector(0, 'spell-cast'))
    units = units if units is not None else (('C', 'C', 'U') if via else ('C', 'U'))
    action, proposal = propose(board, cast, units, origin='graveyard' if via else 'hand')
    return assess(board, action, (), proposal, units, via=cast if via else None, timing=True)


def test_selected_keyword_replaces_only_the_same_stack_move(board):
    (move,) = board.select(Selector(1, 'card-enters-graveyard'))
    paid = payment(board)
    assert paid.permitted is True

    def counter(allocation, **changes):
        facts = {
            'object': 'c',
            'actor': 'you',
            'origin': 'stack',
            'kind': 'spell',
            'copy': False,
            'is_card': True,
            'counterable': True,
            'stack_identity': 'negate',
            'cast_id': 'c',
            'caster': 'A',
        }
        pending = Observation(
            move.output.event, facts | changes, {'c': board.cards[0]}, cast_payment=allocation.spell.cast_payment
        )
        return board.replace_pending(move, pending, (), cast=allocation)

    result = counter(paid)
    assert result.observed and result.observed.event == 'card-exiled'
    assert result.observed.facts['object'] == 'c' and result.producer is move
    assert result.proposed.event == 'card-enters-graveyard'
    ordinary = counter(payment(board, False))
    assert ordinary.observed.event == 'card-enters-graveyard'
    (exile,) = board.select(Selector(3, 'draw-a-card'))
    (grave,) = board.select(Selector(4, 'draw-a-card'))
    assert board.matches_outcome(grave, ordinary) is True
    assert board.matches_outcome(exile, ordinary) is False
    assert board.matches_outcome(exile, result) is True
    assert board.matches_outcome(grave, result) is False
    assert board.matches_outcome(exile, counter(paid, destination_player='A')) is True
    assert board.matches_outcome(exile, replace(result, cast=payment(board, False))) is False
    assert board.matches_outcome(exile, replace(result, applied=())) is False
    forged = replace(ordinary, observed=result.observed, applied=result.applied, status='substituted')
    assert board.matches_outcome(exile, forged) is False
    swapped = replace(result.observed, cast_payment=ordinary.observed.cast_payment)
    assert board.matches_outcome(exile, replace(result, observed=swapped)) is False
    assert counter(payment(board, units=('C', 'C', 'C'))).observed is None
    assert counter(paid, object='other').observed is None
    assert counter(paid, caster='B').observed is None
    assert counter(paid, counterable=False).observed is None
    assert counter(replace(paid)).observed is None
    assert counter(paid).observed.event == 'card-exiled'


def test_return_replacement_keeps_the_copy_and_targets(board):
    (copied,) = board.select(Selector(2, 'spell-copied'))
    (spell,) = board.select(Selector(0, 'draw-a-card'))

    def bounce(allocation, identity='c'):
        return copies.selected_copy(
            board,
            copied,
            spell=spell,
            original=Member(identity, 'spell', 0, 'A', 'A', 'stack'),
            actor='B',
            stack_identity='response',
            copy_identity='duplicate',
            old={},
            original_is_card=True,
            original_cast=allocation,
            original_context=allocation.spell.context(),
        )

    paid = payment(board)
    result = bounce(paid)
    assert result.possible and result.targets_valid and result.card_in_hand is False
    assert bounce(payment(board, False)).card_in_hand is True
    assert bounce(paid, 'other').card_in_hand is None
    assert bounce(paid).card_in_hand is False
