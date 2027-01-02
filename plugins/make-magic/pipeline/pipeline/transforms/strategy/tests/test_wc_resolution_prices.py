"""Actual stack identities distinguish a spell's own cost and default departure."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import cleave_rules, splice_rules
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_foundry import ResolutionMove
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_cleave import OTHER, check, proposal
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_splice import reveal
from pipeline.transforms.strategy.token_rules import Cost

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses canonical direct card declarations')


def study():
    clause = 'Cleave {1}{B}{B}{G}'
    text = clause + '\nSearch your library for a [basic land] card, [reveal it,] put it into your hand, then shuffle.'
    source = card('Dig Up', 'Sorcery', text, mana_cost='{G}') | {'cmc': 1}
    you = {'kind': 'player', 'player': 'you', 'guards': []}
    found = dict(OBJ, zone='library', token=False, snapshot='resolution', fragment='t:basic t:land')
    effects = [
        dict(
            RESULT,
            event='search-library',
            subject=you,
            library_owner=you,
            result_id='seek',
            found=found,
            maximum=1,
            conditions=['[basic land]'],
            optional=False,
        ),
        dict(
            RESULT,
            event='card-revealed',
            subject=ref('seek', 'found'),
            conditions=['[reveal it,]'],
            optional=False,
            from_top=None,
        ),
        dict(RESULT, event='card-put-into-hand', subject=ref('seek', 'found'), optional=False),
        dict(RESULT, event='library-shuffled', subject=you, optional=False),
    ]
    doc = declaration(dict(SPELL, line=2, moves_library=True, effects=effects))
    keyword = dict(BASE, keyword={'name': 'cleave', 'clause': clause})
    return source, packet(*doc.abilities, keywords=[keyword])


def everdream():
    clause = 'Splice onto instant or sorcery {2}{U}'
    source = card('Everdream', 'Instant', 'Draw a card.\n' + clause, mana_cost='{1}{U}')
    keyword = dict(BASE, line=2, keyword={'name': 'splice', 'clause': clause})
    doc = declaration(dict(SPELL, moves_library=True, effects=[DRAW]))
    return source, packet(*doc.abilities, keywords=[keyword])


def test_splice_is_bound_to_the_cleaved_host_and_the_matching_reveal():
    board = deck(study(), everdream())
    assert not board.gaps
    (rule,) = cleave_rules.bound(board)
    (route,) = splice_rules.bound(board, proposal())
    assert route.edge.position == 1
    shown = reveal(board, origin_player='Ada', cast_id='cast')
    price = rule.price(elected=True).model_copy(update={'additional': (Cost(mana='{2}{U}'),)})

    def pay(*reveals, spent=7, charge=price, graph=board):
        receipt = CastPaymentTotal('cast', '0', 'Ada', spent)
        return check(graph, rule, OTHER, elected=True, payment=(charge, receipt), extras=reveals)

    assert pay(shown) is True
    assert pay(shown, spent=4) is False
    assert pay() is False
    assert pay(shown, shown) is False
    assert pay(replace(shown, facts=shown.facts | {'origin_player': 'Bob'})) is False
    assert pay(replace(shown, facts=shown.facts | {'cast_id': 'other'})) is False
    assert pay(replace(shown, facts=shown.facts | {'cast_id': None})) is None
    assert pay(shown, charge=price.model_copy(update={'additional': (Cost(mana='{3}'),)})) is False
    removed = replace(board, abilities=tuple(e for e in board.abilities if e is not route.edge))
    assert pay(shown, graph=removed) is not True
    assert check(removed, rule, OTHER, elected=True) is True
    assert pay(shown) is True


def test_default_departure_needs_the_resolving_card_and_its_owners_graveyard():
    board = deck(everdream(), study())
    spell = Member('D', 'spell', 0, 'A', 'B', 'stack', facts={'is_card': True, 'copy': False})
    move = ResolutionMove('D', 'B', 'B', 'stack', 'graveyard', True, 'resolution', None, None)
    for pos in (0, 1):
        pending = move.pending(board, replace(spell, position=pos))
        assert pending and pending.event == 'card-enters-graveyard' and pending.facts['object'] == 'D'
        assert pending.facts['destination_owner'] == 'B' and not pending.completed
    for other in (
        replace(move, cause='counter'),
        replace(move, spell='other'),
        replace(move, owner='A', destination_owner='A'),
        replace(move, destination_owner=None),
        replace(move, destination='hand'),
        replace(move, origin='battlefield'),
        replace(move, is_card=False),
    ):
        assert other.pending(board, spell) is None
    for other in (
        replace(spell, facts={'copy': True, 'is_card': False}),
        replace(spell, facts={}),
        replace(spell, kind='ability'),
        replace(spell, zone='hand'),
        replace(spell, position=None),
        replace(spell, resolution={'type_line': 'Creature'}),
    ):
        assert move.pending(board, other) is None
    assert move.pending(replace(board, _ordinary=()), spell) is None
    assert move.pending(board, spell)
