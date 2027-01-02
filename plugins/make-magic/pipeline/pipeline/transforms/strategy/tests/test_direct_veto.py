"""Check source vetoes on final graph edges without compiling reader instructions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import branch_coverage, card_rules
from pipeline.transforms.strategy.ability_events import PlayResult
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint, StackResponse
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.tests.test_ability_permissions import ALLOW, LINES
from pipeline.transforms.strategy.tests.test_ability_selection import HEADER, MODES, choice
from pipeline.transforms.strategy.token_rules import Cost

DRAW = Endpoint(event='draw-a-card', subject='player', actor='you', fragment='')
ENTRY = Endpoint(event='land-enters-battlefield', subject='any', actor='you', fragment='')
UNTAP = Endpoint(event='untap', subject='deck', actor='you', fragment='')


def edge(text, **fields):
    return Ability(card='Source', position=0, line=1, branch='result', evidence=text, oracle_id=None, **fields)


def test_restricted_counter_needs_the_response_and_its_single_target():
    text = 'Counter target spell that targets a permanent you control.'
    port = Endpoint(event='spell-countered', actor='either', subject='deck', origin='stack', fragment='')
    counter = edge(text, kind='spell', output=port, targets=True, single_target=True)
    with pytest.raises(ValueError, match='target'):
        card_rules.validate_edge(counter, [text])
    response = StackResponse(operation='counter', kind='spell', clause=text, controlled='')
    checked = replace(counter, response=response)
    card_rules.validate_edge(checked, [text])
    with pytest.raises(ValueError, match='single'):
        card_rules.validate_edge(replace(checked, single_target=False), [text])


def test_activation_requires_payment_and_same_player_preserves_actor():
    activation = Endpoint(event='ability-activated', subject='self', actor='you', fragment='')
    paid = edge('{T}: Draw a card.', kind='activated', activation=activation, payment_id=(0, 1))
    card_rules.validate_edge(paid, [paid.evidence])
    with pytest.raises(ValueError, match='paid action'):
        card_rules.validate_edge(replace(paid, payment_id=None), [paid.evidence])
    draw = edge('Whenever you draw a card, draw a card.', trigger=DRAW, output=DRAW, relation='same')
    card_rules.validate_edge(draw, [draw.evidence])
    with pytest.raises(ValueError, match='same player'):
        card_rules.validate_edge(replace(draw, output=DRAW.model_copy(update={'actor': 'opponent'})), [draw.evidence])


def test_permission_can_stand_alone_without_an_event():
    permission = edge(LINES[0], permission=PlayResult.model_validate(ALLOW))
    card_rules.validate_edge(permission, LINES)
    with pytest.raises(ValueError, match='input or an output'):
        card_rules.validate_edge(replace(permission, permission=None), LINES)


def test_qualification_preserves_the_exact_action_and_rejects_a_missing_guard():
    text = 'Whenever a land enters tapped, you may untap it.'
    action = edge(text, trigger=ENTRY, output=UNTAP, relation='same', action_id=(0, 2))
    with pytest.raises(ValueError, match='tapped status'):
        branch_coverage.qualify_branch(action, text)
    guarded = replace(action, trigger=ENTRY.model_copy(update={'guards': [Guard(condition='event.tapped')]}))
    assert branch_coverage.qualify_branch(guarded, text) == guarded
    draw = replace(action, trigger=DRAW, output=DRAW)
    text = 'Whenever you draw a card except the first one you draw in each of your draw steps, draw a card.'
    qualified = branch_coverage.qualify_branch(draw, text)
    guard = Guard(condition='!event.first_in_own_draw_step')
    assert qualified == replace(draw, trigger=DRAW.model_copy(update={'guards': [guard]}))
    assert branch_coverage.qualify_branch(qualified, text) == qualified


def test_only_payment_discard_binds_the_holder_and_the_price_must_match():
    text = 'Channel — {1}{R}, Discard this card: Draw a card. Then discard a card.'
    discard = Endpoint(event='discard', subject='deck', actor='you', origin='hand', fragment='')
    later = edge(text, kind='activated', output=discard, cost=Cost(mana='{1}{R}', discard=1), action_id=(0, 1))
    payment = replace(later, branch='one-pay-discard')
    assert branch_coverage.qualify_branch(payment, text) == replace(
        payment, output=discard.model_copy(update={'subject': 'self'})
    )
    assert branch_coverage.qualify_branch(later, text) == later
    draw = replace(later, output=DRAW, branch='draw')
    wrong = replace(later, branch='wrong', cost=Cost(discard=1))
    assert branch_coverage.review_edges([later, draw], [text], set()) == ([later, draw], set())
    assert branch_coverage.review_edges([wrong, draw], [text], set()) == ([wrong, draw], {1})
    assert card_rules.supported_edges([wrong, later], [text], {1}, partial=set()) == [later]


def test_review_drops_a_swap_and_only_the_unbound_result_and_keeps_prior_gaps():
    lines = ['Create a Snake token.', 'Whenever a land enters, untap it.', 'Scry 2, then draw a card.', 'Flying']
    swapped = edge(lines[0], output=Endpoint(event='counter-placed', subject='self', actor='you', fragment=''))
    unbound = replace(swapped, line=2, evidence=lines[1], trigger=ENTRY, output=UNTAP, relation='independent')
    draw = replace(swapped, line=3, evidence=lines[2], output=DRAW)
    gaps = {4}
    reviewed = branch_coverage.review_edges([swapped, unbound, draw], lines, gaps)
    assert reviewed == ([replace(unbound, output=None, relation=None), draw], {1, 2, 3, 4})
    assert gaps == {4}
    bound = replace(unbound, relation='same')
    assert branch_coverage.review_edges([bound], lines[:2], set()) == ([bound], {1})


def test_only_the_verified_alternative_can_survive_a_header_gap():
    lines = [HEADER, *MODES]
    exile = Endpoint(event='card-exiled', subject='deck', actor='you', origin='library', fragment='')
    spell = edge(HEADER, kind='spell', output=exile, declaration=choice().abilities[0])
    mode = replace(spell, line=3, mode='play', evidence=lines[2], ability_line=1)
    other = replace(mode, branch='other')
    assert card_rules.supported_edges([mode, other], lines, {1}, partial={'result'}) == [mode]
    unlinked = replace(other, declaration=None)
    assert card_rules.supported_edges([mode, unlinked], lines, {1}, partial={'result', 'other'}) == [mode]
    paid = replace(mode, cost=Cost(mana='{1}'))
    assert not card_rules.supported_edges([paid], lines, {1}, partial={'result'})
    lines[0] = 'As an additional cost to cast this spell, discard a card.'
    assert not card_rules.supported_edges([mode], lines, {1}, partial={'result'})


def test_missing_trigger_does_not_release_a_sibling_or_a_missing_row():
    lines = ['Whenever this creature attacks or blocks, choose one —', '• Create a Clue token.']
    attack = Endpoint(event='creature-attacks', actor='you', subject='self', fragment='')
    clue = Endpoint(event='token-created', actor='you', subject='created', fragment='', token_type='Artifact — Clue')
    maker = edge(lines[1], kind='triggered', trigger=attack, output=clue, rule='clue', mode='investigate')
    known = replace(maker, line=2, ability_line=1)
    sibling = replace(known, branch='sibling')
    assert card_rules.supported_edges([known, sibling], lines, {1}, partial={'result'}) == [known]
    assert not card_rules.supported_edges([known], lines, {1, 2}, partial={'result'})
