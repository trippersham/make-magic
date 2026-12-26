"""A look selects eligible cards. A reveal-until includes cards before the stopping card."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.library_evidence import qualify_library
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_ability_permissions import SHOW
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost

SHOWN = Selector(0, 'card-revealed', origin='library')
MOVED = Selector(0, 'card-enters-graveyard')
DRAW = Selector(1, 'draw-a-card')
OWN = dict(OBJ, zone='library', controller='you')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def source(text, route, effects, **fields):
    ability = dict(TRIGGER, triggers=[route], moves_library=True, effects=effects, **fields)
    return card('Source', 'Creature', text), packet(ability)


def check_owner(edge, side):
    """A card's owner can differ from its controller after the move."""
    assert edge.output and edge.output.actor == side
    for owner in ('you', 'opponent', None):
        facts = {
            'object': 'page',
            'origin': 'library',
            'actor': side,
            'object_owner': owner,
            'object_controller': 'you',
        }
        observed = Observation(edge.output.event, facts, {'page': {'type_line': 'Land'}})
        expected = None if owner is None else owner == side
        assert observed.check(edge.output, holder='source', producer=True) is expected


LOOK = 'look at the top two cards of your library.'
OFFER = 'You may reveal a permanent card from among them and put it into your hand.'
PAID = f'Whenever you sacrifice a Food, you may pay {{1}}. If you do, {LOOK} {OFFER}'
PRICE = {'id': 'fee', 'line': 1, 'cost': Cost(mana='{1}').model_dump(), 'optional': True, 'sacrifice_guards': []}
PERMANENT = '(t:artifact or t:battle or t:creature or t:enchantment or t:land or t:planeswalker)'
PICK = dict(
    SHOW,
    subject=dict(OWN, fragment=PERMANENT),
    from_top=None,
    result_id='pick',
    conditions=[LOOK, OFFER],
    payment='fee',
)


def paid(pick=PICK, price=PRICE, *, partial=False, text=PAID):
    route = trigger('permanent-sacrificed', fragment='t:food')
    effects = [dict(RESULT, unavailable=LOOK, payment='fee'), pick] if partial else [pick]
    return deck(
        source(text, route, effects, payments=[price]),
        watcher('card-revealed', origin='library'),
        (card('Page', 'Land'), packet()),
        (card('Other', 'Instant'), packet()),
    )


def test_only_the_paid_selection_can_reveal_a_permanent():
    def intact():
        view = paid()
        (shown,) = view.select(SHOWN)
        assert shown.trigger and (shown.trigger.event, shown.trigger.fragment) == ('permanent-sacrificed', 't:food')
        assert shown.payment_id and shown.cost == Cost(mana='{1}')
        assert shown.evidence == PAID and shown.conditions == (LOOK, OFFER)
        assert shown.printed_result and shown.printed_result.result_id == 'pick'
        check_owner(shown, 'you')
        assert observe(view, SHOWN, DRAW, participant=2).status == 'supported'
        assert observe(view, SHOWN, DRAW, participant=3).status == 'incompatible'
        partial = paid(partial=True)
        rejected = observe(partial, SHOWN, DRAW, participant=3)
        assert partial.gaps and rejected.status == 'unknown'
        assert rejected.excluded and not rejected.unresolved and not rejected.witnesses
        assert observe(partial, SHOWN, DRAW, participant=2).status == 'supported'

    intact()
    assert not paid(price=dict(PRICE, cost=Cost(mana='{2}').model_dump())).select(SHOWN)
    assert not paid(dict(PICK, payment=None)).select(SHOWN)
    assert not paid(text=PAID.replace('top two', 'bottom two')).select(SHOWN)
    intact()


@pytest.mark.parametrize(
    'change',
    [
        {'subject': OWN},
        {'subject': dict(OWN, fragment='t:land')},
        {'subject': dict(OWN, fragment=PERMANENT, controller='opponent')},
        {'subject': dict(OWN, fragment=PERMANENT, zone='hand')},
        {'subject': dict(OWN, fragment=PERMANENT, snapshot='resolution')},
        {'conditions': [LOOK]},
        {'conditions': [LOOK.replace('two', 'three'), OFFER]},
        {'conditions': [LOOK, OFFER.replace('permanent ', '')]},
    ],
)
def test_paid_look_rejects_a_different_selection(change):
    assert not paid(PICK | change).select(Selector(0, 'card-revealed'))


FOUR = 'look at the top four cards of your library'
OPTIONS = 'You may reveal a Cleric card, a Rogue card, a Warrior card, and/or a Wizard card from among them'
ATTACK = f'Whenever this creature attacks, {FOUR}. {OPTIONS} and put those cards into your hand.'


def test_optional_reveals_keep_each_cited_filter_and_reject_an_unlisted_type():
    types = ['Cleric', 'Rogue', 'Warrior', 'Wizard', 'Scout']
    effects = [dict(SHOW, subject=dict(OWN, fragment='t:' + t.lower()), conditions=[FOUR, OPTIONS]) for t in types]

    def build(choices):
        return deck(
            source(ATTACK, trigger('creature-attacks', subject='self'), choices),
            watcher('card-revealed', origin='library'),
            *((card(t, 'Creature — ' + t), packet()) for t in types),
        )

    view = build(effects[:-1])
    reveals = view.select(Selector(0, 'card-revealed', trigger='creature-attacks', trigger_subject='self'))
    assert {e.output.fragment for e in reveals if e.output} == {'t:cleric', 't:rogue', 't:warrior', 't:wizard'}
    assert len(reveals) == 4 and all(e.conditions == (FOUR, OPTIONS) for e in reveals)
    for i in range(2, 6):
        assert observe(view, SHOWN, DRAW, participant=i).status == 'supported'
    assert observe(view, SHOWN, DRAW, participant=6).status == 'incompatible'
    partial = build(effects)
    assert partial.gaps and len(partial.select(SHOWN)) == 4
    bad = observe(partial, SHOWN, DRAW, participant=6)
    assert bad.status == 'unknown' and len(bad.excluded) == 4 and not bad.unresolved


@pytest.mark.parametrize(
    'change',
    [
        {'subject': OWN},
        {'subject': dict(OWN, fragment='t:cleric or t:rogue')},
        {'subject': dict(OWN, fragment='t:cleric', controller='either')},
        {'conditions': [FOUR, OPTIONS.replace('a Rogue card, ', '')]},
        {'conditions': [OPTIONS, FOUR]},
        {'from_top': None},
    ],
)
def test_unnamed_reveal_needs_the_top_position_and_a_complete_option(change):
    shown = dict(SHOW, subject=dict(OWN, fragment='t:cleric'), conditions=[FOUR, OPTIONS])
    view = deck(source(ATTACK, trigger('creature-attacks', subject='self'), [shown | change]))
    assert view.gaps and not view.select(SHOWN)


def test_a_citation_must_not_clip_a_restriction():
    text = ATTACK.removesuffix('.') + ' only if you control a land.'
    show = dict(SHOW, subject=dict(OWN, fragment='t:cleric'), conditions=[FOUR, OPTIONS])
    view = deck(source(text, trigger('creature-attacks', subject='self'), [show]))
    assert view.gaps and not view.select(SHOWN)


EACH = 'each opponent'
STOP = 'until they reveal a land card'
MOVE = 'then puts those cards into their graveyard'
CAST = f'Whenever you cast a spell, {EACH} reveals cards from the top of their library {STOP}, {MOVE}.'
REVEAL = dict(SHOW, subject=dict(OWN, controller='opponent'), conditions=[EACH, STOP], result_id='pool')
GRAVE = dict(RESULT, event='card-enters-graveyard', conditions=[EACH, MOVE], subject=ref('pool'))


def opponents(show=REVEAL, move=GRAVE, text=CAST):
    return deck(
        source(text, trigger('spell-cast'), [show, move]),
        watcher('card-revealed', actor='opponent'),
        (card('Our page', 'Land'), packet()),
    )


def test_only_the_revealed_cards_go_to_the_same_opponents_graveyard():
    for name in ('pool', 'other'):
        view = opponents(dict(REVEAL, result_id=name), dict(GRAVE, subject=ref(name)))
        (shown,) = view.select(SHOWN)
        (moved,) = view.select(MOVED)
        assert not view.gaps and view.dependencies(moved) == (shown,)
        assert shown.trigger and (shown.trigger.event, shown.trigger.actor) == ('spell-cast', 'you')
        assert shown.conditions == (EACH, STOP) and moved.conditions == (EACH, MOVE)
        for edge in (shown, moved):
            check_owner(edge, 'opponent')
        assert observe(view, SHOWN, DRAW, participant=2).status == 'incompatible'
        missing = opponents(dict(REVEAL, result_id='unrelated'))
        assert missing.select(SHOWN) and not missing.select(MOVED)


@pytest.mark.parametrize(
    'change',
    [
        {'conditions': [EACH]},
        {'conditions': [EACH, STOP.replace('land', 'creature')]},
        {'from_top': None},
        {'subject': OWN},
        {'subject': dict(OWN, controller='opponent', fragment='t:land')},
        {'subject': dict(OWN, controller='opponent', destination='graveyard')},
    ],
)
def test_conflicting_reveal_cannot_supply_a_move(change):
    view = opponents(REVEAL | change)
    assert view.gaps and not view.select(SHOWN) and not view.select(MOVED)


@pytest.mark.parametrize(
    'change',
    [
        {'conditions': ['each player', MOVE]},
        {'conditions': [EACH]},
        {'subject': OWN},
        {'subject': dict(OWN, zone='hand')},
        {'subject': ref('self')},
        {'subject': ref('trigger')},
    ],
)
def test_unrelated_transfer_cannot_borrow_a_reveal(change):
    view = opponents(move=GRAVE | change)
    assert view.select(SHOWN) and not view.select(MOVED)


def test_a_separate_graveyard_instruction_cannot_supply_the_reveal_continuation():
    text = CAST.replace(', then puts', ', then shuffles their library, then puts')
    view = opponents(text=text)
    assert view.select(SHOWN) and not view.select(MOVED)


def test_an_independent_graveyard_move_keeps_its_own_selection_on_the_same_action():
    text = f'{CAST} Put the top card of your library into your graveyard.'
    other = dict(RESULT, event='card-enters-graveyard', subject=OWN)
    view = deck(source(text, trigger('spell-cast'), [REVEAL, GRAVE, other]))
    (shown,) = view.select(SHOWN)
    (linked,) = view.select(Selector(0, 'card-enters-graveyard', actor='opponent'))
    (independent,) = view.select(Selector(0, 'card-enters-graveyard', actor='you'))
    assert not view.gaps and independent.action_id == shown.action_id
    assert view.dependencies(linked) == (shown,) and not view.dependencies(independent)


@pytest.mark.parametrize('other_reveal', [False, True])
def test_a_move_from_a_separate_look_does_not_require_a_reveal_receipt(other_reveal):
    prefix = CAST.removesuffix(f', {MOVE}.') + '. ' if other_reveal else 'Whenever you cast a spell, '
    text = f'{prefix}{EACH} looks at the top two cards of their library, {MOVE}.'
    move = dict(GRAVE, subject=dict(OWN, controller='opponent'))
    view = deck(source(text, trigger('spell-cast'), [REVEAL, move] if other_reveal else [move]))
    (independent,) = view.select(MOVED)
    assert not view.dependencies(independent) and bool(view.select(SHOWN)) == other_reveal


@pytest.mark.parametrize('conditions', [[], [EACH], [EACH, STOP, MOVE]])
def test_a_different_reveal_citation_shape_cannot_supply_the_move(conditions):
    # Exercise the receipt boundary even if the compiler rejects the altered input earlier.
    view = opponents()
    (shown,) = view.select(SHOWN)
    (moved,) = view.select(MOVED)
    changed = packet(dict(TRIGGER, triggers=[trigger('spell-cast')], effects=[dict(REVEAL, conditions=conditions)]))
    prior = replace(shown, declaration=changed.abilities[0], conditions=tuple(conditions))
    unrelated = replace(prior, branch='other')
    assert qualify_library(moved, [unrelated, shown]) == moved
    with pytest.raises(ValueError, match='selection'):
        qualify_library(moved, [prior])


WHEN = 'if this is the second time this ability has resolved this turn'
UNTIL = 'until you reveal an Elf or Elemental card'
ENTRY = (
    'Landfall — Whenever a land you control enters, add one mana of any color. '
    f'Then {WHEN}, reveal cards from the top of your library {UNTIL}.'
)


def test_reveal_until_keeps_both_conditions_without_filtering_the_intervening_cards():
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='any-color', quantity=1, spell_filter=None)
    land = trigger('land-enters-battlefield', fragment='t:land')

    def build(citations):
        show = dict(SHOW, subject=OWN, conditions=citations)
        return deck(
            source(ENTRY, land, [mana, show]),
            watcher('card-revealed', origin='library'),
            (card('Page', 'Instant'), packet()),
        )

    for bad in ([WHEN], [UNTIL], [WHEN, UNTIL[:-5]], [WHEN.replace('second', 'first'), UNTIL]):
        broken = build(bad)
        assert broken.gaps and not broken.select(SHOWN)
        assert broken.select(Selector(0, 'mana-produced'))
    view = build([WHEN, UNTIL])
    (shown,) = view.select(SHOWN)
    (mana_edge,) = view.select(Selector(0, 'mana-produced'))
    assert not mana_edge.conditions and shown.conditions == (WHEN, UNTIL)
    assert shown.action_id == mana_edge.action_id and shown.trigger == mana_edge.trigger
    check_owner(shown, 'you')
    assert observe(view, SHOWN, DRAW, participant=2).status == 'supported'


def test_the_same_look_receipt_works_for_a_single_type_after_an_independent_effect():
    offer = 'You may reveal an artifact card from among them and put it into your hand.'
    text = f'When this creature enters, draw a card. {FOUR.capitalize()}. {offer}'
    route = trigger('creature-enters-battlefield', subject='self')
    draw = dict(RESULT, event='draw-a-card', subject=ref('you'), quantity=1)

    def build(fragment):
        show = dict(SHOW, subject=dict(OWN, fragment=fragment), conditions=[FOUR, offer])
        return deck(
            source(text, route, [draw, show]),
            watcher('card-revealed', origin='library'),
            (card('Rock', 'Artifact'), packet()),
            (card('Page', 'Land'), packet()),
        )

    assert not build('t:land').select(SHOWN)
    view = build('t:artifact')
    assert observe(view, SHOWN, DRAW, participant=2).status == 'supported'
    assert observe(view, SHOWN, DRAW, participant=3).status == 'incompatible'


@pytest.mark.parametrize('prefix', ['', 'draw a card. Then '])
def test_reveal_citations_do_not_depend_on_a_mana_result_or_ordinal(prefix):
    condition = 'if it is your turn'
    stop = 'until you reveal an artifact card'
    text = f'Whenever this creature attacks, {prefix}{condition}, reveal cards from the top of your library {stop}.'
    route = trigger('creature-attacks', subject='self')
    prior = [dict(RESULT, event='draw-a-card', subject=ref('you'), quantity=1)] if prefix else []

    def build(when):
        show = dict(SHOW, subject=OWN, conditions=[when, stop])
        return deck(source(text, route, [*prior, show]))

    assert not build('your turn').select(SHOWN)
    (shown,) = build(condition).select(SHOWN)
    assert shown.conditions == (condition, stop)
    check_owner(shown, 'you')


def test_an_acceptance_clause_cannot_replace_a_payment_or_earlier_action():
    text = (
        'Whenever this creature attacks, you may draw a card. '
        f'If you do, reveal cards from the top of your library {UNTIL}.'
    )
    show = dict(SHOW, subject=OWN, conditions=['if you do', UNTIL])
    view = deck(source(text, trigger('creature-attacks', subject='self'), [show]))
    assert view.gaps and not view.select(SHOWN)


def test_opposing_move_needs_the_cited_stop_on_its_own_action():
    stop = 'until they reveal a creature card'
    text = (
        f'Whenever this creature attacks, draw a card. '
        f'{EACH.capitalize()} reveals cards from the top of their library {stop}, {MOVE}.'
    )
    route = trigger('creature-attacks', subject='self')
    draw = dict(RESULT, event='draw-a-card', subject=ref('you'), quantity=1)
    show = dict(REVEAL, conditions=[EACH, stop])
    broken = deck(source(text, route, [draw, REVEAL, GRAVE]))
    assert not broken.select(SHOWN) and not broken.select(MOVED)
    view = deck(source(text, route, [draw, show, GRAVE]))
    (shown,) = view.select(SHOWN)
    (moved,) = view.select(MOVED)
    assert view.dependencies(moved) == (shown,)
    check_owner(moved, 'opponent')
