"""Kilo replay controls. Preserve the archived branch splits, costs and Oracle clauses."""

from dataclasses import replace
from typing import Literal

import pytest

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.conditional_edges import Ability, Path
from pipeline.transforms.strategy.enablement import enablements
from pipeline.transforms.strategy.event_evidence import AbilityKey

KILO = 'Kilo, Apogee Mind'
FREED = 'Freed from the Real'
REACTOR = 'Darksteel Reactor'
CARDS = [
    {'name': KILO, 'type_line': 'Legendary Artifact Creature — Robot Artificer'},
    {'name': FREED, 'type_line': 'Enchantment — Aura'},
    {'name': REACTOR, 'type_line': 'Artifact'},
    {'name': 'Honor-Worn Shaku', 'type_line': 'Artifact'},
    {'name': 'Everflowing Chalice', 'type_line': 'Artifact'},
    {'name': 'Magosi, the Waterveil', 'type_line': 'Land'},
]


def output(event: str, subject: Literal['self', 'deck', 'player'] = 'self', fragment: str = '') -> Endpoint:
    return Endpoint(event=event, subject=subject, fragment=fragment, actor='either' if subject == 'deck' else 'you')


TAPPED = output('became-tapped')
PROLIFERATE = Ability(
    KILO,
    0,
    2,
    'tapped-proliferate',
    'Whenever Kilo becomes tapped, proliferate. (Choose any number of permanents and/or players, '
    'then give each another counter of each kind already there.)',
    KILO,
    TAPPED,
    output('proliferate', 'player'),
)
TAP = output('became-tapped', 'deck', 't:creature')
COST = ('Enchant the selected creature.', 'Pay {U}.')
TAPPER = Ability(FREED, 1, 2, 'tap-enchanted-creature', '{U}: Tap enchanted creature.', FREED, None, TAP, COST)
UNTAP = Ability(
    FREED,
    1,
    3,
    'untap-enchanted-creature',
    '{U}: Untap enchanted creature.',
    FREED,
    None,
    output('untap', 'deck', 't:creature'),
    COST,
)
HIT = Path(TAPPER, PROLIFERATE, 'became-tapped', KILO, 0, TAP, TAPPED)
CHARGE = Ability(
    REACTOR,
    2,
    2,
    'upkeep-charge',
    'At the beginning of your upkeep, you may put a charge counter on this artifact.',
    REACTOR,
    None,
    output('counter-placed'),
    ('Choose to put a charge counter on this artifact at the beginning of your upkeep.',),
)
WIN = Ability(
    REACTOR,
    2,
    3,
    'win-game',
    'When this artifact has twenty or more charge counters on it, you win the game.',
    REACTOR,
    None,
    output('game-end', 'player'),
    ('This artifact has twenty or more charge counters on it.',),
)


def test_freed_reuses_its_tap_effect_on_the_bound_creature_with_both_costs():
    abilities = (PROLIFERATE, TAPPER, UNTAP)
    (row,) = enablements(abilities, (HIT,), CARDS)
    assert (row.kind, row.tap_role, row.position, row.subject) == ('untap-reuse', 'effect', 0, KILO)
    assert row.source.key == (1, 3, 'untap-enchanted-creature')
    assert row.target.key == (1, 2, 'tap-enchanted-creature')
    assert row.tap_path == HIT
    assert row.source.conditions == row.target.conditions == COST
    assert row.conditions.count('Pay {U}.') == 2
    assert enablements(abilities, (), CARDS) == ()
    assert enablements((PROLIFERATE, TAPPER), (HIT,), CARDS) == ()


def test_tap_payment_can_repeat_but_shaku_untaps_only_itself():
    text = 'Tap an untapped legendary permanent you control: Untap this artifact.'
    payer = Endpoint(event='became-tapped', subject='deck', actor='you', fragment='t:legendary')
    tap = Ability(
        'Honor-Worn Shaku',
        3,
        2,
        'tap-legendary',
        text,
        'shaku',
        None,
        payer,
        ('Tap the selected untapped permanent to pay the activation cost.',),
    )
    reset = replace(tap, branch='untap-self', output=output('untap'))
    hit = replace(HIT, source=tap, producer=payer)
    (row,) = enablements((PROLIFERATE, tap, reset, UNTAP), (hit,), CARDS)
    assert (row.source, row.target, row.tap_role, row.position) == (UNTAP, tap, 'cost', 0)


@pytest.mark.parametrize(
    'restriction',
    [
        {'fragment': 't:land'},
        {'actor': 'opponent'},
        {'guards': [Guard(condition='event.object == event.source')]},
        {'guards': [Guard(slot='second', fragment='t:creature')]},
    ],
)
def test_incompatible_or_unresolved_untap_cannot_reuse_a_qualified_tap(restriction):
    port = output('untap', 'deck', 't:creature').model_copy(update=restriction)
    assert enablements((PROLIFERATE, TAPPER, replace(UNTAP, output=port)), (HIT,), CARDS) == ()


def test_duplicate_names_do_not_let_one_self_untap_reset_another_copy():
    cards = [*CARDS, CARDS[0]]
    reset = replace(
        UNTAP, card=KILO, position=6, oracle_id=KILO, evidence='{U}: Untap this creature.', output=output('untap')
    )
    other = replace(HIT, target=replace(PROLIFERATE, position=6), position=6)
    (row,) = enablements((PROLIFERATE, other.target, TAPPER, reset), (HIT, other), cards)
    assert (row.position, row.tap_path) == (6, other)


def test_proliferate_supports_the_seed_and_keeps_the_threshold_conditional():
    (row,) = enablements((PROLIFERATE, CHARGE, WIN), (), CARDS)
    assert (row.kind, row.position, row.subject, row.counter_type) == ('proliferate', 2, REACTOR, 'charge')
    assert row.source.key == (0, 2, 'tapped-proliferate')
    assert row.target == CHARGE
    assert row.uses == (WIN,)
    assert enablements((PROLIFERATE, WIN), (), CARDS) == ()


def test_keep_counter_kind_and_recipient_when_citing_mana_and_removal():
    seed = replace(
        CHARGE,
        card='Everflowing Chalice',
        oracle_id='chalice',
        position=4,
        branch='charge-counters',
        evidence='This artifact enters with a charge counter on it for each time it was kicked.',
        conditions=('Kick this spell at least once. It enters with one charge counter per payment.',),
    )
    mana = replace(
        seed,
        line=3,
        branch='produce-mana',
        evidence='{T}: Add {C} for each charge counter on this artifact.',
        output=output('mana-produced'),
        conditions=('Tap this artifact with at least one charge counter on it to add {C} per charge counter.',),
    )
    eon = replace(
        CHARGE,
        card='Magosi, the Waterveil',
        oracle_id='magosi',
        position=5,
        line=3,
        branch='place-eon',
        evidence='{U}, {T}: Put an eon counter on this land. Skip your next turn.',
        conditions=('Pay {U} and tap Magosi.',),
    )
    turn = replace(
        eon,
        line=4,
        branch='extra-turn',
        output=output('extra-turn', 'player'),
        evidence="{T}, Remove an eon counter from this land and return it to its owner's hand: "
        'Take an extra turn after this one.',
        conditions=("Tap Magosi, remove an eon counter from it and return it to its owner's hand.",),
    )
    other = replace(mana, branch='wrong-type', evidence='{T}: Add {C} for each age counter on this artifact.')
    rows = enablements((PROLIFERATE, CHARGE, seed, mana, eon, turn, other), (), CARDS)
    assert [(r.position, r.counter_type, r.uses) for r in rows] == [
        (2, 'charge', ()),
        (4, 'charge', (mana,)),
        (5, 'eon', (turn,)),
    ]


@pytest.mark.parametrize(
    'text',
    [
        'Put a charge counter on target artifact.',
        'Move a counter from this artifact onto another target permanent.',
        'Put a counter on this artifact.',
        'You cannot put a charge counter on this artifact.',
        'Put a charge counter on this land.',
        'Remove a charge counter from this artifact: Draw a card.',
    ],
)
def test_untyped_or_external_counter_is_not_a_self_seed_even_with_charge_in_conditions(text):
    assert enablements((PROLIFERATE, replace(CHARGE, evidence=text), WIN), (), CARDS) == ()


def test_event_labels_alone_do_not_establish_source_actions():
    assert (
        enablements((replace(PROLIFERATE, evidence='Whenever Kilo becomes tapped, draw a card.'), CHARGE), (), CARDS)
        == ()
    )
    assert enablements((PROLIFERATE, TAPPER, replace(UNTAP, evidence=TAPPER.evidence)), (HIT,), CARDS) == ()


def test_a_tap_guard_and_untap_must_have_one_compatible_controller():
    tap = TAP.model_copy(update={'guards': [Guard(condition='event.actor == "you"')]})
    source = replace(TAPPER, output=tap)
    listener = TAPPED.model_copy(update={'actor': 'either'})
    target = replace(PROLIFERATE, trigger=listener)
    hit = replace(HIT, source=source, producer=tap, listener=listener, target=target)
    reset = output('untap', 'deck', 't:creature').model_copy(update={'actor': 'opponent'})
    assert enablements((source, target, replace(UNTAP, output=reset)), (hit,), CARDS) == ()
    assert len(enablements((source, target, UNTAP), (hit,), CARDS)) == 1


def test_untap_restriction_and_wrong_output_subject_cannot_reset_kilo():
    for text in ("Enchanted creature doesn't untap this turn.", '{U}: Untap this artifact.'):
        assert enablements((PROLIFERATE, TAPPER, replace(UNTAP, evidence=text)), (HIT,), CARDS) == ()


def test_counter_support_requires_unambiguous_self_placement_and_a_matching_use():
    wrong = replace(CHARGE, output=output('counter-placed', 'deck', 't:artifact'))
    assert enablements((PROLIFERATE, wrong, WIN), (), CARDS) == ()
    mixed = replace(CHARGE, evidence='Put a charge counter on this artifact. Put an age counter on this artifact.')
    assert enablements((PROLIFERATE, mixed, WIN), (), CARDS) == ()
    threshold = replace(WIN, evidence='When this artifact has twenty or more age counters on it, you win the game.')
    (row,) = enablements((PROLIFERATE, CHARGE, threshold), (), CARDS)
    assert row.uses == ()


def test_only_the_holder_can_reuse_its_own_tap_cost():
    tap = replace(TAPPER, card=KILO, oracle_id=KILO, position=0, evidence='{T}: Add {U}.', output=TAPPED, conditions=())
    hit = replace(HIT, source=tap, producer=TAPPED)
    (row,) = enablements((tap, PROLIFERATE, UNTAP), (hit,), CARDS)
    assert (row.position, row.target, row.tap_role) == (0, tap, 'cost')
    granted = replace(tap, evidence='Equipped creature has "{T}: Add one mana of any color."')
    assert enablements((granted, PROLIFERATE, UNTAP), (replace(hit, source=granted),), CARDS) == ()


def test_unresolved_proliferate_guard_cannot_support_a_counter():
    port = output('proliferate', 'player').model_copy(update={'guards': [Guard(condition='event.count >= 2')]})
    assert enablements((replace(PROLIFERATE, output=port), CHARGE), (), CARDS) == ()


@pytest.mark.parametrize(
    'text',
    [
        '{T}: You may tap or untap another target permanent.',
        '{T}, Tap an untapped creature you control: Add one mana of any color.',
    ],
)
def test_resetting_one_permanent_does_not_also_reset_a_second_payer(text: str):
    other = replace(TAPPER, evidence=text, position=3)
    hit = replace(HIT, source=other)
    assert not enablements((PROLIFERATE, other, UNTAP), (hit,), CARDS)


def test_a_shared_position_cannot_pool_counter_payoffs_across_holders():
    token = (2, 1, 'maker')
    second = (2, 1, 'different-maker')
    seed = replace(CHARGE, holder=token)
    payoff = replace(WIN, holder=token)
    sibling = replace(WIN, holder=second)
    subjects: dict[AbilityKey, dict] = {
        token: {'type_line': 'Artifact', 'name': 'First'},
        second: {'type_line': 'Artifact', 'name': 'Second'},
    }
    rows = enablements((PROLIFERATE, CHARGE, WIN, seed, payoff, sibling), (), CARDS, tokens=subjects)
    assert [(r.position, r.subject, r.uses) for r in rows] == [(2, REACTOR, (WIN,)), (None, 'First', (payoff,))]


def test_self_untap_on_token_cannot_untap_its_maker():
    token = (0, 1, 'maker')
    untap = replace(UNTAP, position=0, holder=token, output=output('untap'), evidence='{U}: Untap this creature.')
    subjects: dict[AbilityKey, dict] = {token: {'type_line': 'Creature', 'name': 'Stand-in'}}
    assert enablements((PROLIFERATE, TAPPER, untap), (HIT,), CARDS, tokens=subjects) == ()
