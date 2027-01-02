"""Resolve an optional instruction without predicting whether anyone accepts it."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    EMPTY,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

OFFER = 'you may draw a card'
DRAW_OFFER = dict(DRAW, optional=True, conditions=[OFFER], result_id='offer')
GAIN = dict(RESULT, event='lifegain', quantity=1, subject=ref('you'), optional=False)
SHARED = dict(GAIN, optional=ref('offer', 'action'))
TEXT = 'You may draw a card and gain 1 life.'


def joint(*effects, text=TEXT):
    return deck((card('Offer', 'Sorcery', text), packet(dict(SPELL, effects=list(effects)))))


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('builder', ['direct', 'reader'])
def test_optional_draw_keeps_trigger_quantity_actor_and_reachable_consumers(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    clause = 'Whenever a permanent you control becomes the target of a spell or ability an opponent controls'
    source = card('Battle Mammoth', 'Creature — Elephant', clause + ', you may draw a card.')
    guard = {
        'slot': 'object',
        'snapshot': 'objects',
        'fragment': '',
        'condition': 'event.object_controller == "you"',
    }
    incoming = trigger('became-target', actor='opponent', origin='battlefield', guards=[guard])
    incoming['role'] = 'target'
    doc = packet(
        dict(
            TRIGGER,
            triggers=[incoming],
            conditions=[clause],
            moves_library=True,
            effects=[dict(DRAW_OFFER, result_id=None)],
        )
    )
    for who in ('you', 'opponent'):
        g = deck((source, doc), watcher('draw-a-card', subject='player', actor=who))
        assert not g.gaps
        (draw,) = g.select(Selector(0, 'draw-a-card', trigger='became-target', actor='you', optional=True))
        assert draw.quantity == 1 and draw.trigger and draw.trigger.actor == 'opponent'
        assert draw.optional_choice is not None
        assert not g.select(Selector(0, optional=False))
        paths = [p for p in g.traverse().paths if p.source.position == 0 and p.target.position == 1]
        assert len(paths) == int(who == 'you')
        assert all(p.source.optional and p.source.optional_choice == draw.optional_choice for p in paths)


def test_joint_choice_has_one_identity_and_no_success_dependency():
    g = joint(DRAW_OFFER, SHARED)
    assert not g.gaps
    draw, gain = g.select(Selector(0, optional=True))
    assert draw.optional_choice is not None and draw.optional_choice == gain.optional_choice
    assert not gain.after
    g = joint(
        DRAW_OFFER,
        dict(GAIN, optional=True, conditions=['you may gain 1 life']),
        text='You may draw a card, then you may gain 1 life.',
    )
    draw, gain = g.select(Selector(0, optional=True))
    assert draw.optional_choice != gain.optional_choice


def test_unknown_does_not_become_mandatory_and_text_alone_never_supplies_a_choice():
    g = joint(dict(DRAW_OFFER, optional=None), GAIN, text='You may draw a card. Gain 1 life.')
    (draw,) = g.select(Selector(0, 'draw-a-card'))
    assert draw.optional is None and draw.optional_choice is None
    assert not g.select(Selector(0, optional=True))
    (gain,) = g.select(Selector(0, optional=False))
    assert gain.output and gain.output.event == 'lifegain' and gain.optional_choice is None


@pytest.mark.parametrize(
    'supplier',
    [
        dict(DRAW_OFFER, optional=False),
        dict(DRAW_OFFER, optional=None),
        dict(DRAW_OFFER, result_id='another'),
        dict(DRAW_OFFER, conditions=['you may draw two cards']),
        dict(DRAW_OFFER, conditions=[]),
    ],
)
def test_unverified_or_unrelated_choice_cannot_authorize_shared_results(supplier):
    g = joint(supplier, SHARED)
    assert g.gaps and not g.select(Selector(0, 'lifegain'))
    assert bool(g.select(Selector(0, 'draw-a-card'))) == (supplier['conditions'] == [OFFER])


def test_other_abilities_and_forward_references_cannot_supply_a_choice():
    source = card('Two', 'Sorcery', 'You may draw a card.\nGain 1 life.')
    g = deck((source, packet(dict(SPELL, effects=[DRAW_OFFER]), dict(SPELL, line=2, effects=[SHARED]))))
    assert g.gaps and not g.select(Selector(0, 'lifegain'))
    assert not joint(SHARED, DRAW_OFFER).select(Selector(0, 'lifegain'))


def test_author_and_runtime_require_a_typed_result_local_choice():
    validator = Draft202012Validator(Extraction.model_json_schema())
    for flag in [
        True,
        False,
        None,
        ref('offer', 'action'),
        'true',
        1,
        ref('offer', 'recipient'),
        ref('x', via='owner'),
    ]:
        payload = dict(EMPTY, abilities=[dict(SPELL, effects=[dict(DRAW, optional=flag)])])
        valid = isinstance(flag, bool) or flag is None or flag == ref('offer', 'action')
        assert validator.is_valid(payload) is valid
        if valid:
            assert Extraction.model_validate_json(json.dumps(payload)).model_dump(mode='json') == payload
        else:
            with pytest.raises(ValidationError):
                Extraction.model_validate_json(json.dumps(payload))


def test_accepting_a_result_price_does_not_require_the_event_to_occur():
    """CR 118.11-12. Replacing the draw doesn't undo the decision to pay."""
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ

    source = card(
        'Riddlesmith',
        'Creature — Human Artificer',
        'Whenever you cast an artifact spell, you may draw a card. If you do, discard a card.',
    )
    discard = dict(
        RESULT,
        event='discard',
        quantity=1,
        optional=False,
        payment='offer',
        subject=dict(OBJ, zone='hand', destination='graveyard', controller='you'),
        conditions=['If you do'],
    )

    def compile(*effects):
        action = dict(TRIGGER, triggers=[trigger('spell-cast', fragment='t:artifact')], effects=list(effects))
        return deck((source, packet(action)), watcher('discard', actor='you'), (card('Other', 'Creature'), packet()))

    g = compile(DRAW_OFFER, discard)
    assert not g.gaps
    (paid,) = g.select(Selector(0, 'discard', optional=False))
    (draw,) = g.select(Selector(0, 'draw-a-card', optional=True))
    assert not paid.after and paid.payment_choice == draw.optional_choice
    assert paid.payment_choice is not None
    assert any(p.source == paid and p.target.position == 1 for p in g.traverse().paths)
    for first, second in [
        (DRAW_OFFER, dict(discard, payment=None)),
        (DRAW_OFFER, dict(discard, payment='other')),
        (dict(DRAW_OFFER, optional=None), discard),
        (dict(DRAW_OFFER, optional=False), discard),
        (DRAW_OFFER, dict(discard, after=[ref('offer')])),
    ]:
        bad = compile(first, second)
        assert bad.gaps and not bad.select(Selector(0, 'discard'))
    assert not compile(discard).select(Selector(0, 'discard'))


def test_archive_upgrade_is_explicit_including_token_results():
    from pipeline.transforms.strategy.ability_migration import migrate_outcomes
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPIRIT

    effect = {k: v for k, v in DRAW_OFFER.items() if k != 'optional'}
    action = dict(SPELL, effects=[effect])
    old = dict(EMPTY, abilities=[action], tokens=[{'definition': 'spirit', 'token': dict(SPIRIT, abilities=[action])}])
    with pytest.raises(ValidationError):
        Extraction.model_validate(old)
    doc = Extraction.model_validate(migrate_outcomes(old))
    assert doc.abilities[0].effects[0].optional is None
    assert doc.tokens[0].token.abilities[0].effects[0].optional is None
    assert 'optional' not in effect
    with pytest.raises(ValueError):
        migrate_outcomes(dict(EMPTY, abilities=[dict(SPELL, effects=[DRAW_OFFER])]))


def test_forward_or_uncorroborated_offer_never_gives_a_free_payment():
    text = 'You may draw a card. If you do, gain 1 life.'
    benefit = dict(GAIN, payment='offer', conditions=['If you do'])
    for effects in (
        [benefit, DRAW_OFFER],
        [dict(DRAW_OFFER, conditions=['you may draw two cards']), benefit],
        [DRAW_OFFER, dict(benefit, payment=None, conditions=[])],
        [DRAW_OFFER, dict(benefit, optional=ref('offer', 'action'))],
    ):
        g = joint(*effects, text=text)
        assert g.gaps and not g.select(Selector(0, 'lifegain'))


def test_unrelated_sibling_offer_cannot_be_cited_as_a_price():
    text = 'You may draw a card. You may gain 1 life. If you do, draw a card.'
    life = dict(GAIN, optional=True, conditions=['You may gain 1 life'], result_id='life')
    benefit = dict(DRAW, optional=False, payment='life', conditions=['If you do'])
    g = joint(DRAW_OFFER, life, benefit, text=text)
    (gain,) = g.select(Selector(0, 'lifegain'))
    (paid,) = g.select(Selector(0, 'draw-a-card', optional=False))
    assert g.dependency_roles(paid) == {'payment': (gain,)}
    bad = joint(DRAW_OFFER, life, dict(benefit, payment='offer'), text=text)
    assert bad.gaps and not bad.select(Selector(0, 'draw-a-card', optional=False))


def test_matching_text_on_a_different_command_is_insufficient():
    g = joint(dict(GAIN, optional=True, conditions=[OFFER]), text='You may draw a card. Gain 1 life.')
    assert g.gaps and not g.select(Selector(0, 'lifegain'))


def test_a_separate_instruction_cannot_borrow_the_offer():
    for text in ['You may draw a card. Gain 1 life.', 'You may draw a card. If you do, gain 1 life.']:
        g = joint(DRAW_OFFER, SHARED, text=text)
        assert g.gaps and not g.select(Selector(0, 'lifegain'))


def test_removing_a_payment_marker_cannot_free_a_result_with_unknown_optionality():
    text = 'You may draw a card. If you do, gain 1 life.'
    g = joint(DRAW_OFFER, dict(GAIN, optional=None, conditions=['If you do']), text=text)
    assert g.gaps and not g.select(Selector(0, 'lifegain'))


@pytest.mark.parametrize('amount', [2, 1])
def test_two_accepted_offers_keep_their_own_consequences(amount):
    text = f'You may draw a card. If you do, gain {amount} life. You may gain 1 life. If you do, draw a card.'
    gain = dict(GAIN, quantity=amount, payment='offer', conditions=['If you do'])
    life = dict(GAIN, optional=True, conditions=['You may gain 1 life'], result_id='life')
    for payment in ('life', 'offer'):
        draw = dict(DRAW, optional=False, payment=payment, conditions=['If you do'])
        graph = joint(DRAW_OFFER, gain, life, draw, text=text)
        (first,) = graph.select(Selector(0, 'draw-a-card', optional=True))
        (reward,) = graph.select(Selector(0, 'lifegain', optional=False))
        assert graph.dependency_roles(reward) == {'payment': (first,)}
        (second,) = graph.select(Selector(0, 'lifegain', optional=True))
        final = graph.select(Selector(0, 'draw-a-card', optional=False))
        if payment == 'life':
            assert not graph.gaps
            (paid,) = final
            assert graph.dependency_roles(paid) == {'payment': (second,)}
        else:
            assert graph.gaps and not final
