"""Only a proved restriction can qualify a result on the Event graph."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    card,
    graph,
    packet,
    ref,
)


@pytest.mark.parametrize('face', ['', 'Front | '])
def test_verified_result_table_uses_header_face_and_preserves_ranges(face):
    first = 'Roll a d6.'
    rows = ['1—3 | Draw a card.', '4—6 | Draw two cards.']
    doc = packet(dict(SPELL, effects=[dict(DRAW, line=2), dict(DRAW, line=3, quantity=2)]))

    def read(last):
        return compile_abilities(doc, [face + first, face + rows[0], last + rows[1]], source_name='Die')

    good = read(face)
    assert not good.diagnostics
    assert [b.roll_range for b in good.compile().branches] == [(1, 3), (4, 6)]
    assert not read('Back | ').compile().branches


@pytest.mark.parametrize(('minimum', 'single'), [(0, None), (1, True)])
def test_one_possible_target_is_not_necessarily_one_selected_target(minimum, single):
    slot = dict(CREATURE, minimum=minimum)
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('body'))
    text = 'Destroy ' + ('up to one ' if not minimum else '') + 'target creature.'
    deck = graph((card('Removal', 'Sorcery', text), packet(dict(SPELL, targets=[slot], effects=[destroy]))))
    (selection,) = [a for a in deck.abilities if a.output and a.output.event == 'became-target']
    assert selection.single_target is single


def test_unsupported_guard_does_not_destroy_an_unrelated_result():
    guard = {'fragment': 't:emblem', 'bind': [], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}
    effect = dict(RESULT, event='lifegain', subject=ref('you'), quantity=2, guards=[guard])
    source = card('Reading', 'Sorcery', 'Draw a card. You gain 2 life.')
    deck = graph((source, packet(dict(SPELL, effects=[DRAW, effect]))))
    assert deck.incomplete
    assert [a.output.event for a in deck.abilities if a.output] == ['draw-a-card']


def test_qualified_edges_point_back_to_the_exact_printed_result():
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=3)
    source = card('Discovery', 'Sorcery', 'Draw a card. You gain 3 life.')
    doc = packet(dict(SPELL, effects=[DRAW, gain]))
    edges = graph((source, doc)).abilities
    assert len(edges) == 2
    assert edges[0].declaration is edges[1].declaration
    assert edges[0].declaration == doc.abilities[0]
    assert [a.printed_result for a in edges] == doc.abilities[0].effects


def test_payment_and_target_do_not_inherit_the_first_effect():
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('body'))
    source = card('Removal', 'Sorcery', 'Destroy target creature.')
    doc = packet(dict(SPELL, targets=[CREATURE], effects=[destroy]))
    target, result, *consequences = graph((source, doc)).abilities
    assert consequences and all(
        a.declaration is result.declaration and a.printed_result == result.printed_result for a in consequences
    )
    assert target.declaration == result.declaration == doc.abilities[0]
    assert target.printed_result is None and target.selection_id == 'body'
    assert result.printed_result == doc.abilities[0].effects[0] and result.selection_id is None


@pytest.mark.parametrize('heading', ['Exhaust', 'Corrupted', 'Raid'])
def test_activation_headings_never_replace_or_extend_the_price(heading):
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT
    from pipeline.transforms.strategy.token_rules import Cost

    doc = packet(dict(ACT, cost=Cost(mana='{3}').model_dump(), effects=[DRAW], moves_library=True))

    def read(prefix):
        return compile_abilities(doc, [prefix + ': Draw a card.'], source_name='Mystery').compile().branches

    assert read(heading + ' — {3}')
    assert not read(heading + ' — {4}')
    assert not read(heading + ' — {3}, Sacrifice a creature')
    assert not read('Sacrifice a creature — {3}')
    assert not read('Channel — {3}')


def test_a_life_quantity_can_be_the_sources_power_without_choosing_a_value():
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER, trigger

    source = card('Muse', 'Creature', 'Whenever this creature attacks, you gain life equal to its power.')

    def read(subject):
        effect = dict(
            RESULT, event='lifegain', subject=ref('you'), quantity={'from': ref(subject), 'property': 'power'}
        )
        return graph(
            (source, packet(dict(TRIGGER, triggers=[trigger('creature-attacks', subject='self')], effects=[effect])))
        )

    good = read('self')
    assert not good.incomplete
    (ability,) = good.abilities
    assert ability.output and ability.output.event == 'lifegain' and ability.quantity is None
    assert ability.printed_result and ability.printed_result.model_dump()['quantity']['from']['from'] == 'self'
    assert not read('lost').abilities


def test_other_target_excludes_the_source_on_each_result():
    source = card('Muse', 'Creature', 'When this creature enters, destroy another target creature.')
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER, trigger

    target = dict(CREATURE, distinct_from=['self'])
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('body'))
    doc = packet(
        dict(
            TRIGGER,
            targets=[target],
            triggers=[trigger('creature-enters-battlefield', subject='self')],
            effects=[destroy],
        )
    )
    result = graph((source, doc))
    assert not result.incomplete
    ports = [
        a.output for a in result.abilities if a.output and a.output.event in ('became-target', 'permanent-destroyed')
    ]
    assert len(ports) == 2
    for port in ports:
        (other,) = port.guards
        assert other.check({'source': '0', 'object': '0'}, {}) is False
        assert other.check({'source': '0', 'object': '1'}, {}) is True


def test_invalid_alternative_does_not_erase_an_independent_attack_trigger():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, TRIGGER, trigger

    source = card('Cook', 'Creature', 'Whenever this creature attacks or blocks, create a Food token.')
    attack = trigger('creature-attacks', subject='self')
    block = dict(trigger('creature-becomes-blocked', subject='self'), role='blocker')
    make = dict(
        RESULT,
        event='token-created',
        subject=dict(OBJ, token=True, controller='you'),
        definition=None,
        quantity=1,
        rule='food',
        tapped=None,
    )

    def read(triggers, **kwargs):
        doc = packet(dict(TRIGGER, triggers=triggers, effects=[make]), **kwargs)
        deck = graph((source, doc))
        assert deck.incomplete
        return [a.trigger.event for a in deck.abilities if a.trigger and a.output and a.output.event == 'token-created']

    assert read([attack, block]) == ['creature-attacks']
    assert read([block]) == []
    assert read([attack, block], unsupported=[{'line': 1, 'reason': 'unresolved shared requirement'}]) == []


def test_return_uses_the_same_card_across_zones_and_requires_a_destination():
    from pydantic import ValidationError

    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT
    from pipeline.transforms.strategy.token_rules import Cost

    source = card('Returner', 'Creature', '{2}: Return this card from your graveyard to the battlefield tapped.')
    action = dict(ACT, cost=Cost(mana='{2}').model_dump())
    result = dict(RESULT, event='recursion-from-graveyard', subject=ref('self'), tapped=True)
    for missing in (result, dict(result, destination='hand')):
        with pytest.raises(ValidationError):
            packet(dict(action, effects=[missing]))
    effect = dict(result, destination='battlefield')
    cards = graph((source, packet(dict(action, effects=[effect]))))
    (returned,) = [a for a in cards.abilities if a.output and a.output.event == result['event']]
    assert returned.output and returned.tapped
    assert (returned.output.subject, returned.output.origin, returned.output.destination) == (
        'self',
        'graveyard',
        'battlefield',
    )
    assert returned.cost == Cost(mana='{2}')
    bad = dict(effect, subject=dict(OBJ, zone='battlefield'))
    invalid = graph((source, packet(dict(action, effects=[bad]))))
    assert invalid.incomplete and not invalid.abilities
