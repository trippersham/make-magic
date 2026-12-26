"""One declared sacrifice may select one object from several printed types."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_contingent_payments import fee
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_evidence import SAC, activation
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True, params=['reader', 'direct'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)
    if request.param == 'direct':
        disable_reader(monkeypatch)
    return request.param


def test_greater_gargadon_keeps_the_activation_separate_from_suspend():
    suspend = 'Suspend 10—{R}'
    limit = 'Activate only if this card is suspended.'
    source = card(
        'Greater Gargadon',
        'Creature — Beast',
        f'{suspend}\nSacrifice an artifact, creature, or land: Remove a time counter from this card. {limit}',
    )
    keyword = dict(BASE, keyword={'name': 'suspend', 'clause': suspend, 'mana': None, 'land_type': None, 'value': None})
    remove = dict(
        RESULT, event='counter-removed', line=2, subject=ref('self'), counter_kind='time', quantity=1, placer=None
    )
    fragment = '(t:artifact or t:creature or t:land)'
    action = activation(Cost(sacrifice_count=1, sacrifice=fragment), remove)
    doc = packet(dict(action, line=2, conditions=[limit]), keywords=[keyword])
    view = deck((source, doc))
    (paid,) = view.select(Selector(0, SAC, line=2, subject='deck', actor='you'))
    (effect,) = view.select(Selector(0, 'counter-removed', line=2, subject='self'))
    assert paid.output and paid.output.fragment == fragment
    assert paid.cost == effect.cost == Cost(sacrifice=fragment)
    assert paid.payment_id and paid.payment_id == effect.payment_id
    assert paid.source_id == effect.source_id and paid.action_id == effect.action_id
    assert paid.conditions == effect.conditions == (limit,)
    assert view.select(Selector(0, payment=paid.payment_id)) == (paid, effect)
    assert view.select(Selector(0, 'counter-removed', line=1))


TYPES = 'a land, creature, battle, or enchantment'
CHOICE = 't:battle or t:enchantment or t:creature or t:land'


def test_compound_price_checks_each_alternative_and_excludes_the_source():
    price = '{1}, {T}, Sacrifice another land, creature, battle, or enchantment, Pay 2 life'
    cost = Cost(mana='{1}', tap=True, life=2, sacrifice=CHOICE)
    source = card('Shrine', 'Enchantment', f'{price}: Draw a card.')
    kinds = ['Land', 'Creature', 'Battle', 'Enchantment', 'Artifact', 'Planeswalker', 'Artifact Land']
    view = deck(
        (source, packet(activation(cost, DRAW))),
        watcher(SAC),
        *((card(kind, kind), packet()) for kind in kinds),
    )
    (paid,) = view.select(Selector(0, SAC))
    (draw,) = view.select(Selector(0, 'draw-a-card'))
    assert paid.output and paid.output.fragment == CHOICE
    assert paid.payment_id and paid.payment_id == draw.payment_id
    assert all(a.cost == cost and a.payment_id == paid.payment_id for a in view.select(Selector(0)))
    for position, kind in [(0, None), *enumerate(kinds, 2)]:
        result = observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=position)
        assert result.status == ('incompatible' if kind in (None, 'Artifact', 'Planeswalker') else 'supported')


@pytest.mark.parametrize(
    'selection, changes',
    [
        (TYPES, {'sacrifice': 't:land or t:creature or t:battle'}),
        (TYPES, {'sacrifice': CHOICE + ' or t:artifact'}),
        (TYPES, {'sacrifice': CHOICE.replace('t:battle', 't:land')}),
        (TYPES, {'sacrifice': CHOICE.replace(' or ', ' ')}),
        (TYPES, {'sacrifice': ''}),
        (TYPES, {'sacrifice_count': 2}),
        (TYPES, {'sacrifice_token': False}),
        (TYPES, {'tap': False}),
        (TYPES, {'life': 1}),
        ('a land, creature, battle, enchantment', {}),
        ('a land, creature or battle, or enchantment', {}),
        ('a basic land, creature, battle, or enchantment', {}),
        ('a land, creature, battle, or enchantment token', {}),
        ('a land, creature, battle, and enchantment', {}),
        ('a land, creature, battle, or enchantment of the chosen type', {}),
        ('a land, creature, battle, or enchantment, Discard a card', {}),
        ('a land, creature, battle, or pay 2 life', {}),
    ],
)
def test_partial_or_mixed_choice_cannot_pay(selection, changes):
    source = card('Vault', 'Artifact', f'{{T}}, Sacrifice {selection}: Draw a card.')
    cost = Cost(tap=True, sacrifice=CHOICE).model_copy(update=changes)
    view = deck((source, packet(activation(cost, DRAW))))
    assert view.gaps and not view.select(Selector(0))


def test_braids_price_cannot_prove_a_second_sacrifice_shares_a_type():
    source = card(
        'Braids, Arisen Nightmare',
        'Legendary Creature — Nightmare',
        'At the beginning of your end step, you may sacrifice an artifact, creature, enchantment, '
        'land, or planeswalker. '
        'If you do, each opponent may sacrifice a permanent of their choice that shares a card type with it. '
        "For each opponent who doesn't, that player loses 2 life and you draw a card.",
    )
    cost = Cost(sacrifice='(t:artifact or t:creature or t:enchantment or t:land or t:planeswalker)')
    sacrifice = dict(RESULT, event=SAC, payment='fee', subject=dict(OBJ, zone='battlefield', controller='opponent'))
    loss = dict(
        RESULT,
        event='life-loss-drain',
        payment='fee',
        subject={'kind': 'player', 'player': 'opponent', 'guards': []},
        quantity=2,
    )
    for outcome in (sacrifice, loss):
        action = dict(
            TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], payments=[fee(cost)], effects=[outcome]
        )
        view = deck((source, packet(action)))
        assert view.gaps and not view.select(Selector(0))


def test_result_only_choice_needs_the_exact_earlier_sacrifice(builder):
    def read(command='Sacrifice', fragment=CHOICE, after: str | None = 'spent'):
        source = card('Offering', 'Sorcery', f'{command} {TYPES}. If you do, draw a card.')
        subject = dict(OBJ, fragment=fragment, controller='you', zone='battlefield')
        sacrifice = dict(RESULT, event=SAC, result_id='spent', subject=subject)
        draw = dict(DRAW, after=[ref(after)] if after else [])
        return deck((source, packet(dict(SPELL, effects=[sacrifice, draw]))))

    for bad in (read('You may sacrifice'), read(fragment='t:land'), read(after=None), read(after='unrelated')):
        assert bad.gaps and not bad.select(Selector(0, 'draw-a-card'))
    view = read()
    (spent,) = view.select(Selector(0, SAC))
    assert not spent.payment_id and spent.output and spent.output.fragment == CHOICE
    if builder == 'direct':
        (draw,) = view.select(Selector(0, 'draw-a-card'))
        assert view.dependency_roles(draw) == {'after': (spent,)}
    else:
        assert view.gaps and not view.select(Selector(0, 'draw-a-card'))


@pytest.mark.parametrize(
    'clause',
    [
        'Activate only if this card is suspended.',
        'Activate only if this card is suspended and only as a sorcery.',
        'Activate only if you control a creature and this card is suspended.',
        'Activate only if this card is in your graveyard and only during your turn.',
    ],
)
def test_an_activation_from_elsewhere_cannot_sacrifice_its_source_as_a_permanent(clause):
    source = card('Traveler', 'Artifact', 'Sacrifice an artifact, creature, or land: Draw a card. ' + clause)
    payment = Cost(sacrifice='t:artifact or t:creature or t:land')
    action = dict(activation(payment, DRAW), conditions=[clause])
    graph = deck((source, packet(action)), watcher(SAC), (card('Stone', 'Artifact'), packet()))
    listener = Selector(1, 'draw-a-card')
    assert observe(graph, Selector(0, SAC), listener, participant=2).witnesses
    assert not observe(graph, Selector(0, SAC), listener, participant=0).witnesses


@pytest.mark.parametrize('conditions', [[], ['Activate only if this card is in your hand.']])
def test_the_cited_zone_restriction_cannot_be_removed_or_replaced(conditions):
    text = 'Sacrifice an artifact, creature, or land: Draw a card. Activate only if this card is suspended.'
    cost = Cost(sacrifice='t:artifact or t:creature or t:land')
    action = dict(activation(cost, DRAW), conditions=conditions)
    graph = deck((card('Traveler', 'Creature', text), packet(action)))
    assert graph.gaps and not graph.select(Selector(0, SAC))
    assert not graph.select(Selector(0, 'draw-a-card'))
