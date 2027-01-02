"""A Ward trigger offers its price only to the player who targeted its holder."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def society():
    text = (
        'Deathtouch\n'
        'Ward—Get five poison counters. (A player with ten or more poison counters loses the game.)\n'
        'Whenever another creature you control with deathtouch dies, each opponent sacrifices a nontoken creature '
        'of their choice.'
    )
    source = card('The Serpent Society', 'Legendary Creature — Human Snake Villain', text)
    return source, packet(
        keywords=[
            dict(BASE, keyword={'name': 'deathtouch', 'clause': 'Deathtouch'}),
            dict(BASE, line=2, keyword={'name': 'ward', 'clause': text.splitlines()[1].partition(' (')[0]}),
        ],
        unsupported=[{'line': 3, 'reason': 'Separate death trigger.'}],
    )


def solemnity():
    players = "Players can't get counters."
    permanents = "Counters can't be put on artifacts, creatures, enchantments, or lands."

    def prohibition(line, text, subject, fragment):
        match = trigger('counter-placed', actor='either', subject=subject, fragment=fragment)['match']
        rule = {'kind': 'pending', 'match': match, 'clause': text, 'disposition': {'kind': 'prohibit'}}
        return dict(STATIC, line=line, effects=[effect(replace=rule)])

    return card('Solemnity', 'Enchantment', players + '\n' + permanents), packet(
        prohibition(1, players, 'player', ''),
        prohibition(2, permanents, 'any', '(t:artifact or t:creature or t:enchantment or t:land)'),
    )


def offer(graph, kind='spell'):
    (ward,) = graph.select(Selector(1, kind + '-countered'))
    incoming = {
        'actor': 'opponent',
        'object': '1',
        'object_controller': 'you',
        'origin': 'battlefield',
        'targeting_kind': kind,
        'stack_identity': 'aim',
    }
    target = Observation('became-target', incoming, {'1': graph.cards[1]}, completed=True)
    facts = {'actor': 'opponent', 'object': 'opponent', 'counter_kind': 'poison', 'amount': 5, 'stack_identity': 'aim'}
    return ward, Observation('counter-placed', facts, target.objects, trigger=target, action=ward.source_id)


@pytest.mark.parametrize('kind', ['spell', 'ability'])
def test_only_the_targeting_player_can_take_the_ward_price(kind):
    graph = deck(solemnity(), society())
    ward, price = offer(graph, kind)
    players, permanents = graph.modifiers

    def check(change=price, *mods, **fields):
        return graph.can_pay_ward(ward, replace(change, facts=change.facts | fields), mods)

    assert check(price, permanents) is True
    assert check(price, players) is False
    assert check(price, permanents, players) is False
    assert check(object='you') is False
    assert check(actor='you') is False
    assert check(object=None) is None
    assert check(counter_kind='rad') is False
    assert check(amount=4) is False
    assert check(amount=6) is False
    assert check(quantity=4) is False
    assert check(amount=True) is False
    assert check(amount=5.0) is False
    assert check(payer='you') is False
    assert check(placer='you') is False
    assert check(origin='battlefield') is False
    assert check(source='0') is False
    assert check(source='1') is True
    assert check(replace(price, facts={k: v for k, v in price.facts.items() if k != 'object'})) is None
    # The Ward clause already supplies the amount and kind.
    basic = replace(price, facts={k: v for k, v in price.facts.items() if k not in ('amount', 'counter_kind')})
    assert check(basic, permanents) is True
    assert check(basic, players) is False
    assert check(replace(price, objects={'opponent': graph.cards[1]}), players) is False
    assert check(stack_identity='elsewhere') is False
    assert check(stack_identity=None) is None
    assert check(replace(price, event='counter-removed')) is False
    assert check(replace(price, cause=players.source_id)) is False
    assert check(price, players, players) is False
    assert check(replace(price, completed=True)) is False
    assert check(replace(price, trigger=None)) is None
    assert check(replace(price, action=None)) is None
    assert check(replace(price, action=players.source_id)) is False
    assert check(replace(price, producer_key=players.key)) is False
    assert check(price, permanents) is True


def test_ward_requires_the_actual_trigger_and_not_a_counterable_spell():
    graph = deck(solemnity(), society())
    ward, price = offer(graph)
    target = price.trigger
    assert target

    def check(completed=True, **fields):
        cause = replace(target, completed=completed, facts=target.facts | fields)
        return graph.can_pay_ward(ward, replace(price, trigger=cause), ())

    assert check(counterable=False) is True
    assert check(completed=False) is False
    assert check(object='0') is False
    assert check(object_controller='opponent') is False
    assert check(actor='you') is False
    assert check(actor=None) is None
    assert check(origin='graveyard') is False
    assert check(targeting_controller='you') is False
    assert check(targeting_kind='ability') is False
    assert check(targeting_kind=None) is None
    assert check(kind='player') is False
    assert check(targeting_kind='spell', targeting_cast=True) is True
    for extra in [{'zone': 'graveyard'}, {'controller': 'opponent'}]:
        conflict = replace(target, objects={'1': graph.cards[1] | extra})
        assert graph.can_pay_ward(ward, replace(price, trigger=conflict), ()) is False
    assert check(stack_identity='other') is False
    assert check(stack_identity=None) is None
    assert check(counterable=False) is True
    # Declining the price and attempting to pay it are independent questions.
    facts = {'actor': 'opponent', 'object': 'aim', 'origin': 'stack', 'paid': False, 'counterable': True}
    spell = card('Giant Growth', 'Instant', 'Target creature gets +3/+3 until end of turn.')
    pending = Observation('spell-countered', facts, {'aim': spell}, trigger=target)
    assert graph.replace_pending(ward, pending, graph.modifiers).permitted is True
    assert graph.replace_pending(ward, pending, ()).permitted is True
    assert not graph.payment_components


def test_another_graph_and_another_price_cannot_authorize_this_payment():
    graph = deck(solemnity(), society())
    ward, price = offer(graph)
    other = deck(solemnity(), society())
    foreign, _ = offer(other)
    with pytest.raises(ValueError):
        graph.can_pay_ward(foreign, price, ())
    with pytest.raises(ValueError):
        graph.can_pay_ward(ward, price, other.modifiers)
    (move,) = graph.select(Selector(1, 'card-enters-graveyard'))
    assert graph.can_pay_ward(move, price, ()) is False
    source = card('Graveyard Trespasser', 'Creature — Human Werewolf', 'Ward—Discard a card.')
    clause = source['oracle_text']
    discard = deck(solemnity(), (source, packet(keywords=[dict(BASE, keyword={'name': 'ward', 'clause': clause})])))
    unpaid, wrong = offer(discard)
    assert discard.can_pay_ward(unpaid, wrong, ()) is None


def test_a_controller_specific_poison_ban_follows_the_payer():
    from pipeline.transforms.strategy.tests.test_named_counters import guard

    text = (
        "You can't get poison counters.\n"
        "Creatures you control can't have -1/-1 counters put on them.\n"
        'Creatures your opponents control lose infect.'
    )
    source = card('Melira, Sylvok Outcast', 'Legendary Creature — Human Scout', text)
    match = trigger('counter-placed', subject='player', guards=[guard('event.counter_kind == "poison"')])['match']
    ban = {'kind': 'pending', 'match': match, 'clause': text.splitlines()[0], 'disposition': {'kind': 'prohibit'}}
    rule = dict(STATIC, effects=[effect(replace=ban)])
    omitted = [{'line': n, 'reason': 'Independent restriction on creatures.'} for n in (2, 3)]
    graph = deck((source, packet(rule, unsupported=omitted)), society())
    (restriction,) = graph.modifiers
    ward, price = offer(graph)
    for side, eligible in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        holder = dict(source, controller=side)
        proposed = replace(price, objects={**price.objects, '0': holder})
        assert graph.can_pay_ward(ward, proposed, [restriction]) is eligible


@pytest.mark.parametrize('kind', ['spell', 'ability'])
def test_ward_requires_the_targeted_holder_even_at_the_same_position(kind):
    graph = deck(solemnity(), society())
    ward, price = offer(graph, kind)
    target = price.trigger
    assert target
    other, holder = graph.cards

    def pay(objects, placement=price.objects):
        offer = replace(price, trigger=replace(target, objects=objects), objects=placement)
        return graph.can_pay_ward(ward, offer, ())

    assert pay(target.objects) is True
    assert pay({'1': other}) is False
    assert pay({'1': dict(holder, oracle_id=other['oracle_id'])}) is False
    assert pay(target.objects, {'1': other}) is False
    for wrong in ('spell', 'ability'):
        conflict = replace(target, facts=target.facts | {'kind': wrong})
        assert graph.can_pay_ward(ward, replace(price, trigger=conflict), ()) is False
    assert pay({}) is None
    assert pay({'1': dict(holder, oracle_id=None)}) is None
    # The holder need not remain on the battlefield through payment.
    assert pay(target.objects, {}) is True
    assert pay(target.objects) is True


def test_a_different_target_cannot_supply_the_unpaid_ward_response():
    graph = deck(solemnity(), society())
    ward, price = offer(graph)
    target = price.trigger
    assert target
    facts = {'actor': 'opponent', 'object': 'aim', 'origin': 'stack', 'paid': False, 'counterable': True}
    spell = card('Giant Growth', 'Instant', 'Target creature gets +3/+3 until end of turn.')

    def counter(objects):
        trigger = replace(target, objects=objects)
        pending = Observation('spell-countered', facts, {'aim': spell}, trigger=trigger)
        return graph.replace_pending(ward, pending, ()).permitted

    assert counter(target.objects) is True
    assert counter({'1': graph.cards[0]}) is False
    assert counter({'1': dict(graph.cards[1], oracle_id=None)}) is None
    assert counter(target.objects) is True
