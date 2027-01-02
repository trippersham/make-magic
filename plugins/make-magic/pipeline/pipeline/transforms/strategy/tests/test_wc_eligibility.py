"""Source and occurrence controls for paid grants, disclosures and commander setup."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments as payments
from pipeline.transforms.strategy import corpus_properties as properties
from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.ability_provisions import BoundProvision
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, effect
from pipeline.transforms.strategy.tests.test_wc_granted_price import HENZIE, MYREL, henzie
from pipeline.transforms.strategy.tests.test_wc_keyword_cast import keyword
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Direct keyword and price evidence')


def test_paid_keyword_keeps_caster_spell_and_elected_grant():
    issuer = HENZIE, packet(*henzie())
    graph = deck(issuer, issuer, (MYREL, packet()))
    one, two = (p for p in graph.provisions if isinstance(p.rule, prices.GrantedKeywordPrice))
    action = cast(subject='2', origin='hand', mana_value=4)
    facts = {'object': '2', 'actor': 'you', 'caster': 'a', 'cast_id': 'cast-1', 'origin': 'hand'}

    def allocate(
        via: BoundProvision | None = one,
        units: tuple[payments.Unit, ...] = ('C', 'C', 'C', 'W'),
        *,
        stamp='cast-1',
        timing=True,
        actor='a',
        reduction=0,
    ):
        receipt = CastPaymentTotal('cast-1', '2', 'a', len(units))
        spell = Observation('spell-cast', facts, {'2': MYREL}, cast_payment=receipt)
        choice = None
        if via:
            (gift,) = graph.dependencies(via.edge)
            assert gift
            proposal = Observation(
                'ability-granted', {'object': '2', 'actor': 'you', 'caster': 'you', 'origin': 'stack'}, {'2': MYREL}
            )
            admission = graph.bind_pending(gift, proposal)[0]
            use = prices.PriceAction(
                via.edge.source_id, stamp, actor, 'a', 'granted-blitz', card=MYREL, dependencies=admission
            )
            choice = via, use
        return payments.assess(graph, action, (), spell, tuple(units), via=choice, timing=timing, reduction=reduction)

    def effects(result, identity='cast-1'):
        return payments.paid_blitz(graph, result, identity=identity, spell='2', caster='a')

    paid = allocate()
    assert paid.permitted is True
    first = effects(paid)
    second = effects(allocate(two, ('C', 'W'), reduction=2))
    assert first and second
    assert {e.output.event for e in first if e.output} == {'ability-granted', 'draw-a-card', 'permanent-sacrificed'}
    (grant,) = graph.dependencies(one.edge)
    assert grant and all(e.object_id == '2' and e.granted_by == grant.key for e in first)
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a is not grant))
    assert payments.paid_blitz(missing, paid, identity='cast-1', spell='2', caster='a') is None
    (delayed,) = (e for e in first if e.kind == 'delayed')
    assert delayed.output and not delayed.payment_component
    for obj, controller, expected in [
        ('2', 'you', True),
        ('2', 'opponent', False),
        ('returned', 'you', False),
        ('2', None, None),
        ('2', 'you', True),
    ]:
        move = Observation(
            'permanent-sacrificed',
            {
                'object': obj,
                'source': delayed.object_id,
                'actor': 'you',
                'object_controller': controller,
                'origin': 'battlefield',
            },
            {obj: MYREL},
        )
        assert move.check(delayed.output, holder=delayed.object_id, producer=True) is expected
    assert {e.key for e in first}.isdisjoint(e.key for e in second)
    assert effects(paid, 'cast-2') is None
    assert effects(replace(paid)) is None
    assert allocate(None).permitted is True and effects(allocate(None)) is None
    for invalid in (
        allocate(units=('C', 'C', 'C')),
        allocate(units=('C', 'C', 'C', 'C')),
        allocate(stamp='cast-2'),
        allocate(actor='b'),
        allocate(timing=False),
    ):
        assert invalid.permitted is False and effects(invalid) is None
    assert effects(paid) == first


def test_hidden_self_discard_identifies_announcement_before_payment():
    land = card('Hidden spring', 'Land', 'Channel — {1}, Discard this card: Draw a card.')
    row = dict(ACTIVATE, participants=[], cost=price(mana='{1}', discard=True).model_dump(), effects=[effect(DRAW)])
    graph = deck((land, packet(row)))
    (payment,) = graph.payment_components
    assert payment.output and payment.output.subject == 'self'
    (reveal,) = graph.select(Selector(0, 'card-revealed', action=payment.action_id, origin='hand'))
    assert reveal.source_id == payment.source_id and not reveal.payment_component
    assert reveal.output and reveal.output.subject == 'self'


def test_foretell_disclosure_requires_own_face_down_setup():
    source = keyword('Doomskar', 'Sorcery', 'Foretell {1}{W}{W}', '{3}{W}{W}')
    graph = deck(source, source)
    (setup,) = graph.select(Selector(0, 'card-exiled'))
    (reveal,) = graph.select(Selector(0, 'card-revealed', origin='exile'))
    assert graph.dependencies(reveal) == (setup,)
    assert reveal.conditions and reveal.action_id != setup.action_id
    assert reveal.output
    for face_up, expected in [(False, True), (True, False), (None, None), (False, True)]:
        disclosure = Observation(
            'card-revealed',
            {'source': '0', 'object': '0', 'actor': 'you', 'origin': 'exile', 'face_up': face_up},
            {'0': graph.cards[0]},
        )
        assert disclosure.check(reveal.output, holder='0', producer=True) is expected
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a is not setup))
    assert missing.dependencies(reveal) == (None,)


def test_commander_pair_needs_complete_roster_and_both_colors():
    face = card('Leader', 'Legendary Creature', 'Choose a Background', mana_cost='{G}')
    rule = dict(BASE, keyword={'name': 'choose-a-background', 'clause': 'Choose a Background'})
    leader = dict(face, keywords=['Choose a Background']), packet(keywords=[rule])
    graph = deck(leader).traverse()
    hero = dict(leader[0], role='commander', color_identity=['G'])
    story = {
        'name': 'Story',
        'type_line': 'Legendary Enchantment — Background',
        'role': 'commander',
        'color_identity': ['U'],
    }
    other = {'name': 'Island', 'type_line': 'Basic Land — Island', 'role': 'main', 'color_identity': ['U']}
    cards = [hero, story, *([other] * 98)]

    def allowed(rows):
        return properties.commander_pair(graph, rows, 0, 1)

    assert allowed(cards) is True
    assert allowed(cards[:-1]) is False
    assert allowed([*cards[:-1], dict(other, color_identity=['R'])]) is False
    assert allowed([*cards[:-1], dict(other, role='commander')]) is False
    assert allowed([*cards[:-1], dict(other, color_identity=None)]) is None
    assert allowed(cards) is True
