"""An elected price and the visible spend belong to one proposed cast."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE as COST
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_cast_routes import NO_MANA
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import offer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical price selection')


def spending_ban():
    return {
        'operation': 'cast',
        'eligibility': 'subject == holder',
        'timing': None,
        'duration': 'while-source-applies',
        'disposition': {'kind': 'prohibit-mana'},
        'limit': None,
        'clause': NO_MANA,
    }


def hogaak():
    # Hogaak, Arisen Necropolis, Oracle 97acd977-164d-49d5-b3a1-72e0d75c9016.
    yard = 'You may cast this card from your graveyard.'
    text = '\n'.join([NO_MANA, 'Convoke, delve', yard, 'Trample'])
    face = card('Hogaak, Arisen Necropolis', 'Legendary Creature — Avatar', text, mana_cost='{5}{B/G}{B/G}')
    face['cmc'] = 7
    origin = dict(
        spending_ban(),
        clause=yard,
        eligibility='actor == origin_player && subject == holder',
        disposition={'kind': 'allow-origin', 'origin': 'graveyard'},
    )
    keywords = [
        dict(BASE, line=line, occurrence=index, keyword={'name': term.lower(), 'clause': term})
        for line, index, term in [(2, 1, 'Convoke'), (2, 2, 'delve'), (4, 1, 'Trample')]
    ]
    rules = [
        dict(STATIC, line=line, effects=[effect(regulate=rule)]) for line, rule in [(1, spending_ban()), (3, origin)]
    ]
    return deck((face, packet(*rules, keywords=keywords)))


def assess(graph, units, spent=None, *, choice=None, extras=(), increase: int | None = 0):
    face = graph._cards[0]
    permanent = 'Creature' in face['type_line']
    origin = 'graveyard' if permanent else 'hand'
    action = cast(subject='0', origin=origin, origin_player='a', mana_value=face['cmc'], permanent_spell=permanent)
    decisions = [rule.bind(graph, action, source(rule)) for rule in graph.regulations_for(action)]
    total = CastPaymentTotal('first', '0', 'a', spent) if spent is not None else None
    spell = Observation(
        'spell-cast',
        {'actor': 'you', 'object': '0', 'caster': 'a', 'cast_id': 'first', 'origin': origin},
        {},
        cast_payment=total,
        announcement=choice,
    )
    return casting_payments.assess(
        graph, action, decisions, spell, units, timing=True, extras=extras, increase=increase
    )


def test_visible_spend_cannot_be_erased_by_a_zero_on_the_spell_or_a_contribution():
    graph = hogaak()
    assert not graph.gaps
    lands = [offer(graph, f'Forest {i}', kind='Basic Land — Forest') for i in range(5)]
    elves = offer(graph, 'Llanowar Elves', ['G'])
    bear = offer(graph, 'Runeclaw Bear', ['G'])
    zero = replace(lands[0], cast_payment=CastPaymentTotal('first', '0', 'a', 0))
    helpers = [zero, *lands[1:], elves]
    assert assess(graph, [*lands, elves, bear]).permitted is None
    assert assess(graph, [*helpers, bear]).permitted is True
    for items, spent in ((helpers, None), ([*lands, elves], 0), ([*lands, elves], None)):
        for increase in (None, 0):
            result = assess(graph, [*items, 'G'], spent, increase=increase)
            assert result.route is result.permitted is False
    assert assess(graph, [*helpers, bear]).permitted is True


def test_allocating_hogaak_does_not_retain_the_callers_object_catalog():
    graph = hogaak()

    class Catalog(dict):
        def __deepcopy__(self, memo):
            pytest.fail('An allocation returns no individual receipts')

    units = [offer(graph, f'Forest {i}', kind='Basic Land — Forest') for i in range(5)]
    units.extend([offer(graph, 'Llanowar Elves', ['G']), offer(graph, 'Runeclaw Bear', ['G'])])
    assert assess(graph, [replace(unit, objects=Catalog(unit.objects)) for unit in units], 0).permitted is True


def test_redirect_lightning_only_charges_the_elected_alternative():
    line = 'Change the target of target spell or ability with a single target.'
    text = 'As an additional cost to cast this spell, pay 5 life or pay {2}.\n' + line
    face = card('Redirect Lightning', 'Instant', text, mana_cost='{R}')
    face['cmc'] = 1
    cost = dict(COST, additional={'one_of': {'life': 5, 'mana': '{2}'}})
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': cost}
    eligible = {
        'one_of': [
            {'kind': 'spell', 'zone': 'stack', 'fragment': '', 'controller': 'either', 'guards': []},
            {'kind': 'ability', 'fragment': '', 'controller': 'either', 'guards': []},
        ]
    }
    response = {'operation': 'change', 'kind': 'either', 'clause': line, 'action': ref('chosen'), 'single_only': True}
    spell = dict(
        ACTION,
        kind='spell',
        line=2,
        additional=fee,
        participants=[named(targeting=True, eligible=eligible)],
        effects=[effect(response=response)],
    )
    graph = deck((face, packet(spell)))
    assert not graph.gaps
    (fee_edge,) = graph.payment_components

    def select(arm):
        return action_values(graph, fee_edge, identity='first', actor='a', chosen_x=None, choice=arm)

    life, mana = select('life'), select('mana')
    loss = Observation(
        'life-loss-drain',
        {'object': 'you', 'actor': 'you', 'caster': 'a', 'cast_id': 'first', 'amount': 5},
        {},
        producer_key=fee_edge.key,
    )
    assert assess(graph, 'R', 1).permitted is None
    assert assess(graph, 'R', 1, choice=life, extras=[loss]).permitted is True
    assert assess(graph, 'R', 1, choice=life).permitted is False
    assert assess(graph, 'RRR', 3, choice=mana).permitted is True
    assert assess(graph, 'RRR', 3, choice=mana, extras=[loss]).permitted is False
    assert assess(graph, 'R', 1, choice=mana).permitted is False
    assert assess(graph, 'R', 1, extras=[replace(loss, announcement=life)]).permitted is True


def test_paid_origin_and_price_reduction_are_distinct_proposals():
    from pipeline.transforms.strategy.direct_graph import compile_card
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, packet
    from pipeline.transforms.strategy.tests.test_direct_price import TEXT, TIMING

    source_card = card('Exploration Broodship', 'Artifact — Spacecraft', TEXT)
    cost = dict(
        COST,
        events=[
            {
                'event': 'permanent-sacrificed',
                'subject': dict(OBJ, fragment='t:land', zone='battlefield', controller='you'),
                'quantity': 1,
            }
        ],
    )
    payment = {'id': 'price', 'line': 1, 'optional': False, 'cost': cost}
    clause = {
        'clause': TEXT,
        'duration': 'while-source-applies',
        'timing': 'actor == turn_player',
        'eligibility': 'actor == controller && actor == origin_player && permanent_spell',
        'limit': {'scope': 'grant', 'maximum': 1, 'reset': 'turn'},
        'disposition': {'kind': 'allow-origin', 'origin': 'graveyard'},
    }
    discount = {
        'disposition': {
            'kind': 'generic-price-reduction',
            'clause': TEXT,
            'per': {'kind': 'commander-casts', 'player': 'you', 'origin': 'command', 'period': 'game'},
        }
    }

    def evaluate(terms):
        grant = effect(payment='price', regulate=dict(operation='cast', **terms))
        issuer = dict(STATIC, conditions=[TIMING], payments=[payment], effects=[grant])
        return compile_card(packet(issuer), [TEXT], source_card, 0)

    active = evaluate(clause)
    assert not active.gaps and active.abilities
    failure = evaluate(discount)
    assert not failure.abilities
    (diagnostic,) = failure.diagnostics
    assert diagnostic.pointer == '/abilities/0/effects/0/regulate/disposition/kind'
    assert 'allow-origin' in diagnostic.expected and 'generic-price-reduction' in diagnostic.observed
    assert evaluate(clause).abilities == active.abilities
