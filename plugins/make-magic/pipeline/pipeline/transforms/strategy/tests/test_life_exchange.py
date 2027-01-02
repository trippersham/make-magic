"""CR 701.12. Soul Conduit supplies a single exchange and both ordinary life changes."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import card_extraction, provision_exchange
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.benchmark_continuity import participant_uses
from pipeline.transforms.strategy.casting_payments import Unit
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_damage_rules import LIFE, SHIELDS, WITHER, damage
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
CLAUSE = 'Two target players exchange life totals.'
SOURCE = card('Soul Conduit', 'Artifact', '{6}, {T}: ' + CLAUSE)
RULE = {'kind': 'exchange-life', 'clause': CLAUSE, 'players': 'pair'}
PAIR = named(
    'pair',
    targeting=True,
    eligible={'kind': 'player', 'player': 'either', 'guards': []},
    count={'kind': 'exact', 'amount': 2},
)
GAIN, LOSS = 'lifegain', 'life-loss-drain'
SIX: tuple[Unit, ...] = ('C',) * 6
A = Member('a', 'player', resolution={'life': 4})
B = Member('b', 'player', resolution={'life': 13})


def conduit(rule=RULE, slot=PAIR):
    return dict(activate(dict(BASE, mana='{6}', events=[TAP]), effect(operation=rule)), participants=[slot])


def test_typed_player_pair_and_own_citation():
    prompt = card_extraction.ability_prompt(card_extraction.card_input(SOURCE))
    assert 'operation.exchange-life' in prompt
    assert 'Only exchange of control' not in prompt
    graph = deck((SOURCE, accept(conduit())))
    assert not graph.gaps
    (bound,) = graph.provisions
    assert bound.rule.model_dump() == RULE and bound.edge.output is None
    assert list(participant_uses(bound.edge.printed_result)) == [('provision/players', 'pair')]
    assert not any(p.event in (GAIN, LOSS, 'life-total-set') for _, p in graph.supplies)
    for action in (
        conduit(dict(RULE, players='absent')),
        conduit(dict(RULE, clause='Exchange life totals.')),
        conduit(slot=dict(PAIR, count={'kind': 'up-to', 'amount': 2})),
        conduit(slot=named('pair', targeting=True, count=PAIR['count'])),
        conduit(slot=dict(PAIR, targeting=False)),
        conduit(dict(RULE, clause='{T}')),
        conduit(slot=dict(PAIR, eligible=dict(PAIR['eligible'], player='you'))),
    ):
        bad = deck((SOURCE, packet(action)))
        assert bad.gaps and not bad.provisions
    clause = 'exchange life totals with that player.'
    text = "If the difference between your life total and target player's life total is 5 or less, " + clause
    wrong = spell([PAIR], effect(operation=dict(RULE, clause=clause)))
    transfer = deck((card('Psychic Transfer', 'Sorcery', text), packet(wrong)))
    assert transfer.gaps and not transfer.provisions
    duplicate = dict(conduit(), effects=[effect(operation=RULE)] * 2)
    repeated = deck((SOURCE, packet(duplicate)))
    assert repeated.gaps and len(repeated.provisions) == 1


def listener(source, start, reward):
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[start],
        created_by=None,
        missing_trigger=None,
        effects=[reward],
    )
    return source, packet(action)


def modifier(line, clause, match, kind='prohibit', **terms):
    rule = {'kind': 'pending', 'clause': clause, 'match': match, 'disposition': dict(terms, kind=kind)}
    return dict(STATIC, line=line, effects=[effect(replace=rule)])


@pytest.fixture
def graph():
    torment = (
        card('Everlasting Torment', 'Enchantment', '\n'.join((LIFE, SHIELDS, WITHER))),
        packet(
            modifier(1, LIFE, trigger(GAIN, actor='either', subject='player')['match']),
            modifier(2, SHIELDS, dict(damage(), event='damage-prevented')),
            modifier(3, WITHER, damage(), 'as-wither'),
        ),
    )
    # An isolated prohibition tests the opposite direction independently of Torment.
    ban = "Players can't lose life."
    loss = modifier(1, ban, trigger(LOSS, actor='either', subject='player')['match'])
    double = 'If you would gain life, you gain twice that much life instead.'
    boost = modifier(1, double, trigger(GAIN, subject='player')['match'], 'multiply', factor=2)
    growth = effect(event='counter-placed', subject=ref('self'), quantity=1, counter_kind='+1/+1', placer=None)
    cat = card(
        "Ajani's Pridemate", 'Creature — Cat Soldier', 'Whenever you gain life, put a +1/+1 counter on this creature.'
    )
    blood = card('Exquisite Blood', 'Enchantment', 'Whenever an opponent loses life, you gain that much life.')
    graph = deck(
        (SOURCE, packet(conduit())),
        listener(cat, trigger(GAIN, subject='player'), growth),
        listener(
            blood,
            trigger(LOSS, subject='player', actor='opponent'),
            effect(event=GAIN, subject=ref('you'), quantity=None),
        ),
        torment,
        (card('Loss prohibition', 'Enchantment', ban), packet(loss)),
        (card('Boon Reflection', 'Enchantment', double), packet(boost)),
    )
    assert not graph.gaps
    return graph


def exchange(graph, *members, modifiers=(), units: tuple[Unit, ...] | None = SIX, priority='you', fee=None):
    (bound,) = graph.provisions
    (tap,) = graph.payment_components
    facts = {
        'object': '0',
        'origin': 'battlefield',
        'tapped': False,
        'actor': 'you',
        'activation_id': 'first',
        'object_controller': 'you',
    }
    window = RestrictionFacts(bound.edge.source_id, bound.edge.object_id, controller='you', priority=priority)
    price = Observation('became-tapped', facts | (fee or {}), {'0': SOURCE}, producer_key=tap.key)
    return provision_exchange.resolve_life(
        bound,
        graph,
        {'pair': members},
        actor='a',
        stack_identity='first',
        modifiers=modifiers,
        payments=[price],
        units=units,
        window=window,
    )


def hears(graph, outcome):
    (cat,) = graph.select(Selector(1, 'counter-placed'))
    (blood,) = graph.select(Selector(2, GAIN))
    return graph.matches_outcome(cat, outcome), graph.matches_outcome(blood, outcome)


def test_exchange_uses_both_totals_and_one_activation(graph):
    (bound,) = graph.provisions
    for players in ((A, B), (B, A)):
        result = exchange(graph, *players)
        assert result.permitted is True and hears(graph, result) == (True, True)
        assert {(e.event, e.facts['object'], e.facts['amount']) for e in result.consequences} == {
            (GAIN, 'a', 9),
            (LOSS, 'b', 9),
        }
        assert all(
            e.completed
            and e.cause == bound.edge.source_id
            and e.producer_key == bound.edge.key
            and e.facts['activation_id'] == 'first'
            for e in result.consequences
        )
        first, second = result.consequences
        forged = replace(first, facts=dict(first.facts, object='c'))
        for changes in ((first,), (forged, second)):
            assert hears(graph, replace(result, consequences=changes)) == (False, False)
    reverse = exchange(graph, A, replace(B, resolution={'life': 0}))
    assert hears(graph, reverse) == (False, False)
    assert {(e.event, e.facts['object'], e.facts['amount']) for e in reverse.consequences} == {
        (GAIN, 'b', 4),
        (LOSS, 'a', 4),
    }


def test_prohibition_blocks_the_whole_pair_and_only_the_pair(graph):
    gain, shield, wither, loss, boost = graph.modifiers
    for ban in (gain, loss):
        blocked = exchange(graph, A, B, modifiers=[boost, ban])
        assert blocked.permitted is False and blocked.applied == (ban.key,)
        assert not blocked.consequences and hears(graph, blocked) == (False, False)
        assert hears(graph, exchange(graph, A, B, modifiers=[shield, wither])) == (True, True)
    doubled = exchange(graph, A, B, modifiers=[boost])
    assert [(e.event, e.facts['amount']) for e in doubled.consequences] == [(GAIN, 18), (LOSS, 9)]
    assert hears(graph, doubled) == (True, True)
    assert hears(graph, replace(doubled, applied=())) == (False, False)
    equal = exchange(graph, A, replace(B, resolution=A.resolution), modifiers=[gain, loss])
    assert equal.permitted is True and not equal.consequences and hears(graph, equal) == (False, False)


def test_missing_or_wrong_evidence_never_supplies_one_side(graph):
    for peer, expected in (
        (A, False),
        (replace(B, kind='object'), False),
        (replace(B, identity=None), None),
        (replace(B, resolution=None, facts={'life': 13}), None),
        (replace(B, resolution={'life': True}), None),
    ):
        result = exchange(graph, A, peer)
        assert result.permitted is expected and not result.consequences
        assert hears(graph, result) == (expected, expected)
    for fee in ({'object': 'other'}, {'tapped': True}, {'activation_id': 'second'}):
        assert exchange(graph, A, B, fee=fee).permitted is False
    assert exchange(graph, A, B, units=SIX[:-1]).permitted is False
    assert exchange(graph, A, B, units=None).permitted is None
    assert exchange(graph, A, B, priority='opponent').permitted is False
    assert exchange(graph, A).permitted is False
    assert exchange(graph, A, B, fee={'activation_id': None}).permitted is None
    complete = exchange(graph, A, B)
    edge = complete.producer
    assert edge.cost and edge.cost.mana == '{6}' and edge.cost.tap
    discount = replace(edge, cost=edge.cost.model_copy(update={'mana': '{5}'}))
    partial = replace(graph, abilities=tuple(discount if e is edge else e for e in graph.abilities))
    assert exchange(partial, A, B, units=SIX[:-1]).permitted is False
    assert hears(replace(graph, payments=()), complete) == (None, None)
    assert hears(graph, complete) == (True, True)


def test_spell_exchange_survives_an_unsupported_sibling_but_cannot_borrow_an_activation(graph):
    token = (
        'You create an X/X colorless Horror artifact creature token, '
        "where X is the difference between those players' life totals."
    )
    source = card('Profane Transfusion', 'Sorcery', CLAUSE + ' ' + token, mana_cost='{6}{B}{B}{B}')
    action = spell([PAIR], effect(operation=RULE))
    action['effects'].append(effect(unavailable=token))
    other = deck((source, packet(action)))
    assert [gap.lines for gap in other.gaps] == [(1,)]
    (bound,) = other.provisions
    result = provision_exchange.resolve_life(
        bound, other, {'pair': (A, B)}, actor='a', stack_identity='cast', modifiers=[]
    )
    assert result.permitted and len(result.consequences) == 2
    assert all(e.facts['cast_id'] == 'cast' for e in result.consequences)
    for tag in ({'cast_id': 'other'}, {'activation_id': 'cast'}):
        peer = replace(B, resolution={'life': 13, **tag})
        wrong = provision_exchange.resolve_life(
            bound, other, {'pair': (A, peer)}, actor='a', stack_identity='cast', modifiers=[]
        )
        assert wrong.permitted is False and not wrong.consequences
    with pytest.raises(ValueError, match='this graph'):
        hears(graph, result)
    with pytest.raises(ValueError, match='this graph'):
        exchange(graph, A, B, modifiers=[replace(graph.modifiers[0])])


@pytest.mark.parametrize('alias', [{'line': 1}, {'operation': dict(RULE, clause=CLAUSE[:-1])}])
def test_one_exchange_per_printed_instruction(alias):
    action = conduit()
    action['effects'].append(dict(action['effects'][0], **alias))
    graph = deck((SOURCE, accept(action)))
    assert graph.gaps and len(graph.provisions) == 1


@pytest.mark.parametrize('event', [GAIN, LOSS, 'life-total-set'])
def test_exchange_cannot_emit_an_independent_life_change(event):
    action = conduit()
    action['effects'].insert(0, effect(event=event, quantity=1, subject=ref('you')))
    graph = deck((SOURCE, accept(action)))
    assert not graph.select(Selector(0, event))
    assert graph.gaps and len(graph.provisions) == 1


@pytest.mark.parametrize(
    'field, value', [('object', 'b'), ('activation_id', 'first'), ('stack_identity', 'first'), ('source', '0')]
)
def test_life_must_belong_to_this_player_and_action(graph, field, value):
    peer = replace(B, resolution={'life': 13, field: value})
    good = exchange(graph, A, peer)
    assert good.permitted is True and hears(graph, good) == (True, True)
    for wrong in (replace(peer, resolution={'life': 13, field: 'other'}), replace(peer, facts={field: 'other'})):
        denied = exchange(graph, A, wrong)
        assert denied.permitted is False and not denied.consequences
        assert hears(graph, denied) == (False, False)
        assert hears(graph, replace(good, selected={'pair': (A, wrong)})) == (False, False)
