"""Explicit self-copy links reuse the creator, its trigger and the named token."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.token_derivation import copy_listeners

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical token links')


def horde(*, original='self', success='child', token='child', template='self', linked=True, **changes):
    source = card(
        'Homunculus Horde',
        'Creature — Homunculus',
        "Whenever you draw your second card each turn, create a token that's a copy of this creature.",
        mana_cost='{3}{U}',
        power='2',
        toughness='2',
        colors=['U'],
        keywords=[],
    )
    source['cmc'] = 4
    make = effect(
        MAKE, subject=ref(template), rule='copy', definition=None, result_id='child', quantity=1, optional=False
    )
    link = effect(
        event='creature-copied',
        original=ref(original),
        copy=ref(token),
        optional=False,
        requires=[{'succeeded': success}],
    )
    action = dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        triggers=[trigger('draw-a-card', subject='player', ordinal=2)],
        participants=[],
        effects=[make | changes] + ([link] if linked else []),
    )
    return deck((source, packet(action)))


def test_second_draw_copy_keeps_its_own_trigger():
    g = horde()
    assert not g.gaps
    (token,) = g.tokens
    (maker,) = g.select(Selector(0, 'token-created'))
    (link,) = g.select(Selector(0, 'creature-copied'))
    assert token.original == 0 and token.maker == maker.key and token.mana_cost == '{3}{U}'
    assert g.requires(link) == (maker,) and not maker.replacement
    # A projection of the creation is never a separately payable action.
    detached = Observation('creature-copied', {'actor': 'you', 'object': '0', 'source': '0'}, {})
    assert g.replace_pending(link, detached, ()).observed is None
    assert maker.trigger and maker.trigger.ordinal == 2 and maker.trigger.event == 'draw-a-card'
    facts = {'object': 'new', 'actor': 'you', 'token': True, 'source': '0', 'amount': 1}
    draw = Observation('draw-a-card', {'actor': 'you', 'object': 'a', 'ordinal': 2}, {})
    pending = Observation('token-created', facts, {'new': g.card_at_rest(0)}, trigger=draw)
    for wrong in ({'original': 'other'}, {'object': '0'}, {'object_owner': 'opponent'}):
        assert g.replace_pending(maker, replace(pending, facts=facts | wrong), ()).permitted is False
    for cause, verdict in [(replace(draw, facts=draw.facts | {'ordinal': 1}), False), (None, None)]:
        assert g.replace_pending(maker, replace(pending, trigger=cause), ()).permitted is verdict
    wrong_child = dict(g.card_at_rest(0), mana_cost='{5}')
    assert g.replace_pending(maker, replace(pending, objects={'new': wrong_child}), ()).permitted is False
    normalized = dict(g.card_at_rest(0), type_line='Token Creature — Homunculus', power=2)
    assert g.bind_pending(maker, replace(pending, objects={'new': normalized}))[0] is True
    for cmc, expected in [(4.0, True), (5, False), (True, None)]:
        observation = replace(pending, objects={'new': dict(normalized, cmc=cmc)})
        assert g.replace_pending(maker, observation, ()).permitted is expected
    receipt = g.replace_pending(maker, pending, ()).observed
    assert receipt
    view = copy_listeners(g, maker.key, receipt)
    (listener,) = view.select(Selector(0, 'token-created', holder=maker.key))
    assert listener.trigger == maker.trigger and listener.source_id != maker.source_id


@pytest.mark.parametrize(
    'change',
    [
        {'linked': False},
        {'original': 'trigger'},
        {'success': 'other'},
        {'token': 'other'},
        {'template': 'trigger'},
        {'quantity': 2},
        {'optional': True},
    ],
)
def test_missing_or_inconsistent_copy_claim_never_creates_a_holder(change):
    g = horde(**change)
    assert g.gaps and not g.tokens and not g.select(Selector(0, 'creature-copied'))


@pytest.mark.parametrize('stop', ['', '.'])
def test_tapped_self_copy_uses_its_own_population_and_receipt(stop):
    from pipeline.transforms.strategy import participant_assignments as pa
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPIRIT, TOKEN
    from pipeline.transforms.strategy.tests.test_wc_tapped_keyword import COPY_CLAUSE, build, create

    source = card(
        'Scouring Swarm',
        'Creature — Insect',
        "Whenever you sacrifice a land, create a tapped token that's a copy of this creature "
        'if seven or more land cards are in your graveyard. Otherwise, create a tapped 1/1 black '
        'Insect creature token with flying.',
        mana_cost='{1}{B}{G}',
        colors=['B', 'G'],
        power='1',
        toughness='1',
    )
    source['cmc'] = 3
    copy = create('event.count >= 7', COPY_CLAUSE + stop, subject=ref('self'), rule='copy', definition=None)
    copy['result_id'] = 'child'
    link = effect(
        event='creature-copied',
        original=ref('self'),
        copy=ref('child'),
        optional=False,
        conditions=[COPY_CLAUSE + stop],
        requires=[{'succeeded': 'child'}],
    )
    other = create('event.count < 7', 'Otherwise', subject=dict(TOKEN, controller='you'), definition='fixed')
    token = dict(SPIRIT, type_line='Token Creature — Insect', colors=['B'], keywords=['flying'], lines=['flying'])
    graph = build(
        source,
        trigger('permanent-sacrificed', fragment='t:land', origin='battlefield'),
        't:land',
        [copy, link, other],
        token,
    )
    assert not graph.gaps and len(graph.tokens) == 2
    (copied,) = graph.select(Selector(0, 'creature-copied'))
    for made in graph.tokens:
        (edge,) = [a for a in graph.abilities if a.key == made.maker]
        high = made.original == 0
        assert (graph.requires(copied) == (edge,)) is high
        assert made.tapped and made.quantity == 1
        sacrifice = Observation(
            'permanent-sacrificed',
            {'object': 'land', 'actor': 'you', 'origin': 'battlefield', 'object_controller': 'a'},
            {'land': {'type_line': 'Land'}},
            action=edge.source_id,
        )
        for size, complete, wanted in [(6, True, not high), (7, True, high), (7, False, None)]:
            rows = tuple(
                pa.Member(
                    str(i + 1), 'object', owner='a', zone='graveyard', token=False, resolution={'type_line': 'Land'}
                )
                for i in range(size)
            )
            proof = pa.ParticipantEvidence(edge, {'cards': rows}, {'cards': pa.CandidatePool(rows, complete)}, 'a')
            pending = Observation(
                'token-created',
                {
                    'object': 'child',
                    'actor': 'you',
                    'object_controller': 'a',
                    'token': True,
                    'amount': 1,
                    'tapped': True,
                },
                {},
                trigger=sacrifice,
                participants=proof,
            )
            assert graph.replace_pending(edge, pending, ()).permitted is wanted
            if complete:
                wrong = replace(pending, facts=pending.facts | {'tapped': False})
                assert graph.replace_pending(edge, wrong, ()).permitted is False
