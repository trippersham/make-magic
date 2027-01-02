"""Carry a single paid exile into the shared casting allocation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_foundry as linked
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_exile_allocation import allocate
from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import foundry

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


@pytest.fixture
def graph():
    variable = card('Disorder in the Court', 'Instant', mana_cost='{X}{W}{U}') | {'cmc': 2}
    text = 'As an additional cost to cast this spell, sacrifice a land.\nDraw a card.'
    study = card('Study', 'Sorcery', text, mana_cost='{2}{G}') | {'cmc': 3}
    cost = dict(BASE, events=[sacrifice(fragment='t:land')])
    fee = {'id': 'fee', 'line': 1, 'cost': cost, 'optional': False, 'sacrifice_guards': []}
    spell = dict(SPELL, line=2, additional=fee, effects=[dict(DRAW, payment='fee')])
    instant = card('Arcane Denial', 'Instant', mana_cost='{1}{U}') | {'cmc': 2}
    view = deck(foundry(), (variable, packet()), (study, declaration(spell)), (instant, packet()))
    assert not view.gaps
    return view


def offer(
    graph,
    pos,
    *,
    actor: str | None = 'a',
    paid: bool | None = True,
    activated: bool | None = True,
    origin='holder',
    face=None,
):
    store, release = graph.provisions
    source = linked.ProductionIdentity('holder', 'tap', 'blue', 0)
    key = str(pos)
    payment = linked.CastPayment(replace(source, holder=origin), key, 'b', paid, 'casting', 'payment')
    move = linked.ResolutionMove(key, 'b', 'b', 'stack', 'graveyard', True, 'resolution', True, True, 'link')
    member = Member(key, 'spell', pos, controller='b', zone='stack', resolution=face or graph.cards[pos])
    record = linked.payment_resolution(store, source=source, payment=payment, move=move, spell=member, actor='b')
    exile = linked.LinkedExile(key, 'holder', 'stored', 'link', 'exile')
    return linked.cast_offer(
        release,
        record,
        exile,
        holder='holder',
        occurrence='link',
        activated=activated,
        resolving=True,
        graph=graph,
        activator=actor,
    )


def test_release_binds_the_new_activator_and_exact_exile_not_the_first_caster(graph):
    selected = offer(graph, 3)
    assert selected.activation_cost.mana == '{3}{U}{U}' and selected.activation_cost.tap
    assert allocate(graph, selected, position=3).permitted is True
    assert allocate(graph, selected, ('C', 'U'), position=3).paid is False
    assert allocate(graph, None, ('C', 'U'), position=3).paid is True
    assert allocate(graph, selected, position=3, actor='b').permitted is False
    assert allocate(graph, selected, position=3, origin='hand').permitted is False
    assert allocate(graph, selected, position=1).permitted is False
    assert allocate(replace(graph), selected, position=3).permitted is False
    for bad in (
        replace(selected),
        offer(graph, 3, paid=False),
        offer(graph, 3, origin='land'),
        offer(graph, 3, face=graph.cards[1]),
    ):
        assert allocate(graph, bad, position=3).paid is False
    for unknown in (offer(graph, 3, actor=None), offer(graph, 3, activated=None), offer(graph, 3, paid=None)):
        assert allocate(graph, unknown, position=3).paid is None
    assert allocate(graph, selected, position=3).permitted is True


def test_locked_zero_cost_keeps_x_and_mandatory_nonmana_costs(graph):
    free = offer(graph, 1)
    assert allocate(graph, free, x=0).paid is True
    assert allocate(graph, free, x=1).paid is False
    assert allocate(graph, free, announce=False).paid is None
    selected = offer(graph, 2)
    (fee,) = (p for p in graph.payment_components if p.position == 2)
    facts = {
        'actor': 'you',
        'object': 'land',
        'object_controller': 'you',
        'origin': 'battlefield',
        'cast_id': 'first',
        'caster': 'a',
    }
    land = Observation('permanent-sacrificed', facts, {'land': {'type_line': 'Land'}}, producer_key=fee.key)
    assert allocate(graph, selected, position=2).paid is False
    assert allocate(graph, selected, position=2, extras=(land,)).paid is True
    assert allocate(graph, selected, position=2, extras=(land,), increase=1).paid is False
