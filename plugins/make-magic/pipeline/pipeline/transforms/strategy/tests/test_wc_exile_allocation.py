"""An immediate exile offer supplies exactly one base price per chosen spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_exile import CastOffer, CastRequest, offers
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_exile import permission
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_modify_x import native
from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, route = permission(immediate=True)
    whir = card('Whir of Invention', 'Instant', mana_cost='{X}{U}{U}{U}') | {'cmc': 3}
    text = 'As an additional cost to cast this spell, sacrifice a land.\nDraw a card.'
    study = card('Study', 'Sorcery', text, mana_cost='{2}{G}')
    cost = dict(BASE, events=[sacrifice(fragment='t:land')])
    fee = {'id': 'fee', 'line': 1, 'cost': cost, 'optional': False, 'sacrifice_guards': []}
    spell = dict(SPELL, line=2, additional=fee, effects=[dict(DRAW, payment='fee')])
    graph = deck((source, declaration(route)), (whir, packet()), (study, declaration(spell)))
    assert not graph.gaps and not graph.incomplete
    return graph


def offer(graph, position=1, *, resolving: bool | None = True, empty=False, **changes):
    (grant,) = graph.provisions
    (move,) = (e for e in graph.abilities if e.output and e.output.event == 'card-exiled')
    face = graph.cards[position]
    member = Member(
        str(position),
        'object',
        position=position,
        owner='a',
        zone='library',
        token=False,
        facts={'library_rank': 1},
        resolution=face,
    )
    request = replace(CastRequest(str(position), move, 'a', 'exile', face), **changes)
    return offers(
        graph, grant, (member,), () if empty else (request,), actor='a', during_resolution=resolving, same_turn=True
    )


def allocate(
    graph, selected, units=(), *, position=1, x: int | None = 0, announce=True, actor='a', origin='exile', **kwargs
):
    action = cast(subject=str(position), origin=origin, actor=actor, mana_value=None, permanent_spell=False)
    total = CastPaymentTotal('first', action.subject, actor, len(units))
    choice = None
    if position == 1 and announce:
        choice = action_values(graph, native(graph, position), identity='first', actor=actor, chosen_x=x, payment=total)
    event = Observation(
        'spell-cast',
        {'object': action.subject, 'actor': 'you', 'caster': actor, 'cast_id': 'first'},
        {},
        announcement=choice,
        cast_payment=total,
    )
    return assess(graph, action, (), event, units, timing=True, via=selected, **kwargs)


def test_only_the_bound_exile_offer_waives_the_printed_symbols(graph):
    selected = offer(graph)
    assert selected.possible is True
    printed = ('U',) * 3
    for x, expected in ((0, True), (2, False), (None, None), (0, True)):
        result = allocate(graph, selected, x=x)
        assert result.paid is result.permitted is expected
    assert allocate(graph, selected, announce=False).paid is None
    assert allocate(graph, selected).price == '{0}'
    assert allocate(graph, selected, printed).paid is False
    ordinary = allocate(graph, None, printed)
    assert (ordinary.price, ordinary.paid, ordinary.route) == ('{U}{U}{U}', True, False)
    assert allocate(graph, None, printed, origin='hand').permitted is True


def test_no_transfer_to_another_subject_window_or_graph(graph):
    selected = offer(graph)
    assert allocate(graph, selected, actor='b').permitted is False
    assert allocate(graph, selected, origin='hand').permitted is False
    uncertain = allocate(graph, offer(graph, resolving=None))
    assert uncertain.paid is uncertain.route is uncertain.permitted is None
    expired = offer(graph, resolving=False)
    for invalid in (
        expired,
        replace(expired, possible=True),
        CastOffer(True, True),
        offer(graph, empty=True),
        offer(graph, 2),
        offer(graph, identity='fresh'),
        offer(graph, zone='hand'),
        offer(graph, spell=graph.cards[1] | {'mana_cost': '{0}'}),
        offer(replace(graph)),
    ):
        assert allocate(graph, invalid).permitted is False
    assert allocate(graph, selected).permitted is True


def test_additional_event_and_net_increase_survive_waiver(graph):
    selected = offer(graph, 2)
    (fee,) = graph.payment_components
    facts = {
        'actor': 'you',
        'object': 'land',
        'object_controller': 'you',
        'origin': 'battlefield',
        'cast_id': 'first',
        'caster': 'a',
    }
    payment = Observation('permanent-sacrificed', facts, {'land': {'type_line': 'Land'}}, producer_key=fee.key)
    assert allocate(graph, selected, position=2).paid is False
    foreign = replace(payment, facts=facts | {'cast_id': 'second'})
    assert allocate(graph, selected, position=2, extras=(foreign,)).paid is False
    assert allocate(graph, selected, position=2, extras=(payment,)).permitted is True
    for units, expected in ((('C',), True), ((), False), (('C',), True)):
        result = allocate(graph, selected, units, position=2, extras=(payment,), increase=2, reduction=1)
        assert result.price == '{1}' and result.permitted is expected
