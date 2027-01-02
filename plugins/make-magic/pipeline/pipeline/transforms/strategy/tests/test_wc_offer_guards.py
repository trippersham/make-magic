"""A conditional result cannot spend a broader price than the one printed."""

import os
import subprocess
import sys
from typing import Any

from pipeline.transforms.strategy.conditional_edges import CompiledGraph
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet
from pipeline.transforms.strategy.tests.test_contingent_payments import GAIN
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_contract import CHOSEN, OTHER, SAC, accept, activate, sacrifice

type Row = dict[str, Any]

CHARGE = 'a creature of the chosen type'


def offer(route: str, noun: str, *guards: Row, count: int | None = 1, fragment: str = 't:creature') -> CompiledGraph:
    """Hold the result constant while changing the payment owner or its evidence."""
    price = dict(BASE, events=[sacrifice(*guards, quantity=count, fragment=fragment)])
    if route == 'activated':
        holder = card('Engine', 'Artifact', f'Sacrifice {noun}: Draw a card.')
        return deck((holder, accept(activate(price))))
    extra = route != 'contingent'
    optional = route != 'required'
    if extra:
        choice = 'you may ' if optional else ''
        draw = 'If you paid the additional cost, draw a card.' if optional else 'Draw a card.'
        text = f'As an additional cost to cast this spell, {choice}sacrifice {noun}.\n{draw}'
    else:
        text = f'You may sacrifice {noun}. If you do, draw a card.'
    source = card('Offering', 'Instant', text, mana_cost='{G}')
    fee = {'id': 'fee', 'line': 1, 'cost': price, 'optional': optional}
    spell = dict(
        ACTION,
        kind='spell',
        participants=[],
        line=2 if extra else 1,
        additional=fee if extra else None,
        payments=[] if extra else [fee],
        effects=[effect(DRAW, payment='fee' if optional else None)],
    )
    return deck((source, packet(spell)))


def check_chosen_type_requires_the_selected_permanent_predicate(route: str) -> None:
    for guards in [(), (OTHER,), (dict(CHOSEN, condition='!event.chosen_type'),)]:
        rejected = offer(route, CHARGE, *guards)
        assert rejected.gaps and not rejected.payment_components and not rejected.select(Selector(0, 'draw-a-card'))
    graph = offer(route, CHARGE, CHOSEN)
    assert not graph.gaps
    (paid,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert paid.payment_id and draw.payment_id == paid.payment_id
    assert paid.output and draw.output and not draw.output.guards
    if route in ('contingent', 'activated'):
        assert not paid.casting
    else:
        assert paid.casting and paid.casting.kind == ('optional' if route == 'optional' else 'additional')
    for facts, expected in [({}, None), ({'chosen_type': False}, False), ({'chosen_type': True}, True)]:
        event = Observation(SAC, {'actor': 'you', 'object': 'a', **facts}, {'a': {'type_line': 'Creature'}})
        assert event.check(paid.output, holder=None, producer=True) is expected
        if route == 'required':
            proposal = Observation(
                SAC,
                dict(event.facts, object_controller='you', origin='battlefield', cast_id='first', caster='a'),
                event.objects,
                producer_key=paid.key,
            )
            assert check(graph, 'G', spent=1, origin='hand', extras=[proposal]).permitted is expected


def check_other_excludes_the_source_from_every_slot(route: str, count: int, authored: bool) -> None:
    noun = 'another creature' if count == 1 else 'two other creatures'
    guards = [OTHER] if authored else []
    if authored and count == 2:
        guards.append(dict(OTHER, slot='second', fragment='t:creature', condition='event.second != event.source'))
    graph = offer(route, noun, *guards, count=count)
    assert not graph.gaps
    (paid,) = graph.payment_components
    assert paid.output and paid.quantity == count
    objects = {k: {'type_line': 'Creature'} for k in ('a', 'b', 's')}
    objects['land'] = {'type_line': 'Land'}

    def allowed(first: str, second: str, controller: str = 'you') -> bool | None:
        facts = {'actor': 'you', 'source': 's', 'object': first}
        if count == 2:
            facts.update(second=second, second_controller=controller)
        assert paid.output
        return Observation(SAC, facts, objects).check(paid.output, holder=None, producer=True)

    assert allowed('a', 'b') is True
    assert allowed('s', 'b') is False
    if count == 2:
        assert allowed('a', 's') is False
        assert allowed('a', 'a') is False
        assert allowed('a', 'land') is False
        assert allowed('a', 'b', 'opponent') is False


def check_unsupported_groups(route: str) -> None:
    """A scalar fact cannot prove a restriction for both objects or rescue a wrong price."""
    for graph in (
        offer(route, 'two creatures of the chosen type', CHOSEN, count=2),
        offer(route, 'two creatures of the chosen type', CHOSEN, count=None),
        offer(route, '2 creatures of the chosen type', CHOSEN, count=None),
        offer(route, 'two creatures', count=None),
        offer(route, '2 creatures', count=None),
        offer(route, CHARGE, CHOSEN, fragment='t:land'),
        offer(route, CHARGE, CHOSEN, count=2),
        offer(route, 'a creature token', CHOSEN),
    ):
        assert graph.gaps and not graph.payment_components and not graph.select(Selector(0, 'draw-a-card'))
    pair = offer(route, 'two creatures', count=2)
    assert not pair.gaps
    (paid,) = pair.payment_components
    assert paid.output and paid.quantity == 2
    facts = {'actor': 'you', 'source': 's', 'object': 'a', 'second': 's', 'second_controller': 'you'}
    objects = {k: {'type_line': 'Creature'} for k in ('a', 's')}
    assert Observation(SAC, facts, objects).check(paid.output, holder=None, producer=True) is True


def check_mixed_price() -> None:
    """Losing either component withholds the paid benefit and leaves the independent draw."""
    text = 'Draw a card. You may pay {G} and sacrifice a creature of the chosen type. If you do, gain 3 life.'
    source = card('Offering', 'Instant', text)
    alias = dict(CHOSEN, condition='event.has_chosen_type')
    for mana, guards in [('{G}', [CHOSEN]), ('{G}', []), (None, [CHOSEN]), ('{G}', [alias])]:
        price = dict(BASE, mana=mana, events=[sacrifice(*guards)])
        fee = {'id': 'fee', 'line': 1, 'optional': True, 'cost': price}
        spell = dict(
            ACTION,
            kind='spell',
            participants=[],
            additional=None,
            payments=[fee],
            effects=[effect(DRAW), effect(GAIN, payment='fee')],
        )
        graph = deck((source, packet(spell)))
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        assert not draw.payment_id and not draw.cost
        gains = graph.select(Selector(0, 'lifegain'))
        if not mana or not guards:
            assert graph.gaps and not gains and not graph.payment_components
        else:
            assert not graph.gaps
            (paid,) = graph.payment_components
            (gain,) = gains
            assert paid.payment_id and paid.payment_id == gain.payment_id
            assert paid.cost and paid.cost.mana == '{G}'
            assert paid.output and [g.condition for g in paid.output.guards] == ['event.chosen_type']


def test_offer_guards() -> None:
    """Exercise the direct consumer without changing the default interpreter's author."""
    if CANONICAL:
        check_mixed_price()
        for route in ('required', 'optional', 'contingent', 'activated'):
            check_chosen_type_requires_the_selected_permanent_predicate(route)
            check_unsupported_groups(route)
            for count in (1, 2):
                for authored in (False, True):
                    check_other_excludes_the_source_from_every_slot(route, count, authored)
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_offer_guards()
