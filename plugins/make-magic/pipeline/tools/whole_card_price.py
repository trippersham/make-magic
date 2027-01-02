"""Check a counter payment and its independent tap payment on one compiled graph."""

from collections.abc import Sequence

from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.graph_observation import CompiledGraph, Selector


def _one(edges: Sequence[Ability], role: str) -> Ability:
    """Never pick an arbitrary sibling when the requested role is ambiguous."""
    if not __debug__:
        raise RuntimeError('Price checks require Python assertions')
    assert len(edges) == 1, f'Expected one {role}, found {len(edges)}'
    return edges[0]


def _payment(graph: CompiledGraph, source: int, event: str) -> Ability:
    query = Selector(source, event, subject='self')
    return _one([p for p in graph.payment_components if query.matches(p)], event)


def check_tap_price(graph: CompiledGraph, *, source: int, modifiers: Sequence[Ability]) -> None:
    """The tap and its mana result must survive even if the other activation loses its price."""
    tap = _payment(graph, source, 'became-tapped')
    mana = _one(graph.select(Selector(source, 'mana-produced')), 'mana-produced')
    assert mana.is_mana_ability and tap.payment_id and tap.payment_id == mana.payment_id
    facts = {'object': tap.object_id, 'actor': 'you'}
    objects = {tap.object_id: graph.cards[source]}
    ready = dict(facts, tapped=False, object_controller='you', origin='battlefield')
    price = Observation('became-tapped', ready, objects, producer_key=tap.key)
    add = Observation('mana-produced', facts, objects)
    paid = graph.replace_pending(tap, price, modifiers)
    produced = graph.replace_pending(mana, add, modifiers, payments=[price])
    for result in (paid, produced):
        assert result.permitted is True and result.status == 'unchanged' and not result.applied
        assert result.observed and result.observed.completed


def check_activation_price(graph: CompiledGraph, *, source: int, reduction: int, prohibition: int) -> None:
    """Check a one-counter cost under reduction and prohibition in both orders.

    A legal payment can leave no placement receipt. A prohibition on the original
    payment takes precedence even if a reduction would leave zero counters.
    """
    counter = _payment(graph, source, 'counter-placed')
    untap = _one(graph.select(Selector(source, 'untap')), 'untap')
    assert counter.payment_id and counter.payment_id == untap.payment_id, 'Untap requires the counter payment'
    assert counter.payment_id != _payment(graph, source, 'became-tapped').payment_id

    def modifier(position: int, subject: str, role: str) -> Ability:
        query = Selector(position, 'counter-placed', subject=subject)
        return _one([m for m in graph.modifiers if m.replacement and query.matches(m, m.replacement.pending)], role)

    subtract = modifier(reduction, 'any', 'reduction')
    ban = modifier(prohibition, 'any', 'object prohibition')
    player = modifier(prohibition, 'player', 'player prohibition')
    facts = {'object': counter.object_id, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    price = Observation('counter-placed', facts, {counter.object_id: graph.cards[source]}, producer_key=counter.key)
    move = Observation('untap', facts, price.objects)
    for rules in ((), (subtract,), (ban,), (ban, subtract), (subtract, ban), (player, subtract), (subtract,)):
        check_tap_price(graph, source=source, modifiers=rules)
        paid = graph.replace_pending(counter, price, rules)
        result = graph.replace_pending(untap, move, rules, payments=[price])
        if ban in rules:
            for outcome in (paid, result):
                assert outcome.permitted is False and outcome.status == 'prohibited', 'Expected prohibition'
                assert outcome.observed is None and outcome.applied == (ban.key,), 'Prohibition must apply first'
            continue
        if subtract in rules:
            assert paid.permitted is True and paid.status == 'modified', 'Expected a legal reduction'
            assert paid.applied == (subtract.key,) and paid.observed is None
        else:
            assert paid.permitted is True and paid.status == 'unchanged' and not paid.applied
            assert paid.observed and paid.observed.completed
            receipt = paid.observed.facts
            assert receipt.get('amount') == 1 and receipt.get('counter_kind') == '-1/-1'
        assert result.permitted is True and result.observed and result.observed.completed
