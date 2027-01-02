"""Bind one kind of counter to a bearer in the caller's evidence window."""

from collections.abc import Mapping
from typing import Literal, get_args

# This is the supported literal domain for holder reads. Other printed kinds
# can still be placed or removed in fixed amounts without a balance query.
CounterKind = Literal[
    '+1/+1',
    '-1/-1',
    'charge',
    'defense',
    'energy',
    'experience',
    'fire',
    'landmark',
    'lore',
    'loyalty',
    'luck',
    'oil',
    'poison',
    'rad',
    'shield',
    'time',
]
COUNTER_KEYS = {f'holder.counters["{kind}"]': kind for kind in get_args(CounterKind)}


# Event recipient facts remain distinct from the balance of a resolving holder.
HOLDER_ALIASES = frozenset(
    {
        'event.counter_count',
        'event.counter_kind',
        'event.counters',
        'event.luck_counter',
        'event.has_counter',
        'event.has_counters',
    }
)


def balance(
    snapshot: Mapping[str, dict] | None,
    holder: object,
    kind: str,
    *,
    facts: Mapping[str, object] | None = None,
) -> int | None:
    """Return the exact balance for this occurrence, including an explicit zero.

    Only the selected snapshot supplies stock. Inline or archived assertions
    about this same bearer can contradict it but cannot fill a missing key.
    A placement's amount and a payment's price say nothing about stock.
    """
    if snapshot is None or not isinstance(holder, str) or not holder.strip() or not kind.strip():
        return None
    state = snapshot.get(holder)
    if not isinstance(state, Mapping):
        return None
    stock = state.get('counters')
    if not isinstance(stock, Mapping):
        return None
    total = stock.get(kind)
    if type(total) is not int or total < 0:
        return None
    if state.get('holder', holder) != holder:
        return None
    for field in ('stack_identity', 'activation_id', 'cast_id'):
        if field in state:
            use = state[field]
            if not isinstance(use, str) or not use.strip() or not facts or facts.get(field) != use:
                return None
    inline = facts if facts and facts.get('object') == holder else {}
    for evidence in (state, inline):
        other = evidence.get('counters')
        asserted = [evidence.get(f'{kind}_counters', total)]
        if isinstance(other, Mapping):
            asserted.append(other.get(kind, total))
        if evidence.get('counter_kind') == kind:
            asserted.append(evidence.get('counter_count', total))
            if 'counters' in evidence and not isinstance(other, Mapping):
                asserted.append(other)
        if any(type(n) is not int or n != total for n in asserted):
            return None
    return total
