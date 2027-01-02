"""Bind placement kinds and expose player resources on the same direct Ability."""

from pipeline.transforms.strategy import counter_evidence
from pipeline.transforms.strategy.ability_events import PlacementResult, PlayerResult
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import PERMANENT, compile_fragment

# All these Events check placement guards. Only resource Events imply a placement in reverse (ADR 0025).
_RESOURCES = frozenset({'rad', 'experience', 'energy'})
PLAYER_COUNTERS = _RESOURCES | {'poisoned'}


def declared_counter_kind(ability: Ability) -> str | None:
    """Read the declared result only. A guard can restrict a kind but cannot supply it."""
    out = ability.output
    if not out or (out.event != 'counter-placed' and out.event not in _RESOURCES):
        return None
    result = ability.printed_result
    if isinstance(result, PlacementResult) and result.event == out.event == 'counter-placed':
        return result.counter_kind
    if isinstance(result, PlayerResult) and out.subject == 'player' and result.event == out.event in _RESOURCES:
        return out.event
    return None


def placement_alias(ability: Ability) -> Endpoint | None:
    """Keep the same recipient and guards. A secondary port cannot prove an earlier selection."""
    out = ability.output
    if not out or out.subject != 'player' or ability.from_results or ability.unresolved_actor:
        return None
    kind = ability.counter_kind
    # Like Toxic and Infect, report poison for a known player side. No total or loss follows (ADR 0024).
    if kind == 'poison' and out.actor != 'either' and declared_counter_kind(ability) == kind:
        return out.model_copy(update={'event': 'poisoned'})
    if kind not in _RESOURCES or out.event not in ('counter-placed', kind):
        return None
    event = kind if out.event == 'counter-placed' else 'counter-placed'
    return out.model_copy(update={'event': event})


def proliferation(use: Observation) -> tuple[bool | None, tuple[Observation, ...]]:
    """Check the declared choices at resolution and project only witnessed kinds.

    Proliferating with no choices is legal. A permanent need not be targetable,
    and neither selection nor stock is inherited from the triggering occurrence.
    A player and permanent can be checked together when their stocks are distinct.
    """
    facts = use.facts
    roles = [role for role in ('selected_object', 'player') if role in facts]
    checks: list[bool | None] = []
    if 'count' in facts:
        checks.append(compare_values('eq', facts['count'], len(roles), strict=True))
    children = []
    snapshot = use.objects if use.resolution is None else use.resolution
    for role in roles:
        identity = facts[role]
        if not isinstance(identity, str) or not identity.strip():
            checks.append(None)
            continue
        player = role == 'player'
        card = {} if player else snapshot.get(identity, {})
        if not player:
            checks.append(compile_fragment(PERMANENT)(card))
            if 'zone' in card:
                checks.append(compare_values('eq', card['zone'], 'battlefield'))
            if 'controller' in card and 'selected_controller' in facts:
                checks.append(compare_values('eq', card['controller'], facts['selected_controller']))

        # Named counters distinguish the two recipients. Unqualified counts
        # belong to a single choice and cannot prove stock on a second one.
        balances = {}
        stock: list[bool | None] = []
        for evidence in (facts, card):
            for label in ('poison', 'rad') if player else ('charge',):
                key = f'{label}_counters'
                if key in evidence:
                    if label in balances:
                        checks.append(compare_values('eq', balances[label], evidence[key], strict=True))
                    balances[label] = evidence[key]
            if evidence is facts and len(roles) > 1:
                continue
            for field in ('has_counter', 'has_counters'):
                if field in evidence:
                    checks.append(compare_values('eq', evidence[field], True, strict=True))
            kind = evidence.get('counter_kind')
            for field in ('counters', 'counter_count'):
                if field not in evidence:
                    continue
                n = evidence[field]
                if isinstance(kind, str) and kind.strip():
                    if kind in balances:
                        checks.append(compare_values('eq', balances[kind], n, strict=True))
                    balances[kind] = n
                else:
                    stock.append(compare_values('gt', n, 0, strict=True))
        stock.extend(compare_values('gt', n, 0, strict=True) for n in balances.values())
        if stock:
            checks.append(disjunction(stock))
        elif len(roles) > 1 or not any(k in facts for k in ('has_counter', 'has_counters')):
            checks.append(None)
        if not use.completed:
            continue
        actor = identity if player else facts.get('selected_controller', card.get('controller'))
        recipient = {} if player else {'object_controller': actor, 'origin': 'battlefield'}
        children.extend(
            Observation(
                'counter-placed',
                dict(
                    recipient,
                    object=identity,
                    source=facts.get('source'),
                    actor=actor,
                    placer=facts.get('actor'),
                    counter_kind=label,
                    amount=1,
                ),
                use.objects,
                use.resolution,
                cause=use.cause,
                trigger=use,
                producer_key=use.producer_key,
            )
            for label, n in balances.items()
            if compare_values('gt', n, 0, strict=True) is True
        )
    eligible = conjunction(checks)
    return eligible, tuple(children) if eligible is True else ()


def can_spend(removal: Observation, *, amount: int | None = None) -> bool | None:
    """Check one exact debit against a supplied balance on the same counter.

    The caller binds the holder and counter kind. An ordinary removal
    effect can do as much as possible and is not an exact payment.
    """
    if removal.event != 'counter-removed':
        return False
    facts = removal.facts
    kind = facts.get('counter_kind')
    if not isinstance(kind, str) or not kind.strip():
        return None
    needed = amount if amount is not None else facts.get('amount')
    holder = facts.get('object')
    state = removal.objects.get(holder, {}) if isinstance(holder, str) else {}
    if 'counters' in state:
        balance = counter_evidence.balance(removal.objects, holder, kind, facts=facts)
    else:
        balance = facts.get('counter_count')
    if type(balance) is not int or type(needed) is not int:
        return None
    return conjunction((compare_values('gt', needed, 0), compare_values('gte', balance, needed)))
