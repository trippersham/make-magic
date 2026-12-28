"""Apply the supplied replacement order to one pending damage occurrence.

CR 120.4 separates changing the hit from its consequences. A prevention
receipt belongs to the ability that prevented that portion, never the damage
dealer. Preserve the attempted hit on the receipt for identity and provenance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy import replacement_rules as rules
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Trigger
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


def prevention_creator(edges: Sequence[Ability], line: int, name: str, entry: Trigger) -> str:
    """Resolve the cited action to one earlier prevention rule on this source."""
    candidates = [
        edge
        for edge in edges
        if edge.line == line
        and edge.declaration
        and edge.declaration.id == name
        and edge.replacement
        and isinstance(rules._disposition(edge), ev.Prevent)
    ]
    if len(candidates) != 1 or entry.same_as:
        raise ValueError('A prevention trigger needs its own admitted prevention action')
    return candidates[0].branch


def recipient(pending: Observation) -> bool | None:
    """Players and card objects cannot share a damage identity."""
    facts = pending.facts
    obj = facts.get('object')
    victim = facts.get('victim_type')
    if not isinstance(obj, str) or not obj.strip() or obj == 'player' or victim is None:
        return None
    if victim == 'player':
        if obj in pending.objects or obj in (facts.get('dealer'), facts.get('source')):
            return False
        if obj in ('you', 'opponent'):
            return compare_values('eq', obj, facts.get('actor'))
        return True
    if obj in ('you', 'opponent') or victim not in ('creature', 'planeswalker', 'battle'):
        return False
    checks = []
    if facts.get('object_controller') is not None:
        checks.append(compare_values('eq', facts.get('actor'), facts['object_controller']))
    if obj == facts.get('dealer') and facts.get('dealer_controller') is not None:
        checks.append(compare_values('eq', facts.get('actor'), facts['dealer_controller']))
    return conjunction(checks)


def selections(graph: CompiledGraph, producer: Ability, pending: Observation) -> bool | None:
    """Join the two compiled roles on a shared selector, preserving alternatives."""
    roles = graph.dependency_roles(producer)
    dealers, recipients = roles.get('dealer'), roles.get('recipient')
    if (dealers and not any(dealers)) or (recipients and not any(recipients)):
        return None
    if not dealers or not recipients:
        return True
    facts = pending.facts
    return disjunction(
        None
        if dealer is None or target is None
        else dealer.key != target.key or compare_values('eq', facts.get('dealer'), facts.get('object'))
        for dealer in dealers
        for target in recipients
    )


def qualify(pending: Observation) -> bool | None:
    """Require actual participants, without using the causing action as the dealer."""
    if pending.completed or pending.event not in ('damage-dealt', 'combat-damage-dealt'):
        return False
    facts = pending.facts
    amount = facts.get('amount')
    victim = facts.get('victim_type')
    combat = facts.get('combat')
    checks: list[bool | None] = [
        None if amount is None else type(amount) is int and compare_values('gt', amount, 0),
        recipient(pending),
        None if combat is None else type(combat) is bool and (pending.event == 'damage-dealt' or combat),
    ]
    dealer = facts.get('dealer')
    if not isinstance(dealer, str) or not dealer.strip() or dealer == 'player':
        checks.append(None)
    if 'quantity' in facts:
        n = facts['quantity']
        checks.append(None if n is None else type(n) is int and compare_values('eq', n, amount, strict=True))
    for role in ('actor', 'dealer_controller'):
        side = facts.get(role)
        checks.append(None if side in (None, 'either') else side in ('you', 'opponent'))
    if victim in ('creature', 'planeswalker', 'battle'):
        obj = facts.get('object')
        card = pending.objects.get(obj, {}) if isinstance(obj, str) else {}
        checks.append(compile_fragment('t:' + victim)(card))
    for field in ('wither', 'infect', 'lifelink', 'preventable'):
        if field in facts:
            checks.append(None if facts[field] is None else type(facts[field]) is bool)
    return conjunction(checks)


def _amount(hit: Observation, n: int) -> Observation:
    """Keep equivalent amount fields in step without changing an earlier receipt."""
    facts = dict(hit.facts, amount=n)
    if 'quantity' in facts:
        facts['quantity'] = n
    return replace(hit, facts=facts)


def _view(hit: Observation, event: str) -> Observation:
    """A combat hit also qualifies for general damage rules, once per rule."""
    if hit.event == 'damage-dealt' and event == 'combat-damage-dealt' and hit.facts.get('combat') is True:
        return replace(hit, event=event)
    if event == 'damage-dealt' and hit.event == 'combat-damage-dealt':
        return replace(hit, event=event)
    return hit


def _child(hit: Observation, event: str, cause: Ability | None, **facts: object) -> Observation:
    """Bind a distinct consequence to the actual supplier in this proposal."""
    return Observation(
        event,
        {'source': cause.object_id if cause else hit.facts.get('source'), **facts},
        hit.objects,
        hit.resolution,
        cause=cause.source_id if cause else hit.cause,
        trigger=hit,
        producer_key=cause.key if cause else hit.producer_key,
    )


def _placement(hit: Observation, cause: Ability | None, kind: str, placer: str) -> Observation:
    facts = hit.facts
    return _child(
        hit,
        'counter-placed',
        cause,
        object=facts['object'],
        actor=facts['actor'],
        object_controller=facts.get('object_controller'),
        token=facts.get('token'),
        counter_kind=kind,
        amount=facts['amount'],
        origin='battlefield',
        placer=placer,
    )


def _surviving(hit: Observation, producer: Ability | None, as_wither: bool) -> tuple[Observation, list[Observation]]:
    """Derive each supported CR 120.3 consequence once, even with overlapping properties."""
    facts = hit.facts
    victim = facts['victim_type']
    amount = facts['amount']
    dealer_side = facts['dealer_controller']
    conversion = as_wither or facts.get('wither') or facts.get('infect')
    if victim == 'creature':
        facts = dict(facts, marked=0 if conversion else amount)
    dealt = replace(hit, facts=facts, completed=True, pending_damage=False)
    outputs = []
    if victim == 'creature' and conversion:
        outputs.append(_placement(dealt, producer, '-1/-1', dealer_side))
    elif victim == 'player':
        if facts.get('infect'):
            outputs.append(
                _child(
                    dealt,
                    'counter-placed',
                    producer,
                    object=facts['object'],
                    actor=facts['actor'],
                    counter_kind='poison',
                    amount=amount,
                    placer=dealer_side,
                )
            )
        else:
            outputs.append(
                _child(dealt, 'life-loss-drain', producer, object=facts['object'], actor=facts['actor'], amount=amount)
            )
    if facts.get('lifelink'):
        outputs.append(_child(dealt, 'lifegain', producer, object=dealer_side, actor=dealer_side, amount=amount))
    return dealt, outputs


def resolve_damage(
    graph: CompiledGraph, producer: Ability | None, pending: Observation, modifiers: Sequence[Ability]
) -> rules.ReplacementOutcome:
    """Use explicit candidate rules, never deck presence or a guessed order."""
    if producer is None:
        if any(not any(m is candidate for candidate in graph.modifiers) for m in modifiers):
            raise ValueError('Each modifier must belong to this graph')
        pending = replace(pending, pending_damage=True)
        valid = qualify(pending)
        if valid is False or pending.producer_key or len({m.key for m in modifiers}) != len(modifiers):
            return rules.ReplacementOutcome(None, pending, None, False, (), 'rejected')
        if valid is None:
            return rules.ReplacementOutcome(None, pending, None, None, (), 'unknown')
    player = pending.facts['victim_type'] == 'player'
    permitted, blocked = rules._prohibition(modifiers, pending, producer)
    if permitted is not True:
        return rules.ReplacementOutcome(
            producer, pending, None, permitted, blocked, 'prohibited' if blocked else 'unknown'
        )

    # CR 615.12. Unpreventable damage can still be displaced or modified.
    # Checking the would-be prevention supplies no prevention receipt.
    eligible, restrictions = rules._prohibition(modifiers, replace(pending, event='damage-prevented'), None)
    preventable = conjunction((eligible, pending.facts.get('preventable', True)))
    applied: list[AbilityKey] = list(restrictions)
    results: list[Observation] = []
    prevented = 0
    hit = pending
    as_wither = False
    substituted = False
    unknown = False

    def emit(child: Observation) -> None:
        """A forbidden placement never restores displaced damage or marking."""
        nonlocal unknown
        outcome = rules.apply_pending(None, child, modifiers)
        applied.extend(outcome.applied)
        if outcome.status == 'unknown':
            unknown = True
        if outcome.observed:
            results.append(outcome.observed)

    for modifier in modifiers:
        if hit.facts['amount'] == 0:
            break
        change = rules._disposition(modifier)
        if isinstance(change, ev.Prohibit):
            continue
        evidence = modifier.replacement
        if not evidence or not evidence.pending:
            continue
        match = rules.match_modifier(modifier, _view(hit, evidence.pending.event), player=player)
        if match is False:
            continue
        if match is None or (isinstance(change, ev.Prevent) and preventable is None):
            return rules.ReplacementOutcome(
                producer, pending, None, True, tuple(applied), 'unknown', consequences=tuple(results)
            )
        n = hit.facts['amount']
        applied.append(modifier.key)
        if isinstance(change, ev.Prevent):
            if not preventable:
                continue
            saved = min(n, change.amount) if change.amount is not None else n
            prevented += saved
            portion = _amount(hit, saved)
            receipt = replace(
                portion,
                facts=dict(portion.facts, source=modifier.object_id),
                event='damage-prevented',
                cause=modifier.source_id,
                producer_key=modifier.key,
                action=None,
                trigger=hit,
                completed=True,
                pending_damage=False,
            )
            results.append(receipt)
            if change.result:
                assert change.result.counter_kind
                emit(_placement(receipt, modifier, change.result.counter_kind, 'you'))
            hit = _amount(hit, n - saved)
        elif isinstance(change, ev.Substitute):
            assert isinstance(change.result, ev.ReplacementPlacement) and change.result.counter_kind
            emit(_placement(hit, modifier, change.result.counter_kind, 'you'))
            substituted = True
            break
        elif isinstance(change, ev.AsWither):
            as_wither = True
        elif isinstance(change, ev.AdjustQuantity):
            hit = _amount(hit, cel.adjust(n, change.delta))
        elif isinstance(change, ev.MultiplyQuantity):
            hit = _amount(hit, cel.scale(n, change.factor))

    observed = None
    if not substituted and hit.facts['amount'] > 0:
        hit = replace(hit, facts=dict(hit.facts, preventable=preventable))
        observed, consequences = _surviving(hit, producer, as_wither)
        for child in consequences:
            emit(child)
    return rules.ReplacementOutcome(
        producer,
        pending,
        observed,
        True,
        tuple(applied),
        'unknown'
        if unknown
        else 'substituted'
        if substituted
        else 'prevented'
        if prevented and observed is None
        else 'modified'
        if applied
        else 'unchanged',
        prevented,
        tuple(results),
    )


def listens(listener: Ability, occurrence: Observation) -> bool | None:
    """Bind a completed hit or prevention to the listening action once."""
    port = listener.trigger
    if not port or occurrence.pending_damage or (occurrence.producer_key and not occurrence.completed):
        return False
    if occurrence.action not in (None, listener.source_id) and not (
        occurrence.completed and occurrence.action == occurrence.cause
    ):
        return False
    seen = _view(occurrence, port.event)
    if seen.event != port.event:
        return False
    if seen.event != 'damage-prevented':
        player = seen.facts.get('victim_type') == 'player'
        if player != (port.subject == 'player') and port.subject != 'any':
            return False
        if (
            port.amount is not None
            and compare_values('eq', seen.facts.get('amount'), port.amount, strict=True) is not True
        ):
            return False
    return replace(seen, action=listener.trigger_source_id).check(port, holder=listener.object_id)


def matches(listener: Ability, outcome: rules.ReplacementOutcome) -> bool | None:
    """Check the listener on the surviving damage and each separate receipt."""
    from pipeline.transforms.strategy.trigger_links import matches_trigger

    source = outcome.producer
    if outcome.proposed.producer_key != (source.key if source else None):
        return False
    if source and outcome.proposed.cause != source.source_id:
        return False
    port = listener.trigger
    if listener.trigger_from and (
        not source or not source.output or not matches_trigger(source, listener, source.output, listener.trigger_from)
    ):
        return False
    if not port or (source and not rules.compatible(source, listener)):
        return False
    checks: list[bool | None] = [None] if outcome.status == 'unknown' else []
    for receipt in (outcome.observed, *outcome.consequences):
        if receipt is None or not receipt.completed:
            continue
        if receipt is outcome.observed or receipt.event == 'damage-prevented':
            checks.append(listens(listener, receipt))
            continue
        seen = receipt
        if seen.event != port.event:
            continue
        if seen.event == 'counter-placed':
            on_player = 'origin' not in seen.facts
            if on_player != (port.subject == 'player'):
                continue
        checks.append(replace(seen, action=listener.trigger_source_id).check(port, holder=listener.object_id))
    return disjunction(checks)
