"""Apply the supplied replacement order to one pending damage occurrence.

CR 120.4 separates changing the hit from its consequences. A prevention
receipt belongs to the ability that prevented that portion, never the damage
dealer. Preserve the attempted hit on the receipt for identity and provenance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy import replacement_rules as rules
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _combat_threshold, _identity, listener_present
from pipeline.transforms.strategy.counter_evidence import balance
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Trigger
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import Member


@dataclass(frozen=True, slots=True)
class NextPrevention:
    """One resolved choice and the number of prior matching hits for that cast this turn.

    The protected player and chosen source belong to resolution. The controller
    of the dealer belongs to the hit, which may be later in the same turn.
    """

    rule: Ability
    cast_id: str | None
    turn: str | None
    hit_turn: str | None
    prior: int | None
    chosen: Member
    protected: str | None

    def _eligible_source(self) -> bool | None:
        """CR 609.7a. A choice without zone data denotes a supplied source.

        Other zones can require a separate reference. Without that evidence
        neither a matching name nor the fact that damage is possible suffices.
        """
        source = self.chosen
        if source.kind == 'spell':
            return source.zone in (None, 'stack')
        if source.kind != 'object':
            return False
        if source.zone in (None, 'battlefield', 'stack'):
            return True
        if source.zone == 'command' and source.facts.get('face_down') is False:
            return True
        return None

    def matches(self, hit: Observation) -> bool | None:
        """A lookup spends nothing. The caller supplies the count for this exact cast."""
        from pipeline.transforms.strategy.provision_regulation import under_limit

        if self.prior is not None and (type(self.prior) is not int or self.prior < 0):
            raise ValueError('Prior applications must be a nonnegative count')
        return conjunction(
            (
                True if _identity(self.cast_id) else None,
                compare_values('eq', self.turn, self.hit_turn),
                under_limit(self.prior, 1),
                self._eligible_source(),
                compare_values('eq', _identity(self.chosen.identity), hit.facts.get('dealer')),
                compare_values('eq', _identity(self.protected), hit.facts.get('object')),
            )
        )


@dataclass(kw_only=True)
class PreventionReceipt(Observation):
    """Only a successful replacement supplies a reflexive listener with a receipt."""

    rule: Ability
    scope: NextPrevention | None

    # Earlier replacements can change the amount on trigger. Keep the
    # original proposal by identity, including for equal simultaneous hits.
    proposal: Observation

    def controller_facts(self, resolution: dict[str, dict] | None) -> dict:
        """CR 608.2h. Keep hit evidence intact when the same permanent changes hands."""
        if not resolution or not self.scope or self.scope.chosen.zone != 'battlefield':
            return self.facts
        dealer = self.scope.chosen.identity
        current = resolution.get(dealer) if dealer else None
        if current is None or current.get('zone', 'battlefield') != 'battlefield':
            return self.facts
        controller = _identity(current.get('controller'))
        own = compare_values('eq', controller, self.scope.protected)
        side = None if own is None else 'you' if own else 'opponent'
        return dict(self.facts, dealer_controller_id=controller, dealer_controller=side)

    def valid(self, graph: CompiledGraph) -> bool:
        """Keep the attempted hit distinct from the rule responsible for this portion."""
        hit = self.trigger
        if (
            not self.completed
            or self.pending_damage
            or self.event != 'damage-prevented'
            or not any(self.rule is modifier for modifier in graph.modifiers)
            or not hit
            or hit.completed
            or hit.event not in ('damage-dealt', 'combat-damage-dealt')
            or self.cause != self.rule.source_id
            or self.producer_key != self.rule.key
            or hit.facts.get('preventable') is False
        ):
            return False
        change = rules._disposition(self.rule)
        if isinstance(change, ev.PreventNext):
            if not self.scope or self.scope.rule is not self.rule or self.scope.matches(hit) is not True:
                return False
        elif not isinstance(change, ev.Prevent):
            return False
        amount = hit.facts.get('amount')
        if type(amount) is not int or amount <= 0:
            return False
        if hit is not self.proposal and hit != _amount(self.proposal, amount):
            return False
        saved = min(change.amount, amount) if change.amount is not None else amount
        return self.facts == dict(_amount(hit, saved).facts, source=self.rule.object_id)


def prevention_creator(edges: Sequence[Ability], line: int, name: str, entry: Trigger) -> str:
    """Resolve the cited action to one earlier prevention rule on this source."""
    candidates = [
        edge
        for edge in edges
        if edge.line == line
        and edge.declaration
        and edge.declaration.id == name
        and edge.replacement
        and isinstance(rules._disposition(edge), (ev.Prevent, ev.PreventNext))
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


def dealer_power(
    graph: CompiledGraph, producer: Ability, hit: Observation, value: ev.Power
) -> tuple[bool | None, int | None]:
    """Lowering binds the power reference to the dealer. Read only that occurrence at resolution."""
    dealer = _identity(hit.facts.get('dealer'))
    if dealer is None:
        return None, None
    state = (hit.resolution or {}).get(dealer)
    power = state.get('power') if isinstance(state, dict) else None
    evidence = hit.participants
    if evidence and producer.dealer_from:
        if evidence.edge is not producer:
            return False, None
        slot = value.origin.origin
        if not isinstance(slot, str) or producer.result_index is None:
            return None, None
        assignment = graph.participants(
            producer,
            evidence.assignments,
            pools=evidence.pools,
            actor=evidence.actor,
            context=hit.context(),
            stack_identity=_identity(hit.facts.get('stack_identity')),
            uses={(producer.result_index, 'source'): (dealer,)},
        )
        if assignment.possible is not True:
            return assignment.possible, None
        for member in evidence.assignments[slot]:
            if member.identity == dealer and member.resolution and 'power' in member.resolution:
                current = member.resolution['power']
                if power is not None:
                    consistent = compare_values('eq', power, current, strict=True)
                    if consistent is not True:
                        return consistent, None
                power = current
    if type(power) is not int:
        return None, None
    return compare_values('gt', power, 0), power


def hit_evidence(hit: Observation, *, literal: bool = False) -> bool | None:
    """Check supplied damage before projecting combat damage to the general Event."""
    facts = hit.facts
    # A static amount can be zero, and a bound holder can supply its
    # identity without a victim type. Neither establishes an actual hit.
    checks: list[bool | None] = []
    if not literal or facts.get('victim_type') is not None:
        checks.append(recipient(hit))
    amount = facts.get('amount')
    if amount is not None:
        checks.append(type(amount) is int and compare_values('gte' if literal else 'gt', amount, 0))
    if 'quantity' in facts:
        n = facts['quantity']
        checks.append(None if n is None else type(n) is int and compare_values('eq', n, amount, strict=True))
    if 'combat' in facts:
        combat = facts['combat']
        checks.append(None if combat is None else type(combat) is bool and (hit.event == 'damage-dealt' or combat))
    dealer = facts.get('dealer')
    if not isinstance(dealer, str) or not dealer.strip() or dealer == 'player':
        checks.append(None)
    controller = _identity(facts.get('dealer_controller_id'))
    if controller:
        checks.append(controller not in hit.objects and controller != dealer)
        if facts.get('victim_type') == 'player' and controller == facts.get('object'):
            checks.append(compare_values('eq', facts.get('actor'), facts.get('dealer_controller')))
    return conjunction(checks)


def permits_destruction(
    graph: CompiledGraph, target: Member, *, lethal_damage: Observation | None = None
) -> bool | None:
    """CR 702.12. Check indestructibility for an independently proposed destruction.

    The caller may supply a hit already designated lethal. Check its recipient
    without deriving lethality, a zone change or a death from the damage.
    """
    checks: list[bool | None] = []
    if lethal_damage is not None:
        hit = lethal_damage
        if target.kind != 'object' or not hit.completed or hit.event not in ('damage-dealt', 'combat-damage-dealt'):
            return False
        checks.extend(
            (
                hit_evidence(hit),
                compare_values('eq', hit.facts.get('victim_type'), 'creature'),
                compare_values('eq', hit.facts.get('object'), target.identity),
                compare_values('eq', target.zone, 'battlefield'),
                compare_values('gt', hit.facts.get('amount'), 0, strict=True),
            )
        )
    # The current object's effective status takes precedence over printed abilities.
    if 'indestructible' in target.facts:
        checks.append(compare_values('eq', target.facts['indestructible'], False, strict=True))
    else:
        keywords = target.resolution or {}
        if 'keywords' in keywords:
            protected = compile_fragment('kw:indestructible')(keywords)
            checks.append(None if protected is None else not protected)
        elif target.position is None or not (0 <= target.position < len(graph.cards)):
            checks.append(None)
        else:
            checks.append(
                not any(
                    prop.position == target.position and not prop.holder and prop.property_name == 'indestructible'
                    for prop in graph.abilities
                )
            )
        if target.facts.get('counter_kind') == 'indestructible' and target.facts.get('has_counter') is True:
            checks.append(compare_values('eq', target.facts.get('counter_count'), 0, strict=True))
    return conjunction(checks)


def qualify(pending: Observation) -> bool | None:
    """Require actual participants, without using the causing action as the dealer."""
    if pending.completed or pending.event not in ('damage-dealt', 'combat-damage-dealt'):
        return False
    facts = pending.facts
    victim = facts.get('victim_type')
    checks: list[bool | None] = [
        hit_evidence(pending),
        True if facts.get('amount') is not None and facts.get('combat') is not None else None,
    ]
    # CR 510.1. A proposed combat packet from a specified role requires
    # the dealer still to be in that role at this damage step.
    if facts.get('combat') is True and 'combat_role' in facts:
        role = facts['combat_role']
        field = 'attacking' if role == 'attacker' else 'blocking' if role == 'blocker' else None
        if field is None:
            return False
        # A declared role already supplies participation. A simultaneous
        # contrary fact excludes it, and an explicit unknown stays unknown.
        if field in facts:
            checks.append(compare_values('eq', facts[field], True, strict=True))
    # CR 120.3f. Unknown control never authorizes an owner fallback.
    uncontrolled = facts.get('dealer_uncontrolled') is True
    if uncontrolled:
        checks.append(facts.get('dealer_controller') is None and facts.get('lifelink') is True)
    for role in ('actor', 'dealer_owner' if uncontrolled else 'dealer_controller'):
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


def _counter_facts(hit: Observation, kind: str, amount: int) -> dict:
    """A counter change retains the recipient of the supplying damage proposal."""
    facts = hit.facts
    return {
        'object': facts['object'],
        'actor': facts['actor'],
        'object_controller': facts.get('object_controller'),
        'token': facts.get('token'),
        'origin': 'battlefield',
        'counter_kind': kind,
        'amount': amount,
    }


def _placement(hit: Observation, cause: Ability | None, kind: str, placer: str | None) -> Observation:
    return _child(hit, 'counter-placed', cause, **_counter_facts(hit, kind, hit.facts['amount']), placer=placer)


@dataclass(kw_only=True)
class _PreventionRemoval(Observation):
    """The applying rule owns this removal even when it supplies no prevention receipt."""

    rule: Ability


def _removal(hit: Observation, rule: Ability, result: ev.ReplacementRemoval) -> _PreventionRemoval:
    return _PreventionRemoval(
        result.event,
        dict(_counter_facts(hit, result.counter_kind, result.quantity), source=rule.object_id),
        hit.objects,
        hit.resolution,
        rule=rule,
        cause=rule.source_id,
        trigger=hit,
        producer_key=rule.key,
    )


def counter_balance(hit: Observation, kind: str) -> int | None:
    """Read a single kind and its count together, on this hit or on its recipient.

    Printed loyalty and defense are starting values. Only an explicit current
    balance can establish how many counters actually leave the permanent.
    """
    recipient = hit.facts.get('object')
    if not isinstance(recipient, str) or recipient not in hit.objects:
        return None
    card = hit.objects[recipient]
    if isinstance(card.get('counters'), Mapping):
        return balance(hit.objects, recipient, kind, facts=hit.facts)
    counts: set[int] = set()
    for evidence in (hit.facts, card):
        if evidence.get('counter_kind') != kind:
            continue
        for field in ('counter_count', 'counters'):
            if field in evidence:
                n = evidence[field]
                if type(n) is not int or n < 0:
                    return None
                counts.add(n)
    return next(iter(counts)) if len(counts) == 1 else None


@dataclass(kw_only=True)
class DamageLife(Observation):
    """Keep the original damage and the life proposal separate from their surviving amounts."""

    damage: Observation
    change: Observation
    applied: tuple[AbilityKey, ...]

    def matches_amount(self, graph: CompiledGraph, hit: Observation) -> bool | None:
        """An adjustment to this change does not modify the hit or any other consequence."""
        if self.change.event != self.event:
            return False
        if not self.applied:
            return compare_values('eq', self.facts.get('amount'), hit.facts.get('amount'), strict=True)
        modifiers = {rule.key: rule for rule in graph.modifiers}
        if any(key not in modifiers for key in self.applied):
            return False
        replay = rules.apply_pending(None, self.change, [modifiers[key] for key in self.applied])
        if not replay.observed:
            return None if replay.status == 'unknown' else False
        return conjunction(
            (
                replay.applied == self.applied,
                compare_values('eq', self.facts.get('amount'), replay.observed.facts.get('amount'), strict=True),
            )
        )


def _beneficiary(hit: Observation) -> tuple[str | None, str | None]:
    """CR 120.3f. Only an explicitly uncontrolled source uses its owner."""
    facts = hit.facts
    if facts.get('dealer_uncontrolled') is True:
        return facts.get('dealer_owner'), facts.get('dealer_owner')
    side = facts.get('dealer_controller')
    return _identity(facts.get('dealer_controller_id')) or side, side


def life_evidence(graph: CompiledGraph, listener: Ability, producer: Ability | None, life: Observation) -> bool | None:
    """Bind a life quantity to the surviving hit, then replay only this child's modifiers."""
    from pipeline.transforms.strategy.combat_events import _supplier_matches

    hit = life.trigger
    if not hit or not hit.completed or hit.pending_damage or hit.event not in ('damage-dealt', 'combat-damage-dealt'):
        return False
    if hit.producer_key != life.producer_key:
        return False
    facts = hit.facts
    amount = facts.get('amount')
    checks = [hit_evidence(hit), compare_values('gt', amount, 0, strict=True)]
    if hit.cause != life.cause:
        checks.append(None if hit.cause is None or life.cause is None else False)
    if producer:
        port = producer.output
        if not port or hit.event != port.event or hit.action not in (None, producer.source_id):
            return False
        # The printed amount constrains the original proposal, before prevention or multiplication.
        if isinstance(life, DamageLife):
            valid, _ = graph.bind_pending(producer, life.damage)
            checks.append(valid)
        else:
            # A missing amount cannot contradict the printed literal or establish the hit.
            if amount is None:
                port = port.model_copy(update={'amount': None})
            checks.extend((_supplier_matches(listener, hit, (producer, port)), selections(graph, producer, hit)))
    if life.event == 'life-loss-drain':
        player, side = facts.get('object'), facts.get('actor')
        checks.extend(
            (
                compare_values('eq', facts.get('victim_type'), 'player'),
                compare_values('eq', facts.get('infect', False), False, strict=True),
            )
        )
    else:
        player, side = _beneficiary(hit)
        checks.append(compare_values('eq', facts.get('lifelink', False), True, strict=True))
    checks.extend(
        (
            compare_values('eq', life.facts.get('object'), player),
            compare_values('eq', life.facts.get('actor'), side),
        )
    )
    source = producer.object_id if producer else facts.get('source')
    checks.append(life.facts.get('source', source) == source)
    if isinstance(life, DamageLife):
        checks.extend(
            compare_values('eq', facts.get(role), life.damage.facts.get(role))
            for role in ('dealer', 'object', 'actor', 'source')
            if role in life.damage.facts or role in facts
        )
        checks.append(compare_values('eq', amount, life.change.facts.get('amount'), strict=True))
        checks.append(life.matches_amount(graph, hit))
        valid = conjunction(checks)
        # Incomplete evidence stays unresolved. Even two equal completed hits are distinct.
        return life.change.trigger is hit if valid else valid
    checks.append(compare_values('eq', life.facts.get('amount'), amount, strict=True))
    return conjunction(checks)


def _surviving(
    hit: Observation, producer: Ability | None, as_wither: bool
) -> tuple[Observation, list[Observation], bool]:
    """Derive each supported CR 120.3 consequence once, even with overlapping properties."""
    facts = hit.facts
    victim = facts['victim_type']
    amount = facts['amount']
    dealer_side = facts.get('dealer_controller')
    conversion = as_wither or facts.get('wither') or facts.get('infect')
    # CR 120.3. The declared victim type qualifies the hit. The same
    # permanent can also be a creature, planeswalker or battle.
    card = hit.objects[facts['object']] if victim != 'player' else None
    creature = card is not None and compile_fragment('t:creature')(card)
    if creature:
        facts = dict(facts, marked=0 if conversion else amount)
        # CR 120.4. Only the surviving portion can supply excess. A hybrid
        # permanent needs its other lethal thresholds as well.
        if (
            card is not None
            and 'excess_damage' not in facts
            and compile_fragment('-t:planeswalker -t:battle')(card) is True
        ):
            threshold = _combat_threshold(hit.objects.get(facts['dealer'], {}), card)
            if threshold is not None:
                facts['excess_damage'] = cel.adjust(amount, -threshold)
    dealt = replace(hit, facts=facts, completed=True, pending_damage=False)
    outputs = []
    if creature and conversion:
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
    unknown = False
    if card is not None:
        for role, kind in (('planeswalker', 'loyalty'), ('battle', 'defense')):
            if not compile_fragment('t:' + role)(card):
                continue
            balance = counter_balance(dealt, kind)
            if balance is None:
                unknown = True
            elif balance:
                details = _counter_facts(dealt, kind, min(balance, amount))
                outputs.append(_child(dealt, 'counter-removed', producer, **details))
    if facts.get('lifelink'):
        beneficiary, side = _beneficiary(dealt)
        outputs.append(_child(dealt, 'lifegain', producer, object=beneficiary, actor=side, amount=amount))
    return dealt, outputs, unknown


def resolve_damage(
    graph: CompiledGraph,
    producer: Ability | None,
    pending: Observation,
    modifiers: Sequence[Ability],
    *,
    preventions: Sequence[NextPrevention] = (),
) -> rules.ReplacementOutcome:
    """Use explicit candidate rules, never deck presence or a guessed order."""
    if producer is None:
        if any(not any(m is candidate for candidate in graph.modifiers) for m in modifiers):
            raise ValueError('Each modifier must belong to this graph')
        pending = replace(pending, pending_damage=True)
        valid = qualify(pending)
        if valid is False or pending.producer_key or not rules.distinct_modifiers(modifiers):
            return rules.ReplacementOutcome(None, pending, None, False, (), 'rejected')
        if valid is None:
            return rules.ReplacementOutcome(None, pending, None, None, (), 'unknown')
    scopes: dict[AbilityKey, NextPrevention] = {}
    for scope in preventions:
        if (
            scope.rule.key in scopes
            or not any(scope.rule is m for m in modifiers)
            or not isinstance(rules._disposition(scope.rule), ev.PreventNext)
        ):
            raise ValueError('Supply at most one scope for each chosen-source prevention in this proposal')
        scopes[scope.rule.key] = scope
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
            seen = outcome.observed
            if child.event in ('life-loss-drain', 'lifegain'):
                seen = DamageLife(**vars(seen), damage=pending, change=child, applied=outcome.applied)
            results.append(seen)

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
        scope = scopes.get(modifier.key)
        if isinstance(change, ev.PreventNext) and match is not False:
            if scope:
                # A spell on the stack is an object for this unrestricted
                # non-targeting slot. Keep its typed identity on the receipt.
                chosen = scope.chosen
                if chosen.kind == 'spell':
                    chosen = replace(chosen, kind='object')
                choice = graph.participants(
                    modifier,
                    {change.chosen.origin: (chosen,)},
                    actor=scope.protected,
                    stack_identity=scope.cast_id,
                )
                match = conjunction((match, scope.matches(hit), choice.possible))
            else:
                match = None
        if match is False:
            continue
        if match is None and isinstance(change, ev.PreventNext) and preventable is False:
            # This shield has no independent instruction, even if the source choice matches.
            continue
        if match is None or (isinstance(change, (ev.Prevent, ev.PreventNext)) and preventable is None):
            return rules.ReplacementOutcome(
                producer, pending, None, True, tuple(applied), 'unknown', prevented, tuple(results)
            )
        n = hit.facts['amount']
        applied.append(modifier.key)
        if isinstance(change, (ev.Prevent, ev.PreventNext)):
            # CR 615.12. The attempt can remove a counter without supplying a prevented amount.
            if isinstance(change.result, ev.ReplacementRemoval):
                emit(_removal(pending, modifier, change.result))
            if not preventable:
                continue
            saved = min(n, change.amount) if change.amount is not None else n
            prevented += saved
            portion = _amount(hit, saved)
            receipt = PreventionReceipt(
                rule=modifier,
                proposal=pending,
                scope=scope,
                objects=portion.objects,
                resolution=portion.resolution,
                announcement=portion.announcement,
                cast_payment=portion.cast_payment,
                selection=portion.selection,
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
            if isinstance(change.result, ev.ReplacementPlacement):
                placer = rules.modifier_controller(modifier, hit)
                emit(_placement(receipt, modifier, change.result.counter_kind, placer))
            hit = _amount(hit, n - saved)
        elif isinstance(change, ev.Substitute):
            assert isinstance(change.result, ev.ReplacementPlacement) and change.result.counter_kind
            placer = rules.modifier_controller(modifier, hit)
            emit(_placement(hit, modifier, change.result.counter_kind, placer))
            substituted = True
            break
        elif isinstance(change, ev.AsWither):
            as_wither = True
        elif isinstance(change, ev.AdjustQuantity):
            hit = _amount(hit, cel.adjust(n, change.delta))
        elif isinstance(change, ev.MultiplyQuantity):
            hit = _amount(hit, cel.scale(n, change.factor))

    observed = None
    incomplete = False
    if not substituted and hit.facts['amount'] > 0:
        hit = replace(hit, facts=dict(hit.facts, preventable=preventable))
        observed, consequences, incomplete = _surviving(hit, producer, as_wither)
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
        unresolved_result='counter-removed' if incomplete else None,
    )


def listens(graph: CompiledGraph, listener: Ability, occurrence: Observation, *, literal: bool = False) -> bool | None:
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
    checks: list[bool | None] = []
    if isinstance(seen, PreventionReceipt) and not seen.valid(graph):
        return False
    if seen.event == 'damage-prevented':
        if listener.prevention_from is not None:
            checks.append(isinstance(seen, PreventionReceipt) and seen.cause == listener.trigger_source_id)
    else:
        checks.append(hit_evidence(occurrence, literal=literal))
        checks.append(listener_present(listener, occurrence))
        if port.subject != 'any' and (not literal or seen.facts.get('victim_type') is not None):
            checks.append(
                compare_values('eq' if port.subject == 'player' else 'ne', seen.facts.get('victim_type'), 'player')
            )
        if port.amount is not None:
            checks.append(compare_values('eq', seen.facts.get('amount'), port.amount, strict=True))
    checks.append(replace(seen, action=listener.trigger_source_id).check(port, holder=listener.object_id))
    return conjunction(checks)


def _portions(graph: CompiledGraph, outcome: rules.ReplacementOutcome) -> bool:
    """Each applied shield can supply one portion of this particular proposal."""
    used: set[AbilityKey] = set()
    total = 0
    for receipt in outcome.consequences:
        if receipt.event != 'damage-prevented':
            continue
        if (
            not isinstance(receipt, PreventionReceipt)
            or receipt.proposal is not outcome.proposed
            or receipt.rule.key not in outcome.applied
            or receipt.rule.key in used
            or not receipt.valid(graph)
        ):
            return False
        used.add(receipt.rule.key)
        total += receipt.facts['amount']
    return not used or (
        outcome.permitted is True
        and outcome.status in ('prevented', 'modified', 'substituted', 'unknown')
        and compare_values('eq', total, outcome.prevented, strict=True) is True
    )


def _valid_removal(graph: CompiledGraph, outcome: rules.ReplacementOutcome, receipt: Observation) -> bool:
    """A prevention instruction belongs to this attempt, even across identical damage proposals."""
    from pipeline.transforms.strategy.payment_receipts import same_evidence

    if not isinstance(receipt, _PreventionRemoval):
        # Loyalty and defense are consequences of the surviving hit itself.
        return outcome.observed is not None and receipt.trigger is outcome.observed
    rule = receipt.rule
    if (
        receipt.trigger is not outcome.proposed
        or rule.key not in outcome.applied
        or not any(rule is edge for edge in graph.modifiers)
    ):
        return False
    change = rules._disposition(rule)
    if not isinstance(change, ev.Prevent) or not isinstance(change.result, ev.ReplacementRemoval):
        return False
    expected = _removal(outcome.proposed, rule, change.result)
    return same_evidence(receipt, replace(expected, completed=True))


def matches(graph: CompiledGraph, listener: Ability, outcome: rules.ReplacementOutcome) -> bool | None:
    """Check the listener on the surviving damage and each separate receipt."""
    from pipeline.transforms.strategy.trigger_links import matches_trigger

    source = outcome.producer
    if outcome.proposed.producer_key != (source.key if source else None):
        return False
    if outcome.observed and (
        outcome.observed.event != outcome.proposed.event
        or outcome.observed.producer_key != outcome.proposed.producer_key
        or outcome.observed.cause != outcome.proposed.cause
    ):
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
    if port.event == 'damage-prevented' and not _portions(graph, outcome):
        return False
    # An unknown balance leaves the removal open without obscuring the
    # resolved hit, its status or any independent consequence.
    unresolved = outcome.unresolved_result == port.event and port.subject != 'player'
    if unresolved and outcome.observed and port.subject in ('self', 'other'):
        # The unknown number of counters cannot change which permanent was hit.
        victim = outcome.observed.facts.get('object')
        if isinstance(victim, str):
            unresolved = victim == listener.object_id if port.subject == 'self' else victim != listener.object_id
    checks: list[bool | None] = [None] if outcome.status == 'unknown' or unresolved else []
    for receipt in (outcome.observed, *outcome.consequences):
        if receipt is None or not receipt.completed:
            continue
        if receipt is outcome.observed or receipt.event == 'damage-prevented':
            checks.append(listens(graph, listener, receipt))
            continue
        seen = receipt
        if seen.event != port.event:
            continue
        if seen.event == 'counter-removed' and not _valid_removal(graph, outcome, seen):
            continue
        if seen.event in ('counter-placed', 'counter-removed'):
            on_player = 'origin' not in seen.facts
            if on_player != (port.subject == 'player'):
                continue
        checks.append(replace(seen, action=listener.trigger_source_id).check(port, holder=listener.object_id))
    return disjunction(checks)
