"""Check printed evidence and project payments from resolved ability fields."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import (
    Branch,
    Endpoint,
    PaymentBindings,
    RedirectToSource,
    RequiredEvent,
    TargetPlayer,
    _price_corroborated,
    payment_bindings,
)
from pipeline.transforms.strategy.casting_costs import CastingKind
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.fragments import _CARD_TYPES, _tokens, covers_all_permanents
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.mana_rules import SourceKind
from pipeline.transforms.strategy.source_citations import citation_body
from pipeline.transforms.strategy.token_rules import Cost, SelectedDiscardCost

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Cost as CostDeclaration
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.instructions import Effect


def activation_source(line: int, source_clause: str | None, cost: Cost | None, lines: list[str]) -> str | None:
    """Bind a granted activation only with evidence of its distinct printed price.

    Historical receipts can omit the quotation. Recover it only when a
    single quoted price fits and the enclosing activation cannot match.
    """
    if line > len(lines):
        return None
    text = lines[line - 1].rpartition(' | ')[2]
    outer, *parts = text.split('"')

    def priced(body: str) -> bool:
        price, colon, _ = body.partition(':')
        return bool(colon) and _price_corroborated(price, cost)

    candidates = [clause for clause in parts[::2] if priced(clause)]
    if source_clause:
        if source_clause not in candidates:
            raise ValueError('The quoted activation must support its own price')
        return source_clause
    if len(candidates) == 1 and not priced(outer):
        return candidates[0]
    return None


def payment_quantity(
    price: CostDeclaration | None, index: int, port: Endpoint, bindings: PaymentBindings | None, cost: Cost | None
) -> int | None:
    """Read only this component, including explicit singleton selections folded in the shared price."""
    if price and price.events:
        operation = price.events[index - 1]
        if operation.event != port.event:
            raise ValueError('Payment projection differs from its declared Event')
        if isinstance(quantity := getattr(operation, 'quantity', None), int):
            return quantity
    # Native instructions lack the ordered declaration. Retain only the
    # supplied count for the specific role, never the selected tap on {T}.
    if cost:
        if port.event == 'counter-placed':
            return cost.put_count
        if port.event == 'counter-removed':
            return cost.remove_count
        if port.event == 'became-tapped' and port.subject == 'deck':
            return cost.tap_count
        if port.event == 'permanent-returned' and cost.return_count is not None:
            return cost.return_count
    if CANONICAL and cost:
        if port.event == 'life-loss-drain' and isinstance(cost.life, int):
            return cost.life
        if port.subject == 'deck':
            if port.event == 'discard' and type(cost.discard) is int:
                return cost.discard
            if port.event == 'card-exiled':
                return cost.exile_count
            if port.event == 'permanent-sacrificed':
                return cost.sacrifice_count
    if port.event == 'permanent-returned' and bindings:
        return bindings.return_count
    return None


def selected_payment(port: Endpoint, bindings: PaymentBindings | None) -> Endpoint:
    """Attach restrictions that belong to a verified price, never to a sibling effect."""
    if not bindings:
        return port
    if port.event == 'permanent-sacrificed' and port.subject == 'deck' and bindings.variable_sacrifice:
        guard = Guard(condition='event.x >= 1')
        return port.model_copy(update={'guards': [*port.guards, guard]})
    if port.event == 'discard':
        if bindings.discard_hand:
            # One observed discard cannot establish that the whole hand was paid.
            guard = Guard(condition='event.discard_hand')
            return port.model_copy(update={'guards': [*port.guards, guard]})
        if bindings.discard_fragment:
            return port.model_copy(update={'fragment': bindings.discard_fragment})
    if port.event == 'became-tapped' and port.subject == 'deck' and bindings.tap_count == 2:
        second = Guard(
            slot='second',
            fragment=port.fragment,
            condition='event.object != event.second && event.second_controller == "you"',
        )
        return port.model_copy(update={'guards': [*port.guards, second]})
    return port


def archived_prices(branches: list[Branch], lines: list[str], gaps: set[int]) -> tuple[list[Branch], frozenset[int]]:
    """Recover a shared proof for older instructions lacking typed receipts.

    Corroborate one activation against its printed price. Only its own
    payment ports may supply missing selectors. Reject inconsistent siblings.
    """
    from collections import defaultdict

    groups: dict[int, list[Branch]] = defaultdict(list)
    for branch in branches:
        if branch.payment is not None:
            groups[branch.payment].append(branch)
    updates = {}
    verified = set()
    for index, group in groups.items():
        head = group[0]
        if head.kind != 'activated' or head.line not in gaps or not head.cost:
            continue
        if any(
            (b.action, b.line, b.source_clause, b.cost) != (head.action, head.line, head.source_clause, head.cost)
            for b in group
        ):
            continue
        body = head.source_clause or lines[head.line - 1].rpartition(' | ')[2]
        price, colon, _ = body.partition(':')
        ports = [b for b in group if b.payment_component and b.output]
        if not colon or not ports:
            continue
        guards = tuple(
            g
            for b in ports
            if b.output and b.output.event == 'permanent-sacrificed' and b.output.subject == 'deck'
            for g in b.output.guards
        )
        proof = payment_bindings(price, head.cost, conditions=tuple(ports[0].conditions), sacrifice_guards=guards)
        if not proof or proof.sacrifice_other or proof.discard_hand:
            continue
        changes = {}
        for b in ports:
            if b.output and b.output.subject == 'deck':
                out = selected_payment(b.output, proof)
                if out != b.output:
                    changes[b.branch] = b.model_copy(update={'output': out})
        if changes or not proof.needs_port_filter:
            verified.add(index)
            updates.update(changes)
    return [updates.get(b.branch, b) for b in branches], frozenset(verified)


def payment_events(
    cost: Cost | None,
    keyword_rule: str | None = None,
    *,
    bindings: PaymentBindings | None = None,
    sacrifice_token: bool | None = None,
    sacrifice_guards: Sequence[Guard] = (),
    order: tuple[str, ...] | None = None,
) -> list[Endpoint]:
    """CR 107.5, 118.3b, 701.9a and 701.21a. A cost can act on several objects."""
    if (not cost or cost.sacrifice is None) and (sacrifice_token is not None or sacrifice_guards):
        raise ValueError('A payment restriction requires a selected sacrifice')
    if not cost:
        if order:
            raise ValueError('A payment component requires its own price')
        return []
    if cost.additional:
        # Symbolic payments require a link to the cast and its effects.
        raise ValueError('An additional payment belongs to a cast')
    bindings = bindings or PaymentBindings()
    ports: dict[str, Endpoint] = {}
    if cost.tap:
        ports['tap'] = Endpoint(event='became-tapped', subject='self', actor='you', fragment='')
    other = Guard(condition='event.object != event.source')
    if cost.tap_permanent is not None:
        guards = [other] if keyword_rule else []
        ports['tap_permanent'] = Endpoint(
            event='became-tapped', subject='deck', actor='you', fragment=cost.tap_permanent, guards=guards
        )
    if cost.exile_self_from_graveyard:
        ports['exile_self_from_graveyard'] = Endpoint(
            event='card-exiled', subject='self', actor='you', fragment='', origin='graveyard'
        )
    exiles: tuple[tuple[Literal['hand', 'graveyard'], str | None], ...] = (
        ('hand', cost.exile_from_hand),
        ('graveyard', cost.exile_from_graveyard),
    )
    for zone, fragment in exiles:
        if fragment is not None:
            ports[f'exile_from_{zone}'] = Endpoint(
                event='card-exiled', subject='deck', actor='you', fragment=fragment, origin=zone, guards=[other]
            )
    if cost.unattach is not None:
        ports['unattach'] = Endpoint(
            event='equipment-unattached',
            subject='deck',
            actor='you',
            fragment=cost.unattach,
            origin='battlefield',
        )
    if CANONICAL and cost.remove_from == 'you':
        ports['remove_counter'] = Endpoint(event='counter-removed', subject='player', actor='you', fragment='')
    elif cost.remove_counter and bindings.counter_on_self:
        ports['remove_counter'] = Endpoint(
            event='counter-removed', subject='self', actor='you', fragment='', origin='battlefield'
        )
    if cost.put_counter:
        if not bindings.counter_on_self or cost.put_count is None:
            raise ValueError('A placement payment requires a verified self reference and quantity')
        ports['put_counter'] = Endpoint(
            event='counter-placed',
            subject='self',
            actor='you',
            fragment='',
            origin='battlefield',
            guards=[
                Guard(
                    condition=f'event.counter_kind == {json.dumps(cost.put_counter)} && '
                    f'event.amount == {cost.put_count}'
                )
            ],
        )
    if cost.return_permanent is not None:
        ports['return_permanent'] = Endpoint(
            event='permanent-returned',
            subject='self' if bindings.returned == 'self' else 'deck',
            actor='you',
            # CR 700.7. In a verified self reference the printed noun identifies
            # the holder. Only a selection tests its current characteristics.
            fragment='' if CANONICAL and bindings.returned == 'self' else cost.return_permanent,
            origin='battlefield',
            guards=[other] if keyword_rule or bindings.returned == 'other' else [],
        )
        if CANONICAL and keyword_rule == 'web-slinging':
            # CR 702.188. The returned creature must be tapped before payment.
            permanent = ports['return_permanent']
            ports['return_permanent'] = permanent.model_copy(
                update={'guards': [*permanent.guards, Guard(condition='event.tapped')], 'destination': 'hand'}
            )
    if cost.exile_self_from_hand:
        ports['exile_self_from_hand'] = Endpoint(
            event='card-exiled', subject='self', actor='you', fragment='', origin='hand'
        )
    if cost.discard:
        subject = 'self' if keyword_rule == 'cycling' else 'deck'
        ports['discard'] = Endpoint(
            event='discard',
            subject=subject,
            actor='you',
            fragment=cost.discard_fragment if isinstance(cost, SelectedDiscardCost) else '',
            origin='hand',
            guards=[other] if (keyword_rule or cost.sacrifice_self) and subject == 'deck' else [],
        )
    if cost.life:
        ports['life'] = Endpoint(event='life-loss-drain', subject='player', actor='you', fragment='')
    if cost.sacrifice_self:
        ports['sacrifice_self'] = Endpoint(event='permanent-sacrificed', subject='self', actor='you', fragment='')
    if cost.sacrifice is not None:
        guards = list(sacrifice_guards)
        if cost.sacrifice_self or keyword_rule:
            guards.append(Guard(condition='event.object != event.source'))
        ports['sacrifice'] = Endpoint(
            event='permanent-sacrificed',
            subject='deck',
            actor='you',
            fragment=cost.sacrifice,
            token=sacrifice_token,
            guards=guards,
        )
    if order is None:
        return list(ports.values())
    if len(order) != len(ports) or set(order) != ports.keys():
        raise ValueError('Every declared payment component must have exactly one projected port')
    return [ports[field] for field in order]


def check_targets(
    line: int,
    source_clause: str | None,
    target_player: TargetPlayer | None,
    effects: list[Effect],
    lines: list[str],
    *,
    aura_outer: bool = False,
) -> None:
    """An affected participant or a quoted target cannot attest to the action's selection."""
    refs = {line, *(effect.line for effect in effects if effect.line)}
    if max(refs) > len(lines):
        raise ValueError('Target details need a numbered source')
    sources = [source_clause] if source_clause else [lines[n - 1] for n in refs]

    def outer(source: str) -> str:
        parts = _printed(source).split('"')
        if aura_outer:
            if len(parts) % 2 == 0:
                raise ValueError('Aura selection requires balanced quoted abilities')
            return ' '.join(parts[::2]).casefold()
        return parts[0].casefold()

    text = ' '.join(outer(s) for s in sources)
    if 'target' not in text and not any(e.earthbend for e in effects):
        raise ValueError('Target details need a printed selection')
    terms = ('target player', 'any target', 'any other target', f'target {target_player}')
    if CANONICAL and target_player == 'either':
        # An unqualified plural target can include a player. A qualified group
        # such as "target creatures" cannot supply this alternative.
        terms += (' targets.',)
    if target_player and not any(term in text for term in terms):
        raise RuleViolation(
            'Cite the player target of this action',
            code='player-target-citation',
            expected='The cited instruction must select a player as a target.',
            observed=f'target_player={target_player!r}, source={text!r}',
        )
    responds = any(e.response for e in effects)
    for effect in effects:
        if not effect.output or effect.response:
            continue
        if responds and effect.output.event == 'became-target':
            raise ValueError('The responder selects the stack object, not its target')


def _selection_fact(required: RequiredEvent) -> str | None:
    """Corroborate the author's prior Event without deriving an Event from its citation."""
    port = required.endpoint
    if required.window != 'this-turn' or port.subject != 'any' or port.actor != 'either' or port.token is not None:
        return None
    return {
        ('damage-dealt', None, 'that was dealt damage this turn'): 'damaged_this_turn',
        ('card-milled', 'library', 'that was milled this turn'): 'milled_this_turn',
    }.get((port.event, port.origin, required.clause.casefold()))


def _target_clause(required: RequiredEvent, before: str, after: str) -> bool:
    """Check the qualified noun at the citation boundary, independent of the action verb."""
    port = required.endpoint
    noun = port.fragment.removeprefix('t:')
    if noun not in _CARD_TYPES or not _selection_fact(required):
        return False
    zone = ' card in a graveyard' if port.event == 'card-milled' else ''
    # A destination can follow the selection. A further restriction such
    # as "by a red source" would leave the quoted condition incomplete.
    return f' {before}'.endswith(f' target {noun}{zone} ') and (
        not after or after.startswith(('.', ',', ' to ', ' onto ', ' into '))
    )


def _prior_selection(edge: Ability, body: str, required: RequiredEvent, fact: str) -> Ability:
    """A possible earlier Event cannot substitute for a guard on the actual target."""
    from pipeline.transforms.strategy.ability_contract import Selecting
    from pipeline.transforms.strategy.ability_events import ReturnToPlay
    from pipeline.transforms.strategy.ability_participants import NamedParticipant, Object, ObjectSelection, Ref

    action, result, out = edge.declaration, edge.printed_result, edge.output
    if not isinstance(action, Selecting) or len(action.targets) != 1 or not out:
        raise ValueError('A prior selection needs one declared object')
    slot = action.targets[0]
    if isinstance(slot, NamedParticipant) and not slot.targeting:
        raise ValueError('A prior target restriction needs a targeting declaration')
    target = slot.eligible if isinstance(slot, NamedParticipant) else slot
    if (
        not isinstance(target, (ObjectSelection, Object))
        or target.fragment != required.endpoint.fragment
        or target.zone != ('graveyard' if required.endpoint.event == 'card-milled' else 'battlefield')
        or target.controller != 'either'
        or target.snapshot != 'objects'
        or target.token is not None
        or slot.mode
    ):
        zone = 'graveyard' if required.endpoint.event == 'card-milled' else 'battlefield'
        raise RuleViolation(
            'The prior Event must qualify the selected object',
            code='prior-selection',
            expected=(
                f'{required.endpoint.event} requires one object with fragment={required.endpoint.fragment!r}, '
                f'zone={zone!r}, controller=either, snapshot=objects, token=null and mode=null.'
            ),
            observed=f'slot={slot.id!r}, mode={slot.mode!r}, target={target.model_dump(by_alias=True)}',
        )
    guards = [g.as_guard() for g in target.guards]
    checks = [g for g in guards if fact in g.requirements]
    if not checks or any(
        g.slot != 'object' or g.snapshot != 'objects' or g.requirements[fact] is not True for g in checks
    ):
        raise ValueError('The selected object needs its own prior Event guard')

    def selects(effect: object, name: str | None) -> bool:
        subject = getattr(effect, 'subject', None)
        return (
            isinstance(subject, Ref)
            and subject.origin == name
            and not subject.via
            and subject.role in (None, 'subject')
        )

    # A shared requirement also travels on the payment. Only a reference
    # to the selected slot can establish which result uses the guarded card.
    uses = [e for e in action.effects if selects(e, slot.id)]
    if len(uses) != 1:
        raise ValueError('Require one unambiguous use of the selected card')
    use = uses[0]
    shared = edge.payment_evidence is not None or edge.selection_id == slot.id
    if result is use:
        if (
            out.origin != target.zone
            or out.fragment != target.fragment
            or not all(g in out.guards for g in guards)
            or (target.zone == 'battlefield' and not edge.from_results)
        ):
            raise ValueError('The result must retain the guarded selection')
    elif not shared and not (
        isinstance(use, ReturnToPlay)
        and edge.from_results
        and out.origin == 'battlefield'
        and selects(result, use.result_id)
    ):
        raise ValueError('The result must refer to the selected object or its verified entry')
    if not isinstance(use, ReturnToPlay):
        return edge

    # A selection from either graveyard does not assign control on entry.
    # Check the declared assignment at this destination, before any sibling.
    move = body.partition(required.clause.casefold())[2].partition('.')[0].partition(',')[0]
    control = 'under your control'
    placement = move.partition(f' the {use.destination} ')[2]
    if (
        not any(citation_body(c.casefold(), body) == control for c in use.conditions)
        or placement != ('tapped ' if use.tapped else '') + control
    ):
        raise ValueError('Verify the declared battlefield assignment on the selected card')
    if shared:
        return edge
    if out.subject != 'deck' or out.actor == 'opponent':
        raise ValueError('Contradictory controller of the returned card')
    return replace(edge, output=out.model_copy(update={'actor': 'you'}))


def qualify_participants(edge: Ability, prior: list[Ability] | None = None) -> Ability:
    """Check the precise source clause of a resolved declaration, including reflexive triggers."""
    body = _printed(edge.source_clause or edge.evidence).partition('"')[0].casefold()
    if edge.payment_component and edge.output and edge.output.event == 'counter-placed':
        # A later target or counted exile qualifies the effect alone.
        body = body.partition(':')[0]
    _check_participants(body, edge, prior)
    for required in edge.requires:
        if fact := _selection_fact(required):
            from pipeline.transforms.strategy.ability_events import RuleResult
            from pipeline.transforms.strategy.provision_characteristics import ParticipantChange

            if isinstance(change := edge.printed_result, RuleResult) and isinstance(change.rule, ParticipantChange):
                # A later setter qualifies through the actual guarded return. Never
                # borrow a movement from a sibling action, even on the same line.
                matches = [
                    e
                    for e in prior or ()
                    if e.branch in edge.after
                    and e.action_id == edge.action_id
                    and e.declaration is edge.declaration
                    and required in e.requires
                ]
                if len(matches) != 1:
                    raise ValueError('Missing qualified movement for the characteristic change')
                _prior_selection(matches[0], body, required, fact)
            else:
                edge = _prior_selection(edge, body, required, fact)
    if (
        edge.output
        and edge.output.event == 'token-created'
        and 'its controller creates ' in body
        and (not edge.player_link or edge.player_link.role not in ('controller', 'controller-before-move'))
    ):
        raise ValueError('Creator must refer to the earlier controller')
    if fragment := _counted_exile(body, edge.output):
        return replace(edge, counted_exile=fragment)
    return edge


def _check_participants(body: str, edge: Ability, prior: list[Ability] | None) -> None:
    """Veto widened declarations for unambiguous printed slots. Never synthesize a target."""
    from pipeline.transforms.strategy.corpus_properties import CONTROLLED_OBJECTS

    trigger, result = edge.trigger, edge.output
    header = body.partition(',')[0]
    if trigger and trigger.event == 'spell-cast':
        for suffix, zone in (
            (' from your hand', 'hand'),
            (' from your graveyard', 'graveyard'),
            (' from exile', 'exile'),
        ):
            if header.endswith(suffix) and trigger.origin != zone:
                raise ValueError('The observed spell must be cast from the cited zone')
    if not result:
        return
    if trigger and trigger.event == 'counter-placed' and result.event == 'counter-modified':
        subject = trigger
        descriptor = header.partition(' would be put on a ')[2]
    elif result.event == 'counter-placed' and body.count('target ') == 1:
        subject = result
        descriptor = body.removesuffix('.').partition(' on target ')[2]
    else:
        return
    required = CONTROLLED_OBJECTS.get(descriptor)
    if required:
        if result.event == 'counter-placed' and edge.trigger_from and edge.source_clause:
            # A witnessed input and an eligible creature do not establish
            # that the placement used this trigger's battlefield target.
            bound = any(
                edge.from_results == (target.branch,)
                and target.action_id == edge.action_id
                and target.trigger_from == edge.trigger_from
                and target.selection_id
                and target.output
                and target.output.event == 'became-target'
                and target.output.origin == result.origin == 'battlefield'
                for target in prior or ()
            )
            if not edge.single_target or not bound:
                raise ValueError('The linked counter must use its own battlefield target')
        # Compare simple type conjunctions using the graph's fragment vocabulary.
        terms = {t.replace('type:', 't:') for t in _tokens(subject.fragment) if t not in ('(', ')')}
        if subject.actor != required.requirements['actor'] or terms != set(required.fragment.split()):
            raise ValueError('Counter recipient must preserve the printed controller and card type')


def _counted_exile(body: str, output: Endpoint | None) -> str | None:
    """Restrict a placement witness, never the exile itself or the number of counters.

    This check can only withhold a path. The author must supply both the
    action and the relationship. A citation alone cannot bind a result.
    """
    if not output or output.event != 'counter-placed':
        return None
    noun, marker, _ = body.partition(' cards exiled this way')
    if not marker or 'equal to the number of ' not in noun:
        return None
    kind = noun.rpartition('equal to the number of ')[2]
    if kind not in _CARD_TYPES:
        raise ValueError('Unsupported restriction on the counted cards')
    return 't:' + kind


def check_response(
    line: int,
    source_clause: str | None,
    kind: SourceKind | None,
    cost: Cost | None,
    casting: CastingKind | None,
    effect: Effect,
    lines: list[str],
    *,
    redirect_to_source: bool,
    price_matches: Callable[[str, Cost | None], bool],
) -> None:
    """Check the author's citation against its own command, outside reminders and grants."""
    response = effect.response
    assert response
    n = effect.line or line
    if max(n, line) > len(lines) or (source_clause and n != line):
        raise ValueError('A response needs its owning source line')
    header = _printed(source_clause or lines[line - 1])
    price, colon, command = header.partition(':')
    if kind == 'activated':
        if not colon or not price_matches(price, cost):
            raise ValueError('Cite the full activation price of the response')
    elif colon or (cost and not casting):
        raise ValueError('A spell cannot borrow an activation or its cost')
    body = command.strip() if colon else header
    if n != line:
        body = _printed(lines[n - 1]).removeprefix('• ')
    if response.clause != body or '"' in body:
        raise ValueError('Cite the complete response command on its own line')

    # The citation can veto contradictory fields. Only the author supplies
    # the operation, stack kind, selection count and protected alternatives.
    selector = 'target ' + ('spell or ability' if response.kind == 'either' else response.kind)
    if response.operation == 'change':
        command = body.casefold().removeprefix('you may ').removesuffix('.')
        if response.single_only:
            selector += ' with a single target'
        if redirect_to_source:
            if kind != 'activated' or command != f'change a target of {selector} to this creature':
                raise ValueError('Cite the redirection and its specified replacement')
            return
        if not command.startswith(('change ', 'choose new targets ')) or not command.endswith(' ' + selector):
            raise ValueError('Cite an unrestricted choice of new legal targets')
    else:
        start, separator, protected = body.removesuffix('.').partition(' that targets ')
        if (
            not separator
            or start != f'Counter {selector}'
            or protected.startswith('only ')
            or response.protects_you != ('you' in protected.split(' or '))
            or (response.controlled is not None) != ('you control' in protected)
            or covers_all_permanents(response.controlled) != ('a permanent you control' in protected)
        ):
            raise ValueError('Cite the original action and its protected targets')


def is_holder_placement(port: Endpoint, label: str) -> bool:
    """Require the exact placement on this holder, allowing equivalent CEL for its counter kind."""
    return (
        len(port.guards) == 1
        and port.guards[0].same_constraints(Guard.equals('counter_kind', label))
        and port == Endpoint(event='counter-placed', subject='self', actor='either', fragment='', guards=port.guards)
    )


def _positive_counter_clause(quantity: str, label: str) -> bool:
    """A named positive requirement can take a placement as supporting evidence."""
    from pipeline.transforms.strategy.corpus_spells import _COUNTS

    amount, _, rest = quantity.partition(' ')
    if rest.removeprefix('or more ') not in (f'{label} counter on it', f'{label} counters on it'):
        return False
    return amount in ('a', 'an') or _COUNTS.get(amount, 0) > 0 or (amount.isdecimal() and bool(amount.strip('0')))


def check_requirements(
    line: int,
    source_clause: str | None,
    kind: SourceKind | None,
    trigger: Endpoint | None,
    conditions: Sequence[str],
    requires: RequiredEvent | None,
    effects: list[Effect],
    lines: list[str],
    *,
    direct_target: bool = False,
    source_card: dict | None = None,
) -> None:
    """Verify literal evidence within its printed ability. Only the author selects the Event."""

    def body(n: int) -> str:
        if n > len(lines):
            raise ValueError('A prior Event needs a numbered source line')
        if source_clause:
            if n != line:
                raise ValueError('A quoted requirement cannot cross lines')
            return _printed(source_clause).casefold()
        # An enclosing action cannot borrow a grant or its reminder text.
        return '"'.join(_printed(lines[n - 1]).split('"')[::2]).casefold()

    def cite(required: RequiredEvent, conditions: Sequence[str], source: str) -> None:
        clause = required.clause.casefold().removesuffix('.')
        scope = 'ability.requires' if required is requires else 'effect.requires'
        if required.window == 'on-holder':
            # The endpoint denotes this source, never each beneficiary of
            # a grant. Preserve the entire threshold as cited. A placement
            # can contribute to it without proving any particular quantity.
            from pipeline.transforms.strategy.fragments import _CARD_TYPES

            (guard,) = required.endpoint.guards
            label = guard.requirements['counter_kind']
            holder, _, quantity = clause.partition(' has ')
            valid_counter = (
                isinstance(label, str)
                and bool(label)
                and guard.same_constraints(Guard.equals('counter_kind', label))
                and _positive_counter_clause(quantity, label)
            )
            # A condition on one activated outcome can identify the issuer
            # by its own printed name or card type. The ordinary result of
            # the same activation must remain independent of this condition.
            if source_card and kind == 'activated' and required is not requires and not source_clause:
                name = source_card['name'].casefold()
                types = set(source_card.get('type_line', '').partition('—')[0].casefold().split())
                subject = holder.removeprefix('if ')
                before, found, following = source.partition(clause)
                if (
                    holder.startswith('if ')
                    and (subject == name or (subject.startswith('this ') and subject[5:] in types & set(_CARD_TYPES)))
                    and found
                    and before.endswith((': ', '. '))
                    and following.startswith(', ')
                    and clause in {c.casefold().removesuffix('.') for c in conditions}
                    and valid_counter
                ):
                    return

            if (
                required is not requires
                or kind is not None
                or trigger
                or source_clause
                or not source.startswith(clause + ', ')
                or not holder.startswith('as long as this ')
                or holder.removeprefix('as long as this ') not in _CARD_TYPES
                or not valid_counter
            ):
                in_conditions = clause in {c.casefold().removesuffix('.') for c in conditions}
                raise RuleViolation(
                    'Require one explicit counter condition on the static source',
                    code='holder-counter-condition',
                    expected=(
                        'For window=on-holder, endpoint.guards[0].condition must test only event.counter_kind. '
                        'The clause must give a positive count of that counter on the source itself. '
                        'Static ability.requires must open the unquoted line with "As long as this <type> has …, ". '
                        'An activated effect.requires needs "If <source> has …, " in its own conditions.'
                    ),
                    observed=(
                        f'{scope}, kind={kind or "static"}, clause={required.clause!r}, '
                        f'counter_kind={label!r}, guard={guard.model_dump_json(exclude_defaults=True)}, '
                        f'in conditions={in_conditions}, '
                        f'line starts with clause={source.startswith(clause + ", ")}, '
                        f'quoted={bool(source_clause)}, trigger={trigger.event if trigger else None!r}'
                    ),
                )
            return
        # Only direct construction can check the original slot and its
        # references in qualify_participants. Keep the archive boundary intact.
        before, found, after = source.partition(clause)
        cited = clause in {c.casefold().removesuffix('.') for c in conditions}
        if source_card and cited and required is requires and trigger and trigger.event == 'permanent-dies':
            from pipeline.transforms.strategy.death_copy import damage_clause

            if damage_clause(trigger, required, source):
                return
        if direct_target and found and cited and _target_clause(required, before, after):
            return
        if (
            not found
            or not clause.endswith(' this turn')
            or (before and 'if ' not in clause and not before.endswith('if '))
            or (after and after[0] not in ',.')
            or not cited
        ):
            port = required.endpoint
            target = ''
            if direct_target:
                target = (
                    ' A target restriction needs endpoint.subject=any, endpoint.actor=either, endpoint.token=null '
                    'and a matching card type in endpoint.fragment. "that was milled this turn" needs '
                    'event=card-milled and origin=library. "that was dealt damage this turn" needs '
                    'event=damage-dealt and origin=null.'
                )
            raise RuleViolation(
                'Cite the printed prior Event condition at its own scope',
                code='prior-event-condition',
                expected=(
                    'Include requires[].clause in conditions at the same scope. The printed condition must '
                    'start the text or use "if" and end in "this turn" before a comma, period or end of text.' + target
                ),
                observed=(
                    f'{scope}, clause={required.clause!r}, printed={bool(found)}, in conditions={cited}, '
                    f'direct target={direct_target}, endpoint.event={port.event!r}, subject={port.subject!r}, '
                    f'actor={port.actor!r}, origin={port.origin!r}, fragment={port.fragment!r}, token={port.token!r}'
                ),
            )

    header = body(line)
    schedule = header.partition(', ')[0].rpartition(' — ')[2]
    if schedule.startswith('at '):
        if trigger or schedule not in {c.casefold() for c in conditions}:
            raise ValueError('A prior Event cannot replace the printed schedule')
    elif not trigger and (kind == 'triggered' or schedule.startswith(('when ', 'whenever '))):
        raise ValueError('A prior Event cannot supply the trigger')
    if requires:
        cite(requires, conditions, header)
    for effect in effects:
        if not (requires or effect.requires):
            continue
        from pipeline.transforms.strategy.ability_provisions import ProvisionEffect

        if (
            not isinstance(effect, ProvisionEffect)
            and not effect.earthbend
            and (not effect.output or effect.output.event == 'ability-activated')
        ):
            raise ValueError('A prior Event must qualify an outcome')
        if effect.requires:
            from pipeline.transforms.strategy.instructions import InheritedGrantEffect

            if isinstance(effect, InheritedGrantEffect):
                from pipeline.transforms.strategy.ability_inheritance import check_grant

                check_grant(effect, body(effect.line or line), source_card)
            else:
                cite(effect.requires, effect.conditions, body(effect.line or line))


def validate_effects(base: dict, effects: list[Effect], lines: list[str], *, source_card: dict | None = None) -> None:
    """Check only the evidence claimed for this route, in reader order."""
    line = base['line']
    source_clause = base.get('source_clause')
    if base.get('single_target') is not None or base.get('target_player'):
        check_targets(
            line,
            source_clause,
            base.get('target_player'),
            effects,
            lines,
            aura_outer=base.get('_aura_outer_targets', False),
        )
    if base.get('requires') or any(e.requires for e in effects):
        check_requirements(
            line,
            source_clause,
            base.get('kind'),
            base.get('trigger'),
            base.get('conditions', ()),
            base.get('requires'),
            effects,
            lines,
            source_card=source_card,
            direct_target=base.get('single_target') is True and not base.get('target_player'),
        )
    for effect in effects:
        if effect.response:
            check_response(
                line,
                source_clause,
                base.get('kind'),
                base.get('cost'),
                base.get('casting'),
                effect,
                lines,
                redirect_to_source=isinstance(effect.response, RedirectToSource),
                price_matches=_price_corroborated,
            )


def check_scope(
    line: int,
    kind: str | None,
    source_clause: str | None,
    missing_trigger: str | None,
    trigger: Endpoint | None,
    cost: Cost | None,
    effects: list[Effect],
    lines: list[str],
    unsupported: list[int],
) -> None:
    """Check quoted actions and incomplete alternatives at their original source."""
    from pipeline.transforms.strategy.result_table import mode_line

    if trigger and trigger.event == 'damage-prevented' and line <= len(lines):
        text = source_clause or _printed(lines[line - 1]).partition('"')[0]
        if 'prevented this way' in text.casefold() and not any(
            guard.program and guard.program.requires_same('event.source_ability', 'action.source_ability')
            for guard in trigger.guards
        ):
            raise ValueError('Prevention this way requires the same source ability')
    if not (missing_trigger or source_clause):
        return
    if line > len(lines):
        raise ValueError('Missing source for the ability')
    body = lines[line - 1].rpartition(' | ')[2]
    if source_clause and (kind not in ('activated', 'static', 'triggered') or f'"{source_clause}"' not in body):
        quoted = f'"{source_clause}"' in body
        raise RuleViolation(
            'Cite the complete quoted ability',
            code='quoted-ability',
            expected=(
                'Only activated, static or triggered abilities can cite source_clause. '
                'It must match the entire text inside double quotes on the cited line.'
            ),
            observed=(
                f'line={line}, kind={kind!r}, source_clause length={len(source_clause)}, '
                f'present={source_clause in body}, quoted={quoted}'
            ),
        )
    if missing_trigger:
        header, comma, command = body.partition(', ')
        # Only isolate an alternative in a modal trigger with no intervening
        # requirement. An unresolved payment or condition still blocks the list.
        if not (
            kind == 'triggered'
            and trigger
            and not cost
            and not source_clause
            and line in unsupported
            and comma
            and command.casefold().startswith('choose ')
            and header.startswith(('When ', 'Whenever '))
            and header.endswith(' or ' + missing_trigger)
            and all(
                e.mode and e.line and e.line > line and e.line <= len(lines) and mode_line(lines[e.line - 1])
                for e in effects
            )
        ):
            modes = [
                (e.mode, e.line, bool(e.line and e.line <= len(lines) and mode_line(lines[e.line - 1])))
                for e in effects
            ]
            raise RuleViolation(
                'A missing trigger must cite a separate alternative on a partial modal header',
                code='missing-trigger-scope',
                expected=(
                    'An unsupported triggered line with a trigger, no cost or source_clause, and a When or Whenever '
                    'header ending in " or <missing_trigger>, choose ...". Each effect must cite a later mode line.'
                ),
                observed=(
                    f'kind={kind!r}, trigger={bool(trigger)}, cost={bool(cost)}, source_clause={bool(source_clause)}, '
                    f'line={line}, unsupported={line in unsupported}, '
                    f'header={header.startswith(("When ", "Whenever "))}, comma={bool(comma)}, '
                    f'alternative matches={header.endswith(" or " + missing_trigger)}, '
                    f'choose={command.casefold().startswith("choose ")}, modes (id, line, bullet)={modes}'
                ),
            )


def validate_payment(
    line: int,
    kind: SourceKind | None,
    cost: Cost | None,
    casting: CastingKind | None,
    trigger: Endpoint | None,
    conditions: Sequence[str],
    targets: bool | None,
    single_target: bool | None,
    target_player: TargetPlayer | None,
    effects: list[Effect],
) -> None:
    """Shared prices and target declarations must agree with every dependent outcome."""
    from pipeline.transforms.strategy.casting_costs import mana_symbols

    if kind in ('activated', 'loyalty') and (not cost or trigger):
        raise ValueError('An activation needs its payment and cannot be a trigger')
    if bool(cost and cost.loyalty is not None) != (kind == 'loyalty'):
        raise ValueError('A loyalty activation must identify its loyalty cost')
    if kind in ('triggered', 'delayed', 'upkeep-payment') and not (trigger or conditions):
        raise ValueError('Identify the trigger or its phase')
    if cost and cost.mana:
        mana_symbols(cost.mana)
    if cost and cost.sacrifice_token is not None:
        raise ValueError('Put sacrifice_token on the instruction, alongside cost')
    if casting and (kind != 'spell' or trigger):
        raise ValueError('An additional casting cost requires a spell without a trigger')
    if (single_target is not None or target_player) and (
        targets is not True or not kind or (kind == 'spell' and trigger)
    ):
        raise ValueError('Target details need a targeting spell or ability')
    for effect in effects:
        if (
            effect.output
            and effect.output.event == 'became-target'
            and (targets is False or (kind == 'spell' and trigger))
        ):
            raise ValueError('A permanent target needs a consistent targeting action')
        if casting:
            if (effect.line or 0) <= line and (effect.output or effect.rule or effect.response or effect.line):
                raise ValueError('Cite the effect line after the casting cost')
            if bool(effect.mode) != (casting == 'spree'):
                raise ValueError('Only Spree takes a mode on a priced cast')
        if bool(effect.mode_cost) != (casting == 'spree'):
            raise ValueError('Supply a mode cost for every Spree result and only for Spree')


def validate_citations(
    line: int,
    effects: list[Effect],
    lines: list[str],
    casting: CastingKind | None,
    rows: dict,
    continuations: frozenset[int],
) -> None:
    """A printed alternative may not skip across an intervening ability header."""
    from pipeline.transforms.strategy.result_table import mode_line

    for effect in effects:
        if not effect.line or effect.line == line:
            continue
        if effect.line in rows:
            if effect.mode or casting:
                raise ValueError('A die result cannot be a mode or a separate cast')
        elif effect.mode and not casting and lines:
            if not line < effect.line <= len(lines) or any(not mode_line(body) for body in lines[line : effect.line]):
                raise ValueError('A mode must cite a bullet belonging to this header')
        elif effect.line in continuations and not effect.mode and not casting:
            continue
        elif not (effect.mode or casting):
            raise ValueError('A separate line needs a named mode or an additional casting cost or a die result')
