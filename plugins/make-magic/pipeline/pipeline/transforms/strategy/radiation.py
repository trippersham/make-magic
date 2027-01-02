"""CR 729.1. A player's rad counters enable a separate, sourceless trigger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, population_size
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.named_counters import declared_counter_kind
from pipeline.transforms.strategy.participant_assignments import Member, _side, selected_target
from pipeline.transforms.strategy.payment_receipts import same_evidence

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Step
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


@dataclass(frozen=True)
class Radiation:
    """The mill amount is the instruction. Only linked card results supply the two changes.

    A true linked verdict with no changes means zero nonlands. A false
    verdict rejects a conflicting batch. Missing facts leave it unknown.
    The observations describe base effects before further replacements.
    """

    placement: ReplacementOutcome | None
    triggers: bool | None
    controller: str | None
    resolves: bool | None
    mill: Observation | None = None
    linked: bool | None = None
    consequences: tuple[Observation, ...] = ()


def _recipient(
    graph: CompiledGraph, placement: ReplacementOutcome | None, player: str | None, step: Step | None
) -> bool | None:
    """Replay one surviving player placement, including its selection and applied modifiers."""
    if placement is None:
        return None
    edge = placement.producer
    if not edge or not edge.output or edge.output.subject != 'player' or declared_counter_kind(edge) != 'rad':
        return False
    if not any(edge is candidate for candidate in graph.abilities):
        return None
    if placement.permitted is not True:
        return placement.permitted
    seen = placement.observed
    if not seen or not seen.completed or seen.event not in ('rad', 'counter-placed'):
        return False
    modifiers = {m.key: m for m in graph.modifiers} if placement.applied else {}
    if any(key not in modifiers for key in placement.applied):
        return None
    replay = graph.replace_pending(edge, placement.proposed, [modifiers[k] for k in placement.applied])
    if replay.permitted is not True:
        return replay.permitted
    if replay != placement or not same_evidence(replay.observed, seen):
        return False
    # A pending proposal can be checked without selecting a recipient.
    # A path to that player's turn needs the actual selection and trigger.
    selected = selected_target(graph, edge, seen) if seen.participants else None
    incoming = seen.trigger
    heard = incoming.check(edge.trigger, holder=edge.object_id) if incoming and edge.trigger else None
    facts = seen.facts
    chooser = seen.participants.actor if seen.participants else facts.get('source_controller', 'you')
    return conjunction(
        (
            selected if edge.targets else True,
            heard if edge.trigger else True,
            _side(step.player, player, chooser) if step else None,
            compare_values('eq', facts.get('counter_kind'), 'rad'),
            compare_values('eq', _identity(facts.get('object')), player),
            compare_values('eq', facts.get('actor'), step.player) if step and step.player != 'either' else None,
            compare_values('gt', facts['amount'], 0, strict=True) if 'amount' in facts else True,
        )
    )


def _nonlands(mill: Observation, cards: Sequence[Observation]) -> tuple[bool | None, int | None]:
    """CR 701.17. The complete supplied batch may be shorter than the instruction."""
    facts = mill.facts
    port = Endpoint(
        event='card-milled', subject='deck', actor=facts['actor'], origin='library', token=False, fragment=''
    )
    checks = [compare_values('lte', len(cards), facts['amount']), True if facts['stack_identity'] else None]
    identities: set[str] = set()
    nonlands: list[str] = []
    for card in cards:
        move = card.facts
        identity = _identity(move.get('object'))
        if not card.completed or card.producer_key or card.cause or move.get('source') is not None:
            return False, None
        if card.trigger and not same_evidence(card.trigger, mill):
            return False, None
        checks.extend(
            (
                card.check(port, holder=None),
                compare_values('eq', _identity(move.get('stack_identity')), facts['stack_identity']),
                compare_values('eq', _identity(move.get('object_owner', move.get('owner'))), facts['object']),
            )
        )
        # CR 400.3. Both zones must belong to the player milling these cards.
        for field in ('owner', 'origin_player', 'destination_player'):
            if field in move:
                checks.append(compare_values('eq', _identity(move[field]), facts['object']))
        if identity is None:
            checks.append(None)
            continue
        if identity in identities:
            return False, None
        identities.add(identity)
        nonland = compile_fragment('-t:land')(card.objects.get(identity, {}))
        if nonland is None:
            checks.append(None)
        elif nonland:
            nonlands.append(identity)
    linked = conjunction(checks)
    return linked, population_size(tuple(nonlands)) if linked is True else None


def resolve(
    graph: CompiledGraph,
    placement: ReplacementOutcome | None,
    active: Member | None,
    step: Step | None,
    stack_identity: str | None,
    milled: Sequence[Observation] | None,
) -> Radiation:
    """CR 603.4. The placement supplies the recipient, never either later balance."""
    player = _identity(active.identity) if active else None
    triggers = conjunction(
        (
            _recipient(graph, placement, player, step),
            step.step == 'precombat-main' if step else None,
            active.kind == 'player' if active else None,
            compare_values('gt', active.facts.get('rad_counters'), 0, strict=True) if active else None,
        )
    )
    count = active.resolution.get('rad_counters') if active and active.resolution else None
    resolves = conjunction((triggers, compare_values('gt', count, 0, strict=True)))
    controller = player if triggers else None
    if not resolves or not step:
        return Radiation(placement, triggers, controller, resolves)

    # A placement is evidence for this route, never the cause of the mill.
    facts = {'object': player, 'actor': step.player, 'stack_identity': _identity(stack_identity)}
    mill = Observation('mill', dict(facts, amount=count), {})
    linked, amount = _nonlands(mill, milled) if milled is not None else (None, None)
    changes = ()
    if amount:
        changes = (
            Observation('life-loss-drain', dict(facts, amount=amount), {}, trigger=mill),
            Observation('counter-removed', dict(facts, amount=amount, counter_kind='rad'), {}, trigger=mill),
        )
    return Radiation(placement, triggers, controller, resolves, mill, linked, changes)
