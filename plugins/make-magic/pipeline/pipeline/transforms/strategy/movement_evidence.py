"""Derive CR 605.1a movement from the typed operations of one ability."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.card_rules import RESULT_ZONE, Endpoint
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_windows import PregameOption

if TYPE_CHECKING:
    from pipeline.transforms.strategy.direct_graph import CardCompilation
    from pipeline.transforms.strategy.event_evidence import Ability


def bound_library_move(output: Endpoint) -> bool | None:
    """A resolved result reference can prove movement even if its declaration lacked a zone.

    In particular a search supplies a card still in the library. Only the linked entry or
    exile establishes that transfer. A reveal from the very same selection has no destination.
    """
    destination = RESULT_ZONE.get(output.event, output.destination)
    if not output.origin or not destination:
        return None
    return (output.origin == 'library') != (destination == 'library')


def _transfer(ability: ac.Ability, effect: ev.ObjectResult | ev.EntryResult) -> bool | None:
    """Follow only a direct selection. Result references need a bound receipt to prove their zone."""
    subject = effect.subject
    destination = RESULT_ZONE.get(effect.event)
    if isinstance(subject, p.Object):
        objects = [subject]
    elif (
        isinstance(ability, ac.Selecting)
        and isinstance(subject, p.Ref)
        and isinstance(subject.origin, str)
        and not subject.via
        and subject.role in (None, 'subject')
    ):
        slots = [slot for slot in ability.targets if slot.id == subject.origin]
        if len(slots) != 1 or not isinstance(slots[0], (p.NamedParticipant, p.LibraryParticipant)):
            return None
        objects = [option for option in slots[0].options if isinstance(option, p.Object)]
    else:
        return None
    answers = set()
    for obj in objects:
        target = destination or obj.destination
        if not obj.zone or not target:
            return None
        answers.add((obj.zone == 'library') != (target == 'library'))
    return answers.pop() if len(answers) == 1 else None


def _movement(ability: ac.Ability, effect: ev.Effect, edges: list[Ability] | None) -> bool | None:
    """Neither viewing a library nor shuffling it alone moves cards across its boundary."""
    match effect:
        case ev.CountedResult():
            return effect.event in ('draw-a-card', 'mill')
        case ev.ObjectResult(subject=ev.Commander()):
            return False
        case ev.ShuffleInto() | ev.ObjectResult(event='card-put-into-hand' | 'card-milled'):
            return True
        case ev.ReturnToZone():
            return effect.destination == 'library'
        case ev.SearchResult():
            if effect.found and effect.found.destination in ('battlefield', 'exile'):
                return None
            return bool(effect.found and effect.found.destination == 'hand')
        case (
            ev.EntryResult()
            | ev.ObjectResult(
                event='card-exiled'
                | 'card-enters-graveyard'
                | 'card-moved-from-exile'
                | 'card-manifested'
                | 'card-cloaked'
            )
        ):
            if edges is None:
                return _transfer(ability, effect)
            # Bind through the compiler's exact result. An equal declaration from
            # another packet or another result on this action cannot supply it.
            answers = {
                bound_library_move(port)
                for edge in edges
                if edge.declaration is ability
                and edge.printed_result is effect
                and (port := edge.result_port(effect.event))
            }
            # A verified setup option binds this entry to the opening hand.
            # Ordinary self entries have no implicit zone of departure.
            if (
                answers == {None}
                and isinstance(effect, ev.EntryResult)
                and any(
                    edge.declaration is ability
                    and isinstance(rule := edge.printed_result, ev.RuleResult)
                    and isinstance(rule.rule, PregameOption)
                    and rule.rule.entry.origin == effect.result_id
                    for edge in edges
                )
            ):
                return False
            return answers.pop() if len(answers) == 1 else None
        case ev.ObjectResult(event='explore' | 'connive') | ev.PlayerResult(event='surveil' | 'discover'):
            return True
        case ev.ReplacementResult(replace=ev.PendingReplacement(disposition=ev.Substitute(result=ev.ObjectResult()))):
            # The displaced entry or graveyard move can originate in a library.
            return None
        case ev.RuleResult() | ev.ReplacementResult():
            # Provisions qualify other operations or govern nonlibrary zones.
            # Local alternatives have separate results. The remaining replacements
            # modify an occurrence without supplying a zone transfer.
            return False
        case ev.PlayResult(
            attribute='play-additional-land', additional_plays=int(), from_top=None, subject=p.Object(zone=None)
        ):
            return False
        case ev.PlayResult(subject=p.Object() as obj) | ev.SpellResult(subject=p.Spell() as obj):
            # These declarations also encode permissions. A library origin alone
            # cannot distinguish an authorized action from an exercised one.
            return False if obj.zone not in (None, 'library') else None
        case ev.ObjectResult(event='card-cycled') | ev.MissingResult() | ev.PlayResult() | ev.SpellResult():
            return None
        case _:
            return False


def library_movement(ability: ac.Ability, *, compilation: CardCompilation | None = None) -> bool | None:
    """Consider all modes and optional results, independently of which route is ultimately taken.

    CostEvent and AdditionalPayment restrict card payments to battlefield, hand or graveyard.
    Neither the price nor a selection by itself supplies a library transfer. A known transfer
    suffices to disqualify an activation. Absence requires complete evidence.

    For offline reconciliation pass a complete direct compilation of this exact
    packet. A failed compilation cannot certify a historical declaration.
    """
    if compilation is not None and (
        compilation.gaps
        or compilation.diagnostics
        or not any(edge.declaration is ability for edge in compilation.abilities)
    ):
        return None
    return _combined(ability, compilation.abilities if compilation is not None else None)


def _complete(ability: ac.ActivatedAbility, edges: list[Ability]) -> bool:
    """Require the exact result, including facts carried by other edges."""
    from pipeline.transforms.strategy.ability_lowering import explicit_selection_copy
    from pipeline.transforms.strategy.replacement_rules import has_local_pair

    owned = [edge for edge in edges if edge.declaration is ability]
    for index, effect in enumerate(ability.effects):
        if isinstance(effect, ev.ReplacementResult) and isinstance(effect.replace, ev.LocalReplacement):
            if not has_local_pair(owned, effect, index):
                return False
            continue
        suppliers = [edge for edge in owned if edge.result_index == index and edge.mode == effect.mode]
        if suppliers:
            if isinstance(effect, ev.ManaResult) and any(
                not edge.output
                or edge.output.event != effect.event
                or not edge.production
                or edge.production.symbol != effect.produced_symbol
                or edge.production.spell_filter != (effect.spell_filter or '')
                for edge in suppliers
            ):
                return False
            continue
        # A folded annotation uses the named creation's shared rule as its supplier.
        if (
            index
            and isinstance(creation := ability.effects[index - 1], ev.TokenResult)
            and explicit_selection_copy(creation, effect)
            and any(
                edge.printed_result is creation and edge.mode == effect.mode and edge.rule == creation.rule
                for edge in owned
            )
        ):
            continue
        return False
    return True


def _combined(ability: ac.Ability, edges: list[Ability] | None) -> bool | None:
    moves = {_movement(ability, effect, edges) for effect in ability.effects}
    if True in moves:
        return True
    if None in moves:
        return None
    if CANONICAL and isinstance(ability, ac.ActivatedAbility):
        modes = {effect.mode for effect in ability.effects}
        if ability.choices and any(option.id not in modes for option in ability.choices.options):
            return None
        if edges is not None and not _complete(ability, edges):
            return None
    return False


def activation_movement(
    ability: ac.ActivatedAbility, edges: list[Ability], lines: list[str], gaps: set[int]
) -> bool | None:
    """Only a complete activation can rule out a transfer across all its alternatives."""
    from pipeline.transforms.strategy.result_table import mode_line, roll_ranges

    # A withheld mode or die row may have no declaration and therefore no edge.
    required = set(roll_ranges(lines, ability.line))
    for n in range(ability.line + 1, len(lines) + 1):
        if not mode_line(lines[n - 1]):
            break
        required.add(n)
    cited = {e.line for e in edges if e.declaration is ability and e.result_index is not None}
    moves = _combined(ability, edges)
    if moves is False and (not required <= cited or gaps.intersection(cited | {ability.line})):
        return None
    return moves
