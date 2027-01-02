"""Static source-linked Aura restrictions and actual-cast cleanup dependencies.

These provisions refine existing Events. They never emit a return, grant,
attachment or sacrifice, and their queries do not simulate a game.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, sorcery_timing
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pipeline.transforms.strategy.ability_compiler import Receipt
    from pipeline.transforms.strategy.ability_contract import Ability, Extraction, Step, Trigger
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.ability_resolution import Supply
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.instructions import Effect
    from pipeline.transforms.strategy.typed_guards import PredicateContext


class AuraSourceRecheck(p.Closed):
    """An intervening source-presence condition gates the whole owning ability."""

    kind: Literal['aura-source-recheck']
    clause: p.Text
    source: p.DirectRef
    zone: Literal['battlefield']
    boundaries: list[Literal['trigger', 'resolution']]


class AuraLinkedEnchant(p.Closed):
    """Restrict an existing enchant grant to its own source's returned creature.

    The optional removal describes the original enchant restriction independently
    of the new grant. The selected creature card and returned permanent remain
    distinct identities across the move.
    """

    kind: Literal['aura-linked-enchant']
    clause: p.Text
    source: p.DirectRef
    returned: p.Operation[Literal['subject']]
    grant: p.Operation[Literal['action']]


class AuraEnchantLoss(p.Closed):
    """Remove exactly the original enchant restriction, independently of a return."""

    kind: Literal['aura-enchant-loss']
    clause: p.Text
    source: p.DirectRef
    removed: p.Object


class AuraSubtypeSetting(p.Closed):
    """Refine a type-granted Event as replacing only enchantment subtypes."""

    kind: Literal['aura-subtype-setting']
    clause: p.Text
    grant: p.Operation[Literal['action']]
    subtype: Literal['Aura']
    operation: Literal['set-enchantment-subtypes']
    preserve_other_types: Literal[True]


class AuraOffTimingCleanup(p.Closed):
    """Actual cast circumstances, rather than permission used, create the delay."""

    kind: Literal['aura-off-timing-cleanup']
    clause: p.Text
    sacrifice: p.Operation[Literal['action']]
    baseline: Literal['sorcery']
    schedule: Literal['next-cleanup']
    identifies: Literal['permanent-that-spell-became']


type Rule = AuraSourceRecheck | AuraLinkedEnchant | AuraEnchantLoss | AuraSubtypeSetting | AuraOffTimingCleanup


def _self(ref: p.Ref) -> bool:
    """No source-relative claim may silently bind a player or transformed object."""
    return ref.origin == 'self' and ref.role in (None, 'subject', 'source') and ref.via is None


def source_entry(triggers: Sequence[Trigger | Step]) -> bool:
    """Every alternative must observe the same source entering the battlefield."""
    from pipeline.transforms.strategy.ability_contract import Trigger

    return bool(triggers) and all(
        isinstance(t, Trigger) and t.match.subject == 'self' and t.match.event.endswith('enters-battlefield')
        for t in triggers
    )


def _result(ability: Ability, name: str):
    """Require exactly one executable named result in the owning declaration."""
    found = [e for e in ability.effects if e.result_id == name]
    if len(found) != 1:
        raise ValueError('Aura relation needs one named result in this ability')
    return found[0]


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Check typed relationships without interpreting the cited English clause."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not 0 <= index < len(ability.effects):
        raise ValueError('Aura provision result index is outside its ability')
    effect = ability.effects[index]
    if getattr(effect, 'rule', None) != rule:
        raise ValueError('Aura rule does not belong to its claimed effect')
    if not 0 < ability.line <= len(lines):
        raise ValueError('Aura provision has no source line')
    if isinstance(rule, AuraSourceRecheck):
        if not isinstance(ability, ac.TriggeredAbility) or not _self(rule.source):
            raise ValueError('Source recheck belongs to a source-triggered ability')
        if rule.boundaries != ['trigger', 'resolution']:
            raise ValueError('Intervening source condition must check both boundaries')
        if not source_entry(ability.triggers):
            raise ValueError('Source recheck needs the source entry trigger')
    elif isinstance(rule, AuraLinkedEnchant):
        if not isinstance(ability, ac.TriggeredAbility) or not ability.id or not _self(rule.source):
            raise ValueError('Linked enchant requires its named source entry ability')
        returned = _result(ability, rule.returned.origin)
        grant = _result(ability, rule.grant.origin)
        if not isinstance(returned, ev.ReturnToPlay) or not isinstance(grant, ev.GrantResult):
            raise ValueError('Enchant relation needs a battlefield return and ability grant')
        if grant.granted_keyword != 'enchant' or not isinstance(grant.subject, p.Ref) or not _self(grant.subject):
            raise ValueError('Linked enchant must grant enchant to this source')
        if not any(
            isinstance(e, ev.AttachmentResult)
            and isinstance(e.source, p.Ref)
            and _self(e.source)
            and isinstance(e.recipient, p.Ref)
            and e.recipient.origin == returned.result_id
            and (not CANONICAL or (e.recipient.role in (None, 'subject') and e.recipient.via is None))
            for e in ability.effects
        ):
            raise ValueError('Linked enchant requires attachment to that same returned creature')
    elif isinstance(rule, AuraEnchantLoss):
        from pipeline.transforms.strategy.fragments import object_fragment

        if not isinstance(ability, ac.TriggeredAbility) or not _self(rule.source):
            raise ValueError('Enchant loss needs a source-triggered ability')
        object_fragment(rule.removed.fragment)
    elif isinstance(rule, AuraSubtypeSetting):
        grant = _result(ability, rule.grant.origin)
        if (
            not isinstance(grant, ev.TypeGrantResult)
            or (grant.granted_type or '').casefold() != 'aura'
            or not isinstance(grant.subject, p.Ref)
            or not _self(grant.subject)
        ):
            raise ValueError('Aura subtype setting must refine this source type grant')
    else:
        if not isinstance(ability, ac.TriggeredAbility) or ability.created_by is not None:
            observed = f'kind={ability.kind}'
            if isinstance(ability, ac.TriggeredAbility) and ability.created_by:
                observed += f', created_by={ability.created_by.model_dump_json()}'
            raise RuleViolation(
                'Cleanup depends on actual casting, not a permission action',
                code='cleanup-cast-dependency',
                expected='kind=triggered, created_by=null. The actual cast timing establishes the cleanup trigger.',
                observed=observed,
            )
        if (
            len(ability.triggers) != 1
            or not isinstance(ability.triggers[0], ac.Step)
            or ability.triggers[0].step != 'cleanup'
        ):
            raise ValueError('Off-timing sacrifice needs a cleanup schedule')
        sacrifice = _result(ability, rule.sacrifice.origin)
        if (
            not isinstance(sacrifice, ev.ObjectResult)
            or sacrifice.event != 'permanent-sacrificed'
            or not isinstance(sacrifice.subject, p.Ref)
            or not _self(sacrifice.subject)
        ):
            raise ValueError('Cleanup must sacrifice the permanent this spell became')


def missing_supplier(edge: Edge, earlier: Sequence[Edge]) -> str | None:
    """A named grant, return or sacrifice can fail qualification independently of its modifier."""
    from pipeline.transforms.strategy.ability_events import RuleResult

    if not isinstance(result := edge.printed_result, RuleResult):
        return None
    rule = result.rule
    if isinstance(rule, AuraLinkedEnchant):
        names = (rule.grant.origin, rule.returned.origin)
    elif isinstance(rule, AuraSubtypeSetting):
        names = (rule.grant.origin,)
    elif isinstance(rule, AuraOffTimingCleanup):
        names = (rule.sacrifice.origin,)
    else:
        return None
    admitted = {
        e.printed_result.result_id
        for e in earlier
        if e.declaration is edge.declaration
        and e.source_id == edge.source_id
        and e.action_id == edge.action_id
        and e.route_index == edge.route_index
        and e.output
        and e.printed_result
    }
    return next((name for name in names if name not in admitted), None)


@dataclass(frozen=True)
class AuraSourceWitness:
    """Occurrence identity survives neither leaving nor reentering the battlefield."""

    source: str | None
    observed_source: str | None
    at_trigger: bool | None
    at_resolution: bool | None
    source_position: int | None = None


@dataclass(frozen=True)
class AuraReturnWitness:
    """A witnessed result route binds its producing occurrence and named action."""

    source: str | None
    returning_source: str | None
    returning_ability: str | None
    return_result: str | None
    returned: str | None
    candidate: str | None
    return_succeeded: bool | None
    source_position: int | None = None
    candidate_type_line: str | None = None
    candidate_zone: p.Zone | None = None
    at_trigger: bool | None = None
    at_resolution: bool | None = None


@dataclass(frozen=True)
class AuraCastWitness:
    """Actual casting and spell-to-permanent lineage are independent of flash."""

    spell: str | None
    observed_spell: str | None
    permanent: str | None
    source_permanent: str | None
    was_cast: bool | None
    present: bool | None
    had_priority: bool | None
    own_main_phase: bool | None
    empty_stack: bool | None
    source_position: int | None = None
    cast_by_you: bool | None = None


@dataclass(frozen=True)
class AuraDecision:
    """A conditional static answer keeps the exact declaration and dependencies."""

    bound: BoundProvision
    possible: bool | None
    dependencies: tuple[str, ...]


def _owning(bound: BoundProvision) -> Rule:
    """An intrinsic declaration and its compiled branch must own this exact rule."""
    if not bound.authentic():
        raise ValueError('Aura provision does not match its compiled source route')
    rule = bound.rule
    if not isinstance(
        rule, (AuraSourceRecheck, AuraLinkedEnchant, AuraEnchantLoss, AuraSubtypeSetting, AuraOffTimingCleanup)
    ):
        raise ValueError('Expected a bound Aura provision')
    return rule


def _same(a: str | None, b: str | None) -> bool | None:
    return None if not a or not b else compare_values('eq', a, b)


def _all(values: tuple[bool | None, ...]) -> bool | None:
    return conjunction(values)


def _position(expected: int, observed: int | None) -> bool | None:
    return None if observed is None else expected == observed


def _creature(type_line: str | None) -> bool | None:
    if type_line is None:
        return None
    from pipeline.transforms.strategy.fragments import compile_fragment

    return compile_fragment('t:creature')({'type_line': type_line})


def remaining_enchants(bound: BoundProvision, restrictions: tuple[p.Object, ...]) -> tuple[p.Object, ...]:
    """Project the conditional ability loss; this does not establish resolution."""
    rule = _owning(bound)
    if not isinstance(rule, AuraEnchantLoss):
        raise ValueError('Enchant removal needs its own bound loss provision')
    return tuple(r for r in restrictions if r != rule.removed)


def evaluate(
    bound: BoundProvision,
    witness: AuraSourceWitness | AuraReturnWitness | AuraCastWitness,
    *,
    result_eligible: bool | None = None,
) -> AuraDecision:
    """Evaluate only supplied facts on this bound declaration; missing facts stay unknown.

    True means conditional eligibility, never evidence that an ability resolved,
    a payment occurred or a delayed trigger actually fired.
    """
    rule = _owning(bound)
    if isinstance(rule, AuraSourceRecheck) and isinstance(witness, AuraSourceWitness):
        checks = (
            _position(bound.position, witness.source_position),
            _same(witness.source, witness.observed_source),
            witness.at_trigger,
            witness.at_resolution,
        )
        dependencies = ('source-at-trigger', 'same-source-at-resolution')
    elif isinstance(rule, AuraLinkedEnchant) and isinstance(witness, AuraReturnWitness):
        checks = (
            _position(bound.position, witness.source_position),
            _creature(witness.candidate_type_line),
            _same('battlefield', witness.candidate_zone),
            witness.at_trigger,
            witness.at_resolution,
            _same(witness.source, witness.returning_source),
            _same(bound.declaration.id, witness.returning_ability),
            _same(rule.returned.origin, witness.return_result),
            _same(witness.returned, witness.candidate),
            witness.return_succeeded,
        )
        dependencies = (
            'source-at-trigger',
            'same-source-at-resolution',
            rule.returned.origin,
            rule.grant.origin,
        )
    elif isinstance(rule, AuraOffTimingCleanup) and isinstance(witness, AuraCastWitness):
        normal = sorcery_timing(witness.had_priority, witness.own_main_phase, witness.empty_stack)
        outside = None if normal is None else not normal
        checks = (
            _position(bound.position, witness.source_position),
            witness.cast_by_you,
            _same(witness.spell, witness.observed_spell),
            _same(witness.permanent, witness.source_permanent),
            witness.was_cast,
            witness.present,
            outside,
        )
        dependencies = (
            'actual-cast',
            'spell-became-permanent',
            'next-cleanup',
            rule.sacrifice.origin,
        )
    else:
        raise ValueError('Aura witness does not match the bound provision')
    return AuraDecision(bound, _all((*checks, result_eligible)), ('owning-result-eligible', *dependencies))


def set_subtypes(
    bound: BoundProvision,
    types: tuple[str, ...],
    subtypes: tuple[str, ...],
    *,
    enchantment_subtypes: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Project the conditional subtype change; this does not establish resolution."""
    rule = _owning(bound)
    if not isinstance(rule, AuraSubtypeSetting):
        raise ValueError('Subtype setting requires a bound Aura subtype provision')
    from pipeline.transforms.strategy.fragments import _SOURCES

    known = {s.casefold() for s in _SOURCES['enchantment_types']}
    actual = {s.casefold() for s in subtypes if s.casefold() in known}
    supplied = {s.casefold() for s in enchantment_subtypes}
    if 'enchantment' not in {t.casefold() for t in types} or supplied != actual:
        raise ValueError('Subtype setting needs the complete enchantment subtype classification')
    return types, (*tuple(s for s in subtypes if s.casefold() not in actual), 'Aura')


def entry_link(ability: Ability, lines: tuple[str, ...]) -> AuraLinkedEnchant | None:
    """Authorize only a fully typed source-entry enchant transition, before lowering."""
    links = [
        (n, rule)
        for n, e in enumerate(ability.effects)
        if isinstance(rule := getattr(e, 'rule', None), AuraLinkedEnchant)
    ]
    if not links:
        return None
    if len(links) != 1:
        raise ValueError('An Aura entry needs one linked enchant restriction')
    if CANONICAL:
        from pipeline.transforms.strategy import ability_events as ev
        from pipeline.transforms.strategy.ability_contract import TriggeredAbility

        # This link requires battlefield presence. Other source predicates can allow more zones.
        presence = [r for r in ability.requires if isinstance(r, ev.SourcePresence)]
        zones = get_args(ev.PresenceFacts.model_fields['source_zone'].annotation)
        if (
            not isinstance(ability, TriggeredAbility)
            or not source_entry(ability.triggers)
            or len(presence) != 1
            or not zones
            or presence[0].matches(None) is not None
            or any(presence[0].matches(zone) is not (zone == 'battlefield') for zone in zones)
        ):
            raise ValueError('A linked enchant requires battlefield presence on its source entry trigger')
        relations = links
    else:
        rechecks = [
            (n, rule)
            for n, e in enumerate(ability.effects)
            if isinstance(rule := getattr(e, 'rule', None), AuraSourceRecheck)
        ]
        if len(rechecks) != 1:
            raise ValueError('An Aura entry needs its whole-action source recheck')
        relations = [*links, *rechecks]
    for n, rule in relations:
        validate(rule, ability, n, lines)
        source = ability.source_clause or lines[(ability.effects[n].line or ability.line) - 1]
        if rule.clause not in source:
            raise ValueError('Aura relation needs its exact source citation')
    return links[0][1]


def initial_enchant(ability: Ability, lines: tuple[str, ...]) -> Supply | None:
    """The removed restriction selects the original enchanted object before its move."""
    if entry_link(ability, lines) is None:
        return None
    losses = [
        (n, rule)
        for n, e in enumerate(ability.effects)
        if isinstance(rule := getattr(e, 'rule', None), AuraEnchantLoss)
    ]
    if not losses:
        return None
    if len(losses) != 1:
        raise ValueError('The original enchant restriction must be unambiguous')
    n, rule = losses[0]
    validate(rule, ability, n, lines)
    if rule.clause not in (ability.source_clause or lines[(ability.effects[n].line or ability.line) - 1]):
        raise ValueError('Enchant loss needs its exact source citation')
    from pipeline.transforms.strategy.ability_resolution import participant

    return participant(rule.removed)


def cleanup_clause(ability: Ability, text: str) -> str | None:
    """Recognize the explicit actual-cast dependency, never a generic embedded schedule."""
    rules = [
        (n, rule)
        for n, e in enumerate(ability.effects)
        if isinstance(rule := getattr(e, 'rule', None), AuraOffTimingCleanup)
    ]
    if not rules:
        return None
    if len(rules) != 1:
        raise ValueError('An actual-cast cleanup has one timing dependency')
    from pipeline.transforms.strategy.corpus_rules import _printed

    printed = _printed(text)
    clause = ability.source_clause
    n, rule = rules[0]
    validate(rule, ability, n, ('',) * (ability.line - 1) + (text,))
    if not clause or not printed.endswith('. ' + clause) or rule.clause not in clause:
        raise ValueError('Actual-cast cleanup needs its complete trailing source clause')
    return clause


def departure_creator(
    ability: Ability,
    index: int,
    document: Extraction,
    visible: dict[str, list[Supply]],
    evidence: Mapping[str, Receipt],
    lines: tuple[str, ...],
) -> str | None:
    """Bind a source-departure delayed sacrifice to the creating Aura return receipt."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.corpus_rules import _printed

    if not isinstance(ability, ac.TriggeredAbility) or not ability.created_by:
        return None
    creators = [(i, a) for i, a in enumerate(document.abilities[:index]) if a.id == ability.created_by.origin]
    if len(creators) != 1:
        return None
    creator_index, creator = creators[0]
    link = entry_link(creator, lines)
    if link is None:
        return None
    if ability.line != creator.line or ability.created_by.role not in (None, 'action') or ability.created_by.via:
        raise ValueError('An Aura departure trigger needs its same-line creating action')
    if len(ability.triggers) != 1 or not isinstance(ability.triggers[0], ac.Trigger):
        raise ValueError('Aura departure needs one source-leaves trigger')
    trigger = ability.triggers[0]
    if trigger.match.event != 'permanent-leaves-battlefield' or trigger.match.subject != 'self' or trigger.same_as:
        raise ValueError('Aura departure observes this source, not the returned creature')
    if not ability.source_clause or not _printed(lines[ability.line - 1]).endswith('. ' + ability.source_clause):
        raise ValueError('Aura departure needs its complete trailing source clause')
    if len(ability.effects) != 1:
        raise ValueError('Aura departure must preserve its one linked sacrifice')
    sacrifice = ability.effects[0]
    if (
        not isinstance(sacrifice, ev.ObjectResult)
        or sacrifice.event != 'permanent-sacrificed'
        or not isinstance(sacrifice.subject, p.Ref)
        or sacrifice.subject.origin != link.returned.origin
        or sacrifice.subject.role not in (None, 'subject')
        or sacrifice.subject.via
    ):
        raise ValueError('Aura departure must sacrifice its own returned occurrence')
    supplies = visible.get(link.returned.origin, [])
    if len(supplies) != 1:
        raise ValueError('Aura departure requires its admitted return result')
    supply = supplies[0]
    if not supply.receipt:
        raise ValueError('Aura departure requires a bound return receipt')
    receipt = evidence.get(supply.receipt)
    if (
        supply.event != 'recursion-from-graveyard'
        or not supply.receipt
        or not receipt
        or receipt.ability != creator_index
        or receipt.effect is None
        or not 0 <= receipt.effect < len(creator.effects)
        or creator.effects[receipt.effect].result_id != link.returned.origin
    ):
        raise ValueError('Aura departure cannot borrow another action return')
    return supply.receipt


def sacrifice_control(ability: Ability, effect: Effect, name: str | None, *, departure: bool) -> Effect:
    """The delayed trigger identifies the permanent. Its current controller sacrifices it."""
    from pipeline.transforms.strategy.bindings import Guard

    output = effect.output
    if not output or output.event != 'permanent-sacrificed':
        return effect
    if not departure and not any(
        isinstance(rule := getattr(sibling, 'rule', None), AuraOffTimingCleanup) and rule.sacrifice.origin == name
        for sibling in ability.effects
    ):
        return effect
    guard = Guard(condition='event.actor == event.object_controller')
    port = output.model_copy(update={'actor': 'either', 'guards': [*output.guards, guard]})
    return effect.model_copy(update={'output': port})


def linked_return(graph: CompiledGraph, edge: Edge) -> Edge | None:
    """Find the admitted return shared by the attachment and the delayed sacrifice."""
    if (
        not edge.from_results
        or not edge.output
        or edge.output.event not in ('permanent-attached', 'permanent-sacrificed')
    ):
        return None
    suppliers = graph.dependency_roles(edge).get('subject', ())
    if len(suppliers) != 1 or not (move := suppliers[0]) or not (result := move.printed_result):
        return None
    if any(
        isinstance(bound.rule, AuraLinkedEnchant)
        and bound.declaration is move.declaration
        and bound.edge.source_id == move.source_id
        and bound.edge.route_index == move.route_index
        and bound.rule.returned.origin == result.result_id
        for bound in graph.provisions
    ):
        return move
    return None


def returned_subject(move: Edge, context: PredicateContext | None, proposed: str | None) -> bool | None:
    """A completed return binds one battlefield occurrence regardless of later type or control."""
    if not context or not move.output:
        return None
    return conjunction(
        (
            None if context.completed_key is None else context.completed_key == move.key,
            None if context.cause is None else context.cause == move.source_id,
            None if context.action is None else context.action == move.source_id,
            _same(context.event, move.output.event),
            _same(context.facts.get('source'), move.object_id),
            _same(context.facts.get('destination'), 'battlefield'),
            _same(context.facts.get('object'), proposed),
        )
    )


def pending_use(graph: CompiledGraph, edge: Edge, pending: Observation) -> bool | None:
    """Check the current recipient separately from the creator receipt, when supplied."""
    from pipeline.transforms.strategy.replacement_rules import _same_seat

    facts = pending.facts
    controller = facts.get('source_controller')
    delayed = CANONICAL and pending.event == 'permanent-sacrificed' and 'source_controller' in facts
    if delayed and any(
        isinstance(bound.rule, AuraOffTimingCleanup)
        and bound.declaration is edge.declaration
        and bound.edge.source_id == edge.source_id
        and edge.printed_result
        and bound.rule.sacrifice.origin == edge.printed_result.result_id
        for bound in graph.provisions
    ):
        # The static ability creates this delay on the actual cast. Changing
        # who controls the resulting permanent changes only who sacrifices it.
        cast = pending.cast_payment
        if not cast:
            return None
        return conjunction(
            (
                cast.matches(spell=edge.object_id, cast_id=facts.get('cast_id'), caster=facts.get('caster')),
                _same(cast.cast_id, facts.get('cast_id')),
                _same_seat(controller, cast.caster),
            )
        )
    move = linked_return(graph, edge)
    if not move:
        return True
    key = pending.facts.get('object')
    if not isinstance(key, str) or not key:
        return None
    current = pending.resolution if pending.resolution is not None else pending.objects
    row = current.get(key, {})
    tests: list[bool | None] = []
    if 'zone' in row:
        tests.append(_same(row['zone'], 'battlefield'))
    trigger = pending.trigger
    if pending.event == 'permanent-attached':
        tests.append(_creature(row.get('type_line')))
    if delayed:
        # CR 603.7e. The completed return identifies the creating entry
        # ability. The departing Aura's last controller is a different role.
        returned = trigger.trigger if trigger else None
        entry = returned.trigger if returned else None
        if not returned or not entry or not move.trigger:
            tests.append(None)
        else:
            tests.append(entry.check(move.trigger, holder=move.object_id))
            creator = returned.facts.get(
                'source_controller', entry.facts.get('object_controller', entry.facts.get('actor'))
            )
            tests.append(_same_seat(controller, creator))
    if trigger and edge.trigger:
        tests.append(trigger.check(edge.trigger, holder=edge.object_id))
        if pending.event == 'permanent-sacrificed' and trigger.trigger:
            tests.append(returned_subject(move, trigger.trigger.context(), key))
    return conjunction(tests)
