"""Corroborate static restrictions on the owning action or result and test proposed facts."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from types import EllipsisType
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.cel_program import compile_condition
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COUNTS
from pipeline.transforms.strategy.event_evidence import Ability, Observation, SourceAbilityId
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_characteristics import CharacteristicsBase
from pipeline.transforms.strategy.provision_land import LandRule
from pipeline.transforms.strategy.provision_regulation import Rule as ActionRule
from pipeline.transforms.strategy.source_citations import citation_body
from pipeline.transforms.strategy.typed_guards import PredicateContext, _citation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


@dataclass(frozen=True, slots=True)
class ChapterCrossing:
    """One lore placement can cross more than one printed chapter."""

    threshold: int
    kind: Literal['chapter-crossing'] = 'chapter-crossing'


@dataclass(frozen=True, slots=True)
class OnceOwnTurn:
    """The paid offer verifier corroborates the full prefix on this permission."""

    clause: str
    kind: Literal['once-own-turn'] = 'once-own-turn'


def station_band(lines: list[str], line: int) -> str | None:
    """CR 722.2b. A band includes subsequent lines up to the next symbol on this face."""
    band = None
    for text in reversed(lines[:line]):
        if text == '//':
            break
        if band is None and (match := re.search(r'(?:^| \| )(\d+\+) \| ', text)):
            band = match[1]
        if _printed(text).casefold() == 'station':
            return band
    return None


def _body(text: str, clause: str | None) -> str:
    """An enclosing action cannot borrow an embedded ability's restriction."""
    printed = _printed(text).split('"')
    if clause and clause in printed[1::2]:
        return clause
    return '"'.join(printed[::2])


def _intervening_clause(body: str) -> str | None:
    """CR 603.4 puts the condition immediately after the trigger, before any offer."""
    match = re.match(r'^(?:[^,.]+ — )?(?:when|whenever|at) [^,.]+, (if [^,.]+), ', body, re.I)
    if match and match[1].casefold() != 'if you do':
        return match[1]
    return None


_CountKind = Literal['players-lost', 'unspent-mana', 'charge-counters']


@dataclass(frozen=True, slots=True)
class _PrintedLimit:
    """Identify the evidence window without choosing a comparison for the author."""

    kind: _CountKind | Literal['sorcery-timing']
    clause: str
    minimum: int | None = None

    @property
    def field(self) -> str:
        if CANONICAL and self.kind == 'charge-counters':
            return 'holder.counters["charge"]'
        return 'event.' + self.kind.replace('-', '_')

    @property
    def condition(self) -> str:
        return ev.SORCERY_TIMING if self.minimum is None else f'{self.field} >= {self.minimum}'


def _threshold(kind: _CountKind, clause: str, number: str) -> _PrintedLimit:
    """Require a supported, positive count in the citation even when the CEL is valid."""
    value = int(number) if number.isdecimal() else _COUNTS.get(number.casefold())
    if value is None or value < 1:
        raise ValueError('Unknown threshold')
    return _PrintedLimit(kind, clause, value)


def _limit_citations(action: ac.Ability, lines: list[str]) -> tuple[_PrintedLimit, ...]:
    """Recognize the printed evidence for a declared limit, scoped to its owning clause."""
    body = _body(lines[action.line - 1], action.source_clause)
    if isinstance(action, ac.ActivatedAbility) and (
        match := re.search(r'(?:^|\. )(Activate only as a sorcery(?:\.|$))', body, re.I)
    ):
        return (_PrintedLimit('sorcery-timing', match[1]),)
    if isinstance(action, ac.TriggeredAbility):
        match = re.search(r'^[^,]+, (if (\w+) or more players have lost the game), ', body, re.I)
        if match:
            return (_threshold('players-lost', match[1], match[2]),)
    if isinstance(action, ac.StaticAbility):
        match = re.search(r'\b(as long as you have (\w+) or more unspent mana)\.?$', body, re.I)
        limits = []
        if match:
            limits.append(_threshold('unspent-mana', match[1], match[2]))
        if band := station_band(lines, action.line):
            limits.append(_threshold('charge-counters', band, band[:-1]))
        return tuple(limits)
    return ()


class DerivedRestriction(ev.ActionRestriction):
    """A shared rule supplied this guard. It is never evidence of an authored CEL program."""

    provenance: Literal['shared-rule']


def _shared_limit(limit: _PrintedLimit) -> DerivedRestriction:
    return DerivedRestriction(kind=limit.kind, clause=limit.clause, condition=limit.condition, provenance='shared-rule')


def station_property(citation: ac.Keyword, lines: list[str]) -> ev.ActionRestriction | None:
    """A printed property in a Station band belongs to that band on this face."""
    from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS

    if (
        not isinstance(citation.keyword, ac.PrintedKeyword)
        or citation.keyword.clause.casefold() not in _NEIGHBORS
        or not (band := station_band(lines, citation.line))
    ):
        return None
    limit = _threshold('charge-counters', band, band[:-1])
    if citation.conditions and citation.conditions != [band]:
        raise ValueError('A Station property may cite only its own charge band')
    if not citation.requires:
        return _shared_limit(limit)
    if not _matches_limits(citation.restrictions, (limit,)) or len(citation.requires) != 1:
        raise ValueError('A Station property needs its own charge restriction')
    rule = citation.requires[0]
    assert isinstance(rule, ev.ActionRestriction)
    return rule


def printed_limits(action: ac.Ability, lines: list[str]) -> tuple[ev.ActionRestriction, ...]:
    """Supply guards for offline migration of declarations without restrictions."""
    return tuple(
        ev.ActionRestriction(kind=limit.kind, clause=limit.clause, condition=limit.condition)
        for limit in _limit_citations(action, lines)
    )


def _paid_offer(action: ac.Ability) -> bool:
    return (
        isinstance(action, ac.StaticAbility)
        and bool(action.payments)
        and any(isinstance(e, ev.SpellResult) and e.event == 'spell-cast' for e in action.effects)
    )


def _cited_change(action: ac.Ability, result: ev.StatChangeResult, text: str, name: str | None) -> bool:
    """Corroborate a fixed delta and its own expiry on one instruction.

    Resolve selection, cardinality and eligibility through the declared
    Participant. A joint expiry also needs a grant on the same paid route.
    """
    from pipeline.transforms.strategy.ability_participants import Object
    from pipeline.transforms.strategy.participant_assignments import named_participant

    subject = result.subject
    if (
        not isinstance(action, ac.Selecting)
        or not isinstance(subject, ev.Ref)
        or subject.role not in (None, 'subject')
        or subject.via
        or result.delta.per
        or sum(isinstance(e, ev.StatChangeResult) for e in action.effects) != 1
    ):
        return False
    pair = f'{result.delta.power:+d}/{result.delta.toughness:+d}'
    before, marker, after = text.casefold().partition(f' {pair} ')
    if not marker or text.count(pair) != 1 or len(re.findall(r'\bgets? ', text, re.I)) != 1:
        return False
    suffix = after.partition('.')[0]
    expiry = 'until end of turn'
    if suffix != expiry:
        grants = [
            g
            for g in action.effects
            if isinstance(g, ev.GrantResult)
            and g.granted_keyword
            and g.until == 'end-of-turn'
            and g.payment == result.payment
            and g.mode == result.mode
            and (g.line or action.line) == (result.line or action.line)
        ]
        if len(grants) != 1 or not grants[0].granted_keyword:
            return False
        keyword = grants[0].granted_keyword.replace('-', ' ')
        if not suffix.startswith('and ') or not suffix.endswith(f' {keyword} {expiry}'):
            return False
    if subject.origin == 'self':
        return bool(
            name
            and not isinstance(action, ac.SpellAbility)
            and before.endswith(
                tuple(f'{who} gets' for who in (name.casefold(), name.partition(',')[0].casefold(), 'this creature'))
            )
        )
    slots = [named_participant(t) for t in action.targets if t.id == subject.origin]
    if (
        len(slots) != 1
        or not isinstance(obj := slots[0].eligible, Object)
        or obj.zone != 'battlefield'
        or obj.fragment != 't:creature'
    ):
        return False
    if slots[0].targeting:
        if before.endswith('they each get'):
            return any(
                isinstance(e, ev.ObjectResult)
                and e.subject == subject
                and e.mode == result.mode
                and e.payment == result.payment
                for e in action.effects[: action.effects.index(result)]
            )
        holder = ' you control' if obj.controller == 'you' else ''
        return before.endswith(f'target creature{holder} gets') and obj.controller in ('you', 'either', None)
    if obj.controller != 'you' or slots[0].count.kind != 'each':
        return False
    # A qualified subgroup cannot supply a citation for the entire pool.
    return bool(re.fullmatch(r'(?:[^,]+(?:, | — |: ))?creatures you control get', before))


def printed_duration(
    action: ac.Ability, result: ev.Effect, lines: list[str], *, source_name: str | None = None
) -> tuple[ev.Restriction, ...]:
    """A duration qualifies a change, never unrelated actions on the same line."""
    line = result.line or action.line
    text = _body(lines[line - 1], action.source_clause if line == action.line else None)
    if isinstance(result, ev.ObjectResult) and result.event == 'creature-goaded':
        match = re.search(r'\b(as long as this [\w -]+ remains on the battlefield), [^.]*\bgoaded\b', text, re.I)
        if match:
            return (ev.DurationRestriction(kind='duration', clause=match[1], until='while-source-on-battlefield'),)
    if isinstance(result, ev.StatChangeResult) and not isinstance(action, ac.StaticAbility):
        # Check the declared pair as a unit. Another effect's duration, a
        # different magnitude or a per-member bonus cannot supply this proof.
        from pipeline.transforms.strategy.ability_participants import Object
        from pipeline.transforms.strategy.participant_assignments import named_participant

        if result.restrictions and _cited_change(action, result, text, source_name):
            return (ev.DurationRestriction(kind='duration', clause='until end of turn', until='end-of-turn'),)
        delta = result.delta
        clause = f'gets {delta.power:+d}/{delta.toughness:+d} until end of turn'
        if (
            delta.per is not None
            or not isinstance(action, ac.Selecting)
            or len(action.targets) != 1
            or not (slot := named_participant(action.targets[0])).targeting
            or not isinstance(slot.eligible, Object)
            or slot.eligible.zone != 'battlefield'
            or slot.eligible.fragment != 't:creature'
            or not isinstance(result.subject, ev.Ref)
            or result.subject.origin != action.targets[0].id
            or result.subject.via
            or result.subject.role not in (None, 'subject')
            or not re.search(r'(?:^|: |\. )Target creature ' + re.escape(clause) + r'\.(?: |$)', text, re.I)
            or text.casefold().count('gets ') != 1
        ):
            targets = action.targets if isinstance(action, ac.Selecting) else []
            raise RuleViolation(
                'A resolved stat change needs its own printed, bounded duration',
                code='stat-duration',
                expected='A self or battlefield creature change. The printed magnitude and '
                'end-of-turn duration must match that effect without a per-member adjustment.',
                observed=f'{clause!r}, per member={delta.per is not None}, '
                f'target ids={[t.id for t in targets]}, subject={result.subject.model_dump(by_alias=True)}',
            )
        return (ev.DurationRestriction(kind='duration', clause='until end of turn', until='end-of-turn'),)
    if isinstance(result, ev.TypeGrantResult):
        match = re.search(r'\bbecomes? [^.]*(until end of turn)\b', text, re.I)
        if not match:
            # A leading time clause qualifies the change within that
            # instruction. It cannot bridge a sentence or a later activation.
            match = re.search(r'(?:^|: |\. )(until end of turn), [^.:]*\bbecomes?\b', text, re.I)
        if match:
            return (ev.DurationRestriction(kind='duration', clause=match[1], until='end-of-turn'),)
    return ()


def _matches_limits(declared: tuple[ev.Restriction, ...], printed: tuple[_PrintedLimit, ...]) -> bool:
    """Check every operand against its window. Sorcery timing also needs proof of all three rules."""
    if len(declared) != len(printed):
        return False
    for rule, limit in zip(declared, printed, strict=True):
        if not isinstance(rule, ev.ActionRestriction) or rule.kind != limit.kind or rule.clause != limit.clause:
            return False
        program = compile_condition(rule.condition)
        if limit.kind == 'sorcery-timing':
            if not program.exact or program.mandatory != compile_condition(ev.SORCERY_TIMING).mandatory:
                return False
        elif program.names != {limit.field}:
            return False
    return True


def bind_restrictions(edge: Ability, lines: list[str]) -> Ability:
    """Attach verified requirements to the surviving operation including shared payment ports."""
    if not edge.declaration:
        return edge
    action = edge.declaration
    body = _body(lines[action.line - 1], action.source_clause)
    declared = action.restrictions
    if CANONICAL and edge.trigger and isinstance(action, ac.TriggeredAbility):
        # A standalone turn predicate needs the restriction consumer's clock,
        # not a second, independent fact on the departing object.
        kept = []
        for guard in edge.trigger.guards:
            window = next((key for key in ('own_turn', 'opponent_turn') if guard.names == {f'event.{key}'}), None)
            if (
                not window
                or guard.fragment
                or guard.selection
                or guard.any_of
                or not guard.program
                or not guard.program.exact
                or guard.requirements.get(window) is not True
            ):
                kept.append(guard)
                continue
            kind = window.replace('_', '-')
            if not any(rule.kind == kind for rule in declared):
                rule = ev.ActionRestriction.model_validate({'kind': kind, 'condition': guard.condition, 'clause': body})
                declared = (*declared, rule)
        if len(kept) != len(edge.trigger.guards):
            edge = replace(edge, trigger=edge.trigger.model_copy(update={'guards': kept}))
    # Validate declared windows by source, role and available operands. Whether the
    # chosen predicate captures the printed meaning is an extraction review question.
    result_rules = edge.printed_result.restrictions if edge.printed_result else ()
    if CANONICAL and isinstance(action, ac.SpellAbility):
        # A window on one result governs that result alone. Use the same
        # typed predicate checks and turn evidence as the enclosing action.
        local = tuple(r for r in result_rules if r.kind in ('own-turn', 'opponent-turn'))
        declared += local
        result_rules = tuple(r for r in result_rules if r not in local)
    windows = tuple(
        r
        for r in declared
        if isinstance(r, ev.ActionRestriction)
        and r.kind in ('own-turn', 'opponent-turn', 'actor-off-turn', 'trigger-limit')
    )
    if windows:
        if len({r.kind for r in windows}) != len(windows):
            raise ValueError('Duplicate turn restriction on one action')
        for window in windows:
            if window.clause not in body or (
                window.kind == 'trigger-limit' and not isinstance(action, ac.TriggeredAbility)
            ):
                raise ValueError('A turn restriction must cite its owning action and apply in its window')
            if window.kind == 'actor-off-turn':
                port = edge.trigger
                program = compile_condition(window.condition)
                if (
                    not isinstance(action, ac.TriggeredAbility)
                    or window.clause != _intervening_clause(body)
                    or not port
                    or not (port.tapped_for_mana or port.event == 'spell-cast')
                    or not program.exact
                    or len(program.mandatory) != 1
                    or not program.requires_same('event.actor', 'event.turn_player', different=True)
                ):
                    raise ValueError('An intervening off-turn check needs the tapper or caster and active player')
                continue
            operand = 'prior_triggers' if window.kind == 'trigger-limit' else window.kind.replace('-', '_')
            program = compile_condition(window.condition)
            if program.names != {f'event.{operand}'}:
                raise ValueError('Use only the bound operand of the declared turn restriction')
            # The declared Boolean window must be necessary and sufficient.
            # Check the CEL meaning, including missing evidence, independent of spelling.
            if window.kind != 'trigger-limit' and any(
                _check(window, **{operand: value}) is not value for value in (True, False, None)
            ):
                raise ValueError('A turn restriction must enforce its declared window')
        declared = tuple(rule for rule in declared if rule not in windows)
    limits = tuple(r for r in declared if isinstance(r, ev.ActivationLimit))
    if limits and (
        not isinstance(action, ac.ActivatedAbility)
        or len(limits) != 1
        or limits[0].clause not in body
        or any(limit.clause == limits[0].clause for limit in windows)
    ):
        raise RuleViolation(
            'An activation cap must cite its owning activation',
            code='action-restriction',
            expected='One limit on the activated Ability',
            observed=str(limits),
        )
    if CANONICAL and isinstance(action, ac.ActivatedAbility):
        from pipeline.transforms.strategy.direct_graph import exhaust_payment

        # CR 702.177a. Use the same verified activation as the Event supplier.
        # A turn cap cannot replace this ability's single allowance on its holder.
        if exhaust_payment(edge):
            if limits and (limits[0].reset != 'holder' or limits[0].maximum != 1):
                raise ValueError('Exhaust permits one activation per holder, independent of turn')
            limits = (ev.ActivationLimit(kind='activation-limit', clause='Exhaust', maximum=1, reset='holder'),)
    presence = tuple(r for r in declared if isinstance(r, ev.SourcePresence))
    if presence and (
        not isinstance(action, ac.TriggeredAbility)
        or len(presence) != 1
        or presence[0].clause != _intervening_clause(body)
    ):
        raise RuleViolation(
            'A source recheck must cite its owning trigger',
            code='action-restriction',
            expected='Quote the complete intervening if clause immediately after the trigger',
            observed=str(presence),
        )
    declared = tuple(r for r in declared if not isinstance(r, (ev.ActivationLimit, ev.SourcePresence)))
    expected = _limit_citations(action, lines)
    # The printed band itself scopes static properties, even when the
    # author supplied only its citation. A paid route needs its own guard.
    if expected and expected[-1].kind == 'charge-counters':
        band = expected[-1]
        if any(c.endswith('+') and c[:-1].isdecimal() and c != band.clause for c in action.conditions):
            raise ValueError('A static ability cannot cite a different Station band')
        if not action.payments and not any(r.kind == band.kind for r in declared):
            declared += (_shared_limit(band),)
    # Multiple conjuncts are independent of the order on the wire.
    if expected:
        order: dict[str, int] = {r.kind: i for i, r in enumerate(expected)}
        declared = tuple(sorted(declared, key=lambda r: order.get(r.kind, len(order))))
    if (
        len(declared) == len(expected) == 1
        and isinstance(declared[0], ev.ActionRestriction)
        and declared[0].kind != 'sorcery-timing'
        and declared[0].clause == expected[0].clause + '.'
        and declared[0].clause in body
    ):
        # Permit a printed sentence stop without weakening the clause or window check.
        declared = (declared[0].model_copy(update={'clause': expected[0].clause}),)
    if not _matches_limits(declared, expected):
        raise RuleViolation(
            'Restriction does not match its source action',
            code='action-restriction',
            expected=f'Printed action restrictions {[(r.kind, r.clause) for r in expected]}',
            observed=f'Declared action restrictions {[r.model_dump() for r in declared]}',
        )
    rules: tuple[ev.Restriction | OnceOwnTurn | ChapterCrossing, ...] = (*declared, *windows, *limits, *presence)
    if isinstance(action, ac.TriggeredAbility) and isinstance(edge.printed_result, ev.GrantResult):
        from pipeline.transforms.strategy.chapter_grants import chapter_line, chapter_threshold

        line = lines[action.line - 1]
        if edge.printed_result.granted_ability and chapter_line(line):
            rules += (ChapterCrossing(chapter_threshold(line)),)
    if _paid_offer(action) and (prefix := body.partition(', ')[0]).casefold() == 'once during each of your turns':
        if not any(citation_body(q, body) == prefix for q in action.conditions):
            raise ValueError('Missing once-per-own-turn offer prefix')
        rules += (OnceOwnTurn(prefix),)
    if result := edge.printed_result:
        if (
            isinstance(result, ev.GrantResult)
            and any(r.kind == 'unspent-mana' for r in rules)
            and result.until != 'while-source-applies'
        ):
            raise ValueError('A continuous mana threshold needs a continuous grant')
        duration = printed_duration(action, result, lines, source_name=edge.card)
        # The signed result and its complete printed clause suffice to derive
        # this duration. Never trust free text or replace an authored guard.
        if isinstance(result, ev.StatChangeResult) and not result_rules:
            rules += duration
        elif result_rules != duration:
            raise ValueError('Restriction does not match this result')
        else:
            rules += result_rules
    return replace(edge, restrictions=rules) if rules else edge


@dataclass(frozen=True, slots=True)
class TurnUses:
    """Prior uses of this permission on a single proposed turn, across controller changes."""

    source: SourceAbilityId
    turn: str | None
    count: int | None


@dataclass(frozen=True, slots=True)
class HolderUses:
    """Prior uses of this exact activation on the same object, across turns and controllers."""

    source: SourceAbilityId
    holder: str
    count: int | None


@dataclass(frozen=True, slots=True)
class RestrictionFacts:
    """One proposed use and its snapshots. A pool includes only currently unspent units."""

    source: SourceAbilityId
    holder: str | None
    controller: str | None = None
    turn_player: str | None = None
    priority: str | None = None
    main_phase: bool | None = None
    empty_stack: bool | None = None
    lost_at_trigger: int | None = None
    lost_at_resolution: int | None = None
    pool_owner: str | None = None
    unspent: tuple[Literal['W', 'U', 'B', 'R', 'G', 'C'], ...] | None = None
    charge_counters: int | None = None
    turn: str | None = None
    uses: TurnUses | HolderUses | None = None
    source_remained: bool | None | EllipsisType = ...
    cleanup_reached: bool | None | EllipsisType = ...
    zone_at_trigger: str | None | EllipsisType = ...
    zone_at_resolution: str | None = None
    # Optional endpoints of one placement on this holder. No history is reconstructed.
    lore_before: int | None = None
    lore_after: int | None = None
    # CR 605.3a. An ordinary priority window excludes requests for mana
    # during casting, activation or resolution. No history is implied.
    outside_payment: bool = False
    # Complete opponents of the controller. A different active player could be a teammate.
    opponents: tuple[str, ...] | None = None
    # CR 603.4. The actor belongs to one occurrence. Each check needs its own active player.
    trigger: Observation | None = None
    turn_player_at_resolution: str | None = None


@dataclass(frozen=True, slots=True)
class RestrictionCheck:
    """Eligibility under these restrictions alone. Other dependencies still apply."""

    edge: Ability
    possible: bool | None
    at_trigger: bool | None
    # A charge-only query can qualify the type grant. Its base also needs
    # a battlefield snapshot and both printed stats on that holder.
    station_base: CharacteristicsBase | None = None


def _count(value: int | None) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError('A supplied count must be a nonnegative integer')
    return value


def _same_player(left: str | None, right: str | None) -> bool | None:
    """Compare roles within a single action, including a supplied opposing controller."""
    if left == right == 'opponent':
        return True
    return _same_seat(left, right)


def _same_seat(left: str | None, right: str | None) -> bool | None:
    """Across independent bindings a relative side cannot identify an opponent."""
    from pipeline.transforms.strategy.combat_events import _identity

    if (left, right) in (('you', 'opponent'), ('opponent', 'you')):
        return False
    return compare_values('eq', _identity(left), _identity(right))


def _check(rule: ev.ActionRestriction, **values: int | bool | str | None) -> bool | None:
    """Supply only the owning window's evidence to the verified program."""
    return compile_condition(rule.condition).evaluate(PredicateContext(values, {}))


# CR 606.3, 702.6a, 702.84a and 702.184a apply to the activation across its payment and
# result branches. Keyword expansions have no authored action declaration.
_ACTIVATION_WINDOW = _shared_limit(_PrintedLimit('sorcery-timing', 'Activate only as a sorcery.'))


def station_type(edge: Ability) -> bool:
    """A static self type change shares the charge band's battlefield duration."""
    return bool(
        isinstance(edge.printed_result, ev.TypeGrantResult)
        and isinstance(edge.declaration, ac.StaticAbility)
        and edge.output
        and edge.output.subject == 'self'
        and any(rule.kind == 'charge-counters' for rule in edge.restrictions)
    )


def _station_base(graph: CompiledGraph, edge: Ability) -> CharacteristicsBase | None:
    """CR 722.2b-c. Only the active creature band supplies the printed base, before modifiers."""
    from pipeline.transforms.strategy.corpus_triggers import _number

    if not station_type(edge) or not edge.output or (edge.output.granted_type or '').casefold() != 'creature':
        return None
    if not graph._available(edge):
        return None
    card = edge.subject(list(graph._cards), graph._subjects)
    power, toughness = _number(card.get('power')), _number(card.get('toughness'))
    if power is None or toughness is None:
        return None
    return CharacteristicsBase(kind='base-power-toughness', power=power, toughness=toughness)


def _result_duration(edge: Ability, facts: RestrictionFacts) -> tuple[bool | None, ...]:
    """Bind a duration only to its result, never to a sibling or payment."""
    from pipeline.transforms.strategy.provision_prices import GenericPriceReduction, GrantedKeywordPrice, ManaCostWaiver

    result = edge.printed_result
    if (
        isinstance(edge.declaration, ac.StaticAbility)
        and isinstance(result, ev.RuleResult)
        and isinstance(result.rule, (GrantedKeywordPrice, GenericPriceReduction, ManaCostWaiver))
    ):
        # CR 113.6, 601.2f. Qualify the standing issuer at price determination.
        # This check neither pays the quoted price nor revisits a locked cost.
        zone = 'stack' if not isinstance(result.rule, GrantedKeywordPrice) and result.rule.self_cast else 'battlefield'
        return (compare_values('eq', facts.zone_at_resolution, zone),)
    if (
        isinstance(result, ev.RegulateResult)
        and isinstance(result.regulate, (LandRule, ActionRule))
        and result.regulate.duration == 'end-of-turn'
        and facts.cleanup_reached is not ...
    ):
        return (compare_values('eq', facts.cleanup_reached, False, strict=True),)
    if (
        edge.printed_number
        and edge.printed_number.name == 'crew'
        and edge.output
        and edge.output.event == 'type-granted'
    ):
        # CR 702.122a. The type grant expires at cleanup. Payment and activation are separate.
        return () if facts.cleanup_reached is ... else (compare_values('eq', facts.cleanup_reached, False),)
    if isinstance(result, ev.SignedStatResult):
        if result.delta.until == 'end-of-turn' and facts.cleanup_reached is not ...:
            return (compare_values('eq', facts.cleanup_reached, False),)
        return ()
    attached = (
        isinstance(result, ev.StatChangeResult)
        and isinstance(result.subject, ev.Ref)
        and result.subject.via in ('enchanted', 'equipped')
    )
    grant = isinstance(result, ev.GrantResult) and result.until == 'while-source-applies'
    if isinstance(result, ev.GrantResult) and result.until == 'end-of-turn':
        if edge.restrictions and facts.cleanup_reached is ...:
            return ()
        return (compare_values('eq', facts.cleanup_reached, False),)
    if station_type(edge) or ((attached or grant) and isinstance(edge.declaration, ac.StaticAbility)):
        # CR 113.6 and 611.3b. Check supplied zones of the issuer, not the recipient.
        checks = [
            compare_values('eq', zone, 'battlefield')
            for zone in (facts.zone_at_trigger, facts.zone_at_resolution)
            if zone is not None and zone is not ...
        ]
        if (
            not edge.restrictions
            or facts.source_remained is not ...
            or any(r.kind in ('own-turn', 'opponent-turn') for r in edge.restrictions)
        ):
            checks.append(compare_values('eq', facts.source_remained, True))
        return tuple(checks)
    return ()


def _sorcery_window(rule: ev.ActionRestriction, facts: RestrictionFacts, own_turn: bool | None) -> bool | None:
    main_phase = facts.main_phase if type(facts.main_phase) is bool else None
    return _check(
        rule,
        priority=_same_player(facts.controller, facts.priority),
        own_main_phase=conjunction((own_turn, main_phase)),
        empty_stack=facts.empty_stack,
    )


def _seat(value: object) -> str | None:
    """Sides cannot identify a player for a comparison across windows."""
    from pipeline.transforms.strategy.combat_events import _identity

    seat = _identity(value)
    return seat if seat and seat != 'you' and seat == seat.strip() else None


def _trigger_actor(edge: Ability, facts: RestrictionFacts) -> tuple[bool | None, str | None]:
    """Keep the observed actor tied to the admitted trigger, including its side and object guards."""
    from pipeline.transforms.strategy.regulations import Source

    incoming, port = facts.trigger, edge.trigger
    if incoming is None or port is None:
        return None, None
    if incoming.action is not None and _citation(incoming.action) != edge.source_id:
        return False, None
    matched = incoming.check(port, holder=edge.object_id)
    side = incoming.facts.get('actor')
    if port.tapped_for_mana:
        if incoming.facts.get('origin') not in (None, 'battlefield'):
            return False, None
        return matched, _seat(side)
    actor = _seat(incoming.facts.get('caster'))
    if side == 'opponent' and actor is not None:
        source = Source(
            holder=edge.object_id, controller=_seat(facts.controller), active=None, opponents=facts.opponents
        )
        matched = conjunction((matched, source.opponent(actor)))
    elif side == 'you':
        matched = conjunction((matched, _same_player(_seat(facts.controller), actor)))
    elif _seat(side) is not None:
        matched = conjunction((matched, _same_player(side, actor)))
    return matched, actor


def evaluate(graph: CompiledGraph, edge: Ability, facts: RestrictionFacts) -> RestrictionCheck:
    """Bind participants before CEL compares operands. A known failure survives unknown siblings."""
    if not any(a is edge for a in graph.abilities):
        raise ValueError('Restriction check needs an admitted edge of this graph')
    if _citation(facts.source) != edge.source_id:
        raise ValueError('Evidence belongs to another ability')
    holder = compare_values('eq', facts.holder, edge.object_id)
    own_turn = _same_seat(facts.controller, facts.turn_player)
    rules = edge.restrictions
    intrinsic = edge.kind == 'loyalty' or (
        edge.kind == 'activated' and edge.keyword_rule in ('equip', 'station', 'unearth')
    )
    if intrinsic and not any(rule.kind == 'sorcery-timing' for rule in rules):
        # A charge-only query checks Station availability across bands. Any window
        # evidence, including a known false operand, requires the complete CEL check.
        window = (facts.controller, facts.turn_player, facts.priority, facts.main_phase, facts.empty_stack)
        if edge.keyword_rule != 'station' or facts.charge_counters is None or any(v is not None for v in window):
            rules = (*rules, _ACTIVATION_WINDOW)
    duration = _result_duration(edge, facts)
    checks = [holder, *duration] if rules or intrinsic or duration else []
    # CR 117.1b, 605.3a. Check an offered timing window, not a bare
    # capability query. Mana abilities can also be used during payment.
    timing = (facts.priority, facts.main_phase, facts.empty_stack, facts.turn_player)
    if (
        edge.kind == 'activated'
        and edge.payment_id
        and not intrinsic
        and (facts.outside_payment or (edge.is_mana_ability is False and any(v is not None for v in timing)))
    ):
        checks.extend((holder, _same_player(facts.controller, facts.priority)))
    if edge.keyword_rule == 'foretell' and edge.payment_component and edge.output and edge.output.origin == 'hand':
        # CR 702.143a. This special action has no empty-stack or main-phase requirement.
        checks.extend((holder, own_turn, _same_player(facts.controller, facts.priority)))
    if edge.keyword_rule in ('flashback', 'foretell') and edge.output and edge.output.event == 'spell-cast':
        from pipeline.transforms.strategy.fragments import compile_fragment

        # A keyword price does not change the ordinary casting window.
        # Timing permissions from other sources compose in regulations.resolve.
        fast = compile_fragment('t:instant or kw:flash')(graph._cards[edge.position])
        checks.extend(
            (
                holder,
                _same_player(facts.controller, facts.priority),
                disjunction((fast, _sorcery_window(_ACTIVATION_WINDOW, facts, own_turn))),
            )
        )
    # CR 305.1. A window on a standing "you" rule describes the controller's
    # proposed play. A source or charge check alone only qualifies the grant.
    if (
        any(v is not None for v in (facts.priority, facts.main_phase, facts.empty_stack))
        and isinstance(result := edge.printed_result, ev.RuleResult)
        and isinstance(land := result.rule, LandRule)
        and land.duration == 'while-source-applies'
        and land.actor == 'you'
    ):
        checks.extend((holder, _sorcery_window(_ACTIVATION_WINDOW, facts, own_turn)))
    # CR 606.3 counts activations on the permanent, across all its loyalty
    # abilities. A timing-only query need not propose a particular turn.
    if edge.kind == 'loyalty' and (facts.turn is not None or facts.uses is not None):
        from pipeline.transforms.strategy.provision_regulation import under_limit

        prior = facts.uses
        if not isinstance(prior, TurnUses):
            checks.append(None)
        else:
            source = _citation(prior.source)
            earlier = next((a for a in graph.abilities if a.kind == 'loyalty' and a.source_id == source), None)
            checks.append(earlier is not None)
            checks.append(compare_values('eq', prior.turn, facts.turn))
            if earlier and earlier.object_id == edge.object_id:
                checks.append(under_limit(_count(prior.count), 1))
    trigger = None
    zone = None if facts.zone_at_trigger is ... else facts.zone_at_trigger
    # CR 113.6, 113.7a and 400.7. A permanent watching another cast
    # must be active when it happens. Its independent results survive
    # departure, but a returned permanent cannot receive its old counters.
    if (
        edge.kind == 'triggered'
        and edge.trigger
        and edge.trigger.event == 'spell-cast'
        and edge.trigger.subject != 'self'
        and not edge.command_source
        and not any(isinstance(rule, ev.SourcePresence) for rule in rules)
    ):
        from pipeline.transforms.strategy.fragments import PERMANENT, compile_fragment

        if compile_fragment(PERMANENT)(edge.subject(list(graph._cards), graph._subjects)) is True:
            if facts.zone_at_trigger is not ...:
                trigger = conjunction((holder, compare_values('eq', zone, 'battlefield')))
                checks.append(trigger)
            if edge.output and edge.output.subject == 'self' and isinstance(edge.printed_result, ev.PlacementResult):
                if facts.zone_at_resolution is not None:
                    checks.extend((holder, compare_values('eq', facts.zone_at_resolution, 'battlefield')))
                if facts.source_remained is not ...:
                    checks.extend((holder, compare_values('eq', facts.source_remained, True)))
    if (
        (facts.zone_at_trigger is not ... or facts.zone_at_resolution is not None)
        and isinstance(edge.declaration, ac.TriggeredAbility)
        and edge.declaration.created_by is None
        and edge.trigger
        and edge.trigger.event in ('permanent-dies', 'permanent-sacrificed')
        and not any(isinstance(rule, ev.SourcePresence) for rule in rules)
    ):
        # CR 603.10. A standing listener can leave with the observed
        # permanent. Its later location cannot prove its earlier presence.
        trigger = conjunction((holder, compare_values('eq', zone, 'battlefield')))
        checks.append(trigger)
    heard = edge.trigger
    if (
        heard
        and edge.kind == 'triggered'
        and isinstance(edge.declaration, ac.TriggeredAbility)
        and not rules
        and facts.zone_at_trigger is not ...
        and not edge.granted_by
        and not edge.command_source
        and (
            (heard.subject == 'self' and heard.event == 'permanent-leaves-battlefield')
            or (heard.event == 'became-target' and heard.origin == 'battlefield')
        )
    ):
        # CR 113.6, 603.10. Check the permanent's trigger window alone.
        # For its own departure this is the instant before it left play.
        from pipeline.transforms.strategy.fragments import PERMANENT, compile_fragment

        if compile_fragment(PERMANENT)(graph._cards[edge.position]) is True:
            trigger = conjunction((holder, compare_values('eq', zone, 'battlefield')))
            checks.append(trigger)
    trigger_checks: list[bool | None] = []
    for rule in rules:
        if isinstance(rule, ev.DurationRestriction):
            if rule.until == 'end-of-turn':
                checks.append(compare_values('eq', facts.cleanup_reached, False))
            else:
                checks.append(compare_values('eq', facts.source_remained, True))
        elif isinstance(rule, (OnceOwnTurn, ev.ActivationLimit)):
            from pipeline.transforms.strategy.provision_regulation import under_limit

            uses = facts.uses
            if isinstance(rule, OnceOwnTurn):
                checks.append(own_turn)
            lifetime = isinstance(rule, ev.ActivationLimit) and rule.reset == 'holder'
            if isinstance(uses, HolderUses) and lifetime:
                checks.append(compare_values('eq', uses.holder, edge.object_id))
            elif isinstance(uses, TurnUses) and not lifetime:
                checks.append(compare_values('eq', uses.turn, facts.turn))
            else:
                checks.append(None)
                continue
            checks.append(_citation(uses.source) == edge.source_id)
            checks.append(under_limit(_count(uses.count), rule.maximum if isinstance(rule, ev.ActivationLimit) else 1))
        elif isinstance(rule, ChapterCrossing):
            crossing = conjunction(
                (
                    holder,
                    compare_values('lt', _count(facts.lore_before), rule.threshold),
                    compare_values('gte', _count(facts.lore_after), rule.threshold),
                )
            )
            trigger = crossing if trigger is None else conjunction((trigger, crossing))
            checks.append(crossing)
        elif isinstance(rule, ev.SourcePresence):
            now = conjunction((holder, rule.matches(zone)))
            trigger = now if trigger is None else conjunction((trigger, now))
            # A source leaving one allowed zone for another changes identity
            # even if both snapshots separately satisfy the predicate.
            checks.extend(
                (
                    now,
                    rule.matches(facts.zone_at_resolution),
                    compare_values('eq', zone, facts.zone_at_resolution),
                    compare_values('eq', facts.source_remained, True),
                )
            )
        elif rule.kind == 'sorcery-timing':
            checks.append(_sorcery_window(rule, facts, own_turn))
        elif rule.kind == 'own-turn':
            timing_check = _check(rule, own_turn=own_turn)
            if edge.kind == 'triggered':
                trigger_checks.append(timing_check)
            else:
                checks.append(timing_check)
        elif rule.kind == 'opponent-turn':
            from pipeline.transforms.strategy.regulations import Source

            opposed = None
            if own_turn is not None and facts.turn_player is not None:
                source = Source(
                    holder=edge.object_id, controller=facts.controller, active=None, opponents=facts.opponents
                )
                opposed = source.opponent(facts.turn_player)
            opposed_check = _check(rule, opponent_turn=opposed)
            if edge.kind == 'triggered':
                trigger_checks.append(opposed_check)
            else:
                checks.append(opposed_check)
        elif rule.kind == 'actor-off-turn':
            matched, actor = _trigger_actor(edge, facts)
            trigger_checks.extend((matched, _check(rule, actor=actor, turn_player=_seat(facts.turn_player))))
            checks.append(_check(rule, actor=actor, turn_player=_seat(facts.turn_player_at_resolution)))
        elif rule.kind == 'trigger-limit':
            uses = facts.uses
            if not isinstance(uses, TurnUses):
                trigger_checks.append(None)
            else:
                trigger_checks.extend(
                    (
                        _citation(uses.source) == edge.source_id,
                        compare_values('eq', uses.turn, facts.turn),
                        _check(rule, prior_triggers=_count(uses.count)),
                    )
                )
        elif rule.kind == 'players-lost':
            count = conjunction((holder, _check(rule, players_lost=_count(facts.lost_at_trigger))))
            trigger = count if trigger is None else conjunction((trigger, count))
            checks.extend((count, _check(rule, players_lost=_count(facts.lost_at_resolution))))
        elif rule.kind == 'unspent-mana':
            checks.append(_same_player(facts.pool_owner, facts.controller))
            if facts.unspent is not None and any(unit not in ('W', 'U', 'B', 'R', 'G', 'C') for unit in facts.unspent):
                raise ValueError('Expected individual unspent mana units')
            total = None if facts.unspent is None else len(facts.unspent)
            checks.append(_check(rule, unspent_mana=total))
        elif CANONICAL:
            # Station supplies one count in its own action window, independently of result snapshots.
            current = {edge.object_id: {'counters': {'charge': _count(facts.charge_counters)}}}
            context = PredicateContext({'source': edge.object_id}, {}, current)
            checks.append(compile_condition(rule.condition).evaluate(context))
        else:
            checks.append(_check(rule, charge_counters=_count(facts.charge_counters)))
    if trigger_checks:
        if trigger is not None:
            trigger_checks.append(trigger)
        if (
            facts.zone_at_trigger is not ...
            and not edge.command_source
            and isinstance(edge.declaration, ac.TriggeredAbility)
            and edge.declaration.created_by is None
        ):
            from pipeline.transforms.strategy.fragments import PERMANENT, compile_fragment

            if compile_fragment(PERMANENT)(edge.subject(list(graph._cards), graph._subjects)) is True:
                trigger_checks.append(compare_values('eq', zone, 'battlefield'))
        trigger = conjunction((holder, *trigger_checks))
        checks.append(trigger)
    # A bare restriction query need not supply a schedule. When a
    # window is offered, check it against this specific trigger route.
    if (
        isinstance(edge.declaration, ac.TriggeredAbility)
        and edge.route_index is not None
        and edge.route_index < len(edge.declaration.triggers)
        and isinstance(step := edge.declaration.triggers[edge.route_index], ac.Step)
        and step.step == 'beginning-of-combat'
        and any(v is not None for v in (facts.turn, facts.turn_player, facts.main_phase))
    ):
        window_checks = [holder, compare_values('eq', facts.main_phase, False, strict=True)]
        if step.player == 'you':
            window_checks.append(own_turn)
        if trigger is not None or any(rule.kind == 'players-lost' for rule in rules):
            window_checks.append(trigger)
        trigger = conjunction(window_checks)
        checks.append(trigger)
    possible = conjunction(checks)
    base = None
    if CANONICAL and possible is True and facts.zone_at_resolution == 'battlefield':
        base = _station_base(graph, edge)
    return RestrictionCheck(edge, possible, trigger, base)
