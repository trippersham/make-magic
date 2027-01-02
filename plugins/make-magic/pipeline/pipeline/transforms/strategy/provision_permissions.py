"""Source-bound permissions constrain proposed actions without producing Events.

The caller supplies occurrence evidence. A resolved grant persists independently
of its source; a continuous rule needs its source to apply. Neither result proves
that an action happened, pays a cost, or overrides another rule's prohibition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

from pydantic import ConfigDict, Field, model_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers, disjunction, number
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
    from pipeline.transforms.strategy.provision_copies import CopyValues
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


PermanentType = Literal['artifact', 'creature', 'enchantment', 'land', 'planeswalker', 'battle', 'tribal', 'kindred']
type RestrictedType = Literal['artifact', 'creature', 'enchantment']


class CastingAsFlash(p.Closed):
    """Timing only: self preserves the exact source occurrence for self-casting."""

    kind: Literal['casting-as-flash']
    clause: p.Text
    scope: Literal['self', 'spells-you-cast']
    until: Literal['while-source-applies', 'end-of-turn']


class CastProhibition(p.Closed):
    """Opponents cannot cast during the continuous source controller's turn."""

    kind: Literal['cast-prohibition']
    clause: p.Text
    during: Literal['controller-turn']


class CastManaValueProhibition(p.Closed):
    """A continuous ban on opponents casting spells up to an inclusive mana value."""

    kind: Literal['cast-mana-value-prohibition'] = Field(description='Restrict proposed casts by opponents.')
    clause: p.Text = Field(description='Cite the complete printed restriction including the upper limit.')
    maximum: int = Field(ge=0, description='Inclusive mana value limit on the proposed spell.')


class ActivationProhibition(p.Closed):
    """A union of source types covers mana and nonmana activated abilities."""

    kind: Literal['activation-prohibition']
    clause: p.Text
    during: Literal['controller-turn']
    source_types: Annotated[list[RestrictedType], Field(min_length=1)]

    @model_validator(mode='after')
    def distinct(self) -> Self:
        if len(set(self.source_types)) != len(self.source_types):
            raise ValueError('Duplicate source types')
        return self


class ActivationManaAnyColor(p.Closed):
    """Permission to spend existing mana as any color, never to produce mana.

    The source is a creature permanent controlled by the actor. Counter state
    and inherited abilities are deliberately independent of this permission.
    """

    kind: Literal['activation-mana-any-color']
    clause: p.Text
    source_types: list[Literal['creature']] = Field(min_length=1, max_length=1)


class BlockingProhibition(p.Closed):
    """An established effect ends at the first break in its controller's control."""

    kind: Literal['blocking-prohibition']
    clause: p.Text
    subject: p.DirectRef
    until: Literal['uninterrupted-control']


class CombatProhibition(p.Closed):
    """Restrict declarations by the enchanted creature or blocks against the selected attacker."""

    kind: Literal['attack-prohibition', 'block-prohibition', 'be-blocked-prohibition'] = Field(
        description='Give both operations for attack and block bans. A ban on being blocked governs block only.'
    )
    clause: p.Text
    subject: p.Ref[Literal['enchanted'] | None] = Field(
        description='Use self via enchanted, or the direct target for this turn.'
    )
    until: Literal['while-source-applies', 'end-of-turn']

    @property
    def operation(self) -> Literal['attack', 'block']:
        return 'attack' if self.kind == 'attack-prohibition' else 'block'


class UntapProhibition(p.Closed):
    """Use regulate.operation untap for normal turn-based untapping. An instruction or cost can still untap it."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'prohibit',
                    'clause': "This artifact doesn't untap during your untap step.",
                    'timing': 'controller == turn_player',
                }
            ]
        }
    )

    kind: Literal['prohibit']
    clause: p.Text = Field(description='Cite the continuous restriction on this permanent.')
    timing: p.Text = Field(
        description='Boolean CEL on controller, actor and turn_player during the untap step.',
        examples=['controller == turn_player'],
    )

    @model_validator(mode='after')
    def checked(self) -> Self:
        from pipeline.transforms.strategy.provision_regulation import Timing

        p.compile_scoped(self.timing, Timing)
        return self


class AttackAlone(p.Closed):
    """This permanent can only be declared as an attacker alone. Entry attacking remains legal."""

    kind: Literal['attack-alone'] = Field(description='Restrict the declaration of this attacker.')
    clause: p.Text = Field(
        description='Cite the printed attack restriction.', examples=['This creature can only attack alone.']
    )


class CombatAssignmentProhibition(p.Closed):
    """On resolution, the unblocked attacker assigns no combat damage for the rest of this combat."""

    kind: Literal['combat-assignment-prohibition'] = Field(description='Apply to the holder of this unblocked trigger.')
    clause: p.Text = Field(
        description='Cite the printed restriction on combat damage assignment.',
        examples=['This creature assigns no combat damage this combat.'],
    )
    until: Literal['end-of-combat'] = Field(description='Expire at the end of the triggering combat.')


type Rule = (
    CastingAsFlash
    | CastProhibition
    | CastManaValueProhibition
    | ActivationProhibition
    | ActivationManaAnyColor
    | BlockingProhibition
    | AttackAlone
    | CombatAssignmentProhibition
)


def validate(
    rule: Rule | CombatProhibition | UntapProhibition, ability: Ability, index: int, lines: tuple[str, ...]
) -> None:
    """Check owning form and references; the shared validator checks citations."""
    if not 0 <= index < len(ability.effects):
        raise ValueError('Permission must belong to an effect')
    if isinstance(rule, CastingAsFlash):
        if rule.scope == 'self':
            if ability.kind != 'static' or rule.until != 'while-source-applies':
                raise ValueError('Self timing must be a continuous static permission')
        elif ability.kind == 'static' or rule.until != 'end-of-turn':
            raise RuleViolation(
                'A resolved timing grant needs an action and turn duration',
                code='timing-grant',
                expected='spells-you-cast requires a spell, activated or triggered ability and until=end-of-turn.',
                observed=f'kind={ability.kind!r}, scope={rule.scope!r}, until={rule.until!r}',
            )
    elif isinstance(rule, CombatAssignmentProhibition):
        from pipeline.transforms.strategy.ability_contract import Trigger, TriggeredAbility

        if not (
            isinstance(ability, TriggeredAbility)
            and len(ability.triggers) == 1
            and isinstance(witness := ability.triggers[0], Trigger)
            and witness.match.event == 'creature-unblocked'
            and witness.match.subject == 'self'
        ):
            raise ValueError('The unblocked attacker must be the holder of this trigger')
    elif isinstance(rule, CombatProhibition):
        from pipeline.transforms.strategy.ability_events import RegulateResult

        result = ability.effects[index]
        if not isinstance(result, RegulateResult) or result.regulate.operation != rule.operation:
            raise ValueError('The prohibition must govern the corresponding declaration')
        ref = rule.subject
        if rule.kind == 'be-blocked-prohibition':
            if (
                ability.kind == 'static'
                or rule.until != 'end-of-turn'
                or ref.via
                or ref.role not in (None, 'subject')
                or len(ability.targets) != 1
                or not isinstance(slot := ability.targets[0], p.NamedParticipant)
                or slot.id != ref.origin
                or not slot.targeting
                or slot.group_by
                or slot.mode
                or slot.count != p.BoundedCount(kind='exact', amount=1)
                or not isinstance(slot.eligible, p.Object)
                or slot.eligible.zone != 'battlefield'
            ):
                raise ValueError('A block against the attacker needs one resolved battlefield target this turn')
        elif (
            ability.kind != 'static'
            or rule.until != 'while-source-applies'
            or ref.origin != 'self'
            or ref.role not in (None, 'subject')
            or ref.via != 'enchanted'
        ):
            raise ValueError('A continuous declaration ban needs the creature enchanted by this Aura')
    elif isinstance(rule, BlockingProhibition):
        if ability.kind == 'static':
            raise ValueError('Uninterrupted control begins on resolution')
        ref = rule.subject
        if not isinstance(ref.origin, str) or ref.role is not None or ref.via is not None:
            raise ValueError('Block restriction needs one direct participant')
        slots = [s for s in ability.targets if isinstance(s, p.NamedParticipant) and s.id == ref.origin]
        if len(slots) != 1 or any(not isinstance(o, p.Object) or o.zone != 'battlefield' for o in slots[0].options):
            raise ValueError('Block restriction needs one declared battlefield object')
        for check in ability.effects[index].check:
            if check.participant != ref or check.guard.slot != 'object' or check.guard.snapshot != 'resolution':
                raise ValueError('Block restriction must recheck the selected object at resolution')
    elif ability.kind != 'static':
        raise ValueError('This permission or prohibition is continuous and static')
    elif isinstance(rule, CastManaValueProhibition):
        if lines[ability.line - 1] != rule.clause:
            raise ValueError('The restriction must cite its complete static ability')
        # This legacy provision has a fixed affected party. Require its own
        # subject citation, without rebuilding a comparison from the sentence.
        if not rule.clause.casefold().startswith(('your opponents ', 'opponents ', 'each opponent ')):
            raise RuleViolation(
                'An opponent-only prohibition requires an opponent subject',
                code='prohibition-subject',
                expected='Cite the complete static restriction addressed to your opponents.',
                observed=rule.clause,
            )


@dataclass(frozen=True)
class ProposedAction:
    """One proposed action with concrete occurrence identities, never a game move."""

    kind: Literal[
        'cast', 'activate', 'block', 'attack', 'play-land', 'enter-attacking', 'assign-combat-damage', 'untap'
    ]
    actor: str | None
    subject: str | None
    source_types: tuple[PermanentType, ...] | None = None
    source_zone: str | None = None
    source_controller: str | None = None
    mana_ability: bool | None = None
    declared_attackers: int | None = None
    combat: str | None = None
    mana_value: int | float | None = None
    # On a proposed block the subject is the blocker. Keep the other end of the pair separate.
    attacker: str | None = None
    # A turn-based untap is distinct from an effect or cost, even during the same step.
    cause: Literal['turn-based', 'instruction', 'cost'] | None = None


@dataclass(frozen=True)
class PermissionFacts:
    """Evidence for this bound source and route, supplied without inferring play.

    controller is the continuous source controller, or the controller of the
    resolved ability for a lasting grant. resolved includes the paid activation
    or trigger's resolution; result_eligible includes its common proof, checks,
    mode, dependencies and optional payment. None keeps missing proof unknown.
    uninterrupted_control describes the entire interval since resolution, not
    merely current control, so a lost and regained source cannot restart it.
    """

    position: int
    source: str | None
    controller: str | None
    applies: bool | None = None
    resolved: bool | None = None
    result_eligible: bool | None = None
    current_turn: str | None = None
    effect_turn: str | None = None
    turn_player: str | None = None
    uninterrupted_control: bool | None = None
    opponents: tuple[str, ...] | None = None
    resolution: dict[str, dict] | None = None
    trigger: Observation | None = None
    exile: ParticipantEvidence | None = None
    # Supplied window from resolution through the end of the controller's next turn.
    through_next_turn: bool | None = None
    attached_to: str | None = None


@dataclass(frozen=True)
class PermissionDecision:
    """Keep each reason and original declaration available beside other rules."""

    bound: BoundProvision
    applies: bool | None
    effect: Literal['timing-permission', 'prohibition', 'mana-color-permission']
    dependencies: tuple[str, ...]


def _equal(left: str | None, right: str | None) -> bool | None:
    return compare_values('eq', left, right) if left and right else None


def _types(action: ProposedAction, wanted: Sequence[str]) -> bool | None:
    if action.source_types is None:
        return None
    return bool(set(action.source_types).intersection(wanted))


def evaluate(
    bound: BoundProvision,
    action: ProposedAction,
    facts: PermissionFacts,
    *,
    assignments: Mapping[str, tuple[str | None, ...]] | None = None,
) -> PermissionDecision:
    """Evaluate one bound rule conditionally, preserving provenance and unknowns.

    Requiring the actual owning effect rejects forged rule/declaration pairs.
    Position ties supplied source facts to this bound source; source identifies
    the concrete source occurrence. Assignment identities must be established by
    the graph participant consumer before supplying them to this query.
    """
    if facts.position != bound.position:
        raise ValueError('Permission facts have the wrong source position')
    if not bound.authentic():
        raise ValueError('Permission does not match its owning effect')
    rule = cast(Rule | CombatProhibition | UntapProhibition, bound.rule)
    if not isinstance(
        rule,
        (
            CastingAsFlash,
            CastProhibition,
            CastManaValueProhibition,
            ActivationProhibition,
            ActivationManaAnyColor,
            BlockingProhibition,
            CombatProhibition,
            UntapProhibition,
            AttackAlone,
            CombatAssignmentProhibition,
        ),
    ):
        raise ValueError('Not a permission provision')
    checks: list[bool | None] = [
        True if facts.source else None,
        True if action.subject else None,
        facts.result_eligible,
    ]
    dependencies = ['source-identity', 'proposed-identity', 'result-eligible']
    if bound.edge.linked_face:
        checks.append(_equal(facts.source, bound.edge.object_id))
        dependencies.append('linked-holder')
    continuous = bound.declaration.kind == 'static'
    checks.append(facts.applies if continuous else facts.resolved)
    dependencies.append('source-applies' if continuous else 'owning-action-resolved')
    same_actor = _equal(action.actor, facts.controller)
    if isinstance(rule, CastingAsFlash):
        checks.extend([action.kind == 'cast', same_actor])
        effect_kind = 'timing-permission'
        if rule.scope == 'self':
            checks.append(_equal(action.subject, facts.source))
            dependencies.append('same-source-occurrence')
        else:
            checks.append(_equal(facts.current_turn, facts.effect_turn))
            dependencies.append('resolution-turn')
    elif isinstance(rule, (CastProhibition, CastManaValueProhibition, ActivationProhibition)):
        checks.extend(
            [
                action.kind == ('activate' if isinstance(rule, ActivationProhibition) else 'cast'),
                None if facts.opponents is None else covers(facts.opponents, (action.actor,)),
                None if same_actor is None else not same_actor,
            ]
        )
        if isinstance(rule, CastManaValueProhibition):
            value = action.mana_value
            checks.append(compare_values('lte', value, rule.maximum) if number(value) and value >= 0 else None)
            dependencies.append('spell-mana-value')
        else:
            checks.append(_equal(facts.turn_player, facts.controller))
            dependencies.append('source-controller-turn')
        effect_kind = 'prohibition'
        if isinstance(rule, ActivationProhibition):
            checks.extend([_equal(action.source_zone, 'battlefield'), _types(action, rule.source_types)])
            dependencies.append('activation-source-types')
    elif isinstance(rule, ActivationManaAnyColor):
        checks.extend(
            [
                action.kind == 'activate',
                same_actor,
                _equal(action.source_zone, 'battlefield'),
                _types(action, rule.source_types),
                _equal(action.source_controller, facts.controller),
            ]
        )
        dependencies.append('controlled-creature-activation')
        effect_kind = 'mana-color-permission'
    elif isinstance(rule, CombatProhibition):
        from pipeline.transforms.strategy.combat_events import _identity

        subject = _identity(action.subject)
        checks.extend([action.kind == rule.operation, _equal(facts.source, bound.edge.object_id)])
        if rule.kind == 'be-blocked-prohibition':
            assert isinstance(rule.subject.origin, str)
            chosen = (assignments or {}).get(rule.subject.origin)
            attacker = _identity(action.attacker)
            selected = None if chosen is None else len(chosen) == 1 and _equal(attacker, _identity(chosen[0]))
            checks.extend(
                [selected, compare_values('ne', subject, attacker), _equal(facts.current_turn, facts.effect_turn)]
            )
            dependencies.extend(['selected-attacker', 'resolution-turn'])
        else:
            checks.extend([_equal(subject, _identity(facts.attached_to)), compare_values('ne', subject, facts.source)])
            dependencies.append('enchanted-creature')
        effect_kind = 'prohibition'
    elif isinstance(rule, UntapProhibition):
        from pipeline.transforms.strategy.provision_regulation import Timing

        window = {'actor': action.actor, 'controller': facts.controller, 'turn_player': facts.turn_player}
        checks.extend(
            [
                action.kind == 'untap',
                _equal(action.cause, 'turn-based'),
                _equal(facts.source, bound.edge.object_id),
                _equal(action.subject, facts.source),
                _equal(action.actor, facts.turn_player),
                p.evaluate_scoped(rule.timing, Timing, {k: v for k, v in window.items() if v and v != 'either'}),
            ]
        )
        dependencies.extend(['same-source-occurrence', 'turn-based-untap'])
        effect_kind = 'prohibition'
    elif isinstance(rule, AttackAlone):
        count = action.declared_attackers
        checks.extend(
            [
                action.kind == 'attack',
                same_actor,
                _equal(action.subject, facts.source),
                compare_values('gt', count, 1) if type(count) is int and count > 0 else None,
            ]
        )
        dependencies.extend(['same-source-occurrence', 'declared-attackers'])
        effect_kind = 'prohibition'
    elif isinstance(rule, CombatAssignmentProhibition):
        checks.extend([action.kind == 'assign-combat-damage', _equal(action.subject, facts.source)])
        trigger = facts.trigger
        if trigger and bound.edge.trigger:
            checks.extend(
                [
                    trigger.action is None or trigger.action == bound.edge.source_id,
                    trigger.check(bound.edge.trigger, holder=facts.source),
                    _equal(action.combat, trigger.facts.get('occurrence')),
                ]
            )
        else:
            checks.append(None)
        dependencies.extend(['unblocked-attacker', 'triggering-combat'])
        effect_kind = 'prohibition'
    else:
        assert isinstance(rule, BlockingProhibition) and isinstance(rule.subject.origin, str)
        chosen = (assignments or {}).get(rule.subject.origin)
        if chosen is None or action.subject is None or any(x is None for x in chosen):
            selected = None
        else:
            selected = action.subject in chosen
        checks.extend([action.kind == 'block', selected, facts.uninterrupted_control])
        if getattr(bound, 'edge', None) and (result := bound.edge.printed_result):
            for test in result.check:
                # The subject is an occurrence identity. A slot name alone
                # cannot identify a card in a resolution snapshot.
                checks.append(test.guard.as_guard().check({'object': action.subject}, {}, facts.resolution))
        dependencies.extend(['selected-participant', 'uninterrupted-source-control'])
        effect_kind = 'prohibition'
    return PermissionDecision(bound, conjunction(checks), effect_kind, tuple(dependencies))


def mana_color_payment(
    bound: BoundProvision,
    action: ProposedAction,
    facts: PermissionFacts,
    *,
    spent: Literal['W', 'U', 'B', 'R', 'G', 'C'],
    required: Literal['W', 'U', 'B', 'R', 'G', 'C', 'snow'],
    spending_allowed: bool | None,
) -> bool | None:
    """Check only the any-color substitution while preserving spending restrictions.

    The symbol actually spent is never altered. Colorless and snow requirements
    receive no allowance from this rule, and the caller must supply independent
    evidence that this mana's spending restrictions permit this activation.
    """
    decision = evaluate(bound, action, facts)
    if decision.effect != 'mana-color-permission':
        raise ValueError('An any-color payment needs its own mana-color provision')
    return conjunction([decision.applies, required in ('W', 'U', 'B', 'R', 'G'), spending_allowed])


@dataclass(frozen=True, slots=True)
class CombatDesignation:
    """Check a single designation without declaring an attack.

    The first goad requirement can apply even when the proposed destination
    fails the second. A false match never rules out attacking under another rule.
    """

    menace: bool | None = False
    cannot_block: bool | None = False
    must_attack: bool | None = False
    attack_matches: bool | None = False


def _defenders(
    legal: CandidatePool | None, beneficiary: Member, goader: str | None, attacker: PermissionFacts | None
) -> tuple[bool | None, bool | None]:
    """CR 701.15b. Only an exhaustive search can excuse attacking the goader."""
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.fragments import compile_fragment

    target = _identity(beneficiary.facts.get('attack_target'))
    kind = beneficiary.facts.get('attack_target_kind')
    controller = _identity(beneficiary.controller)

    def opponent(player: str | None) -> bool | None:
        distinct = compare_values('ne', player, controller)
        if attacker and attacker.opponents is not None:
            return conjunction((distinct, covers(map(_identity, attacker.opponents), (player,))))
        return distinct

    # A partial pool cannot excuse an expressly illegal destination.
    valid = opponent(target) if kind == 'player' else None if kind is None else kind in ('battle', 'planeswalker')
    if legal is None:
        return None, conjunction((valid, None))
    available: list[bool | None] = [] if legal.complete else [None]
    matching = available.copy()
    alternatives = available.copy()
    for defender in legal.members:
        identity = _identity(defender.identity)
        if defender.kind == 'player':
            eligible = opponent(identity)
            same_kind = _equal(kind, 'player')
            alternatives.append(conjunction((eligible, compare_values('ne', identity, goader))))
        elif defender.kind == 'object':
            # An attackable permanent can satisfy only the first requirement.
            face = defender.resolution or {}
            eligible = compile_fragment('t:battle or t:planeswalker')(face)
            same_kind = disjunction(
                conjunction((_equal(kind, role), compile_fragment(f't:{role}')(face)))
                for role in ('battle', 'planeswalker')
            )
        else:
            raise ValueError('Expected an attackable player or permanent')
        available.append(eligible)
        matching.append(conjunction((eligible, same_kind, _equal(target, identity))))
    preferred = conjunction((_equal(kind, 'player'), compare_values('ne', target, goader)))
    no_alternative = compare_values('eq', disjunction(alternatives), False)
    matches = conjunction((valid, disjunction(matching), disjunction((preferred, no_alternative))))
    return disjunction(available), matches


def combat_designation(
    graph: CompiledGraph,
    receipt: ReplacementOutcome,
    beneficiary: Member,
    action: ProposedAction,
    *,
    source_remained: bool | None = None,
    legal_defenders: CandidatePool | None = None,
    attacker: PermissionFacts | None = None,
    copied: CopyValues | None = None,
    holder_names: tuple[str, ...] | None = None,
    candidate_names: tuple[str, ...] | None = None,
) -> CombatDesignation:
    """Check one supplied active designation against a proposed action.

    Supply the current status for this result on the same occurrence. A
    namesake grant needs the copy choice, both sets of current names and
    continued presence of the source. Bind the beneficiary to the proposed
    combat. For an attack supply tapped, attack_target and attack_target_kind
    on that same member, with its current face and any attack-alone evidence.

    The legal destinations apply to this creature and combat after independent
    restrictions and voluntary costs. An opponent roster alone supplies no
    legal destinations.
    """
    from pipeline.transforms.strategy import provision_copies as copies
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.fragments import compile_fragment
    from pipeline.transforms.strategy.participant_assignments import selected_target

    edge, seen = receipt.producer, receipt.observed
    if not edge or not edge.output or edge.output.event not in ('creature-suspected', 'creature-goaded'):
        raise ValueError('Expected a suspect or goad result')
    event = edge.output.event
    status = 'suspected' if event == 'creature-suspected' else 'goaded'
    duration = RestrictionFacts(edge.source_id, edge.object_id, source_remained=source_remained)
    checks = [
        graph.check_restrictions(edge, duration).possible,
        graph._available(edge),
        receipt.permitted,
        beneficiary.kind == 'object',
        _equal(beneficiary.zone, 'battlefield'),
        compare_values('eq', beneficiary.facts.get(status), True),
    ]
    if seen is None:
        checks.append(None if receipt.status == 'unknown' else False)
    else:
        checks.extend(
            (
                seen.completed
                and seen.event == event
                and seen.producer_key == edge.key
                and seen.cause == edge.source_id,
                _equal(beneficiary.identity, seen.facts.get('object')),
            )
        )
        if edge.trigger:
            incoming = seen.trigger
            checks.append(incoming.check(edge.trigger, holder=edge.object_id) if incoming else None)
        if edge.targets:
            checks.append(selected_target(graph, edge, seen) if seen.participants else None)
        if edge.granted_by:
            # A quoted goad is conditional on the grant and its current recipients.
            names = next(
                (
                    term
                    for term in graph.provisions
                    if isinstance(term.rule, copies.SharedName)
                    and term.edge.granted_by == edge.granted_by
                    and copies._same_route(term.edge, edge)
                    and edge.printed_result
                    and term.rule.result == edge.printed_result.result_id
                    and graph._available(term.edge)
                ),
                None,
            )
            if copied and names:
                checks.extend(
                    (
                        _equal(copied.identity, seen.facts.get('source')),
                        copies.namesake(
                            names,
                            graph,
                            copied,
                            beneficiary,
                            holder_names=holder_names,
                            candidate_names=candidate_names,
                            active=source_remained,
                            actor=seen.facts.get('source_controller'),
                        ),
                    )
                )
            else:
                checks.append(None)
    active = conjunction(checks)
    proposed = conjunction(
        (
            active,
            _equal(action.subject, beneficiary.identity),
            _equal(action.actor, beneficiary.controller),
            _equal(action.combat, beneficiary.facts.get('occurrence')),
        )
    )
    if status == 'suspected':
        # CR 701.60c. Menace persists even when no block is proposed.
        return CombatDesignation(menace=active, cannot_block=conjunction((proposed, action.kind == 'block')))

    goader = _identity(seen.facts.get('source_controller')) if seen else None
    available, destination = _defenders(legal_defenders, beneficiary, goader, attacker)
    required = conjunction(
        (
            proposed,
            action.kind == 'attack',
            available,
            compile_fragment('t:creature -t:battle')(beneficiary.resolution or {}),
            compare_values('eq', beneficiary.facts.get('tapped'), False),
        )
    )
    # CR 508.1c-d. An attack requirement cannot override an attack restriction.
    compatible = [required, destination, True if beneficiary.position is not None else None]
    if attacker:
        compatible.extend(
            (
                compare_values('eq', attacker.position, beneficiary.position),
                _equal(attacker.source, action.subject),
                _equal(attacker.controller, action.actor),
            )
        )
    for bound in graph.provisions:
        if bound.position == beneficiary.position and isinstance(bound.rule, AttackAlone):
            banned = (
                evaluate(bound, action, attacker).applies if attacker and bound.position == attacker.position else None
            )
            compatible.append(compare_values('eq', banned, False))
    return CombatDesignation(must_attack=required, attack_matches=conjunction(compatible))
