"""Source-bound permissions constrain proposed actions without producing Events.

The caller supplies occurrence evidence. A resolved grant persists independently
of its source; a continuous rule needs its source to apply. Neither result proves
that an action happened, pays a cost, or overrides another rule's prohibition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

from pydantic import Field, model_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision


type PermanentType = Literal[
    'artifact', 'creature', 'enchantment', 'land', 'planeswalker', 'battle', 'tribal', 'kindred'
]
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


type Rule = CastingAsFlash | CastProhibition | ActivationProhibition | ActivationManaAnyColor | BlockingProhibition


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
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


@dataclass(frozen=True)
class ProposedAction:
    """One proposed action with concrete occurrence identities, never a game move."""

    kind: Literal['cast', 'activate', 'block', 'attack', 'play-land']
    actor: str | None
    subject: str | None
    source_types: tuple[PermanentType, ...] | None = None
    source_zone: str | None = None
    source_controller: str | None = None
    mana_ability: bool | None = None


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
    effect = bound.declaration.effects[bound.result_index]
    if getattr(effect, 'provision', None) != bound.rule:
        raise ValueError('Permission does not match its owning effect')
    rule = cast(Rule, bound.rule)
    if not isinstance(
        rule, (CastingAsFlash, CastProhibition, ActivationProhibition, ActivationManaAnyColor, BlockingProhibition)
    ):
        raise ValueError('Not a permission provision')
    checks: list[bool | None] = [
        True if facts.source else None,
        True if action.subject else None,
        facts.result_eligible,
    ]
    dependencies = ['source-identity', 'proposed-identity', 'result-eligible']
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
    elif isinstance(rule, (CastProhibition, ActivationProhibition)):
        checks.extend(
            [
                action.kind == ('cast' if isinstance(rule, CastProhibition) else 'activate'),
                None if facts.opponents is None or action.actor is None else action.actor in facts.opponents,
                None if same_actor is None else not same_actor,
                _equal(facts.turn_player, facts.controller),
            ]
        )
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
