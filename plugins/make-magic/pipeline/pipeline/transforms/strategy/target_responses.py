"""Qualify one response against the original action. No stack or resolution simulation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from pipeline.transforms.strategy.ability_contract import Selecting
from pipeline.transforms.strategy.ability_participants import Player
from pipeline.transforms.strategy.ability_selection import is_targeting, slot_options
from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.card_rules import Endpoint, RedirectToSource
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, Path, _qualifies
from pipeline.transforms.strategy.corpus_properties import enchant_eligible
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.participant_assignments import Member, named_participant
from pipeline.transforms.strategy.targeting import Targeting, assignments, relative
from pipeline.transforms.strategy.typed_guards import PredicateContext


@dataclass(frozen=True)
class ResponseResult:
    """Selection and a useful outcome can disagree. None means evidence is missing."""

    selected: bool | None
    possible: bool | None
    reason: str
    paths: tuple[Path, ...] = ()


_ANY = Endpoint(event='became-target', subject='any', actor='either', fragment='')


def protected_target(
    response: Ability, member: Member, controller: str | None, context: PredicateContext
) -> bool | None:
    """A supplied targeting event must concern this spell and a protected player or permanent.

    CR 115.9b checks the existing target, without selecting it again.
    An ability's targeting source names its holder, not its stack occurrence.
    """
    rule = response.response
    if not rule or rule.operation != 'counter' or context.event != 'became-target':
        return True
    facts = context.facts
    obj = facts.get('object')
    checks = [
        compare_values('eq', facts.get('targeting_kind'), member.kind),
        compare_values('eq', facts.get('targeting_controller'), member.controller),
    ]
    if member.kind == 'spell':
        checks.append(compare_values('eq', facts.get('targeting_source'), member.identity))
    else:
        # No spell identity links an activated or triggered ability to
        # the supplied holder. This event can only rule it out.
        checks.append(None)
    if facts.get('kind') == 'player':
        return conjunction((*checks, rule.protects_you, compare_values('eq', obj, controller)))
    if rule.controlled is None:
        return False
    checks.extend(
        (
            compare_values('eq', facts.get('origin'), 'battlefield'),
            compare_values('eq', facts.get('object_controller'), controller),
            compile_fragment(rule.controlled)(context.objects.get(obj, {})) if isinstance(obj, str) and obj else None,
        )
    )
    return conjunction(checks)


def _selection(
    graph: ConditionalGraph, source: Ability, response: Ability, position: int, rules: AttachmentRules
) -> tuple[bool | None, Targeting | None]:
    """Use the original selector for both objects, independently of who changes the target."""
    out = source.output
    if not out or out.event != 'became-target' or out.subject != 'deck' or source.holder:
        return None, None
    if source.kind == 'spell' and position == source.position:
        return False, None
    opposing = source.position in graph._opposing
    owner = relative('you', position in graph._opposing)
    card = graph._cards[position]
    if not card.get('name'):
        return None, None
    result = False
    for assignment in assignments(source, out, response, _ANY, owner=owner, opposing=opposing):
        if assignment.external:
            return None, None
        if assignment.controller != relative('you', opposing):
            continue
        path = Path(source, response, out.event, card['name'], position, out, _ANY, targeting=assignment)
        accepted = _qualifies(path, card, list(graph._cards), {}, rules=rules)
        if accepted:
            return True, assignment
        if accepted is None:
            result = None
    return result, None


def _listeners(
    graph: ConditionalGraph,
    source: Ability,
    position: int,
    roles: Targeting,
    rules: AttachmentRules,
) -> tuple[Path, ...]:
    """A changed target can trigger Ward on the *original* action. There is no new cast."""
    out = source.output
    assert out
    cards = list(graph._cards)
    card = cards[position]
    triggered = []
    for listener in graph.abilities:
        need = listener.trigger
        if not need or need.event != 'became-target' or listener.holder or listener.position in graph._opposing:
            continue
        if source.kind == 'spell' and listener.object_id == source.object_id:
            continue
        for assignment in assignments(
            source, out, listener, need, owner=roles.object_controller, opposing=roles.opposing_source
        ):
            if assignment != roles:
                continue
            redirected = replace(assignment, cast=False, redirected=True)
            path = Path(source, listener, out.event, card['name'], position, out, need, targeting=redirected)
            if _qualifies(path, card, cards, {}, rules=rules):
                triggered.append(path)
    return tuple(triggered)


def _player_only(action: Ability) -> bool:
    """A mixed target also sets target_player. Require the sole target to bind only a player."""
    declaration = action.declaration
    if action.single_target is not True or not isinstance(declaration, Selecting):
        return False
    slots = [s for s in declaration.targets if s.mode in (None, action.mode) and is_targeting(s)]
    return len(slots) == 1 and isinstance(named_participant(slots[0]).eligible, Player)


def _stack_only(action: Ability) -> bool:
    """A spell or ability on the stack cannot be the protected permanent or player."""
    declaration = action.declaration
    if not isinstance(declaration, Selecting):
        return False
    options = [
        option
        for slot in declaration.targets
        if slot.mode in (None, action.mode) and is_targeting(slot)
        for option in slot_options(slot)
    ]
    return bool(options) and all(o.kind in ('spell', 'ability') for o in options)


def evaluate(
    graph: ConditionalGraph,
    response: Ability,
    action: Ability,
    target: int | Literal['you', 'opponent'] | None,
    replacement: int | None,
) -> ResponseResult:
    """A multi-target spell needs one specified slot. Never join different slots by type."""
    if response not in graph.abilities or action not in graph.abilities:
        raise ValueError('Both branches must belong to this graph')
    rule = response.response
    if not rule or response.holder or action.holder:
        return ResponseResult(None, None, 'missing-response')
    for pos in (target, replacement):
        if isinstance(pos, int) and not 0 <= pos < len(graph._cards):
            raise IndexError('Target outside this graph')
    if action.action_id == response.action_id and action.action_id is not None:
        return ResponseResult(False, False, 'itself')
    if action.property_name == 'enchant' and isinstance(target, str) and enchant_eligible(action, None):
        # A player-only restriction excludes a permanent even when the
        # property alone cannot establish an action on the stack.
        if rule.operation == 'counter' and not rule.protects_you:
            return ResponseResult(False, False, 'player')
        if rule.operation == 'change' and type(replacement) is int:
            return ResponseResult(None, False, 'replacement')
    # A special action is a known non-stack operation (CR 116).
    # Its payment is distinct from the spell that can be cast later.
    if action.payment_component and action.keyword_rule in ('foretell', 'plot') and action.kind is None:
        return ResponseResult(False, False, 'special-action')
    if action.kind not in ('spell', 'triggered', 'delayed', 'activated', 'loyalty'):
        return ResponseResult(None, None, 'missing-action')
    kind = 'spell' if action.kind == 'spell' else 'ability'
    if rule.kind not in ('either', kind):
        return ResponseResult(False, False, 'kind')
    if action.is_mana_ability:
        return ResponseResult(False, False, 'mana-ability')
    change = rule.operation == 'change'
    if action.targets is False:
        return ResponseResult(change and not rule.single_only, False, 'no-target')
    if rule.single_only and action.single_target is not True:
        return ResponseResult(action.single_target, action.single_target, 'count')
    selected = True if change else None
    if target is None:
        return ResponseResult(selected, None, 'missing-target')
    if _stack_only(action):
        if not change:
            return ResponseResult(False, False, 'original-target')
        if isinstance(rule, RedirectToSource):
            return ResponseResult(True, False, 'replacement')
    controller = relative('you', response.position in graph._opposing)
    if isinstance(target, str):
        if action.target_player is None:
            return ResponseResult(selected, None, 'missing-selector')
        player = relative(action.target_player, action.position in graph._opposing)
        if change:
            if type(replacement) is int and player in ('either', target) and _player_only(action):
                return ResponseResult(True, False, 'replacement')
            return ResponseResult(selected, None, 'missing-selector')
        matches = rule.protects_you and target == controller and player in ('either', target)
        return ResponseResult(matches, matches, 'player')
    rules = AttachmentRules(graph.abilities)
    accepted, roles = _selection(graph, action, response, target, rules)
    if not roles:
        return ResponseResult(selected if change else accepted, accepted, 'original-target')
    if not change:
        if rule.controlled is None or roles.object_controller != controller:
            return ResponseResult(False, False, 'controller')
        qualifies = compile_fragment(rule.controlled)(graph._cards[target])
        if not qualifies:
            return ResponseResult(qualifies, qualifies, 'protected-type')
        return ResponseResult(True, roles.counterable, 'counterable')
    if replacement is None:
        return ResponseResult(True, None, 'missing-replacement')
    if isinstance(rule, RedirectToSource) and replacement != response.position:
        return ResponseResult(True, False, 'replacement-source')
    if replacement == target:
        return ResponseResult(True, False, 'unchanged')
    accepted, new_roles = _selection(graph, action, response, replacement, rules)
    if not new_roles:
        return ResponseResult(True, accepted, 'replacement')
    return ResponseResult(True, True, 'changed', _listeners(graph, action, replacement, new_roles, rules))
