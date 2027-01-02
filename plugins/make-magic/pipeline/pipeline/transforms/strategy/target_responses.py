"""Qualify one response against the original action. No stack or resolution simulation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Literal

from pipeline.transforms.strategy.ability_contract import Selecting
from pipeline.transforms.strategy.ability_participants import Player
from pipeline.transforms.strategy.ability_selection import is_targeting, slot_options
from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.card_rules import Endpoint, RedirectToSource
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.conditional_edges import (
    CompiledGraph,
    ConditionalGraph,
    Path,
    _path_subject,
    _qualifies,
)
from pipeline.transforms.strategy.corpus_properties import enchant_eligible
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.participant_assignments import Member, named_participant
from pipeline.transforms.strategy.targeting import assignments, counterable, relative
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


def redirect_choice(
    graph: CompiledGraph,
    response: Ability,
    change: Observation,
    *,
    resolving: Member,
    chooser: str | None,
) -> bool | None:
    """CR 113.8 and 608.2c-d. Check who may choose a proposed redirect on resolution.

    The participant assignment identifies the activator. Target legality
    is a separate question for response and check_retarget, evaluated from
    the original targeting action.
    """
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.participant_assignments import selected_target, stack_ability

    if response.kind != 'activated' or not isinstance(response.response, RedirectToSource):
        return False
    valid, bound = graph.bind_pending(response, change)
    proof = bound.participants
    if valid is False:
        return False
    if not proof:
        return None
    facts = bound.facts
    controller = _identity(resolving.controller)
    return conjunction(
        (
            valid,
            True if CANONICAL else selected_target(graph, response, bound),
            proof.edge is response,
            resolving.kind == 'ability' and stack_ability(resolving.facts),
            resolving.facts.get('ability_kind') in (None, response.kind),
            compare_values('eq', facts.get('redirected'), True, strict=True),
            compare_values('eq', resolving.position, response.position, strict=True),
            compare_values('eq', resolving.zone, 'stack'),
            compare_values('eq', _identity(resolving.identity), _identity(facts.get('activation_id'))),
            compare_values('eq', _identity(resolving.identity), _identity(facts.get('stack_identity'))),
            compare_values('eq', controller, _identity(proof.actor)),
            compare_values('eq', controller, _identity(chooser)),
        )
    )


def _selection(
    graph: ConditionalGraph, source: Ability, response: Ability, target: int | Member, rules: AttachmentRules
) -> tuple[bool | None, Path | None]:
    """Use the original selector for both objects, independently of who changes the target."""
    out = source.output
    if not out or out.event != 'became-target' or out.subject != 'deck' or source.holder:
        return None, None
    support = None
    if isinstance(target, Member):
        # A token's maker supplies provenance, never the maker's printed face or position.
        support = next((edge for edge in graph.abilities if edge.key == response.holder), None)
        if not support or not support.output or support.output.event != 'token-created':
            return None, None
        position = None
        owner = target.controller
        card = graph._subjects[support.key]
    else:
        position = target
        if source.kind == 'spell' and position == source.position:
            return False, None
        owner = relative('you', position in graph._opposing)
        card = graph._cards[position]
    if not card.get('name'):
        return None, None
    opposing = source.position in graph._opposing
    receipts = graph._receipts if response.holder else None
    result = False
    for assignment in assignments(source, out, response, _ANY, owner=owner, opposing=opposing):
        if assignment.external:
            return None, None
        if assignment.controller != relative('you', opposing) or (support and assignment.object_controller != owner):
            continue
        path = Path(source, response, out.event, card['name'], position, out, _ANY, support, targeting=assignment)
        accepted = _qualifies(path, card, list(graph._cards), graph._subjects, rules=rules, receipts=receipts)
        if accepted:
            return True, path
        if accepted is None:
            result = None
    return result, None


def _listeners(graph: ConditionalGraph, selected: Path, rules: AttachmentRules) -> tuple[Path, ...]:
    """A changed target can trigger Ward on the *original* action. There is no new cast."""
    source, out, roles = selected.source, selected.producer, selected.targeting
    assert roles
    cards = list(graph._cards)
    card = _path_subject(selected, cards, graph._subjects)
    assert card
    receipts = graph._receipts if selected.support else None
    if receipts:
        # A hypothetical redirection must not register new trigger witnesses on the walk.
        receipts = replace(receipts, triggers=deepcopy(receipts.triggers))
    triggered = []
    for listener in graph.abilities:
        need = listener.trigger
        if not need or need.event != 'became-target' or listener.position in graph._opposing:
            continue
        if listener.holder and (not selected.support or listener.holder != selected.support.key):
            continue
        if source.kind == 'spell' and listener.object_id == source.object_id:
            continue
        for assignment in assignments(
            source, out, listener, need, owner=roles.object_controller, opposing=roles.opposing_source
        ):
            if assignment != roles:
                continue
            redirected = replace(assignment, cast=False, redirected=True)
            path = replace(selected, target=listener, listener=need, targeting=redirected)
            if _qualifies(path, card, cards, graph._subjects, rules=rules, receipts=receipts):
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
    replacement: int | Member | None,
) -> ResponseResult:
    """A multi-target spell needs one specified slot. Never join different slots by type."""
    if not any(edge is response for edge in graph.abilities) or not any(edge is action for edge in graph.abilities):
        raise ValueError('Both branches must belong to this graph')
    rule = response.response
    if (
        not rule
        or action.holder
        or (response.holder and (response.linked_face or not isinstance(rule, RedirectToSource)))
    ):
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
        if rule.operation == 'change' and replacement is not None:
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
            if replacement is not None and player in ('either', target) and _player_only(action):
                return ResponseResult(True, False, 'replacement')
            return ResponseResult(selected, None, 'missing-selector')
        matches = rule.protects_you and target == controller and player in ('either', target)
        return ResponseResult(matches, matches and counterable(action.output), 'player')
    if response.holder:
        # Only traversal knows the token's effective face, protections and creation routes.
        if not graph._subjects.get(response.holder) or graph._rules is None or graph._receipts is None:
            return ResponseResult(selected, None, 'missing-holder')
        rules = graph._rules
    else:
        rules = AttachmentRules(graph.abilities)
    accepted, original = _selection(graph, action, response, target, rules)
    if not original:
        return ResponseResult(selected if change else accepted, accepted, 'original-target')
    if not change:
        roles = original.targeting
        assert roles
        if rule.controlled is None or roles.object_controller != controller:
            return ResponseResult(False, False, 'controller')
        qualifies = compile_fragment(rule.controlled)(graph._cards[target])
        if not qualifies:
            return ResponseResult(qualifies, qualifies, 'protected-type')
        return ResponseResult(True, roles.counterable, 'counterable')
    if replacement is None:
        return ResponseResult(True, None, 'missing-replacement')
    if response.holder:
        if not isinstance(replacement, Member):
            return ResponseResult(True, False, 'replacement-source')
        matches = conjunction(
            (
                replacement.kind == 'object',
                replacement.position is None,
                replacement.zone in (None, 'battlefield'),
                compare_values('eq', replacement.token, True),
                compare_values('eq', replacement.identity, response.object_id),
            )
        )
        if matches is not True:
            return ResponseResult(True, matches, 'replacement-source')
        if replacement.controller not in ('you', 'opponent'):
            return ResponseResult(True, None, 'missing-controller')
    elif isinstance(rule, RedirectToSource) and replacement != response.position:
        return ResponseResult(True, False, 'replacement-source')
    elif isinstance(replacement, Member):
        return ResponseResult(True, None, 'missing-replacement')
    if replacement == target:
        return ResponseResult(True, False, 'unchanged')
    accepted, new_target = _selection(graph, action, response, replacement, rules)
    if not new_target:
        return ResponseResult(True, accepted, 'replacement')
    return ResponseResult(True, True, 'changed', _listeners(graph, new_target, rules))
