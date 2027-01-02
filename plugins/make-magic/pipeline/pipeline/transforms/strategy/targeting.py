"""Distinguish a targeting action from its target and from an action that redirects it."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from pipeline.transforms.strategy.attachment_roles import binding
from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.corpus_properties import enchant_guard
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.typed_guards import TargetingKind


@dataclass(frozen=True)
class Targeting:
    """One compatible assignment, relative to the deck. An external action has no deck identity."""

    controller: str
    object_controller: str | None
    kind: TargetingKind | None
    external: bool
    cast: bool | None
    counterable: bool | None
    opposing_source: bool = False
    redirected: bool = False

    def facts(self, source: str) -> dict:
        facts: dict = {
            'targeting_controller': self.controller,
            'object_controller': self.object_controller,
            'redirected': self.external or self.redirected,
            'targeting_cast': self.cast,
            'counterable': self.counterable,
        }
        if self.kind:
            facts['targeting_kind'] = self.kind
        if not self.external:
            facts['targeting_source'] = source
        return facts


def relative(role: str, opposing: bool) -> str:
    """Translate the source's 'you' once. Listener evidence stays in the deck's frame."""
    if not opposing or role == 'either':
        return role
    return 'you' if role == 'opponent' else 'opponent'


class AuraTarget(Endpoint):
    """CR 115.1b. All enchant clauses restrict a single spell target."""


def selections(source: Ability) -> Iterator[Endpoint]:
    """Two targeted keyword actions. Moving equipment or returning an Aura need not target."""
    if source.keyword_rule == 'equip' and source.output and source.output.event == 'permanent-attached':
        yield source.output.model_copy(update={'event': 'became-target'})
    elif source.property_name == 'enchant':
        # CR 115.1b. Enchant limits the recipient of a cast Aura. Apply all clauses together.
        guard = enchant_guard(source)
        if guard is None:
            if not CANONICAL:
                return
            player = Guard(
                condition='event.kind == "player" && event.targeting_kind == "spell" && event.targeting_cast'
            )
            yield AuraTarget(event='became-target', subject='player', fragment='', actor='you', guards=[player])
            return
        if guard.requirements.get('origin') == 'graveyard':
            # A card has no battlefield controller. Keep its type and token checks on the cast.
            yield AuraTarget(
                event='became-target', subject='deck', fragment='', actor='you', origin='graveyard', guards=[guard]
            )
        else:
            yield AuraTarget(event='became-target', subject='deck', fragment='', actor='you', origin='battlefield')


def _flag(port: Endpoint, name: str, value: bool) -> bool:
    """Literal and equality guards have identical meaning."""
    return any(g.requirements.get(name) is value for g in port.guards)


def counterable(port: Endpoint | None, *, external: bool = False) -> bool | None:
    """The original spell or ability keeps its restriction regardless of the target."""
    if port and _flag(port, 'counterable', False):
        return False
    return None if external else True


def assignments(
    source: Ability,
    port: Endpoint,
    listener: Ability,
    need: Endpoint,
    *,
    owner: str | None,
    opposing: bool,
) -> Iterator[Targeting]:
    """Bind a single controller pair for producer and listener. Never read a sentence to choose one."""
    # Changing a target keeps the controller of the original spell or ability
    # (CR 115.7). An unspecified actor on a self-redirection also leaves its
    # original action external to the deck.
    if source.property_name == 'enchant' and port.origin == need.origin == 'graveyard':
        # A graveyard card has an owner but no controller. The spell still has a controller.
        caster = relative(port.actor, opposing)
        if need.actor in ('either', caster):
            yield Targeting(
                caster, None, 'spell', external=False, cast=True, counterable=None, opposing_source=opposing
            )
        return
    if port.origin not in (None, 'battlefield') or need.origin not in (None, 'battlefield'):
        return
    external = _flag(port, 'redirected', True) or (port.subject == 'self' and port.actor == 'either')
    kind: TargetingKind | None = None
    if external:
        cited = binding(port, 'targeting_kind')
        if cited in ('spell', 'ability'):
            kind = 'spell' if cited == 'spell' else 'ability'
    elif source.kind == 'spell' or source.property_name == 'enchant':
        kind = 'spell'
    elif source.kind in ('activated', 'loyalty', 'triggered', 'delayed'):
        kind = 'ability'
    # A generic targeting action can supply the common Ward trigger. It cannot
    # also prove both typed consequences without identifying the original kind.
    if listener.keyword_rule == 'ward' and listener.mode in ('spell', 'ability') and listener.mode != kind:
        return
    cast = not external and kind == 'spell' if kind or external else None
    can_counter = counterable(port, external=external)
    if _flag(port, 'targeting_cast', False):
        cast = False
    listener_actor = relative(need.actor, listener.keyword_rule == 'ward' and owner == 'opponent')
    for actor in ('you', 'opponent'):
        if relative(port.actor, opposing) not in (actor, 'either') or listener_actor not in (actor, 'either'):
            continue
        # A token's translated trigger may allow either actor. Ward still
        # requires a different controller from that of the chosen permanent.
        if listener.keyword_rule == 'ward' and owner == actor:
            continue
        if source.keyword_rule == 'equip':
            yield Targeting(actor, actor, kind, external, cast, can_counter, opposing)
        else:
            for role in (owner,) if owner else ('you', 'opponent'):
                yield Targeting(actor, role, kind, external, cast, can_counter, opposing)


def legal_target(
    rules: AttachmentRules,
    assignment: Targeting,
    source: Ability,
    origin: dict,
    subject: dict,
    key: str,
    token: bool,
    *,
    zone: str | None = None,
) -> bool | None:
    """Check protection against the actual source, keeping unknown external characteristics unknown."""
    if zone == 'graveyard' and source.property_name == 'enchant':
        # Battlefield protection does not apply to the card. All Enchant clauses still apply.
        return rules.enchants(source.object_id, subject, origin=zone, actor=None, token=token)
    if assignment.object_controller is None:
        return None
    allowed = rules.target_legal(
        key,
        source=None if assignment.external else origin,
        controller=assignment.controller,
        object_controller=assignment.object_controller,
    )
    if source.property_name != 'enchant' and source.keyword_rule != 'equip':
        return allowed
    eligible = rules.legal(
        source.object_id,
        origin,
        subject,
        recipient_id=key,
        actor='you' if assignment.controller == assignment.object_controller else 'opponent',
        token=token,
    )
    return conjunction((allowed, eligible))


def selected_result(rules: AttachmentRules, source: Ability, out: Endpoint, facts: dict, objects: dict) -> bool | None:
    """Enforce the selected permanent's restrictions on its results, including derived departures.

    Only pair matching object selectors of the same action and mode. A payment,
    a player reward or an effect on the holder does not inherit this selection.
    """
    if out.subject != 'deck' or out.origin not in (None, 'battlefield') or '-pay-' in source.branch:
        return True
    candidates = rules.selectors_for(source, out.fragment)
    if not candidates or _independent_choice(source):
        return True
    if len(candidates) == 1:
        return _selected_object(rules, source, candidates[0], facts, objects)
    # An archived bite can distinguish equal filters by the two required
    # controllers. Neither selector can authorize the other object.
    if (
        len(candidates) == 2
        and out.event == 'damage-dealt'
        and not source.declaration
        and not source.from_results
        and (key := facts.get('dealer')) in objects
        and key != source.object_id
        and any(g.slot == 'dealer' and g.fragment == out.fragment and g.snapshot == 'objects' for g in out.guards)
    ):
        dealer = binding(out, 'dealer_controller')
        by_side = {binding(port, 'object_controller'): port for port in candidates}
        if {dealer, out.actor} == {'you', 'opponent'} and by_side.keys() == {dealer, out.actor}:
            return conjunction(
                (
                    _selected_object(rules, source, by_side[out.actor], facts, objects),
                    _selected_object(rules, source, by_side[dealer], _role_facts('dealer', facts, objects), objects),
                )
            )
    return None


def _independent_choice(source: Ability) -> bool:
    """A typed object or non-target choice does not inherit a sibling's target."""
    from pipeline.transforms.strategy.ability_contract import Selecting
    from pipeline.transforms.strategy.ability_events import ObjectResult
    from pipeline.transforms.strategy.ability_participants import Object, Ref
    from pipeline.transforms.strategy.ability_selection import is_targeting

    if not isinstance(source.declaration, Selecting) or source.from_results:
        return False
    result = source.printed_result
    if not isinstance(result, ObjectResult):
        return False
    subject = result.subject
    if isinstance(subject, Object):
        return True
    if isinstance(subject, Ref) and not subject.via and subject.role in (None, 'subject'):
        return any(slot.id == subject.origin and not is_targeting(slot) for slot in source.declaration.targets)
    return False


def _role_facts(role: str, facts: dict, objects: dict) -> dict:
    """Use the separately selected printed card, without the recipient's token or controller facts."""
    key = facts[role]
    return {
        'source': facts['source'],
        'object': key,
        'object_name': objects[key].get('name'),
        'object_owner': 'you' if key.isdecimal() else None,
        'actor': facts.get(role + '_controller'),
        'token': key.startswith('token:'),
    }


def selected_attachment(
    rules: AttachmentRules, source: Ability, out: Endpoint, facts: dict, objects: dict
) -> bool | None:
    """Check a mover's separate targeting of the attachment, independently of the bearer.

    Archived moves identify the second selector by its exact role filter.
    Typed attachment sources are self or non-target choices, so an unrelated
    targeting of the same type cannot constrain them.
    """
    key = facts.get('attachment')
    if source.declaration or key is None or key == source.object_id:
        return True
    selected = _role_facts('attachment', facts, objects)
    checks: list[bool | None] = []
    for guard in out.guards:
        if guard.slot != 'attachment' or not guard.fragment or guard.snapshot != 'objects':
            continue
        candidates = rules.selectors_for(source, guard.fragment)
        if len(candidates) == 1:
            checks.append(_selected_object(rules, source, candidates[0], selected, objects))
        elif candidates:
            checks.append(None)
    return conjunction(checks)


def _selected_object(
    rules: AttachmentRules, source: Ability, selector: Endpoint, facts: dict, objects: dict
) -> bool | None:
    """Recheck a single object on a matching selector of the same action and mode."""
    key, actor = facts['object'], facts['actor']
    if key == source.object_id and (source.kind == 'spell' or actor != selector.actor != 'either'):
        return False
    checks: list[bool | None] = []
    for assignment in assignments(source, selector, source, selector, owner=actor, opposing=False):
        selected = {
            **facts,
            **assignment.facts(source.object_id),
            'actor': assignment.controller,
            'origin': 'battlefield',
        }
        check = Observation('became-target', selected, objects).check(selector, holder=None, producer=True)
        allowed = legal_target(rules, assignment, source, objects[source.object_id], objects[key], key, facts['token'])
        checks.append(conjunction((check, allowed)))
    return True if True in checks else None if None in checks else False
