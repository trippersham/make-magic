"""Bind the other end of an attachment without assuming a battlefield."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.corpus_properties import enchant_eligible
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment


@dataclass(frozen=True)
class Participant:
    """A second object selected by the producing instruction, kept with the path as evidence."""

    role: Literal['attachment', 'dealer', 'recipient']
    object_id: str
    card: str
    controller: str | None


def aura_entries(abilities: Iterable[Ability]) -> Iterator[tuple[Ability, Endpoint]]:
    """An Aura can enter attached (CR 303.4). Multiple Enchant restrictions describe one entry."""
    seen = set()
    for ref in abilities:
        if ref.property_name != 'enchant' or ref.object_id in seen or ref.holder:
            continue
        seen.add(ref.object_id)
        player = enchant_eligible(ref, None)
        yield (
            ref,
            Endpoint(event='permanent-attached', subject='player' if player else 'deck', actor='either', fragment=''),
        )


def binding(port: Endpoint, name: str) -> str | None:
    """Read a required literal, never a reference spelled as a string."""
    values = {v for g in port.guards if isinstance(v := g.requirements.get(name), str)}
    return next(iter(values)) if len(values) == 1 else None


def linked_role(port: Endpoint, name: str, choices: tuple[str, ...]) -> str | None:
    """Find a uniquely proven participant. Never infer identity from a literal."""
    roles = [role for role in choices if any(g.links(name, role) for g in port.guards)]
    return roles[0] if len(roles) == 1 else None


def participants(
    source: Ability, port: Endpoint, cards: list[dict], controller: str | None
) -> Iterator[Participant | None]:
    """Only the producer can supply an object. A listener's query can narrow that choice."""
    role: Literal['attachment', 'dealer', 'recipient']
    if port.event == 'permanent-attached':
        role = 'attachment'
        if source.keyword_rule in ('equip', 'living-weapon') or source.property_name == 'enchant':
            yield Participant('attachment', source.object_id, source.card, controller)
            return
    elif port.event == 'damage-dealt':
        role = 'dealer'
    elif port.is_battlefield_entry and any(g.slot == 'recipient' and g.fragment for g in port.guards):
        role = 'recipient'
    else:
        yield None
        return

    if any(g.links(role, 'source') for g in port.guards):
        yield Participant(role, source.object_id, source.card, controller)
        return
    filters = [
        compile_fragment(g.fragment) for g in port.guards if g.slot == role and g.fragment and g.snapshot == 'objects'
    ]
    if not filters:
        yield None
        return
    constraint = binding(port, role + '_controller')
    # A controller explicitly identified with the actor takes part in
    # the same assignment. The guard will reject the opposite value.
    if any(g.links(role + '_controller', 'actor') for g in port.guards) or (
        role == 'dealer' and source.dealer_from and constraint is None
    ):
        # A named selector can establish permission for just one controller.
        controllers = ('you', 'opponent')
    else:
        controllers = (constraint if constraint in ('you', 'opponent') else None,)
    for position, card in enumerate(cards):
        if card.get('name') and all(match(card) is not False for match in filters):
            for owner in controllers:
                yield Participant(role, str(position), card['name'], owner)


def attached_role(port: Endpoint) -> str | None:
    """A guard names the actual recipient. Other guard expressions stay unresolved."""
    return linked_role(port, 'attached_to', ('object', 'dealer'))


def check_port(
    occurrence: Observation,
    port: Endpoint,
    ability: Ability,
    rules: AttachmentRules | None,
    *,
    listener: str,
    producer: bool = False,
    evidence: list[Ability] | None = None,
) -> bool | None:
    """An existing attachment is local to this holder. Two Auras need independent proof."""
    allowed = True
    if rules and port.guards and (role := attached_role(port)):
        facts = occurrence.facts
        key = facts.get(role)
        recipient = occurrence.objects.get(key) if isinstance(key, str) else None
        attachment = occurrence.objects.get(ability.object_id)
        if (
            isinstance(key, str)
            and recipient is not None
            and attachment is not None
            and (role == 'dealer' or port.subject != 'player')
        ):
            allowed, routes = rules.routes(
                ability,
                attachment,
                recipient,
                recipient_id=key,
                actor=rules.relative_to_holder(
                    ability,
                    facts.get('object_controller', facts.get('actor'))
                    if role == 'object'
                    else facts.get('dealer_controller'),
                ),
                token=key.startswith('token:'),
            )
            if allowed is True:
                if evidence is not None:
                    evidence.extend(routes)
                occurrence = Observation(
                    occurrence.event, {**facts, 'attached_to': key}, occurrence.objects, occurrence.resolution
                )
    return conjunction((allowed, occurrence.check(port, holder=listener, producer=producer)))
