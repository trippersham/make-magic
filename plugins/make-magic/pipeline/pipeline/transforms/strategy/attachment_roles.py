"""Bind the other end of an attachment without assuming a battlefield."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import PrivateAttr

from pipeline.transforms.strategy.attachment_rules import AttachmentRules, AuraEntry
from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.corpus_properties import enchant_eligible
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


@dataclass(frozen=True)
class Participant:
    """A second object selected by the producing instruction, kept with the path as evidence."""

    role: Literal['attachment', 'dealer', 'recipient']
    object_id: str
    card: str
    controller: str | None


class AuraPort(Endpoint):
    """Keep the spell selector on the two projections of a cast Aura, outside the wire contract."""

    _selectors: tuple[Endpoint, ...] = PrivateAttr()

    @classmethod
    def bind(cls, port: Endpoint, selectors: tuple[Endpoint, ...]) -> 'AuraPort':
        result = cls.model_validate(port.model_dump())
        result._selectors = selectors
        return result

    def matches(self, pending: Observation, holder: str | None) -> bool | None:
        """CR 303.4. A spell keeps its target. A noncast entry supplies its own recipient."""
        incoming = pending.trigger
        if not incoming:
            return True
        facts, prior = pending.facts, incoming.facts
        attaching = self.event == 'permanent-attached'
        source = _identity(facts.get('attachment' if attaching else 'object'))
        recipient = _identity(facts.get('object') if attaching else facts.get('recipient', facts.get('attached_to')))
        tests = [compare_values('eq', source, holder), compare_values('ne', source, recipient)]
        if not attaching and facts.get('attached_to') is not None:
            tests.append(compare_values('eq', recipient, _identity(facts['attached_to'])))
        if incoming.event == 'became-target':
            tests.extend(
                (
                    compare_values('eq', prior.get('targeting_kind'), 'spell'),
                    compare_values('eq', prior.get('targeting_cast'), True, strict=True),
                    compare_values('eq', _identity(prior.get('targeting_source')), source),
                    compare_values('eq', _identity(prior.get('object')), recipient),
                    compare_values('eq', facts.get('actor'), prior.get('actor')),
                )
            )
            for selector in self._selectors:
                tests.append(incoming.check(selector, holder=holder, producer=True))
                if attaching:
                    tests.append(compare_values('eq', facts.get('origin'), selector.origin))
                for snapshot in (incoming.resolution, pending.resolution):
                    if snapshot is None:
                        continue
                    row = snapshot.get(recipient or '', {})
                    now = dict(
                        prior, origin=row.get('zone', prior.get('origin')), token=row.get('token', prior.get('token'))
                    )
                    tests.append(
                        Observation(incoming.event, now, snapshot).check(selector, holder=holder, producer=True)
                    )
        elif attaching and prior.get('cast') is False and prior.get('destination') == 'battlefield':
            tests.extend(
                (
                    incoming.completed,
                    compare_values('eq', source, _identity(prior.get('object'))),
                    compare_values('eq', recipient, _identity(prior.get('recipient', prior.get('attached_to')))),
                    compare_values('eq', recipient, _identity(prior.get('attached_to', recipient))),
                    compare_values('eq', facts.get('actor'), prior.get('actor')),
                )
            )
        else:
            return True
        return conjunction(tests)


class BattlefieldAuraPort(AuraPort, AuraEntry):
    """Keep both the spell selector and the battlefield pair restrictions on native entry."""


def bind_aura_ports(supplies: list[tuple[Ability, Endpoint]], missing: set[str]) -> None:
    """Bind admitted enchant clauses to the same native entry and initial attachment."""
    selectors: dict[str, list[Endpoint]] = {}
    for ability, port in supplies:
        if ability.property_name == 'enchant' and port.event == 'became-target':
            selectors.setdefault(ability.object_id, []).append(port)
    if not selectors:
        return
    for i, (ability, port) in enumerate(supplies):
        key = ability.object_id
        if key not in selectors or key in missing:
            continue
        if (not ability.line and port.event == 'permanent-enters-battlefield') or (
            ability.property_name == 'enchant' and port.event == 'permanent-attached'
        ):
            native = not ability.line and any(p.origin == 'battlefield' for p in selectors[key])
            kind = BattlefieldAuraPort if native else AuraPort
            supplies[i] = ability, kind.bind(port, tuple(selectors[key]))


def entering_attached(graph: 'CompiledGraph', entry: Observation, *, holder: str | None = None) -> bool | None:
    """Recheck an explicit noncast recipient against the entrant's enchant properties."""
    key = _identity(entry.facts.get('object'))
    holder = holder or key
    if (
        not key
        or not holder
        or not any(a.object_id == holder and a.property_name == 'enchant' for a in graph.abilities)
    ):
        return True
    target = _identity(entry.facts.get('recipient', entry.facts.get('attached_to')))
    if not target:
        return None
    if target == key or entry.facts.get('attached_to') not in (None, target):
        return False
    rules = AttachmentRules(graph.abilities, missing_enchant=graph._missing_enchant)
    if rules.battlefield_recipient(holder):
        return rules.entry_pair(entry, holder, targeted=False)
    snapshot = entry.objects if entry.resolution is None else entry.resolution
    row = snapshot.get(target, {})
    if not row.get('zone'):
        return None
    token = row.get('token')
    if token is None:
        if graph.is_token_identity(target):
            token = True
        elif any(
            str(i) == target and card.get('oracle_id') and card['oracle_id'] == row.get('oracle_id')
            for i, card in enumerate(graph.cards)
        ):
            token = False
    return rules.enchants(holder, row, origin=row['zone'], actor=row.get('controller'), token=token)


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
