"""Bind supplied graveyard membership to a single pending occurrence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import Field, create_model

from pipeline.transforms.strategy.cel_collections import compile_collection, evaluate_collection
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.fragments import _CARD_TYPES, _has_type
from pipeline.transforms.strategy.typed_guards import Closed

if TYPE_CHECKING:
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.participant_assignments import CandidatePool


# The historical name and the current name contribute a single card type.
CARD_TYPES = sorted(_CARD_TYPES - {'tribal'})
MAX_CARDS = 256
EXAMPLE = 'card_types.filter(t, graveyard.exists(c, t in c.types)).size() >= 4'
GUIDANCE = (
    'Boolean CEL for pending damage. Use graveyard (your cards), c.types (types of one card) and '
    'card_types (each card type once). Use filter, exists, all, in, size and integer comparisons. '
    'Keep combat and dealer restrictions on match.guards.'
)

_CardType = Literal[tuple(CARD_TYPES)]
_Card = create_model('GraveyardCard', __base__=Closed, types=(list[_CardType], Field(max_length=len(CARD_TYPES))))
_Scope = create_model(
    'GraveyardScope',
    __base__=Closed,
    card_types=(list[_CardType], Field(max_length=len(CARD_TYPES))),
    graveyard=(list[_Card], Field(max_length=MAX_CARDS)),
)


def check_condition(source: str) -> str:
    """Require an actual reference to the supplied pool on the author wire."""
    compile_collection(source, _Scope, 'graveyard')
    return source


@dataclass(frozen=True)
class Graveyard:
    """The controller's cards at the indicated damage proposal, in the caller's frame."""

    edge: Ability
    occurrence: str
    owner: str
    window: Literal['pending']
    pool: CandidatePool


def _types(card: dict) -> list[str] | None:
    """Use the supplied effective face. Subtypes and supertypes never add to the count."""
    line = card.get('type_line')
    if not isinstance(line, str) or card.get('card_faces') or '//' in line or _has_type(line, 'token') is not False:
        return None
    head = line.lower().partition('—')[0].split()
    if len(set(head)) != len(head):
        return None
    return [t for t in CARD_TYPES if t in head or (t == 'kindred' and 'tribal' in head)]


def graveyard_condition(source: str, edge: Ability, hit: Observation, owner: str | None) -> bool | None:
    """Withhold a conflicting scope. Missing characteristics leave a partial lower bound."""
    zone = hit.graveyard
    if (
        zone is None
        or zone.edge is not edge
        or zone.window != 'pending'
        # Two relative opponents can be different seats.
        or not _identity(owner)
        or owner != zone.owner
        or not _identity(zone.occurrence)
        or zone.occurrence != hit.facts.get('occurrence')
    ):
        return None
    holder = hit.objects.get(edge.object_id, {})
    dealer = _identity(hit.facts.get('dealer'))
    if holder.get('zone', 'battlefield') != 'battlefield' or not dealer:
        return None
    source_card = hit.objects.get(dealer, {})
    if 'controller' in source_card and source_card['controller'] != hit.facts.get('dealer_controller'):
        return None
    pool = zone.pool
    if len(pool.members) > MAX_CARDS:
        raise ValueError(f'Graveyard exceeds the {MAX_CARDS} member limit')
    complete = pool.complete is True
    known = []
    seen: set[str] = set()
    for member in pool.members:
        key = _identity(member.identity)
        if (
            not key
            or key in seen
            or key in ('you', edge.object_id, hit.facts.get('object'))
            or member.kind != 'object'
            or member.owner not in (owner, None)
            or member.zone not in ('graveyard', None)
            or (member.token is not False and member.token is not None)
        ):
            return None
        seen.add(key)
        card = hit.objects.get(key, {})
        if (
            card.get('owner', owner) != owner
            or card.get('zone', 'graveyard') != 'graveyard'
            or card.get('token', False) is not False
        ):
            return None
        if member.owner is None or member.zone is None or member.token is None:
            complete = False
            continue
        types = _types(card)
        if types is None:
            complete = False
        else:
            known.append(types)
    values = {'card_types': CARD_TYPES, 'graveyard': [{'types': row} for row in known]}
    return evaluate_collection(source, _Scope, values, partial=None if complete else 'graveyard')
