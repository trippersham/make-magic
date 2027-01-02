"""Bind a deck's explicit face choice to the original extraction lines (ADR 0028)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.card_extraction import card_input, fingerprint

if TYPE_CHECKING:
    from pipeline.transforms.strategy.casting_payments import Unit
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


@dataclass(frozen=True)
class ReviewedBack:
    """A verified second label for a flat front-only name. Never accept a catalog JSON field as review."""

    fingerprint: str
    name: str


def _parts(value: str) -> list[str]:
    return [part.strip() for part in value.split('//')]


def _structured(card: dict, faces: list[dict], lines: list[str]) -> tuple[dict, set[int]] | None:
    """Check the face labels against the same source that numbered the record."""
    if len(faces) < 2:
        return None
    for face in faces:
        if not isinstance(face, dict) or not isinstance(face.get('oracle_text'), str) or face.get('card_faces'):
            return None
        for field in ('name', 'type_line'):
            value = face.get(field)
            if not isinstance(value, str) or not value.strip() or '//' in value or '|' in value:
                return None

    names = [face['name'] for face in faces]
    choice = card['selected_face']
    if choice not in names or len(set(names)) != len(names):
        return None
    source = card_input(card)
    if lines != source['lines']:
        return None
    for field in ('name', 'type_line'):
        combined = source[field] or ''
        if '//' in combined and _parts(combined) != [face[field] for face in faces]:
            return None

    # Only the face supplies characteristics. The parent supplies the record identity.
    effective = {**faces[names.index(choice)], 'oracle_id': card['oracle_id']}
    effective.pop('card_faces', None)
    indices = {i for i, line in enumerate(lines, 1) if line.startswith(f'{choice} | ')}
    return effective, indices


def card_at_rest(card: dict) -> dict:
    """Use the whole split card and the front of a double-faced card (CR 709.4, 712.8)."""
    faces = card.get('card_faces')
    if not faces and card.get('layout') in (None, 'adventure'):
        # CR 716. Outside an Adventure spell, only the normal characteristics apply.
        types = _parts(card.get('type_line') or '')
        if len(types) == 2 and types[1] in ('Instant — Adventure', 'Sorcery — Adventure'):
            source = card_input(card)
            names = _parts(source['name'])
            if len(names) == 2 and 'Adventure' not in types[0].split():
                normal = present_face(dict(card, selected_face=names[0]), source['lines'])
                if normal:
                    return normal[0]
    if card.get('layout') == 'split' or not faces:
        return card
    if card.get('layout') in ('modal_dfc', 'transform', 'adventure'):
        front = {**card, **faces[0]}
        front.pop('card_faces', None)
        return front
    return card


def select_face(card: dict, lines: list[str]) -> tuple[dict, set[int]] | None:
    """Return one effective face and its one-based record positions, or leave the choice unresolved."""
    choice = card.get('selected_face')
    if not isinstance(choice, str) or not choice.strip() or not card.get('oracle_id'):
        return None
    if not isinstance(card.get('name'), str) or not isinstance(card.get('type_line') or '', str):
        return None
    faces = card.get('card_faces')
    if faces:
        return _structured(card, faces, lines) if isinstance(faces, list) else None

    if not isinstance(card.get('oracle_text'), str):
        return None
    source = card_input(card)
    names = _parts(source['name'])
    review = card.get('_reviewed_back')
    if isinstance(review, ReviewedBack):
        # This label affects selection only. The original source still owns the fingerprint.
        if len(names) != 1 or review.fingerprint != fingerprint(source) or '//' in review.name or '|' in review.name:
            return None
        names.append(review.name)
    types = _parts(source['type_line'] or '')
    if len(names) < 2 or len(names) != len(types) or not all(names) or not all(types):
        return None
    if choice not in names or len(set(names)) != len(names) or lines != source['lines']:
        return None

    # The lake joins face texts with a standalone separator. A missing boundary
    # leaves the line owner unknown, even when the names and types agree.
    boundaries = [i for i, line in enumerate(lines) if line == '//']
    if len(boundaries) != len(names) - 1:
        return None
    index = names.index(choice)
    start = boundaries[index - 1] + 1 if index else 0
    stop = boundaries[index] if index < len(boundaries) else len(lines)
    effective = {
        'oracle_id': card['oracle_id'],
        'name': choice,
        'type_line': types[index],
        'oracle_text': '\n'.join(lines[start:stop]),
    }
    return effective, set(range(start + 1, stop + 1))


def present_face(card: dict, lines: list[str]) -> tuple[dict, set[int]] | None:
    """Price a selected flat spell only when the ordered prices align with both verified names."""
    selection = select_face(card, lines)
    if not selection or card.get('card_faces') or not isinstance(card.get('mana_cost'), str):
        return selection
    names = _parts(card_input(card)['name'])
    prices = _parts(card['mana_cost'])
    if len(names) != 2 or len(prices) != len(names):
        return selection
    from pipeline.transforms.strategy.casting_costs import mana_symbols

    try:
        for price in prices:
            mana_symbols(price)
    except ValueError:
        return selection
    face, _ = selection
    face['mana_cost'] = prices[names.index(face['name'])]
    return selection


def bind_transform_value(card: dict, selected: dict, lines: list[str], edges: list['Ability']) -> None:
    """CR 202.3b. A reviewed label alone cannot establish a transforming double-faced card."""
    if not isinstance(card.get('_reviewed_back'), ReviewedBack) or card.get('layout') not in (None, 'transform'):
        return
    front = select_face(dict(card, selected_face=card['name']), lines)
    if not front:
        return
    _, positions = front
    if not any(
        edge.line in positions
        and (edge.ability_line or edge.line) in positions
        and edge.kind == 'activated'
        and edge.granted_by is None
        and edge.holder is None
        and edge.command_source is None
        and edge.output
        and edge.output.event == 'permanent-transformed'
        and edge.output.subject == 'self'
        for edge in edges
    ):
        return
    bind_front_value(card.get('mana_cost'), card.get('cmc'), selected)


def bind_front_value(mana: object, cmc: object, selected: dict) -> None:
    """CR 202.3b. Corroborate the value of a transforming face without copying the front cost."""
    from pipeline.transforms.strategy.casting_costs import SelectedCost

    if not isinstance(mana, str) or type(cmc) not in (int, float):
        return
    try:
        value = SelectedCost(base_mana=mana, modes=(), additional=()).total_mana
    except ValueError:
        return
    if value is not None and value == cmc:
        selected['cmc'] = value


def transform_in_place(graph: 'CompiledGraph', producer: 'Ability', pending: 'Observation') -> bool:
    """CR 701.27c,g. Reject contrary evidence without reconstructing change history."""
    holder = producer.object_id
    before = pending.objects.get(holder, {})
    current = (pending.resolution or {}).get(holder, {})
    if any(pending.facts.get(key) not in (None, 'battlefield') for key in ('origin', 'zone', 'destination')):
        return False
    if any(view.get('zone') not in (None, 'battlefield') for view in (before, current)):
        return False
    # Only two battlefield snapshots establish a change before the effect.
    # A printed face alone may instead describe the proposed result.
    if before.get('zone') != 'battlefield' or current.get('zone') != 'battlefield':
        return True
    if producer.holder or producer.command_source or producer.granted_by or producer.kind != 'activated':
        return True
    if any(view.get('oracle_id') not in (None, producer.oracle_id) for view in (before, current)):
        return False
    card = graph.card_at_rest(producer.position)
    review = card.get('_reviewed_back')
    return not (
        isinstance(review, ReviewedBack)
        and card.get('layout') in (None, 'transform')
        and before.get('oracle_id') == current.get('oracle_id') == producer.oracle_id
        and before.get('name') == producer.card == card['name']
        and current.get('name') == review.name
    )


def adventurer(card: dict, lines: list[str], selected: dict) -> dict | None:
    """Bind both sets of copiable values to one verified choice (CR 716.2b-3b)."""
    from pipeline.transforms.strategy.casting_costs import SelectedCost
    from pipeline.transforms.strategy.entrant_copy import copiable_values

    names = _parts(card_input(card)['name'])
    if card.get('layout') not in (None, 'adventure') or len(names) != 2:
        return None
    normal = present_face(dict(card, selected_face=names[0]), lines)
    inset = present_face(dict(card, selected_face=names[1]), lines)
    if (
        not normal
        or not inset
        or 'Adventure' in normal[0]['type_line'].split()
        or inset[0]['type_line'] not in ('Instant — Adventure', 'Sorcery — Adventure')
    ):
        return None
    for face in (normal[0], inset[0]):
        if isinstance(mana := face.get('mana_cost'), str):
            try:
                value = SelectedCost(base_mana=mana, modes=(), additional=()).total_mana
            except ValueError:
                return None
            if value is not None:
                face['cmc'] = value
    normal[0]['adventure'] = copiable_values(inset[0])
    selected.update(inset[0] if selected['name'] == names[1] else normal[0])
    return normal[0]


def can_turn_face_up(
    graph: 'CompiledGraph',
    entry: 'ReplacementOutcome',
    permanent: 'Member',
    *,
    actor: str | None,
    priority: bool | None,
    remained_face_down: bool | None,
    shown_to_all: str | None,
    units: Sequence['Unit'] | None,
    uses_stack: bool | None,
) -> bool | None:
    """Check the printed-cost special action for a manifested or cloaked card.

    CR 116.2b, 701.40a-b and 701.58a-b. Supply uninterrupted face-down
    status since entry, even when control has changed. The card shown
    to everyone determines the price independently of morph or disguise.
    """
    from pipeline.transforms.strategy.card_rules import FACE_DOWN_ENTRIES
    from pipeline.transforms.strategy.casting_payments import allocate_ability_mana
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.fragments import compile_fragment

    edge, seen = entry.producer, entry.observed
    if not edge or not edge.output or edge.output.event not in FACE_DOWN_ENTRIES or entry.permitted is False:
        return False
    if not any(edge is a for a in graph.abilities) or not graph._available(edge):
        return None
    if not seen:
        return None if entry.status == 'unknown' else False
    if not seen.completed or seen.event != edge.output.event or seen.producer_key != edge.key:
        return False
    proof = seen.participants
    if not proof or not edge.selection_id:
        return None
    chosen = proof.assignments.get(edge.selection_id)
    if chosen is None:
        return None
    if proof.edge is not edge or len(chosen) != 1:
        return False
    card = chosen[0]
    position = card.position
    if position is None:
        return None
    if type(position) is not int or not 0 <= position < len(graph._cards):
        return False
    face = graph.card_at_rest(position)
    price = face.get('mana_cost')
    identity = _identity(card.identity)
    selection = graph.participants(
        edge, proof.assignments, pools=proof.pools, actor=proof.actor, context=entry.proposed.context()
    )
    return conjunction(
        (
            entry.permitted,
            selection.possible,
            seen.action == seen.cause == edge.source_id,
            entry.proposed.producer_key == edge.key,
            entry.proposed.event == seen.event,
            compare_values('eq', _identity(entry.proposed.facts.get('object')), identity),
            compare_values('eq', seen.facts.get('destination'), 'battlefield'),
            compare_values('eq', seen.objects.get(identity or '', {}).get('oracle_id'), face.get('oracle_id')),
            compare_values('eq', permanent.token, False, strict=True),
            card.kind == permanent.kind == 'object',
            compare_values('eq', _identity(seen.facts.get('object')), identity),
            compare_values('eq', _identity(permanent.identity), identity),
            compare_values('eq', permanent.position, position, strict=True),
            compare_values('eq', permanent.zone, 'battlefield'),
            compare_values('eq', permanent.facts.get('face_up'), False, strict=True),
            compare_values('eq', permanent.facts.get('face_down', True), True, strict=True),
            compare_values('eq', remained_face_down, True, strict=True),
            compare_values('eq', _identity(permanent.controller), _identity(actor)),
            compare_values('eq', priority, True, strict=True),
            compare_values('eq', uses_stack, False, strict=True),
            compare_values('eq', _identity(shown_to_all), identity),
            compile_fragment('t:creature')(face),
            False if price == '' else allocate_ability_mana(graph, price, units, actor=actor),
        )
    )


def turned_face_up(
    graph: 'CompiledGraph',
    entry: 'ReplacementOutcome',
    permanent: 'Member',
    *,
    actor: str | None,
    priority: bool | None,
    remained_face_down: bool | None,
    shown_to_all: str | None,
    units: Sequence['Unit'] | None,
    uses_stack: bool | None,
    unmodified: bool | None,
) -> 'Member | None':
    """CR 708.8, 708.10. Project normal copiable values without a second entry.

    Require evidence that no copy or other effect changes the normal values.
    Leave the same permanent's status and counters outside that projection.
    """
    from pipeline.transforms.strategy.entrant_copy import copiable_values

    if unmodified is not True or permanent.facts.get('copy', False) is not False or permanent.position is None:
        return None
    if (
        can_turn_face_up(
            graph,
            entry,
            permanent,
            actor=actor,
            priority=priority,
            remained_face_down=remained_face_down,
            shown_to_all=shown_to_all,
            units=units,
            uses_stack=uses_stack,
        )
        is not True
    ):
        return None
    normal = copiable_values(graph.card_at_rest(permanent.position))
    facts = dict(permanent.facts, face_up=True)
    if 'face_down' in facts:
        facts['face_down'] = False
    return replace(permanent, facts=facts, resolution=normal)
