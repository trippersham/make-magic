"""Bind a deck's explicit face choice to the original extraction lines (ADR 0028)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.card_extraction import card_input, fingerprint

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation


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
    # The single front cost must independently agree with the catalog value.
    # The reverse face does not acquire that cost.
    from pipeline.transforms.strategy.casting_costs import SelectedCost

    mana = card.get('mana_cost')
    if not isinstance(mana, str) or type(card.get('cmc')) not in (int, float):
        return
    try:
        value = SelectedCost(base_mana=mana, modes=(), additional=()).total_mana
    except ValueError:
        return
    if value is not None and value == card['cmc']:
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
