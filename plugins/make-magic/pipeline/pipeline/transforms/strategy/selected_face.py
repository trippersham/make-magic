"""Bind a deck's explicit face choice to the original extraction lines (ADR 0028)."""

from dataclasses import dataclass

from pipeline.transforms.strategy.card_extraction import card_input, fingerprint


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
