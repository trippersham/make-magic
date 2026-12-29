"""Inspect a certified flat card with a separately reviewed name, outside historical replay."""

from dataclasses import replace
from pathlib import Path

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.graph_builder import direct_enabled
from pipeline.transforms.strategy.selected_face import ReviewedBack, select_face
from tools.whole_card_behavior import Frame, Pin, Row, _frame, _inspect
from tools.whole_card_inventory import inventory, question_index, sealed


def _bind(card: Row, subject: Row, citations: Row, supplement: Row, meta: Row, layout: str) -> Row:
    """Check the independent labels and all line owners against the production selector."""
    source = card_input(card)
    names = subject['faces']
    if (
        'card_faces' in card
        or '_reviewed_back' in card
        or card.get('layout', meta['layout']) != meta['layout']
        or not isinstance(layout, str)
        or not layout.strip()
        or subject['layout_evidence'] != layout
        or subject['characteristics'] != meta
        or subject['fingerprint'] != fingerprint(source)
        or not source['oracle_id'] == subject['oracle_id'] == meta['oracle_id']
    ):
        raise ValueError('review does not match the flat source')
    if (
        not isinstance(names, list)
        or len(names) != 2
        or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in names)
        or not card['name'] == source['name'] == subject['name'] == names[0]
        or meta['name'] != ' // '.join(names)
        or supplement != {'name': meta['name']}
        or [face['name'] for face in meta['faces']] != names
        or ' // '.join(face['type_line'] for face in meta['faces']) != source['type_line']
        or ('mana_cost' in card and card['mana_cost'] != meta['faces'][0].get('mana_cost'))
    ):
        raise ValueError('reviewed face order or characteristics differ')

    bound = dict(card, _reviewed_back=ReviewedBack(subject['fingerprint'], names[1]))
    lines = source['lines']
    owners: dict[int, str] = {}
    for name in names:
        selection = select_face(dict(bound, selected_face=name), lines)
        if not selection or not selection[1]:
            raise ValueError('unresolved reviewed face or boundary')
        for line in selection[1]:
            owners[line] = name
    for i, (ref, quote) in enumerate(zip(subject['lines'], lines, strict=True), 1):
        row = citations[ref]
        if type(row['line']) is not int or row != {
            'line': i,
            'quote': quote,
            'face': owners.get(i),
            'oracle_id': source['oracle_id'],
        }:
            raise ValueError('reviewed citation or face differs from source')
    return bound


def reviewed_faces(
    root: Path, key: str, *, campaign: Pin, catalog: Pin, supplement: Pin, characteristics: Pin, layouts: Pin
) -> Frame:
    """Authenticate the pins externally. Only the explicit offline query uses the reviewed second label."""
    if not direct_enabled():
        raise ValueError('reviewed faces require the direct builder')
    study = sealed(root, campaign)
    panel = inventory(root)
    if study['version'] != 'campaign-v1' or study['inventory'] != panel.digest or key not in panel.certified:
        raise ValueError('expected a certified source in the reviewed campaign')
    question_index(panel, root, study['questions'], tuple(study['ids']))
    questions = sealed(root, study['questions'])
    subject = questions['subjects'][key]
    card = sealed(root, catalog)[key]
    if card_input(card) != panel.inputs[key]:
        raise ValueError('changed characteristics source')
    bound = _bind(
        card,
        subject,
        questions['citations'],
        sealed(root, supplement),
        sealed(root, characteristics)[key],
        sealed(root, layouts)[key],
    )
    files = sealed(root, {'path': 'inventory.json', 'sha256': panel.digest})
    raw = sealed(root, files['documents'])[key]
    events = set(load_assets().events)
    original = _frame(card, raw, Extraction.model_json_schema(), events)
    if original.record is None:
        raise ValueError('cannot inspect a rejected document')
    faces = tuple(_inspect(bound, name, original.record, events) for name in subject['faces'])
    return replace(original, faces=faces)
