"""Bind separately reviewed back-face labels for offline inspection of flat sources."""

from pathlib import Path

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.graph_builder import direct_enabled
from pipeline.transforms.strategy.selected_face import ReviewedBack, select_face
from tools.whole_card_behavior import Frame, Pin, Row, _frame
from tools.whole_card_inventory import archive_fingerprint, inventory, question_index, sealed


def _bind(
    card: Row, subject: Row, citations: Row, supplement: Row, meta: Row, layout: str, *, migration: bool = False
) -> Row:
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
        or subject['fingerprint'] != (archive_fingerprint(source) if migration else fingerprint(source))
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

    # Bind the verified label to the full input used by the replay graph, including its checked price.
    bound = dict(card, _reviewed_back=ReviewedBack(fingerprint(source), names[1]))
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


def reviewed_back(
    root: Path, key: str, card: Row, questions: Row, pins: dict[str, Pin], *, migration: bool = False
) -> ReviewedBack:
    """Require all three independent seals for the same source and reviewed question set."""
    if not isinstance(pins, dict) or pins.keys() != {'supplement', 'characteristics', 'layouts'}:
        raise ValueError('expected supplement, characteristics and layouts pins')
    try:
        bound = _bind(
            card,
            questions['subjects'][key],
            questions['citations'],
            sealed(root, pins['supplement']),
            sealed(root, pins['characteristics'])[key],
            sealed(root, pins['layouts'])[key],
            migration=migration,
        )
    except (KeyError, TypeError) as error:
        raise ValueError('incomplete reviewed face evidence') from error
    return bound['_reviewed_back']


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
    card = sealed(root, catalog)[key]
    if card_input(card) != panel.inputs[key]:
        raise ValueError('changed characteristics source')
    pins = {'supplement': supplement, 'characteristics': characteristics, 'layouts': layouts}
    back = reviewed_back(root, key, card, questions, pins)
    files = sealed(root, {'path': 'inventory.json', 'sha256': panel.digest})
    raw = sealed(root, files['documents'])[key]
    events = set(load_assets().events)
    frame = _frame(card, raw, Extraction.model_json_schema(), events, back=back)
    if frame.record is None:
        raise ValueError('cannot inspect a rejected document')
    return frame
