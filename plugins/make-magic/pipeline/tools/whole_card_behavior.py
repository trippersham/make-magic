"""Replay sealed whole-card declarations offline. Only independent questions can judge the graphs."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pipeline.transforms.strategy import direct_graph, machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import migrate_targets
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.compiler_diagnostics import GRAPH_LIMITATIONS
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph
from pipeline.transforms.strategy.extraction_repair import _omissions
from pipeline.transforms.strategy.graph_builder import direct_enabled
from pipeline.transforms.strategy.graph_observation import CompiledGraph, inspect_card
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.selected_face import ReviewedBack
from pipeline.transforms.strategy.structured_author import checked_document
from tools.verify_mechanics import study_object
from tools.whole_card_admission import Admission, Finding, Retained, Status
from tools.whole_card_inventory import Panel, inventory, sealed
from tools.whole_card_references import replay_documents

type Pin = dict[str, str]
type Row = dict[str, Any]


@dataclass(frozen=True)
class Face:
    """Keep the graph even if traversal fails. A missing graph cannot prove absence."""

    name: str
    graph: CompiledGraph | None = None
    traversal: ConditionalGraph | None = None
    failure: Row | None = None

    def report(self) -> Row:
        return {
            'face': self.name,
            'source': asdict(self.graph.sources[0]) if self.graph else None,
            'gaps': [asdict(gap) for gap in self.graph.gaps] if self.graph else None,
            'traversed': self.traversal is not None,
            'failure': self.failure,
        }


@dataclass(frozen=True)
class Frame:
    """Keep one complete record for replay in independently selected partner decks."""

    card: Row
    faces: tuple[Face, ...]
    record: CardRecord | None = None
    admission: Admission | None = None
    failure: Row | None = None

    def report(self) -> Row:
        return {
            'oracle_id': self.card['oracle_id'],
            'fingerprint': fingerprint(card_input(self.card)),
            'failure': self.failure,
            'admission': self.admission.model_dump(mode='json', exclude={'consumer_ns'}) if self.admission else None,
            'faces': [face.report() for face in self.faces],
        }


@dataclass(frozen=True)
class Replay:
    """The linked record is available to a resolver but never occupies a roster position."""

    certified: dict[str, Frame]
    held: dict[str, str]
    linked: Frame
    inventory_digest: str
    catalog_digests: tuple[str, ...]
    linked_digest: str
    review_digest: str | None = None
    face_digests: dict[str, dict[str, str]] | None = None

    held_frames: dict[str, Frame] = field(default_factory=dict)

    def report(self) -> Row:
        """Emit deterministic operational evidence separately from reviewed questions and answers."""
        return {
            'version': 'behavior-operational-v2' if self.review_digest else 'behavior-operational-v1',
            **({'review': self.review_digest} if self.review_digest else {}),
            **({'face_supplements': self.face_digests} if self.face_digests else {}),
            'inventory': self.inventory_digest,
            'catalogs': list(self.catalog_digests),
            'linked_document': self.linked_digest,
            'extraction': machine_vocab.EXTRACTION_VERSION,
            'derivation': machine_vocab.DERIVATION_VERSION,
            'certified': {key: frame.report() for key, frame in self.certified.items()},
            'held': self.held,
            **({'held_frames': {k: f.report() for k, f in self.held_frames.items()}} if self.held_frames else {}),
            'linked': self.linked.report(),
        }


def _failure(stage: str, error: Exception) -> Row:
    """Exclude rejected input text and retain each validation location."""
    result: Row = {'stage': stage, 'error': type(error).__name__}
    if isinstance(error, ValidationError):
        result['issues'] = [{'code': e['type'], 'location': e['loc']} for e in error.errors(include_input=False)]
    return result


def _inspect(card: Row, name: str, record: CardRecord, events: set[str]) -> Face:
    graph = None
    try:
        graph = inspect_card(dict(card, selected_face=name), record, events)
        if graph.sources[0].face != name:
            return Face(name, graph, failure={'stage': 'face', 'error': 'unresolved'})
        return Face(name, graph, graph.traverse())
    except Exception as error:
        # One bad face must not suppress another face or the rest of the inventory.
        return Face(name, graph, failure=_failure('inspect' if graph is None else 'traverse', error))


def _frame(
    card: Row, raw: Row, schema: Row, events: set[str], *, back: ReviewedBack | None = None, historical: bool = True
) -> Frame:
    data = card_input(card)
    names = [face['name'] for face in card.get('card_faces') or ()]
    if not names:
        names = (
            [part.strip() for part in data['name'].split('//')] if '//' in (data['type_line'] or '') else [card['name']]
        )
    if back is not None:
        names = [card['name'], back.name]
    stage = 'migration'
    omissions = ()
    try:
        # migrate_targets also migrates archived guards. Recheck the complete current wire document.
        current = migrate_targets(raw) if historical else raw
        stage = 'schema'
        text = checked_document(json.dumps(current, allow_nan=False).encode(), schema)
        stage = 'typed'
        packet = Extraction.model_validate_json(text)
        record = CardRecord(
            oracle_id=data['oracle_id'],
            source_name=data['name'],
            source_type_line=data['type_line'],
            fingerprint=fingerprint(data),
            lines=data['lines'],
            model_id='offline',
            extraction_version=machine_vocab.EXTRACTION_VERSION,
            extraction=packet,
        )
        stage = 'compiler'
        omissions = tuple(
            Finding(source='author', code=d.code, line=d.line, pointer=d.pointer) for _, d in _omissions(packet)
        )
        compilation = direct_graph.compile_card(packet, record.lines, card, 0)
    except Exception as error:
        rejected = None
        if stage == 'compiler':
            issue = Finding(source='compiler', code='rejected-document')
            rejected = Admission(status='compiler', diagnostics=(*omissions, issue))
        return Frame(card, tuple(Face(name) for name in names), admission=rejected, failure=_failure(stage, error))

    findings = tuple(
        Finding(source=d.source, code=d.code, line=d.line, pointer=d.pointer) for d in compilation.diagnostics
    )
    findings += tuple(item for item in omissions if item not in findings)
    status: Status = 'admitted'
    if any(d.source == 'compiler' and d.code not in GRAPH_LIMITATIONS for d in findings):
        status = 'compiler'
    elif findings or compilation.gaps:
        status = 'unsupported'
    admission = Admission(
        status=status,
        diagnostics=findings,
        gaps=tuple(sorted(compilation.gaps)),
        retained=tuple(Retained(line=a.line, result_index=a.result_index) for a in compilation.abilities),
    )
    # Only selection consumes the label. Compilation and the returned source keep their original identity.
    selection = dict(card, _reviewed_back=back) if back is not None else card
    return Frame(card, tuple(_inspect(selection, name, record, events) for name in names), record, admission)


def replay(
    root: Path,
    panel: Panel,
    *,
    catalogs: Sequence[Pin],
    linked_document: Pin,
    review: Pin | None = None,
    face_supplements: dict[str, dict[str, Pin]] | None = None,
) -> Replay:
    """Read externally reviewed JSON pins. Catalogs use inventory keys plus a separate linked row.

    The caller authenticates the pins alongside its question manifest. Ignore unrelated catalog
    rows. Refuse missing or crossed characteristics before using any document as graph evidence.
    Reviewed campaigns may supply supplement, characteristics and layouts pins per flat source.
    """
    if not direct_enabled():
        raise ValueError('behavior replay requires the direct builder')
    if inventory(root) != panel:
        raise ValueError('changed inventory')
    files = sealed(root, {'path': 'inventory.json', 'sha256': panel.digest})
    documents = sealed(root, files['documents'])
    linked = sealed(root, linked_document)
    historical, held = True, set(panel.held)
    if review is not None:
        documents, historical, held = replay_documents(root, panel, review, documents, linked)
    support = sealed(root, files['linked'])
    cards: dict[str, Row] = {}
    for pin in catalogs:
        for key, card in sealed(root, pin).items():
            if key not in panel.inputs and key != 'linked':
                continue
            if key in cards:
                raise ValueError(f'duplicate characteristics for {key}')
            expected = support if key == 'linked' else panel.inputs[key]
            if card_input(card) != expected:
                raise ValueError(f'changed characteristics source for {key}')
            cards[key] = card
    if 'linked' in panel.inputs or not {*documents, 'linked'} <= cards.keys():
        raise ValueError('missing or ambiguous certified or linked characteristics')
    backs: dict[str, ReviewedBack] = {}
    if face_supplements is not None:
        from tools.whole_card_faces import reviewed_back

        if review is None or not isinstance(face_supplements, dict) or not face_supplements.keys() <= documents.keys():
            raise ValueError('face supplements require reviewed certified sources')
        # Use the question digest authorized by the same ledger that promoted the documents.
        campaign = study_object((root / 'campaign.json').read_bytes())
        questions = sealed(root, {'path': campaign['questions']['path'], 'sha256': sealed(root, review)['questions']})
        backs = {key: reviewed_back(root, key, cards[key], questions, pins) for key, pins in face_supplements.items()}
    schema = Extraction.model_json_schema()
    events = set(load_assets().events)
    frames = {
        key: _frame(cards[key], document, schema, events, back=backs.get(key), historical=historical)
        for key, document in documents.items()
    }
    return Replay(
        {key: frame for key, frame in frames.items() if key not in held},
        {key: card['oracle_id'] for key, card in panel.inputs.items() if key in held},
        _frame(cards['linked'], linked, schema, events, historical=historical),
        panel.digest,
        tuple(pin['sha256'] for pin in catalogs),
        linked_document['sha256'],
        review['sha256'] if review is not None else None,
        held_frames={key: frame for key, frame in frames.items() if key in held},
        face_digests={
            key: {role: pin['sha256'] for role, pin in pins.items()} for key, pins in (face_supplements or {}).items()
        },
    )
